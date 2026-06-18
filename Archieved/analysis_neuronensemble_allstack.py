import argparse
import os
import sys
import os.path as osp
import random
import copy
import json
from sklearn.svm import LinearSVC


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
OBJECT_DIR = os.path.join(PROJECT_ROOT, "object")
if OBJECT_DIR not in sys.path:
    sys.path.insert(0, OBJECT_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

import network
import loss
from data_list import ImageList


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("true", "1", "yes", "y", "t"):
        return True
    if v in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def op_copy(optimizer):
    for param_group in optimizer.param_groups:
        param_group["lr0"] = param_group["lr"]
    return optimizer


def lr_scheduler(optimizer, iter_num, max_iter, gamma=10, power=0.75):
    decay = (1 + gamma * iter_num / max_iter) ** (-power)
    for param_group in optimizer.param_groups:
        param_group["lr"] = param_group["lr0"] * decay
        param_group["weight_decay"] = 1e-3
        param_group["momentum"] = 0.9
        param_group["nesterov"] = True
    return optimizer


def image_train(resize_size=256, crop_size=224):
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])


def image_test(resize_size=256, crop_size=224):
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        normalize,
    ])


def print_args(args):
    s = "==========================================\n"
    for arg, content in args.__dict__.items():
        if arg == "out_file":
            continue
        s += "{}:{}\n".format(arg, content)
    return s


def save_loss_history(output_dir, savename, train_loss_history, val_loss_history):
    np.savez(
        osp.join(output_dir, f"loss_history_{savename}.npz"),
        train_loss=np.asarray(train_loss_history, dtype=np.float32),
        val_loss=np.asarray(val_loss_history, dtype=np.float32),
    )


def save_loss_curve(output_dir, savename, train_loss_history, val_loss_history):
    if len(train_loss_history) == 0:
        return
    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(train_loss_history) + 1), train_loss_history, label="train")
    plt.plot(np.arange(1, len(val_loss_history) + 1), val_loss_history, label="val")
    plt.xlabel("Eval step")
    plt.ylabel("Loss")
    plt.title(f"Loss ({savename})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(osp.join(output_dir, f"loss_curve_{savename}.png"), dpi=200)
    plt.close()


def _extract_label(line):
    return int(str(line).strip().split()[-1])


def stratified_split_lines(lines, seed):
    labels = np.array([_extract_label(x) for x in lines])
    indices = np.arange(len(lines))

    train_idx, temp_idx, train_y, temp_y = train_test_split(
        indices,
        labels,
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )

    val_idx, test_idx, _, _ = train_test_split(
        temp_idx,
        temp_y,
        test_size=0.5,
        random_state=seed,
        stratify=temp_y,
    )

    train_txt = [lines[i] for i in train_idx]
    val_txt = [lines[i] for i in val_idx]
    test_txt = [lines[i] for i in test_idx]

    return train_txt, val_txt, test_txt


def data_load(args):
    dsets = {}
    dset_loaders = {}
    train_bs = args.batch_size

    if not osp.exists(args.t_dset_path):
        raise FileNotFoundError(f"target list not found: {args.t_dset_path}")

    txt_all = open(args.t_dset_path).readlines()
    train_txt, val_txt, test_txt = stratified_split_lines(txt_all, args.seed)

    dsets["train"] = ImageList(train_txt, transform=image_train())
    dset_loaders["train"] = DataLoader(
        dsets["train"],
        batch_size=train_bs,
        shuffle=True,
        num_workers=args.worker,
        drop_last=False,
    )

    dsets["val"] = ImageList(val_txt, transform=image_test())
    dset_loaders["val"] = DataLoader(
        dsets["val"],
        batch_size=train_bs * 2,
        shuffle=False,
        num_workers=args.worker,
        drop_last=False,
    )

    dsets["test"] = ImageList(test_txt, transform=image_test())
    dset_loaders["test"] = DataLoader(
        dsets["test"],
        batch_size=train_bs * 2,
        shuffle=False,
        num_workers=args.worker,
        drop_last=False,
    )

    dsets["train_eval"] = ImageList(train_txt, transform=image_test())
    dset_loaders["train_eval"] = DataLoader(
        dsets["train_eval"],
        batch_size=train_bs * 2,
        shuffle=False,
        num_workers=args.worker,
        drop_last=False,
    )

    return dset_loaders, train_txt, val_txt, test_txt


def cal_acc(loader, netF, netB, netC, args):
    start_test = True
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_n = 0

    with torch.no_grad():
        iter_test = iter(loader)
        for _ in range(len(loader)):
            data = next(iter_test)
            inputs = data[0].to(args.device)
            labels = data[1].to(args.device)

            outputs = netC(netB(netF(inputs)))
            batch_loss = criterion(outputs, labels)

            bs = inputs.size(0)
            total_loss += batch_loss.item() * bs
            total_n += bs

            if start_test:
                all_output = outputs.float().cpu()
                all_label = labels.long().cpu()
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_label = torch.cat((all_label, labels.long().cpu()), 0)

    _, predict = torch.max(all_output, 1)
    accuracy = torch.sum(torch.squeeze(predict).long() == all_label).item() / float(all_label.size()[0])
    mean_ent = torch.mean(loss.Entropy(nn.Softmax(dim=1)(all_output))).cpu().data.item()
    avg_loss = total_loss / max(total_n, 1)
    return accuracy * 100, mean_ent, avg_loss


def build_model(args):
    netF = network.ResBase(res_name="resnet50").to(args.device)

    netB = network.feat_bottleneck(
        type="bn",
        feature_dim=netF.in_features,
        bottleneck_dim=args.bottleneck,
    ).to(args.device)

    netC = network.feat_classifier(
        type="wn",
        class_num=args.class_num,
        bottleneck_dim=args.bottleneck,
    ).to(args.device)

    return netF, netB, netC


def init_module_random(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
        if m.weight is not None:
            nn.init.ones_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    elif isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def randomize_model(netF, netB, netC):
    netF.apply(init_module_random)
    netB.apply(init_module_random)
    netC.apply(init_module_random)


def load_source_weights(netF, netB, netC, source_dir):
    pathF = osp.join(source_dir, "source_F.pt")
    pathB = osp.join(source_dir, "source_B.pt")
    pathC = osp.join(source_dir, "source_C.pt")

    if not osp.exists(pathF):
        raise FileNotFoundError(f"missing source checkpoint: {pathF}")
    if not osp.exists(pathB):
        raise FileNotFoundError(f"missing source checkpoint: {pathB}")
    if not osp.exists(pathC):
        raise FileNotFoundError(f"missing source checkpoint: {pathC}")

    netF.load_state_dict(torch.load(pathF, map_location="cpu"))
    netB.load_state_dict(torch.load(pathB, map_location="cpu"))
    netC.load_state_dict(torch.load(pathC, map_location="cpu"))


def load_source_model_from_dir(args, source_dir):
    netF, netB, netC = build_model(args)
    load_source_weights(netF, netB, netC, source_dir)
    netF.eval()
    netB.eval()
    netC.eval()
    return netF, netB, netC


def load_source_model_for_eval(args):
    return load_source_model_from_dir(args, args.output_dir_src)


def get_optimizer_all(netF, netB, netC, args):
    param_group = []

    for _, v in netF.named_parameters():
        if v.requires_grad:
            param_group += [{"params": v, "lr": args.lr * args.lr_backbone_mult}]

    for _, v in netB.named_parameters():
        if v.requires_grad:
            param_group += [{"params": v, "lr": args.lr}]

    for _, v in netC.named_parameters():
        if v.requires_grad:
            param_group += [{"params": v, "lr": args.lr}]

    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)
    return optimizer


def train_model(args, dset_loaders, init_mode, save_prefix, source_dir=None):
    netF, netB, netC = build_model(args)

    if init_mode == "finetune":
        if source_dir is None:
            source_dir = args.output_dir_src
        load_source_weights(netF, netB, netC, source_dir)

        netF.eval()
        for p in netF.parameters():
            p.requires_grad = False

        netB.train()
        for p in netB.parameters():
            p.requires_grad = True

        netC.train()
        for p in netC.parameters():
            p.requires_grad = True

        param_group = []
        for _, v in netB.named_parameters():
            if v.requires_grad:
                param_group += [{"params": v, "lr": args.lr}]
        for _, v in netC.named_parameters():
            if v.requires_grad:
                param_group += [{"params": v, "lr": args.lr}]

        optimizer = optim.SGD(param_group)
        optimizer = op_copy(optimizer)

    elif init_mode == "scratch":
        netF.train()
        for p in netF.parameters():
            p.requires_grad = True

        netB.train()
        for p in netB.parameters():
            p.requires_grad = True

        netC.train()
        for p in netC.parameters():
            p.requires_grad = True

        optimizer = get_optimizer_all(netF, netB, netC, args)

    else:
        raise ValueError(f"unknown init_mode: {init_mode}")

    criterion = nn.CrossEntropyLoss()

    max_iter = args.max_epoch * len(dset_loaders["train"])
    interval_iter = max(1, max_iter // args.interval)
    iter_num = 0

    step_train_loss_sum = 0.0
    step_train_count = 0
    train_loss_history = []
    val_loss_history = []

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_netF = None
    best_netB = None
    best_netC = None

    iter_target = iter(dset_loaders["train"])

    while iter_num < max_iter:
        try:
            inputs_target, labels_target = next(iter_target)
        except StopIteration:
            iter_target = iter(dset_loaders["train"])
            inputs_target, labels_target = next(iter_target)

        if inputs_target.size(0) == 1:
            continue

        inputs_target = inputs_target.to(args.device)
        labels_target = labels_target.to(args.device)

        iter_num += 1
        lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

        outputs_target = netC(netB(netF(inputs_target)))
        classifier_loss = criterion(outputs_target, labels_target)

        optimizer.zero_grad()
        classifier_loss.backward()
        optimizer.step()

        bs = inputs_target.size(0)
        step_train_loss_sum += classifier_loss.item() * bs
        step_train_count += bs

        if iter_num % interval_iter == 0 or iter_num == max_iter:
            netF.eval()
            netB.eval()
            netC.eval()

            val_acc, _, val_loss = cal_acc(dset_loaders["val"], netF, netB, netC, args)
            avg_train_loss = step_train_loss_sum / max(step_train_count, 1)

            train_loss_history.append(avg_train_loss)
            val_loss_history.append(val_loss)

            log_str = (
                "[{}] Task: {}, Iter:{}/{}; Val Accuracy = {:.2f}%; "
                "Train Loss = {:.4f}; Val Loss = {:.4f}"
            ).format(init_mode, args.name, iter_num, max_iter, val_acc, avg_train_loss, val_loss)

            args.out_file.write(log_str + "\n")
            args.out_file.flush()
            print(log_str)

            if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_netF = copy.deepcopy(netF.state_dict())
                best_netB = copy.deepcopy(netB.state_dict())
                best_netC = copy.deepcopy(netC.state_dict())

            if init_mode == "finetune":
                netF.eval()
                netB.train()
                netC.train()
            else:
                netF.train()
                netB.train()
                netC.train()

            step_train_loss_sum = 0.0
            step_train_count = 0

    if best_netF is None:
        raise RuntimeError(f"{init_mode} training failed: no best checkpoint captured.")

    netF.load_state_dict(best_netF)
    netB.load_state_dict(best_netB)
    netC.load_state_dict(best_netC)

    netF.eval()
    netB.eval()
    netC.eval()

    test_acc, _, test_loss = cal_acc(dset_loaders["test"], netF, netB, netC, args)

    final_log = (
        "[{}] Best Val Accuracy = {:.2f}%; Best Val Loss = {:.4f}; "
        "Final Test Accuracy = {:.2f}%; Final Test Loss = {:.4f}"
    ).format(init_mode, best_val_acc, best_val_loss, test_acc, test_loss)

    args.out_file.write(final_log + "\n")
    args.out_file.flush()
    print(final_log)

    save_loss_history(args.output_dir, save_prefix, train_loss_history, val_loss_history)
    save_loss_curve(args.output_dir, save_prefix, train_loss_history, val_loss_history)

    if args.issave:
        torch.save(netF.state_dict(), osp.join(args.output_dir, f"{save_prefix}_F.pt"))
        torch.save(netB.state_dict(), osp.join(args.output_dir, f"{save_prefix}_B.pt"))
        torch.save(netC.state_dict(), osp.join(args.output_dir, f"{save_prefix}_C.pt"))

    return netF, netB, netC, {
        "best_val_acc": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "test_acc": float(test_acc),
        "test_loss": float(test_loss),
    }


@torch.no_grad()
def extract_bottleneck_features(loader, netF, netB, args):
    netF.eval()
    netB.eval()

    all_feat = []
    all_label = []

    for data in loader:
        inputs = data[0].to(args.device)
        labels = data[1].long()

        feat = netB(netF(inputs))
        all_feat.append(feat.cpu().numpy())
        all_label.append(labels.numpy())

    all_feat = np.concatenate(all_feat, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    return all_feat, all_label


@torch.no_grad()
def extract_onehot_outputs(loader, netF, netB, netC, args):
    netF.eval()
    netB.eval()
    netC.eval()

    all_onehot = []
    all_label = []

    for data in loader:
        inputs = data[0].to(args.device)
        labels = data[1].long()

        logits = netC(netB(netF(inputs)))
        pred = torch.argmax(logits, dim=1)

        onehot = torch.zeros(
            pred.size(0),
            args.class_num,
            device=pred.device,
            dtype=torch.float32,
        )
        onehot.scatter_(1, pred.view(-1, 1), 1.0)

        all_onehot.append(onehot.cpu().numpy())
        all_label.append(labels.numpy())

    all_onehot = np.concatenate(all_onehot, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    return all_onehot, all_label


def extract_mixed_features(loader, bottleneck_model_list, onehot_model_list, args):
    feat_list = []
    block_info = []
    ref_y = None
    cur_start = 0

    for model_name, netF, netB in bottleneck_model_list:
        feat, y = extract_bottleneck_features(loader, netF, netB, args)

        if ref_y is None:
            ref_y = y
        elif not np.array_equal(ref_y, y):
            raise RuntimeError(f"labels mismatch for bottleneck model {model_name}")

        feat_list.append(feat)

        cur_end = cur_start + feat.shape[1]
        block_info.append({
            "name": model_name,
            "type": "bottleneck",
            "start": cur_start,
            "end": cur_end,
            "dim": int(feat.shape[1]),
        })
        cur_start = cur_end

    for model_name, netF, netB, netC in onehot_model_list:
        feat, y = extract_onehot_outputs(loader, netF, netB, netC, args)

        if ref_y is None:
            ref_y = y
        elif not np.array_equal(ref_y, y):
            raise RuntimeError(f"labels mismatch for onehot model {model_name}")

        feat_list.append(feat)

        cur_end = cur_start + feat.shape[1]
        block_info.append({
            "name": model_name,
            "type": "output_onehot",
            "start": cur_start,
            "end": cur_end,
            "dim": int(feat.shape[1]),
        })
        cur_start = cur_end

    X = np.concatenate(feat_list, axis=1)
    return X, ref_y, block_info


class MixedFeaturePreprocessor:
    def __init__(self, block_info):
        self.block_info = block_info
        self.scaler = StandardScaler()
        self.bottleneck_idx = None
        self.onehot_idx = None

    def fit(self, X):
        bottleneck_indices = []
        onehot_indices = []

        for block in self.block_info:
            idx = list(range(block["start"], block["end"]))
            if block["type"] == "bottleneck":
                bottleneck_indices.extend(idx)
            elif block["type"] == "output_onehot":
                onehot_indices.extend(idx)
            else:
                raise ValueError(f"unknown block type: {block['type']}")

        self.bottleneck_idx = np.asarray(bottleneck_indices, dtype=np.int64)
        self.onehot_idx = np.asarray(onehot_indices, dtype=np.int64)

        if len(self.bottleneck_idx) > 0:
            self.scaler.fit(X[:, self.bottleneck_idx])

        return self

    def transform(self, X):
        X_out = X.astype(np.float32).copy()

        if len(self.bottleneck_idx) > 0:
            X_out[:, self.bottleneck_idx] = self.scaler.transform(
                X[:, self.bottleneck_idx]
            ).astype(np.float32)

        return X_out


def fit_second_stage_models(X_train, y_train, X_val, y_val, class_num, block_info, args):
    preprocessor = MixedFeaturePreprocessor(block_info)
    preprocessor.fit(X_train)

    X_train_std = preprocessor.transform(X_train)
    X_val_std = preprocessor.transform(X_val)

    C_list = [float(x) for x in args.C_list.split(",")]

    best_model = None
    best_info = None
    best_kind = None
    best_val_acc = -1.0
    best_val_loss = float("inf")
    all_results = []

    # 1) L2 Logistic Regression
    for C in C_list:
        clf = LogisticRegression(
            C=C,
            penalty="l2",
            solver="lbfgs",
            max_iter=args.logreg_max_iter,
            random_state=args.seed,
            n_jobs=args.logreg_n_jobs,
        )
        clf.fit(X_train_std, y_train)

        val_prob = clf.predict_proba(X_val_std)
        val_pred = np.argmax(val_prob, axis=1)

        val_acc = accuracy_score(y_val, val_pred) * 100.0
        val_ce = log_loss(y_val, val_prob, labels=np.arange(class_num))

        result = {
            "model": "logistic_l2",
            "C": float(C),
            "val_acc": float(val_acc),
            "val_logloss": float(val_ce),
        }
        all_results.append(result)

        log_str = (
            "[logistic-l2] C={:.6g}; Val Accuracy={:.2f}%; Val CE={:.6f}"
        ).format(C, val_acc, val_ce)
        args.out_file.write(log_str + "\n")
        args.out_file.flush()
        print(log_str)

        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_ce < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_ce
            best_model = clf
            best_info = result
            best_kind = "linear_prob"

    # 2) Linear SVM
    for C in C_list:
        clf = LinearSVC(
            C=C,
            penalty="l2",
            loss="squared_hinge",
            max_iter=args.svm_max_iter,
            random_state=args.seed,
        )
        clf.fit(X_train_std, y_train)

        val_pred = clf.predict(X_val_std)
        val_acc = accuracy_score(y_val, val_pred) * 100.0

        result = {
            "model": "linear_svm",
            "C": float(C),
            "val_acc": float(val_acc),
            "val_logloss": None,
        }
        all_results.append(result)

        log_str = "[linear-svm] C={:.6g}; Val Accuracy={:.2f}%".format(C, val_acc)
        args.out_file.write(log_str + "\n")
        args.out_file.flush()
        print(log_str)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = float("inf")
            best_model = clf
            best_info = result
            best_kind = "linear_svm"

    return preprocessor, best_model, best_kind, best_info, all_results



def eval_second_stage_model(preprocessor, clf, model_kind, X, y, class_num):
    X_use = preprocessor.transform(X)

    if model_kind == "linear_prob":
        prob = clf.predict_proba(X_use)
        pred = np.argmax(prob, axis=1)
        acc = accuracy_score(y, pred) * 100.0
        ce = log_loss(y, prob, labels=np.arange(class_num))
        return {"acc": float(acc), "logloss": float(ce)}

    elif model_kind == "linear_svm":
        pred = clf.predict(X_use)
        acc = accuracy_score(y, pred) * 100.0
        return {"acc": float(acc), "logloss": None}

    else:
        raise ValueError(f"unknown model_kind: {model_kind}")


def save_second_stage_model(clf, preprocessor, block_info, best_model_kind, args):
    import joblib

    save_path = osp.join(args.output_dir, f"best_second_stage_model_{args.savename}.joblib")
    joblib.dump(
        {
            "model": clf,
            "model_kind": best_model_kind,
            "preprocessor": preprocessor,
            "block_info": block_info,
        },
        save_path,
    )

    with open(osp.join(args.output_dir, f"feature_blocks_{args.savename}.json"), "w") as f:
        json.dump(block_info, f, indent=2)

    if hasattr(clf, "coef_"):
        coef = clf.coef_.astype(np.float32)
        intercept = clf.intercept_.astype(np.float32)
        feature_l2 = np.linalg.norm(coef, axis=0).astype(np.float32)

        save_dict = {
            "coef": coef,
            "intercept": intercept,
            "feature_l2": feature_l2,
            "block_names": np.array([b["name"] for b in block_info], dtype=object),
            "block_types": np.array([b["type"] for b in block_info], dtype=object),
            "block_starts": np.array([b["start"] for b in block_info], dtype=np.int32),
            "block_ends": np.array([b["end"] for b in block_info], dtype=np.int32),
        }

        if len(preprocessor.bottleneck_idx) > 0:
            save_dict["bottleneck_mean"] = preprocessor.scaler.mean_.astype(np.float32)
            save_dict["bottleneck_scale"] = preprocessor.scaler.scale_.astype(np.float32)
            save_dict["bottleneck_idx"] = preprocessor.bottleneck_idx.astype(np.int32)

        if len(preprocessor.onehot_idx) > 0:
            save_dict["onehot_idx"] = preprocessor.onehot_idx.astype(np.int32)

        block_norm_summary = {}

        for block in block_info:
            name = block["name"]
            start = block["start"]
            end = block["end"]
            block_coef = coef[:, start:end]

            save_dict[f"class_block_l2__{name}"] = np.linalg.norm(
                block_coef, axis=1
            ).astype(np.float32)

            block_norm_summary[name] = {
                "type": block["type"],
                "start": int(start),
                "end": int(end),
                "dim": int(block["dim"]),
                "fro_norm": float(np.linalg.norm(block_coef, ord="fro")),
                "mean_feature_l2": float(feature_l2[start:end].mean()),
                "max_feature_l2": float(feature_l2[start:end].max()),
            }

        np.savez(
            osp.join(args.output_dir, f"linear_coef_analysis_{args.savename}.npz"),
            **save_dict,
        )

        with open(osp.join(args.output_dir, f"linear_coef_norm_summary_{args.savename}.json"), "w") as f:
            json.dump(block_norm_summary, f, indent=2)

def run_one_task(args):
    dset_loaders, train_txt, val_txt, test_txt = data_load(args)

    args.out_file.write(f"Train size: {len(train_txt)}\n")
    args.out_file.write(f"Val size: {len(val_txt)}\n")
    args.out_file.write(f"Test size: {len(test_txt)}\n")
    args.out_file.flush()

    names = ["Art", "Clipart", "Product", "RealWorld"]
    letters = [x[0].upper() for x in names]

    cur_src_letter = names[args.s][0].upper()
    cur_tgt_letter = args.name[1].upper()

    srcF, srcB, srcC = load_source_model_for_eval(args)
    src_val_acc, _, src_val_loss = cal_acc(dset_loaders["val"], srcF, srcB, srcC, args)
    src_test_acc, _, src_test_loss = cal_acc(dset_loaders["test"], srcF, srcB, srcC, args)

    source_log = (
        "[source-zero-bottleneck] Val Accuracy = {:.2f}%; Val Loss = {:.4f}; "
        "Test Accuracy = {:.2f}%; Test Loss = {:.4f}"
    ).format(src_val_acc, src_val_loss, src_test_acc, src_test_loss)
    args.out_file.write(source_log + "\n")
    args.out_file.flush()
    print(source_log)

    ftF, ftB, ftC, finetune_stats = train_model(
        args=args,
        dset_loaders=dset_loaders,
        init_mode="finetune",
        save_prefix="finetuneBC_best_" + args.savename,
    )

    scF, scB, scC, scratch_stats = train_model(
        args=args,
        dset_loaders=dset_loaders,
        init_mode="scratch",
        save_prefix="scratch_best_" + args.savename,
    )

    extra_onehot_models = []
    extra_onehot_summary = {}

    for letter in letters:
        if letter == cur_src_letter:
            continue
        if letter == cur_tgt_letter:
            continue

        extra_source_dir = osp.join(args.output_src, "uda", "office-home", letter)
        if not osp.exists(extra_source_dir):
            raise FileNotFoundError(f"extra source checkpoint dir not found: {extra_source_dir}")

        model_name = f"finetune{letter}_on_{cur_tgt_letter}_onehot"

        fF, fB, fC, f_stats = train_model(
            args=args,
            dset_loaders=dset_loaders,
            init_mode="finetune",
            save_prefix=f"{model_name}_{args.savename}",
            source_dir=extra_source_dir,
        )

        extra_onehot_models.append((model_name, fF, fB, fC))
        extra_onehot_summary[model_name] = f_stats

    bottleneck_model_list = [
        (f"zeroshot{cur_src_letter}_bottleneck", srcF, srcB),
        (f"finetune{cur_src_letter}_on_{cur_tgt_letter}_bottleneck", ftF, ftB),
        ("scratch_imagenet_bottleneck", scF, scB),
    ]

    onehot_model_list = extra_onehot_models

    args.out_file.write(
        "Bottleneck feature sources: "
        + ", ".join([x[0] for x in bottleneck_model_list])
        + "\n"
    )
    args.out_file.write(
        "Output-onehot feature sources: "
        + ", ".join([x[0] for x in onehot_model_list])
        + "\n"
    )
    args.out_file.flush()

    X_train, y_train, block_info = extract_mixed_features(
        dset_loaders["train_eval"],
        bottleneck_model_list,
        onehot_model_list,
        args,
    )
    X_val, y_val, _ = extract_mixed_features(
        dset_loaders["val"],
        bottleneck_model_list,
        onehot_model_list,
        args,
    )
    X_test, y_test, _ = extract_mixed_features(
        dset_loaders["test"],
        bottleneck_model_list,
        onehot_model_list,
        args,
    )

    feat_log = "[feature] train={}, val={}, test={}, dim={}".format(
        X_train.shape[0],
        X_val.shape[0],
        X_test.shape[0],
        X_train.shape[1],
    )
    args.out_file.write(feat_log + "\n")
    args.out_file.flush()
    print(feat_log)

    if args.save_features:
        np.savez(
            osp.join(args.output_dir, f"mixed_features_{args.savename}.npz"),
            X_train=X_train.astype(np.float32),
            y_train=y_train.astype(np.int64),
            X_val=X_val.astype(np.float32),
            y_val=y_val.astype(np.int64),
            X_test=X_test.astype(np.float32),
            y_test=y_test.astype(np.int64),
        )

        with open(osp.join(args.output_dir, f"feature_blocks_{args.savename}.json"), "w") as f:
            json.dump(block_info, f, indent=2)

    preprocessor, clf, best_model_kind, best_model_info, all_second_stage_results = fit_second_stage_models(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        class_num=args.class_num,
        block_info=block_info,
        args=args,
    )

    train_metrics = eval_second_stage_model(preprocessor, clf, best_model_kind, X_train, y_train, args.class_num)
    val_metrics = eval_second_stage_model(preprocessor, clf, best_model_kind, X_val, y_val, args.class_num)
    test_metrics = eval_second_stage_model(preprocessor, clf, best_model_kind, X_test, y_test, args.class_num)

    final_log = (
        "[best-second-stage] model={}; "
        "Train Acc={:.2f}% Train CE={}; "
        "Val Acc={:.2f}% Val CE={}; "
        "Test Acc={:.2f}% Test CE={}"
    ).format(
        best_model_info["model"],
        train_metrics["acc"], train_metrics["logloss"],
        val_metrics["acc"], val_metrics["logloss"],
        test_metrics["acc"], test_metrics["logloss"],
    )
    args.out_file.write(final_log + "\n")
    args.out_file.flush()
    print(final_log)

    with open(osp.join(args.output_dir, f"second_stage_all_results_{args.savename}.json"), "w") as f:
        json.dump(all_second_stage_results, f, indent=2)

    save_second_stage_model(
        clf=clf,
        preprocessor=preprocessor,
        block_info=block_info,
        best_model_kind=best_model_kind,
        args=args,
    )

    summary = {
        "task": args.name,
        "feature_design": {
            "bottleneck_models": [x[0] for x in bottleneck_model_list],
            "output_onehot_models": [x[0] for x in onehot_model_list],
            "block_info": block_info,
        },
        "source_zeroshot": {
            "val_acc": float(src_val_acc),
            "val_loss": float(src_val_loss),
            "test_acc": float(src_test_acc),
            "test_loss": float(src_test_loss),
        },
        "finetune_current_source": finetune_stats,
        "scratch": scratch_stats,
        "extra_onehot_finetune": extra_onehot_summary,
        "best_second_stage": best_model_info,
        "best_second_stage_kind": best_model_kind,
        "second_stage_ensemble": {
            "train_acc": train_metrics["acc"],
            "train_logloss": train_metrics["logloss"],
            "val_acc": val_metrics["acc"],
            "val_logloss": val_metrics["logloss"],
            "test_acc": test_metrics["acc"],
            "test_logloss": test_metrics["logloss"],
            "feature_dim": int(X_train.shape[1]),
        },
    }

    with open(osp.join(args.output_dir, f"summary_{args.savename}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mixed bottleneck + output-onehot ensemble on Office-Home"
    )

    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--cpu", type=str2bool, default=False)

    parser.add_argument("--s", type=int, default=0, help="source domain index")
    parser.add_argument("--max_epoch", type=int, default=50)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--worker", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--lr_backbone_mult", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2020)

    parser.add_argument("--bottleneck", type=int, default=256)
    parser.add_argument("--logreg_max_iter", type=int, default=3000)
    parser.add_argument("--logreg_n_jobs", type=int, default=-1)
    parser.add_argument("--save_features", type=str2bool, default=True)

    parser.add_argument("--C_list", type=str, default="0.001,0.003,0.01,0.03,0.1")

    parser.add_argument("--svm_max_iter", type=int, default=5000)

   

    parser.add_argument(
        "--output",
        type=str,
        default=osp.join(PROJECT_ROOT, "object", "ckps", "mixed_bottleneck_onehot_logreg"),
    )
    parser.add_argument(
        "--output_src",
        type=str,
        default=osp.join(PROJECT_ROOT, "object", "ckps", "source"),
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=osp.join(PROJECT_ROOT, "object", "data", "office-home"),
    )
    parser.add_argument("--issave", type=str2bool, default=True)

    args = parser.parse_args()

    names = ["Art", "Clipart", "Product", "RealWorld"]
    args.class_num = 65

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))

    seed_all(args.seed)

    for t in range(len(names)):
        if t == args.s:
            continue

        args.t_dset_path = osp.join(args.data_root, names[t] + "_list.txt")
        args.output_dir_src = osp.join(args.output_src, "uda", "office-home", names[args.s][0].upper())
        args.output_dir = osp.join(
            args.output,
            "uda",
            "office-home",
            names[args.s][0].upper() + names[t][0].upper(),
        )
        args.name = names[args.s][0].upper() + names[t][0].upper()
        args.savename = "mixed_bottleneck_onehot_L2LogReg_LinearSVM_stratified801010"

        os.makedirs(args.output_dir, exist_ok=True)

        args.out_file = open(osp.join(args.output_dir, "log_" + args.savename + ".txt"), "w")
        args.out_file.write(print_args(args) + "\n")
        args.out_file.flush()

        print(f"Running mixed bottleneck + onehot ensemble: source={names[args.s]} -> target={names[t]}")
        run_one_task(args)

        args.out_file.close()