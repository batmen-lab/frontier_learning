import argparse
import os
import sys
import os.path as osp
import random
import copy
import json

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


def train_model(args, dset_loaders, init_mode, save_prefix):
    netF, netB, netC = build_model(args)

    if init_mode == "finetune":
        load_source_weights(netF, netB, netC, args.output_dir_src)

        # freeze F and B, only train C
        netF.eval()
        for _, v in netF.named_parameters():
            v.requires_grad = False

        netB.eval()
        for _, v in netB.named_parameters():
            v.requires_grad = False

        netC.train()
        for _, v in netC.named_parameters():
            v.requires_grad = True

        param_group = []
        for _, v in netC.named_parameters():
            if v.requires_grad:
                param_group += [{"params": v, "lr": args.lr}]

    elif init_mode == "scratch":
        # current setting: ImageNet init target-only, full training
        netF.train()
        for _, v in netF.named_parameters():
            v.requires_grad = True

        netB.train()
        for _, v in netB.named_parameters():
            v.requires_grad = True

        netC.train()
        for _, v in netC.named_parameters():
            v.requires_grad = True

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

    else:
        raise ValueError(f"unknown init_mode: {init_mode}")

    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)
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

    while iter_num < max_iter:
        try:
            inputs_target, labels_target = next(iter_target)
        except:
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
                netB.eval()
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


def load_source_model_for_eval(args):
    netF, netB, netC = build_model(args)
    load_source_weights(netF, netB, netC, args.output_dir_src)
    netF.eval()
    netB.eval()
    netC.eval()
    return netF, netB, netC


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


def extract_concat_features(loader, model_triplet, args):
    (srcF, srcB), (ftF, ftB), (scF, scB) = model_triplet

    src_feat, y = extract_bottleneck_features(loader, srcF, srcB, args)
    ft_feat, y2 = extract_bottleneck_features(loader, ftF, ftB, args)
    sc_feat, y3 = extract_bottleneck_features(loader, scF, scB, args)

    if not (np.array_equal(y, y2) and np.array_equal(y, y3)):
        raise RuntimeError("labels mismatch while extracting bottleneck features")

    X = np.concatenate([src_feat, ft_feat, sc_feat], axis=1)
    return X, y


class EnsembleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, class_num, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, class_num),
        )

    def forward(self, x):
        return self.net(x)


def make_tensor_data(X, y, device):
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.long, device=device)
    return X_tensor, y_tensor


@torch.no_grad()
def eval_mlp(model, X, y, batch_size, class_num, device):
    model.eval()

    if isinstance(X, np.ndarray):
        X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    else:
        X_tensor = X.to(device)

    logits_list = []
    n = X_tensor.size(0)

    for i in range(0, n, batch_size):
        xb = X_tensor[i:i + batch_size]
        logits = model(xb)
        logits_list.append(logits)

    logits = torch.cat(logits_list, dim=0)
    prob = torch.softmax(logits, dim=1).cpu().numpy()
    pred = np.argmax(prob, axis=1)

    acc = accuracy_score(y, pred) * 100.0
    ce = log_loss(y, prob, labels=np.arange(class_num))

    return {
        "acc": float(acc),
        "logloss": float(ce),
    }


def fit_mlp_ensemble(X_train, y_train, X_val, y_val, class_num, args):
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_val_std = scaler.transform(X_val)

    input_dim = X_train_std.shape[1]

    hidden_dim_list = [128, 256]
    wd_list = [1e-4, 1e-3]

    best_model_state = None
    best_hidden_dim = None
    best_weight_decay = None
    best_val_acc = -1.0
    best_val_loss = float("inf")

    Xtr, ytr = make_tensor_data(X_train_std, y_train, args.device)
    n_train = Xtr.size(0)

    for hidden_dim in hidden_dim_list:
        for weight_decay in wd_list:
            model = EnsembleMLP(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                class_num=class_num,
                dropout=args.mlp_dropout,
            ).to(args.device)

            optimizer = optim.AdamW(
                model.parameters(),
                lr=args.mlp_lr,
                weight_decay=weight_decay,
            )
            criterion = nn.CrossEntropyLoss()

            best_local_state = None
            best_local_val_acc = -1.0
            best_local_val_loss = float("inf")
            patience_count = 0

            for epoch in range(args.mlp_epochs):
                model.train()

                perm = torch.randperm(n_train, device=args.device)
                epoch_loss_sum = 0.0
                epoch_count = 0

                for i in range(0, n_train, args.mlp_batch_size):
                    idx = perm[i:i + args.mlp_batch_size]
                    xb = Xtr[idx]
                    yb = ytr[idx]

                    logits = model(xb)
                    loss_ce = criterion(logits, yb)

                    optimizer.zero_grad()
                    loss_ce.backward()
                    optimizer.step()

                    bs = xb.size(0)
                    epoch_loss_sum += loss_ce.item() * bs
                    epoch_count += bs

                val_metrics = eval_mlp(
                    model=model,
                    X=X_val_std,
                    y=y_val,
                    batch_size=args.mlp_batch_size,
                    class_num=class_num,
                    device=args.device,
                )

                log_str = (
                    "[mlp] hidden_dim={}; wd={:.1e}; epoch={}/{}; "
                    "Train CE={:.6f}; Val Acc={:.2f}%; Val CE={:.6f}"
                ).format(
                    hidden_dim,
                    weight_decay,
                    epoch + 1,
                    args.mlp_epochs,
                    epoch_loss_sum / max(epoch_count, 1),
                    val_metrics["acc"],
                    val_metrics["logloss"],
                )
                args.out_file.write(log_str + "\n")
                args.out_file.flush()
                print(log_str)

                if (
                    val_metrics["acc"] > best_local_val_acc
                    or (
                        val_metrics["acc"] == best_local_val_acc
                        and val_metrics["logloss"] < best_local_val_loss
                    )
                ):
                    best_local_val_acc = val_metrics["acc"]
                    best_local_val_loss = val_metrics["logloss"]
                    best_local_state = copy.deepcopy(model.state_dict())
                    patience_count = 0
                else:
                    patience_count += 1

                if patience_count >= args.mlp_patience:
                    break

            if best_local_state is None:
                continue

            if (
                best_local_val_acc > best_val_acc
                or (
                    best_local_val_acc == best_val_acc
                    and best_local_val_loss < best_val_loss
                )
            ):
                best_val_acc = best_local_val_acc
                best_val_loss = best_local_val_loss
                best_model_state = copy.deepcopy(best_local_state)
                best_hidden_dim = hidden_dim
                best_weight_decay = weight_decay

    if best_model_state is None:
        raise RuntimeError("MLP ensemble training failed.")

    best_model = EnsembleMLP(
        input_dim=input_dim,
        hidden_dim=best_hidden_dim,
        class_num=class_num,
        dropout=args.mlp_dropout,
    ).to(args.device)
    best_model.load_state_dict(best_model_state)
    best_model.eval()

    return scaler, best_model, {
        "best_hidden_dim": int(best_hidden_dim),
        "best_weight_decay": float(best_weight_decay),
        "val_acc": float(best_val_acc),
        "val_logloss": float(best_val_loss),
    }


def run_one_task(args):
    dset_loaders, train_txt, val_txt, test_txt = data_load(args)

    args.out_file.write(f"Train size: {len(train_txt)}\n")
    args.out_file.write(f"Val size: {len(val_txt)}\n")
    args.out_file.write(f"Test size: {len(test_txt)}\n")
    args.out_file.flush()

    srcF, srcB, srcC = load_source_model_for_eval(args)
    src_val_acc, _, src_val_loss = cal_acc(dset_loaders["val"], srcF, srcB, srcC, args)
    src_test_acc, _, src_test_loss = cal_acc(dset_loaders["test"], srcF, srcB, srcC, args)

    source_log = (
        "[source] Val Accuracy = {:.2f}%; Val Loss = {:.4f}; "
        "Test Accuracy = {:.2f}%; Test Loss = {:.4f}"
    ).format(src_val_acc, src_val_loss, src_test_acc, src_test_loss)
    args.out_file.write(source_log + "\n")
    args.out_file.flush()
    print(source_log)

    ftF, ftB, ftC, finetune_stats = train_model(
        args=args,
        dset_loaders=dset_loaders,
        init_mode="finetune",
        save_prefix="finetune_best_" + args.savename,
    )

    scF, scB, scC, scratch_stats = train_model(
        args=args,
        dset_loaders=dset_loaders,
        init_mode="scratch",
        save_prefix="scratch_best_" + args.savename,
    )

    model_triplet = (
        (srcF, srcB),
        (ftF, ftB),
        (scF, scB),
    )

    X_train, y_train = extract_concat_features(dset_loaders["train_eval"], model_triplet, args)
    X_val, y_val = extract_concat_features(dset_loaders["val"], model_triplet, args)
    X_test, y_test = extract_concat_features(dset_loaders["test"], model_triplet, args)

    feat_log = "[feature] train={}, val={}, test={}, dim={}".format(
        X_train.shape[0], X_val.shape[0], X_test.shape[0], X_train.shape[1]
    )
    args.out_file.write(feat_log + "\n")
    args.out_file.flush()
    print(feat_log)

    if args.save_features:
        np.savez(
            osp.join(args.output_dir, f"bottleneck_features_{args.savename}.npz"),
            X_train=X_train.astype(np.float32),
            y_train=y_train.astype(np.int64),
            X_val=X_val.astype(np.float32),
            y_val=y_val.astype(np.int64),
            X_test=X_test.astype(np.float32),
            y_test=y_test.astype(np.int64),
        )

    scaler, clf, mlp_val_stats = fit_mlp_ensemble(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        class_num=args.class_num,
        args=args,
    )

    X_train_std = scaler.transform(X_train)
    X_val_std = scaler.transform(X_val)
    X_test_std = scaler.transform(X_test)

    train_metrics = eval_mlp(clf, X_train_std, y_train, args.mlp_batch_size, args.class_num, args.device)
    val_metrics = eval_mlp(clf, X_val_std, y_val, args.mlp_batch_size, args.class_num, args.device)
    test_metrics = eval_mlp(clf, X_test_std, y_test, args.mlp_batch_size, args.class_num, args.device)

    final_log = (
        "[neuron-ensemble-mlp] best_hidden_dim={}; best_weight_decay={:.1e}; "
        "Train Acc={:.2f}% Train CE={:.6f}; "
        "Val Acc={:.2f}% Val CE={:.6f}; "
        "Test Acc={:.2f}% Test CE={:.6f}"
    ).format(
        mlp_val_stats["best_hidden_dim"],
        mlp_val_stats["best_weight_decay"],
        train_metrics["acc"], train_metrics["logloss"],
        val_metrics["acc"], val_metrics["logloss"],
        test_metrics["acc"], test_metrics["logloss"],
    )
    args.out_file.write(final_log + "\n")
    args.out_file.flush()
    print(final_log)

    np.savez(
        osp.join(args.output_dir, f"mlp_preprocess_{args.savename}.npz"),
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
    )

    torch.save(
        clf.state_dict(),
        osp.join(args.output_dir, f"ensemble_mlp_{args.savename}.pt"),
    )

    summary = {
        "task": args.name,
        "source": {
            "val_acc": float(src_val_acc),
            "val_loss": float(src_val_loss),
            "test_acc": float(src_test_acc),
            "test_loss": float(src_test_loss),
        },
        "finetune": finetune_stats,
        "scratch": scratch_stats,
        "neuron_ensemble_mlp": {
            "best_hidden_dim": mlp_val_stats["best_hidden_dim"],
            "best_weight_decay": mlp_val_stats["best_weight_decay"],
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
        description="Neuron ensemble with bottleneck features from source/finetune/scratch models on Office-Home using small MLP"
    )

    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--cpu", type=str2bool, default=False)

    parser.add_argument("--s", type=int, default=0, help="source domain index")
    parser.add_argument("--max_epoch", type=int, default=50)
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--worker", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--lr_backbone_mult", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2020)

    parser.add_argument("--bottleneck", type=int, default=256)
    parser.add_argument("--save_features", type=str2bool, default=True)

    parser.add_argument("--mlp_lr", type=float, default=1e-3)
    parser.add_argument("--mlp_epochs", type=int, default=50)
    parser.add_argument("--mlp_batch_size", type=int, default=256)
    parser.add_argument("--mlp_dropout", type=float, default=0.2)
    parser.add_argument("--mlp_patience", type=int, default=5)

    parser.add_argument(
        "--output",
        type=str,
        default=osp.join(PROJECT_ROOT, "object", "ckps", "neuron_ensemble_mlp"),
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
        args.savename = "neuronEnsemble_mlp_stratified801010"

        os.makedirs(args.output_dir, exist_ok=True)

        args.out_file = open(osp.join(args.output_dir, "log_" + args.savename + ".txt"), "w")
        args.out_file.write(print_args(args) + "\n")
        args.out_file.flush()

        print(f"Running neuron ensemble MLP: source={names[args.s]} -> target={names[t]}")
        run_one_task(args)

        args.out_file.close()