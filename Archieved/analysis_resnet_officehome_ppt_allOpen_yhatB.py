import argparse
import os
import sys
import os.path as osp
import random
import copy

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
    plt.title(f"Training Loss ({savename})")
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

    return dset_loaders


def build_F_B(args):
    netF = network.ResBase(res_name="resnet50").to(args.device)
    netB = network.feat_bottleneck(
        type="bn",
        feature_dim=netF.in_features,
        bottleneck_dim=args.bottleneck,
    ).to(args.device)
    return netF, netB


def build_C(args, classifier_type="wn"):
    netC = network.feat_classifier(
        type=classifier_type,
        class_num=args.class_num,
        bottleneck_dim=args.bottleneck,
    ).to(args.device)
    return netC


def freeze_module(module):
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_module(module):
    for p in module.parameters():
        p.requires_grad = True


class PPTModelSourceBottleneckCopyC(nn.Module):
    def __init__(
        self,
        source_F,
        source_B,
        source_C,
        target_F,
        target_B,
        target_C,
        bottleneck_dim,
        class_num,
        alpha_init=0.0,
        gamma_init=0.0,
        beta_init_mode="source",
    ):
        super().__init__()
        self.source_F = source_F
        self.source_B = source_B
        self.source_C = source_C

        self.target_F = target_F
        self.target_B = target_B
        self.target_C = target_C

        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.tensor(gamma_init, dtype=torch.float32))

        beta_type = getattr(source_C, "type", "linear")
        self.beta = network.feat_classifier(
            type=beta_type,
            class_num=class_num,
            bottleneck_dim=bottleneck_dim,
        ).to(next(source_C.parameters()).device)

        if beta_init_mode == "source":
            self.beta.load_state_dict(source_C.state_dict())
        elif beta_init_mode == "random":
            pass
        else:
            raise ValueError(f"Unsupported beta_init_mode: {beta_init_mode}")

    def forward(self, x):
        with torch.no_grad():
            source_feat = self.source_B(self.source_F(x))
        source_term = self.beta(source_feat)

        target_feat = self.target_B(self.target_F(x))
        fx = self.target_C(target_feat)

        logits = self.alpha * fx + source_term + self.gamma
        return target_feat, fx, source_feat, logits


def cal_acc(loader, model, args):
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

            _, _, _, outputs = model(inputs)
            batch_loss = criterion(outputs, labels)

            bs = inputs.size(0)
            total_loss += batch_loss.item() * bs
            total_n += bs

            if start_test:
                all_output = outputs.float().cpu()
                all_label = labels.float().cpu()
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_label = torch.cat((all_label, labels.float().cpu()), 0)

    _, predict = torch.max(all_output, 1)
    accuracy = torch.sum(torch.squeeze(predict).float() == all_label).item() / float(all_label.size()[0])
    mean_ent = torch.mean(loss.Entropy(nn.Softmax(dim=1)(all_output))).cpu().data.item()
    avg_loss = total_loss / max(total_n, 1)
    return accuracy * 100, mean_ent, avg_loss


def load_source_checkpoint(args, netF, netB, netC):
    f_path = osp.join(args.output_dir_src, "source_F.pt")
    b_path = osp.join(args.output_dir_src, "source_B.pt")
    c_path = osp.join(args.output_dir_src, "source_C.pt")

    netF.load_state_dict(torch.load(f_path, map_location="cpu"))
    netB.load_state_dict(torch.load(b_path, map_location="cpu"))
    netC.load_state_dict(torch.load(c_path, map_location="cpu"))


def build_model(args):
    source_F, source_B = build_F_B(args)
    source_C = build_C(args, classifier_type="wn")
    load_source_checkpoint(args, source_F, source_B, source_C)

    freeze_module(source_F)
    freeze_module(source_B)
    freeze_module(source_C)
    source_F.eval()
    source_B.eval()
    source_C.eval()

    target_F, target_B = build_F_B(args)
    target_C = build_C(args, classifier_type="wn")

    unfreeze_module(target_F)
    unfreeze_module(target_B)
    unfreeze_module(target_C)

    model = PPTModelSourceBottleneckCopyC(
        source_F=source_F,
        source_B=source_B,
        source_C=source_C,
        target_F=target_F,
        target_B=target_B,
        target_C=target_C,
        bottleneck_dim=args.bottleneck,
        class_num=args.class_num,
        alpha_init=args.alpha_init,
        gamma_init=args.gamma_init,
        beta_init_mode=args.beta_init_mode,
    ).to(args.device)

    return model


def build_optimizer(args, model):
    param_group = []

    f_lr = args.lr * args.lr_decay1
    b_lr = args.lr * args.lr_decay2
    c_lr = args.lr * args.lr_decay3
    beta_lr = args.lr * args.lr_beta
    scalar_lr = args.lr * args.lr_scalar

    for _, v in model.target_F.named_parameters():
        if v.requires_grad:
            param_group += [{"params": v, "lr": f_lr}]

    for _, v in model.target_B.named_parameters():
        if v.requires_grad:
            param_group += [{"params": v, "lr": b_lr}]

    for _, v in model.target_C.named_parameters():
        if v.requires_grad:
            param_group += [{"params": v, "lr": c_lr}]

    if args.train_beta:
        for _, v in model.beta.named_parameters():
            if v.requires_grad:
                param_group += [{"params": v, "lr": beta_lr}]

    if args.train_alpha:
        param_group += [{"params": [model.alpha], "lr": scalar_lr}]
    if args.train_gamma:
        param_group += [{"params": [model.gamma], "lr": scalar_lr}]

    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)
    return optimizer


def set_train_eval_modes(model):
    model.source_F.eval()
    model.source_B.eval()
    model.source_C.eval()

    model.target_F.train()
    model.target_B.train()
    model.target_C.train()
    model.beta.train()


def debug_check_init_equivalence(model, loader, args):
    model.source_F.eval()
    model.source_B.eval()
    model.source_C.eval()
    model.beta.eval()

    with torch.no_grad():
        x, _ = next(iter(loader))
        x = x.to(args.device)

        source_feat = model.source_B(model.source_F(x))
        source_logits = model.source_C(source_feat)
        beta_logits = model.beta(source_feat)

        max_abs_diff = (source_logits - beta_logits).abs().max().item()
        mean_abs_diff = (source_logits - beta_logits).abs().mean().item()

    print(f"[DEBUG] source_C(source_feat) vs beta(source_feat): max diff = {max_abs_diff:.8f}")
    print(f"[DEBUG] source_C(source_feat) vs beta(source_feat): mean diff = {mean_abs_diff:.8f}")


def train_target(args):
    dset_loaders = data_load(args)
    model = build_model(args)
    optimizer = build_optimizer(args, model)

    criterion = nn.CrossEntropyLoss()

    debug_check_init_equivalence(model, dset_loaders["val"], args)
    init_val_acc, _, init_val_loss = cal_acc(dset_loaders["val"], model, args)
    print(f"[INIT] Val Accuracy = {init_val_acc:.2f}%, Val Loss = {init_val_loss:.4f}")

    max_iter = args.max_epoch * len(dset_loaders["train"])
    interval_iter = max(1, max_iter // args.interval)
    iter_num = 0

    step_train_loss_sum = 0.0
    step_train_count = 0
    train_loss_history = []
    val_loss_history = []

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = None

    set_train_eval_modes(model)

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

        _, _, _, outputs_target = model(inputs_target)
        classifier_loss = criterion(outputs_target, labels_target)

        optimizer.zero_grad()
        classifier_loss.backward()
        optimizer.step()

        bs = inputs_target.size(0)
        step_train_loss_sum += classifier_loss.item() * bs
        step_train_count += bs

        if iter_num % interval_iter == 0 or iter_num == max_iter:
            model.target_F.eval()
            model.target_B.eval()
            model.target_C.eval()
            model.beta.eval()

            val_acc, _, val_loss = cal_acc(dset_loaders["val"], model, args)
            avg_train_loss = step_train_loss_sum / max(step_train_count, 1)

            train_loss_history.append(avg_train_loss)
            val_loss_history.append(val_loss)

            log_str = (
                "Task: {}, Iter:{}/{}; Val Accuracy = {:.2f}%; "
                "Train Loss = {:.4f}; Val Loss = {:.4f}"
            ).format(args.name, iter_num, max_iter, val_acc, avg_train_loss, val_loss)
            scalar_str = "alpha={:.6f}, gamma={:.6f}".format(
                model.alpha.item(), model.gamma.item()
            )
            log_str = log_str + "\n" + scalar_str

            args.out_file.write(log_str + "\n")
            args.out_file.flush()
            print(log_str + "\n")

            if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_state = {
                    "target_F": model.target_F.state_dict(),
                    "target_B": model.target_B.state_dict(),
                    "target_C": model.target_C.state_dict(),
                    "beta": model.beta.state_dict(),
                    "alpha": model.alpha.detach().cpu().clone(),
                    "gamma": model.gamma.detach().cpu().clone(),
                }

            step_train_loss_sum = 0.0
            step_train_count = 0
            set_train_eval_modes(model)

    model.target_F.load_state_dict(best_state["target_F"])
    model.target_B.load_state_dict(best_state["target_B"])
    model.target_C.load_state_dict(best_state["target_C"])
    model.beta.load_state_dict(best_state["beta"])
    model.alpha.data.copy_(best_state["alpha"].to(args.device))
    model.gamma.data.copy_(best_state["gamma"].to(args.device))

    model.target_F.eval()
    model.target_B.eval()
    model.target_C.eval()
    model.beta.eval()

    test_acc, _, test_loss = cal_acc(dset_loaders["test"], model, args)

    final_log = (
        "Best Val Accuracy = {:.2f}%; Best Val Loss = {:.4f}; "
        "Final Test Accuracy = {:.2f}%; Final Test Loss = {:.4f}"
    ).format(best_val_acc, best_val_loss, test_acc, test_loss)
    final_scalar = "alpha={:.6f}, gamma={:.6f}".format(
        model.alpha.item(), model.gamma.item()
    )

    args.out_file.write(final_log + "\n" + final_scalar + "\n")
    args.out_file.flush()
    print(final_log)
    print(final_scalar)

    save_loss_history(args.output_dir, args.savename, train_loss_history, val_loss_history)
    save_loss_curve(args.output_dir, args.savename, train_loss_history, val_loss_history)

    if args.issave:
        torch.save(model.target_F.state_dict(), osp.join(args.output_dir, "target_F_" + args.savename + ".pt"))
        torch.save(model.target_B.state_dict(), osp.join(args.output_dir, "target_B_" + args.savename + ".pt"))
        torch.save(model.target_C.state_dict(), osp.join(args.output_dir, "target_C_" + args.savename + ".pt"))
        torch.save(model.beta.state_dict(), osp.join(args.output_dir, "target_beta_" + args.savename + ".pt"))
        torch.save(
            {
                "alpha": model.alpha.detach().cpu(),
                "gamma": model.gamma.detach().cpu(),
            },
            osp.join(args.output_dir, "target_scalar_" + args.savename + ".pt"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PPT supervised learning with source bottleneck feature and single-layer beta classifier"
    )

    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--cpu", type=str2bool, default=False)

    parser.add_argument("--s", type=int, default=0)
    parser.add_argument("--max_epoch", type=int, default=30)
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--worker", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=2020)

    parser.add_argument("--lr_decay1", type=float, default=0.1)
    parser.add_argument("--lr_decay2", type=float, default=1.0)
    parser.add_argument("--lr_decay3", type=float, default=1.0)
    parser.add_argument("--lr_beta", type=float, default=1.0)
    parser.add_argument("--lr_scalar", type=float, default=1e-1)

    parser.add_argument("--bottleneck", type=int, default=256)

    parser.add_argument("--train_alpha", type=str2bool, default=True)
    parser.add_argument("--train_beta", type=str2bool, default=True)
    parser.add_argument("--train_gamma", type=str2bool, default=True)

    parser.add_argument("--alpha_init", type=float, default=0.0)
    parser.add_argument("--gamma_init", type=float, default=0.0)
    parser.add_argument("--beta_init_mode", type=str, default="source", choices=["source", "random"])

    parser.add_argument(
        "--output",
        type=str,
        default=osp.join(PROJECT_ROOT, "object", "ckps", "ppt_target_supervised"),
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
    args.device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    for t in range(len(names)):
        if t == args.s:
            continue

        args.t_dset_path = osp.join(args.data_root, names[t] + "_list.txt")

        args.output_dir_src = osp.join(
            args.output_src, "uda", "office-home", names[args.s][0].upper()
        )
        args.output_dir = osp.join(
            args.output, "uda", "office-home", names[args.s][0].upper() + names[t][0].upper()
        )
        args.name = names[args.s][0].upper() + names[t][0].upper()
        args.savename = "supervised_randomFBC_sourceBottleneck_copySourceC_stratified801010"

        os.makedirs(args.output_dir, exist_ok=True)

        args.out_file = open(osp.join(args.output_dir, "log_" + args.savename + ".txt"), "w")
        args.out_file.write(print_args(args) + "\n")
        args.out_file.flush()

        print(
            f"Running supervised PPT with source bottleneck + copied single-layer source classifier: "
            f"source={names[args.s]} -> target={names[t]}"
        )
        train_target(args)

        args.out_file.close()