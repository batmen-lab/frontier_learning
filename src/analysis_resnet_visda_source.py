import os
import sys
import os.path as osp
import random
import argparse
import copy

CURRENT_DIR = osp.dirname(osp.abspath(__file__))
PROJECT_ROOT = osp.dirname(CURRENT_DIR)
OBJECT_DIR = osp.join(PROJECT_ROOT, "object")
VISDA_ROOT = osp.join(PROJECT_ROOT, "VisDA_Dataset")

if OBJECT_DIR not in sys.path:
    sys.path.insert(0, OBJECT_DIR)

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from torchvision import transforms
from tqdm import tqdm

import network
from data_list import ImageList
from loss import CrossEntropyLabelSmooth


DOMAINS = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def image_train(resize_size=256, crop_size=224):
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def image_test(resize_size=256, crop_size=224):
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def read_txt_with_abs_paths(txt_path, data_root):
    lines_abs = []

    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue

            img_rel = parts[0]
            label = parts[-1]

            if osp.isabs(img_rel):
                img_path = img_rel
            else:
                img_path = osp.join(data_root, img_rel)

            lines_abs.append(f"{img_path} {label}\n")

    return lines_abs


def stratified_train_val_split(lines, val_ratio=0.1, seed=0):
    label_to_lines = {}

    for line in lines:
        parts = line.strip().split()
        label = int(parts[-1])
        label_to_lines.setdefault(label, []).append(line)

    rng = random.Random(seed)
    train_lines, val_lines = [], []

    for _, label_lines in label_to_lines.items():
        rng.shuffle(label_lines)
        n_val = max(1, int(len(label_lines) * val_ratio)) if len(label_lines) > 1 else 0
        val_lines.extend(label_lines[:n_val])
        train_lines.extend(label_lines[n_val:])

    rng.shuffle(train_lines)
    rng.shuffle(val_lines)

    return train_lines, val_lines


def build_model(args):
    netF = network.ResBase(res_name="resnet50").cuda()

    netB = network.feat_bottleneck(
        type="bn",
        feature_dim=netF.in_features,
        bottleneck_dim=args.bottleneck,
    ).cuda()

    netC = network.feat_classifier(
        type="wn",
        class_num=args.class_num,
        bottleneck_dim=args.bottleneck,
    ).cuda()

    return netF, netB, netC


def build_loaders(args, domain):
    train_txt_path = osp.join(args.data_root, f"{domain}_train.txt")
    test_txt_path = osp.join(args.data_root, f"{domain}_test.txt")

    train_all_lines = read_txt_with_abs_paths(train_txt_path, args.data_root)
    test_lines = read_txt_with_abs_paths(test_txt_path, args.data_root)

    train_lines, val_lines = stratified_train_val_split(
        train_all_lines,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    dsets = {
        "train": ImageList(train_lines, transform=image_train()),
        "val": ImageList(val_lines, transform=image_test()),
        "test": ImageList(test_lines, transform=image_test()),
    }

    loaders = {
        "train": DataLoader(
            dsets["train"],
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            drop_last=False,
        ),
        "val": DataLoader(
            dsets["val"],
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        ),
        "test": DataLoader(
            dsets["test"],
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=args.num_workers,
            drop_last=False,
        ),
    }

    return loaders, len(train_lines), len(val_lines), len(test_lines)


def make_optimizer(args, netF, netB, netC):
    param_group = []

    for _, v in netF.named_parameters():
        param_group.append({"params": v, "lr": args.lr * 0.1})

    for _, v in netB.named_parameters():
        param_group.append({"params": v, "lr": args.lr})

    for _, v in netC.named_parameters():
        param_group.append({"params": v, "lr": args.lr})

    optimizer = optim.SGD(
        param_group,
        momentum=0.9,
        weight_decay=args.weight_decay,
        nesterov=True,
    )

    for group in optimizer.param_groups:
        group["lr0"] = group["lr"]

    return optimizer


def lr_scheduler(optimizer, iter_num, max_iter, gamma=10, power=0.75):
    decay = (1 + gamma * iter_num / max_iter) ** (-power)

    for group in optimizer.param_groups:
        group["lr"] = group["lr0"] * decay

    return optimizer


@torch.no_grad()
def evaluate(loader, netF, netB, netC, criterion):
    netF.eval()
    netB.eval()
    netC.eval()

    total_loss = 0.0
    total_correct = 0
    total_num = 0

    for inputs, labels in loader:
        inputs = inputs.cuda()
        labels = labels.cuda().long()

        logits = netC(netB(netF(inputs)))
        loss = criterion(logits, labels)

        pred = torch.argmax(logits, dim=1)
        total_correct += (pred == labels).sum().item()
        total_loss += loss.item() * labels.size(0)
        total_num += labels.size(0)

    avg_loss = total_loss / max(total_num, 1)
    acc = 100.0 * total_correct / max(total_num, 1)

    return avg_loss, acc


def save_loss_curve(train_losses, val_losses, out_path, domain):
    plt.figure(figsize=(7, 5))
    plt.plot(train_losses, label="train loss")
    plt.plot(val_losses, label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"VisDA source training: {domain}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def train_one_domain(args, domain):
    out_dir = osp.join(args.output_root, domain)
    os.makedirs(out_dir, exist_ok=True)

    log_path = osp.join(out_dir, "log.txt")

    loaders, n_train, n_val, n_test = build_loaders(args, domain)

    with open(log_path, "w") as log:
        log.write(f"Domain: {domain}\n")
        log.write(f"Project root: {PROJECT_ROOT}\n")
        log.write(f"Object dir: {OBJECT_DIR}\n")
        log.write(f"Data root: {args.data_root}\n")
        log.write(f"Output dir: {out_dir}\n")
        log.write(f"Class num: {args.class_num}\n")
        log.write(f"Epochs: {args.epochs}\n")
        log.write(f"Batch size: {args.batch_size}\n")
        log.write(f"LR: {args.lr}\n")
        log.write(f"Weight decay: {args.weight_decay}\n")
        log.write(f"Val ratio: {args.val_ratio}\n")
        log.write("Custom data split: official train.txt is split into train/val.\n")
        log.write("Custom path handling: relative image paths in txt are converted to absolute paths.\n\n")
        log.write(f"Train samples: {n_train}\n")
        log.write(f"Val samples: {n_val}\n")
        log.write(f"Test samples: {n_test}\n\n")

    netF, netB, netC = build_model(args)
    optimizer = make_optimizer(args, netF, netB, netC)

    criterion = CrossEntropyLabelSmooth(
        num_classes=args.class_num,
        epsilon=args.smooth,
    ).cuda()

    max_iter = args.epochs * len(loaders["train"])
    iter_num = 0

    best_val_loss = float("inf")
    best_epoch = -1

    train_losses = []
    val_losses = []
    val_accs = []
    test_losses = []
    test_accs = []

    for epoch in range(1, args.epochs + 1):
        netF.train()
        netB.train()
        netC.train()

        epoch_loss_sum = 0.0
        epoch_num = 0

        pbar = tqdm(loaders["train"], desc=f"[{domain}] Epoch {epoch}/{args.epochs}")

        for inputs, labels in pbar:
            if inputs.size(0) == 1:
                continue

            iter_num += 1
            lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

            inputs = inputs.cuda()
            labels = labels.cuda().long()

            logits = netC(netB(netF(inputs)))
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss_sum += loss.item() * labels.size(0)
            epoch_num += labels.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = epoch_loss_sum / max(epoch_num, 1)
        val_loss, val_acc = evaluate(loaders["val"], netF, netB, netC, criterion)
        test_loss, test_acc = evaluate(loaders["test"], netF, netB, netC, criterion)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        log_str = (
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.2f}% | "
            f"test_loss={test_loss:.4f} | "
            f"test_acc={test_acc:.2f}%"
        )

        print(log_str)
        with open(log_path, "a") as log:
            log.write(log_str + "\n")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch

            torch.save(netF.state_dict(), osp.join(out_dir, "source_F.pt"))
            torch.save(netB.state_dict(), osp.join(out_dir, "source_B.pt"))
            torch.save(netC.state_dict(), osp.join(out_dir, "source_C.pt"))

    np.savez(
        osp.join(out_dir, "loss_history.npz"),
        train_loss=np.array(train_losses),
        val_loss=np.array(val_losses),
        val_acc=np.array(val_accs),
        test_loss=np.array(test_losses),
        test_acc=np.array(test_accs),
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
    )

    save_loss_curve(
        train_losses,
        val_losses,
        osp.join(out_dir, "loss_curve.png"),
        domain,
    )

    with open(log_path, "a") as log:
        log.write("\n")
        log.write(f"Best epoch: {best_epoch}\n")
        log.write(f"Best val loss: {best_val_loss:.6f}\n")
        log.write("Saved weights: source_F.pt, source_B.pt, source_C.pt\n")

    print(f"[{domain}] Done. Best epoch={best_epoch}, best_val_loss={best_val_loss:.6f}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_root",
        type=str,
        default=VISDA_ROOT,
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=osp.join(PROJECT_ROOT, "visda_source_checkpoints"),
    )
    parser.add_argument(
        "--domains",
        type=str,
        nargs="+",
        default=DOMAINS,
    )
    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--seed", type=int, default=2020)

    parser.add_argument("--class_num", type=int, default=345)
    parser.add_argument("--bottleneck", type=int, default=256)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--smooth", type=float, default=0.1)

    parser.add_argument("--val_ratio", type=float, default=0.1)

    args = parser.parse_args()

    args.data_root = osp.abspath(args.data_root)
    args.output_root = osp.abspath(args.output_root)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    set_seed(args.seed)

    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("OBJECT_DIR:", OBJECT_DIR)
    print("DATA_ROOT:", args.data_root)
    print("OUTPUT_ROOT:", args.output_root)

    if not osp.exists(args.data_root):
        raise FileNotFoundError(f"Data root does not exist: {args.data_root}")

    for domain in args.domains:
        train_file = osp.join(args.data_root, f"{domain}_train.txt")
        test_file = osp.join(args.data_root, f"{domain}_test.txt")

        if not osp.exists(train_file):
            raise FileNotFoundError(f"Missing train txt: {train_file}")
        if not osp.exists(test_file):
            raise FileNotFoundError(f"Missing test txt: {test_file}")

    os.makedirs(args.output_root, exist_ok=True)

    for domain in args.domains:
        train_one_domain(args, domain)


if __name__ == "__main__":
    main()