import os
import sys
import os.path as osp
import argparse
import copy
import random
import csv

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler


# =========================================================
# Paths
# =========================================================

CURRENT_DIR = osp.dirname(osp.abspath(__file__))
PROJECT_ROOT = osp.dirname(CURRENT_DIR)
OBJECT_DIR = osp.join(PROJECT_ROOT, "object")

if OBJECT_DIR not in sys.path:
    sys.path.insert(0, OBJECT_DIR)

if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)


# =========================================================
# Project imports
# =========================================================

import network
from data_list import ImageList
from loss import CrossEntropyLabelSmooth

# Reuse the original source-domain training function.
from analysis_resnet_visda_source import train_one_domain


# =========================================================
# Experiment configuration
# =========================================================

TARGET_DOMAIN = "painting"

SOURCE_DOMAINS = [
    "real",
    "clipart",
    "sketch",
]

FINETUNE_DOMAINS = [
    "real",
    "clipart",
]

ZEROSHOT_DOMAINS = [
    "sketch",
]

CLASS_NUM = 345


# =========================================================
# Reproducibility
# =========================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# Image transforms
# =========================================================

def image_train(
    resize_size=256,
    crop_size=224,
):
    return transforms.Compose(
        [
            transforms.Resize(
                (resize_size, resize_size)
            ),
            transforms.RandomCrop(
                crop_size
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406,
                ],
                std=[
                    0.229,
                    0.224,
                    0.225,
                ],
            ),
        ]
    )


def image_test(
    resize_size=256,
    crop_size=224,
):
    return transforms.Compose(
        [
            transforms.Resize(
                (resize_size, resize_size)
            ),
            transforms.CenterCrop(
                crop_size
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406,
                ],
                std=[
                    0.229,
                    0.224,
                    0.225,
                ],
            ),
        ]
    )


# =========================================================
# Data utilities
# =========================================================

def read_txt_with_abs_paths(
    txt_path,
    data_root,
):
    lines_abs = []

    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 2:
                continue

            img_rel = parts[0]
            label = parts[-1]

            img_path = (
                img_rel
                if osp.isabs(img_rel)
                else osp.join(
                    data_root,
                    img_rel,
                )
            )

            lines_abs.append(
                f"{img_path} {label}\n"
            )

    return lines_abs


def stratified_split_lines(
    lines,
    val_ratio,
    seed,
):
    label_to_lines = {}

    for line in lines:
        parts = line.strip().split()
        label = int(parts[-1])

        label_to_lines.setdefault(
            label,
            [],
        ).append(line)

    rng = random.Random(seed)

    train_lines = []
    val_lines = []

    for _, label_lines in label_to_lines.items():
        rng.shuffle(label_lines)

        n_val = (
            max(
                1,
                int(
                    len(label_lines)
                    * val_ratio
                ),
            )
            if len(label_lines) > 1
            else 0
        )

        val_lines.extend(
            label_lines[:n_val]
        )

        train_lines.extend(
            label_lines[n_val:]
        )

    rng.shuffle(train_lines)
    rng.shuffle(val_lines)

    return train_lines, val_lines


def build_image_loader(
    lines,
    batch_size,
    num_workers,
    train=False,
):
    dset = ImageList(
        lines,
        transform=(
            image_train()
            if train
            else image_test()
        ),
    )

    return DataLoader(
        dset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=True,
        persistent_workers=(
            num_workers > 0
        ),
    )


# =========================================================
# Model utilities
# =========================================================

def build_shot_model(
    class_num=CLASS_NUM,
    bottleneck=256,
):
    netF = network.ResBase(
        res_name="resnet50"
    ).cuda()

    netB = network.feat_bottleneck(
        type="bn",
        feature_dim=netF.in_features,
        bottleneck_dim=bottleneck,
    ).cuda()

    netC = network.feat_classifier(
        type="wn",
        class_num=class_num,
        bottleneck_dim=bottleneck,
    ).cuda()

    return netF, netB, netC


def load_full_model_from_dir(
    model_dir,
    bottleneck=256,
):
    netF, netB, netC = build_shot_model(
        bottleneck=bottleneck
    )

    netF.load_state_dict(
        torch.load(
            osp.join(
                model_dir,
                "source_F.pt",
            ),
            map_location="cuda",
        )
    )

    netB.load_state_dict(
        torch.load(
            osp.join(
                model_dir,
                "source_B.pt",
            ),
            map_location="cuda",
        )
    )

    netC.load_state_dict(
        torch.load(
            osp.join(
                model_dir,
                "source_C.pt",
            ),
            map_location="cuda",
        )
    )

    return netF, netB, netC


def save_full_model(
    netF,
    netB,
    netC,
    out_dir,
):
    os.makedirs(
        out_dir,
        exist_ok=True,
    )

    torch.save(
        netF.state_dict(),
        osp.join(
            out_dir,
            "source_F.pt",
        ),
    )

    torch.save(
        netB.state_dict(),
        osp.join(
            out_dir,
            "source_B.pt",
        ),
    )

    torch.save(
        netC.state_dict(),
        osp.join(
            out_dir,
            "source_C.pt",
        ),
    )


# =========================================================
# Painting direct training
# =========================================================

def train_painting_direct(args):
    """
    Retrain Painting Direct using the current experiment seed.

    Checkpoint output:

        args.out_dir/
            painting_direct/
                painting/
                    source_F.pt
                    source_B.pt
                    source_C.pt
    """

    direct_output_root = osp.join(
        args.out_dir,
        "painting_direct",
    )

    target_direct_dir = osp.join(
        direct_output_root,
        TARGET_DOMAIN,
    )

    print(
        f"\n===== Train {TARGET_DOMAIN}_direct "
        f"with seed={args.seed} =====",
        flush=True,
    )

    # Reset the random state before direct training.
    set_seed(args.seed)

    direct_args = SimpleNamespace(
        data_root=args.data_root,
        output_root=direct_output_root,
        seed=args.seed,
        class_num=CLASS_NUM,
        bottleneck=args.bottleneck,

        # Reuse existing command-line parameters.
        epochs=args.ft_epochs,
        lr=args.ft_lr,
        weight_decay=args.ft_weight_decay,
        batch_size=args.image_batch_size,
        num_workers=args.num_workers,
        smooth=args.smooth,
        val_ratio=args.val_ratio,
    )

    train_one_domain(
        direct_args,
        TARGET_DOMAIN,
    )

    required_files = [
        "source_F.pt",
        "source_B.pt",
        "source_C.pt",
    ]

    for filename in required_files:
        checkpoint_path = osp.join(
            target_direct_dir,
            filename,
        )

        if not osp.exists(checkpoint_path):
            raise FileNotFoundError(
                "Painting Direct training finished, "
                "but checkpoint was not found:\n"
                f"{checkpoint_path}"
            )

    torch.cuda.empty_cache()

    return target_direct_dir


# =========================================================
# Fine-tuning utilities
# =========================================================

def open_layer4_bottleneck_fc_only(
    netF,
    netB,
    netC,
):
    """
    Finetune rule:

    - Freeze all ResNet backbone parameters first.
    - Open only ResNet layer4.
    - Open all bottleneck parameters.
    - Open all classifier/fc parameters.
    """

    for p in netF.parameters():
        p.requires_grad = False

    if hasattr(netF, "layer4"):
        for p in netF.layer4.parameters():
            p.requires_grad = True

    elif (
        hasattr(netF, "model")
        and hasattr(
            netF.model,
            "layer4",
        )
    ):
        for p in netF.model.layer4.parameters():
            p.requires_grad = True

    else:
        raise AttributeError(
            "Cannot find layer4 in netF. "
            "Please check the structure of "
            "network.ResBase."
        )

    for p in netB.parameters():
        p.requires_grad = True

    for p in netC.parameters():
        p.requires_grad = True


def count_trainable_params(
    netF,
    netB,
    netC,
):
    nF = sum(
        p.numel()
        for p in netF.parameters()
        if p.requires_grad
    )

    nB = sum(
        p.numel()
        for p in netB.parameters()
        if p.requires_grad
    )

    nC = sum(
        p.numel()
        for p in netC.parameters()
        if p.requires_grad
    )

    return (
        nF,
        nB,
        nC,
        nF + nB + nC,
    )


def make_optimizer(
    args,
    netF,
    netB,
    netC,
):
    param_group = []

    for _, p in netF.named_parameters():
        if p.requires_grad:
            param_group.append(
                {
                    "params": p,
                    "lr": args.ft_lr * 0.1,
                }
            )

    for _, p in netB.named_parameters():
        if p.requires_grad:
            param_group.append(
                {
                    "params": p,
                    "lr": args.ft_lr,
                }
            )

    for _, p in netC.named_parameters():
        if p.requires_grad:
            param_group.append(
                {
                    "params": p,
                    "lr": args.ft_lr,
                }
            )

    optimizer = optim.SGD(
        param_group,
        momentum=0.9,
        weight_decay=args.ft_weight_decay,
        nesterov=True,
    )

    for group in optimizer.param_groups:
        group["lr0"] = group["lr"]

    return optimizer


def lr_scheduler(
    optimizer,
    iter_num,
    max_iter,
    gamma=10,
    power=0.75,
):
    decay = (
        1
        + gamma
        * iter_num
        / max_iter
    ) ** (-power)

    for group in optimizer.param_groups:
        group["lr"] = (
            group["lr0"]
            * decay
        )

    return optimizer


# =========================================================
# Evaluation
# =========================================================

@torch.no_grad()
def eval_full_model(
    loader,
    netF,
    netB,
    netC,
    criterion=None,
):
    netF.eval()
    netB.eval()
    netC.eval()

    total_loss = 0.0
    total_correct = 0
    total_num = 0

    for inputs, labels in loader:
        inputs = inputs.cuda(
            non_blocking=True
        )

        labels = labels.cuda(
            non_blocking=True
        ).long()

        logits = netC(
            netB(
                netF(inputs)
            )
        )

        if criterion is not None:
            loss = criterion(
                logits,
                labels,
            )

            total_loss += (
                loss.item()
                * labels.size(0)
            )

        pred = torch.argmax(
            logits,
            dim=1,
        )

        total_correct += (
            pred == labels
        ).sum().item()

        total_num += labels.size(0)

    avg_loss = (
        total_loss
        / max(total_num, 1)
        if criterion is not None
        else np.nan
    )

    acc = (
        100.0
        * total_correct
        / max(total_num, 1)
    )

    return avg_loss, acc


# =========================================================
# Plotting
# =========================================================

def save_loss_curve(
    train_losses,
    val_losses,
    out_path,
    title,
):
    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        train_losses,
        label="train loss",
    )

    plt.plot(
        val_losses,
        label="val loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        out_path,
        dpi=200,
    )

    plt.close()


# =========================================================
# Fine-tuning
# =========================================================

def finetune_source_to_target(
    args,
    source_domain,
    train_loader,
    val_loader,
    test_loader,
):
    src_dir = osp.join(
        args.source_ckpt_root,
        source_domain,
    )

    out_dir = osp.join(
        args.out_dir,
        f"{source_domain}_to_"
        f"{TARGET_DOMAIN}_finetune",
    )

    os.makedirs(
        out_dir,
        exist_ok=True,
    )

    if args.reuse_finetune and all(
        osp.exists(
            osp.join(
                out_dir,
                f,
            )
        )
        for f in [
            "source_F.pt",
            "source_B.pt",
            "source_C.pt",
        ]
    ):
        print(
            f"[reuse] "
            f"{source_domain}_to_"
            f"{TARGET_DOMAIN}_finetune "
            f"exists. Skipping training.",
            flush=True,
        )

        netF, netB, netC = (
            load_full_model_from_dir(
                out_dir,
                bottleneck=args.bottleneck,
            )
        )

        _, test_acc = eval_full_model(
            test_loader,
            netF,
            netB,
            netC,
        )

        del netF, netB, netC
        torch.cuda.empty_cache()

        return out_dir, test_acc

    print(
        f"\n===== Finetune layer4 + "
        f"bottleneck + fc: "
        f"{source_domain} -> "
        f"{TARGET_DOMAIN} =====",
        flush=True,
    )

    netF, netB, netC = (
        load_full_model_from_dir(
            src_dir,
            bottleneck=args.bottleneck,
        )
    )

    open_layer4_bottleneck_fc_only(
        netF,
        netB,
        netC,
    )

    (
        nF,
        nB,
        nC,
        nTotal,
    ) = count_trainable_params(
        netF,
        netB,
        netC,
    )

    print(
        f"Trainable params | "
        f"netF(layer4 only): {nF:,} | "
        f"netB: {nB:,} | "
        f"netC: {nC:,} | "
        f"total: {nTotal:,}",
        flush=True,
    )

    criterion = CrossEntropyLabelSmooth(
        num_classes=CLASS_NUM,
        epsilon=args.smooth,
    ).cuda()

    optimizer = make_optimizer(
        args,
        netF,
        netB,
        netC,
    )

    max_iter = (
        args.ft_epochs
        * len(train_loader)
    )

    iter_num = 0

    best_val_loss = float("inf")
    best_epoch = -1

    train_losses = []
    val_losses = []
    val_accs = []

    log_path = osp.join(
        out_dir,
        "log.txt",
    )

    with open(
        log_path,
        "w",
    ) as f:
        f.write(
            f"Finetune from "
            f"{source_domain} "
            f"to {TARGET_DOMAIN}\n"
        )

        f.write(
            "Finetune setting: only "
            "layer4 + bottleneck + "
            "classifier/fc are trainable.\n"
        )

        f.write(
            "Frozen: earlier ResNet "
            "backbone layers.\n"
        )

        f.write(
            f"source checkpoint: "
            f"{src_dir}\n"
        )

        f.write(
            f"ft_epochs: "
            f"{args.ft_epochs}\n"
        )

        f.write(
            f"ft_lr: "
            f"{args.ft_lr}\n"
        )

        f.write(
            f"ft_weight_decay: "
            f"{args.ft_weight_decay}\n"
        )

        f.write(
            f"val_ratio: "
            f"{args.val_ratio}\n"
        )

        f.write(
            f"trainable_netF_layer4_params: "
            f"{nF}\n"
        )

        f.write(
            f"trainable_netB_params: "
            f"{nB}\n"
        )

        f.write(
            f"trainable_netC_params: "
            f"{nC}\n"
        )

        f.write(
            f"trainable_total_params: "
            f"{nTotal}\n"
        )

        f.write(
            "Test is evaluated only once "
            "after selecting best checkpoint "
            "by val loss.\n\n"
        )

    for epoch in range(
        1,
        args.ft_epochs + 1,
    ):
        netF.train()
        netB.train()
        netC.train()

        total_loss = 0.0
        total_num = 0

        for inputs, labels in train_loader:
            if inputs.size(0) == 1:
                continue

            iter_num += 1

            lr_scheduler(
                optimizer,
                iter_num,
                max_iter,
            )

            inputs = inputs.cuda(
                non_blocking=True
            )

            labels = labels.cuda(
                non_blocking=True
            ).long()

            logits = netC(
                netB(
                    netF(inputs)
                )
            )

            loss = criterion(
                logits,
                labels,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item()
                * labels.size(0)
            )

            total_num += labels.size(0)

        train_loss = (
            total_loss
            / max(total_num, 1)
        )

        val_loss, val_acc = (
            eval_full_model(
                val_loader,
                netF,
                netB,
                netC,
                criterion,
            )
        )

        train_losses.append(
            train_loss
        )

        val_losses.append(
            val_loss
        )

        val_accs.append(
            val_acc
        )

        msg = (
            f"Epoch "
            f"{epoch:03d}/"
            f"{args.ft_epochs} | "
            f"train_loss="
            f"{train_loss:.4f} | "
            f"val_loss="
            f"{val_loss:.4f} | "
            f"val_acc="
            f"{val_acc:.2f}%"
        )

        print(
            msg,
            flush=True,
        )

        with open(
            log_path,
            "a",
        ) as f:
            f.write(
                msg + "\n"
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch

            save_full_model(
                netF,
                netB,
                netC,
                out_dir,
            )

    (
        best_netF,
        best_netB,
        best_netC,
    ) = load_full_model_from_dir(
        out_dir,
        bottleneck=args.bottleneck,
    )

    _, final_test_acc = (
        eval_full_model(
            test_loader,
            best_netF,
            best_netB,
            best_netC,
        )
    )

    save_loss_curve(
        train_losses,
        val_losses,
        osp.join(
            out_dir,
            "loss_curve.png",
        ),
        title=(
            f"{source_domain} -> "
            f"{TARGET_DOMAIN} "
            f"finetune "
            f"layer4+bottleneck+fc"
        ),
    )

    with open(
        log_path,
        "a",
    ) as f:
        f.write("\n")

        f.write(
            f"Best epoch: "
            f"{best_epoch}\n"
        )

        f.write(
            f"Best val loss: "
            f"{best_val_loss:.6f}\n"
        )

        f.write(
            f"Final test acc at best "
            f"val checkpoint: "
            f"{final_test_acc:.4f}\n"
        )

    del (
        netF,
        netB,
        netC,
        best_netF,
        best_netB,
        best_netC,
    )

    torch.cuda.empty_cache()

    return out_dir, final_test_acc


# =========================================================
# Feature extraction
# =========================================================

@torch.no_grad()
def extract_bottleneck(
    loader,
    netF,
    netB,
):
    netF.eval()
    netB.eval()

    feats_all = []
    labels_all = []

    for inputs, labels in loader:
        inputs = inputs.cuda(
            non_blocking=True
        )

        feats = netB(
            netF(inputs)
        )

        feats_all.append(
            feats.cpu().numpy()
        )

        labels_all.append(
            labels.numpy()
        )

    X = np.concatenate(
        feats_all,
        axis=0,
    )

    y = np.concatenate(
        labels_all,
        axis=0,
    ).astype(int)

    return X, y


@torch.no_grad()
def extract_onehot_prediction(
    loader,
    netF,
    netB,
    netC,
):
    netF.eval()
    netB.eval()
    netC.eval()

    preds_all = []
    labels_all = []

    for inputs, labels in loader:
        inputs = inputs.cuda(
            non_blocking=True
        )

        logits = netC(
            netB(
                netF(inputs)
            )
        )

        pred = torch.argmax(
            logits,
            dim=1,
        )

        onehot = torch.zeros(
            pred.size(0),
            CLASS_NUM,
            device=pred.device,
        )

        onehot.scatter_(
            1,
            pred.unsqueeze(1),
            1.0,
        )

        preds_all.append(
            onehot.cpu().numpy()
        )

        labels_all.append(
            labels.numpy()
        )

    X = np.concatenate(
        preds_all,
        axis=0,
    ).astype(np.float32)

    y = np.concatenate(
        labels_all,
        axis=0,
    ).astype(int)

    return X, y


def extract_stacked_features(
    args,
    model_specs,
    loader,
    split_name,
):
    blocks = []
    y_ref = None

    for spec in model_specs:
        print(
            f"Extracting "
            f"{split_name}: "
            f"{spec['name']} "
            f"({spec['feature_type']})",
            flush=True,
        )

        (
            netF,
            netB,
            netC,
        ) = load_full_model_from_dir(
            spec["ckpt_dir"],
            bottleneck=args.bottleneck,
        )

        if (
            spec["feature_type"]
            == "onehot"
        ):
            X, y = (
                extract_onehot_prediction(
                    loader,
                    netF,
                    netB,
                    netC,
                )
            )

        else:
            X, y = extract_bottleneck(
                loader,
                netF,
                netB,
            )

        blocks.append(X)

        if y_ref is None:
            y_ref = y

        else:
            assert np.array_equal(
                y_ref,
                y,
            ), "Label order mismatch."

        del netF, netB, netC
        torch.cuda.empty_cache()

    X_stack = np.concatenate(
        blocks,
        axis=1,
    )

    print(
        f"{split_name} "
        f"stacked feature shape: "
        f"{X_stack.shape}",
        flush=True,
    )

    return X_stack, y_ref


# =========================================================
# Linear head
# =========================================================

def make_tensor_loader(
    X,
    y,
    batch_size,
    shuffle,
):
    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
    )

    y_tensor = torch.tensor(
        y,
        dtype=torch.long,
    )

    return DataLoader(
        TensorDataset(
            X_tensor,
            y_tensor,
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
        pin_memory=True,
    )


class LinearHead(nn.Module):
    def __init__(
        self,
        input_dim,
        class_num,
    ):
        super().__init__()

        self.fc = nn.Linear(
            input_dim,
            class_num,
        )

    def forward(self, x):
        return self.fc(x)


def eval_head(
    model,
    loader,
):
    model.eval()

    total_correct = 0
    total_num = 0

    with torch.no_grad():
        for X, y in loader:
            X = X.cuda(
                non_blocking=True
            )

            y = y.cuda(
                non_blocking=True
            )

            logits = model(X)

            pred = torch.argmax(
                logits,
                dim=1,
            )

            total_correct += (
                pred == y
            ).sum().item()

            total_num += y.size(0)

    return (
        100.0
        * total_correct
        / max(total_num, 1)
    )


def train_linear_head(
    args,
    X_train,
    y_train,
    X_val,
    y_val,
    weight_decay,
):
    train_loader = make_tensor_loader(
        X_train,
        y_train,
        args.head_batch_size,
        shuffle=True,
    )

    val_loader = make_tensor_loader(
        X_val,
        y_val,
        args.head_batch_size,
        shuffle=False,
    )

    model = LinearHead(
        X_train.shape[1],
        CLASS_NUM,
    ).cuda()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.head_lr,
        weight_decay=weight_decay,
    )

    best_val_acc = -1.0
    best_state = None

    for epoch in range(
        1,
        args.head_epochs + 1,
    ):
        model.train()

        total_loss = 0.0
        total_num = 0

        for X, y in train_loader:
            X = X.cuda(
                non_blocking=True
            )

            y = y.cuda(
                non_blocking=True
            )

            logits = model(X)

            loss = criterion(
                logits,
                y,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item()
                * y.size(0)
            )

            total_num += y.size(0)

        train_loss = (
            total_loss
            / max(total_num, 1)
        )

        val_acc = eval_head(
            model,
            val_loader,
        )

        print(
            f"head wd="
            f"{weight_decay:g} | "
            f"epoch="
            f"{epoch:03d}/"
            f"{args.head_epochs} | "
            f"train_loss="
            f"{train_loss:.4f} | "
            f"val_acc="
            f"{val_acc:.2f}%",
            flush=True,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            best_state = {
                k: (
                    v.detach()
                    .cpu()
                    .clone()
                )
                for k, v
                in model.state_dict().items()
            }

    model.load_state_dict(
        best_state
    )

    return model, best_val_acc


# =========================================================
# Frontier Learning ensemble
# =========================================================

def run_ensemble(
    args,
    model_specs,
    train_lines,
    val_lines,
    test_lines,
):
    print(
        "\n===== Extract ensemble "
        "bottleneck features =====",
        flush=True,
    )

    train_loader = build_image_loader(
        train_lines,
        args.extract_batch_size,
        args.num_workers,
        train=False,
    )

    val_loader = build_image_loader(
        val_lines,
        args.extract_batch_size,
        args.num_workers,
        train=False,
    )

    test_loader = build_image_loader(
        test_lines,
        args.extract_batch_size,
        args.num_workers,
        train=False,
    )

    X_train, y_train = (
        extract_stacked_features(
            args,
            model_specs,
            train_loader,
            "ensemble_train",
        )
    )

    X_val, y_val = (
        extract_stacked_features(
            args,
            model_specs,
            val_loader,
            "ensemble_val",
        )
    )

    X_test, y_test = (
        extract_stacked_features(
            args,
            model_specs,
            test_loader,
            "ensemble_test",
        )
    )

    scaler = StandardScaler()

    X_train_std = (
        scaler.fit_transform(
            X_train
        ).astype(np.float32)
    )

    X_val_std = (
        scaler.transform(
            X_val
        ).astype(np.float32)
    )

    X_test_std = (
        scaler.transform(
            X_test
        ).astype(np.float32)
    )

    best_wd = None
    best_val_acc = -1.0
    best_model = None
    records = []

    print(
        "\n===== Train GPU logistic "
        "ensemble head =====",
        flush=True,
    )

    for wd in args.head_weight_decays:
        model, val_acc = (
            train_linear_head(
                args,
                X_train_std,
                y_train,
                X_val_std,
                y_val,
                weight_decay=wd,
            )
        )

        records.append(
            (
                wd,
                val_acc,
            )
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_wd = wd
            best_model = copy.deepcopy(
                model
            )

        del model
        torch.cuda.empty_cache()

    test_loader_head = (
        make_tensor_loader(
            X_test_std,
            y_test,
            args.head_batch_size,
            shuffle=False,
        )
    )

    ensemble_test_acc = eval_head(
        best_model,
        test_loader_head,
    )

    torch.save(
        best_model.state_dict(),
        osp.join(
            args.out_dir,
            "ensemble_gpu_logreg_head.pt",
        ),
    )

    return (
        ensemble_test_acc,
        best_val_acc,
        best_wd,
        records,
    )


# =========================================================
# Main
# =========================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_root",
        type=str,
        default=osp.join(
            PROJECT_ROOT,
            "VisDA_Dataset",
        ),
    )

    parser.add_argument(
        "--source_ckpt_root",
        type=str,
        default=osp.join(
            PROJECT_ROOT,
            "visda_source_checkpoints",
        ),
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default=osp.join(
            PROJECT_ROOT,
            "visda_painting_target_direct_plus_ft_ensemble",
        ),
    )

    parser.add_argument(
        "--gpu_id",
        type=str,
        default="0",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2020,
    )

    parser.add_argument(
        "--bottleneck",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--ft_epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--ft_lr",
        type=float,
        default=1e-2,
    )

    parser.add_argument(
        "--ft_weight_decay",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--smooth",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--image_batch_size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--extract_batch_size",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--head_epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--head_lr",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--head_batch_size",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--head_weight_decays",
        type=float,
        nargs="+",
        default=[
            1e-1,
            3e-2,
            1e-2,
            3e-3,
            1e-3,
        ],
    )

    parser.add_argument(
        "--reuse_finetune",
        action="store_true",
    )

    args = parser.parse_args()

    os.environ[
        "CUDA_VISIBLE_DEVICES"
    ] = args.gpu_id

    set_seed(args.seed)

    args.data_root = osp.abspath(
        args.data_root
    )

    args.source_ckpt_root = osp.abspath(
        args.source_ckpt_root
    )

    args.out_dir = osp.abspath(
        args.out_dir
    )

    os.makedirs(
        args.out_dir,
        exist_ok=True,
    )

    print(
        "DATA_ROOT:",
        args.data_root,
        flush=True,
    )

    print(
        "SOURCE_CKPT_ROOT:",
        args.source_ckpt_root,
        flush=True,
    )

    print(
        "OUT_DIR:",
        args.out_dir,
        flush=True,
    )

    print(
        "Target:",
        TARGET_DOMAIN,
        flush=True,
    )

    print(
        "Finetune domains:",
        FINETUNE_DOMAINS,
        flush=True,
    )

    print(
        "Zeroshot domains:",
        ZEROSHOT_DOMAINS,
        flush=True,
    )

    target_train_txt = osp.join(
        args.data_root,
        f"{TARGET_DOMAIN}_train.txt",
    )

    target_test_txt = osp.join(
        args.data_root,
        f"{TARGET_DOMAIN}_test.txt",
    )

    target_train_full_lines = (
        read_txt_with_abs_paths(
            target_train_txt,
            args.data_root,
        )
    )

    target_test_lines = (
        read_txt_with_abs_paths(
            target_test_txt,
            args.data_root,
        )
    )

    train_lines, val_lines = (
        stratified_split_lines(
            target_train_full_lines,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    )

    train_loader = build_image_loader(
        train_lines,
        args.image_batch_size,
        args.num_workers,
        train=True,
    )

    val_loader = build_image_loader(
        val_lines,
        args.image_batch_size,
        args.num_workers,
        train=False,
    )

    test_loader = build_image_loader(
        target_test_lines,
        args.image_batch_size,
        args.num_workers,
        train=False,
    )

    base_results = {}

    # =====================================================
    # direct
    # =====================================================

    print(
        f"\n===== Train and evaluate "
        f"{TARGET_DOMAIN}_direct =====",
        flush=True,
    )

    # The only behavioral change:
    # retrain Painting Direct for the current seed.
    target_direct_dir = (
        train_painting_direct(
            args
        )
    )

    netF, netB, netC = (
        load_full_model_from_dir(
            target_direct_dir,
            bottleneck=args.bottleneck,
        )
    )

    _, target_direct_test_acc = (
        eval_full_model(
            test_loader,
            netF,
            netB,
            netC,
        )
    )

    base_results[
        f"{TARGET_DOMAIN}_direct"
    ] = target_direct_test_acc

    print(
        f"{TARGET_DOMAIN}_direct "
        f"test_acc="
        f"{target_direct_test_acc:.2f}%",
        flush=True,
    )

    del netF, netB, netC
    torch.cuda.empty_cache()

    # =====================================================
    # finetune
    # =====================================================

    ft_model_dirs = {}

    for src in FINETUNE_DOMAINS:
        ft_dir, ft_test_acc = (
            finetune_source_to_target(
                args,
                src,
                train_loader,
                val_loader,
                test_loader,
            )
        )

        name = (
            f"{src}_to_"
            f"{TARGET_DOMAIN}_finetune"
        )

        ft_model_dirs[
            name
        ] = ft_dir

        base_results[
            name
        ] = ft_test_acc

    # =====================================================
    # zeroshot
    # =====================================================

    for src in ZEROSHOT_DOMAINS:
        ckpt_dir = osp.join(
            args.source_ckpt_root,
            src,
        )

        netF, netB, netC = (
            load_full_model_from_dir(
                ckpt_dir,
                bottleneck=args.bottleneck,
            )
        )

        _, test_acc = eval_full_model(
            test_loader,
            netF,
            netB,
            netC,
        )

        base_results[
            f"{src}_zeroshot"
        ] = test_acc

        print(
            f"{src}_zeroshot "
            f"test_acc="
            f"{test_acc:.2f}%",
            flush=True,
        )

        del netF, netB, netC
        torch.cuda.empty_cache()

    # =====================================================
    # ensemble specs
    # =====================================================

    model_specs = [
        {
            "name": (
                f"{TARGET_DOMAIN}_direct"
            ),
            "ckpt_dir": (
                target_direct_dir
            ),
            "feature_type": (
                "bottleneck"
            ),
        }
    ]

    for src in FINETUNE_DOMAINS:
        name = (
            f"{src}_to_"
            f"{TARGET_DOMAIN}_finetune"
        )

        model_specs.append(
            {
                "name": name,
                "ckpt_dir": (
                    ft_model_dirs[name]
                ),
                "feature_type": (
                    "bottleneck"
                ),
            }
        )

    for src in ZEROSHOT_DOMAINS:
        model_specs.append(
            {
                "name": (
                    f"{src}_zeroshot"
                ),
                "ckpt_dir": osp.join(
                    args.source_ckpt_root,
                    src,
                ),
                "feature_type": (
                    "onehot"
                ),
            }
        )

    # =====================================================
    # ensemble
    # =====================================================

    (
        ensemble_test_acc,
        ensemble_val_acc,
        best_wd,
        head_records,
    ) = run_ensemble(
        args,
        model_specs,
        train_lines,
        val_lines,
        target_test_lines,
    )

    base_results[
        f"ensemble_"
        f"{TARGET_DOMAIN}_"
        f"direct_plus_ft"
    ] = ensemble_test_acc

    # =====================================================
    # print
    # =====================================================

    print(
        "\n===== Final comparison =====",
        flush=True,
    )

    for k, v in base_results.items():
        print(
            f"{k}: {v:.2f}%",
            flush=True,
        )

    # =====================================================
    # Save CSV
    # =====================================================

    csv_path = osp.join(
        args.out_dir,
        "summary_results.csv",
    )

    with open(
        csv_path,
        "w",
        newline="",
    ) as f:
        writer = csv.writer(f)

        writer.writerow(
            [
                "method",
                "test_acc",
            ]
        )

        for k, v in base_results.items():
            writer.writerow(
                [
                    k,
                    f"{v:.4f}",
                ]
            )

    # =====================================================
    # Save TXT
    # =====================================================

    txt_path = osp.join(
        args.out_dir,
        "results.txt",
    )

    with open(
        txt_path,
        "w",
    ) as f:
        f.write(
            f"Target = "
            f"{TARGET_DOMAIN}\n"
        )

        f.write(
            "Feature set = "
            "direct + finetune + "
            "zeroshot\n"
        )

        f.write(
            "Models:\n"
        )

        f.write(
            f"  "
            f"{TARGET_DOMAIN}_direct\n"
        )

        for src in FINETUNE_DOMAINS:
            f.write(
                f"  "
                f"{src}_to_"
                f"{TARGET_DOMAIN}_"
                f"finetune\n"
            )

        for src in ZEROSHOT_DOMAINS:
            f.write(
                f"  "
                f"{src}_zeroshot\n"
            )

        f.write(
            "\nBase model "
            "test accuracies:\n"
        )

        for k, v in base_results.items():
            f.write(
                f"  {k}: "
                f"{v:.4f}\n"
            )

        f.write(
            "\nEnsemble head "
            "validation records:\n"
        )

        for wd, acc in head_records:
            f.write(
                f"  weight_decay="
                f"{wd:g}: "
                f"val_acc="
                f"{acc:.4f}\n"
            )

        f.write(
            f"\nBest ensemble "
            f"weight_decay="
            f"{best_wd:g}\n"
        )

        f.write(
            f"Best ensemble "
            f"val_acc="
            f"{ensemble_val_acc:.4f}\n"
        )

        f.write(
            f"Final ensemble "
            f"test_acc="
            f"{ensemble_test_acc:.4f}\n"
        )

    print(
        f"\nSaved summary to: "
        f"{csv_path}",
        flush=True,
    )

    print(
        f"Saved details to: "
        f"{txt_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()