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
from sklearn.model_selection import train_test_split

import network
import loss
from data_list import ImageList
from loss import CrossEntropyLabelSmooth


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
        std=[0.229, 0.224, 0.225]
    )
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ])


def image_test(resize_size=256, crop_size=224):
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        normalize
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
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(train_loss_history) + 1), train_loss_history, label="train")
    if len(val_loss_history) == len(train_loss_history):
        plt.plot(np.arange(1, len(val_loss_history) + 1), val_loss_history, label="val")
    plt.xlabel("Eval step")
    plt.ylabel("Loss")
    plt.title(f"Loss Curve ({savename})")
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

    if not osp.exists(args.domain_dset_path):
        raise FileNotFoundError(f"domain list not found: {args.domain_dset_path}")

    txt_domain = open(args.domain_dset_path).readlines()
    train_txt, val_txt, test_txt = stratified_split_lines(txt_domain, args.seed)

    dsets["train"] = ImageList(train_txt, transform=image_train())
    dset_loaders["train"] = DataLoader(
        dsets["train"],
        batch_size=train_bs,
        shuffle=True,
        num_workers=args.worker,
        drop_last=False
    )

    dsets["val"] = ImageList(val_txt, transform=image_test())
    dset_loaders["val"] = DataLoader(
        dsets["val"],
        batch_size=train_bs * 2,
        shuffle=False,
        num_workers=args.worker,
        drop_last=False
    )

    dsets["test"] = ImageList(test_txt, transform=image_test())
    dset_loaders["test"] = DataLoader(
        dsets["test"],
        batch_size=train_bs * 2,
        shuffle=False,
        num_workers=args.worker,
        drop_last=False
    )

    return dset_loaders


def cal_acc(loader, netF, netB, netC, args):
    start_test = True
    test_loss_sum = 0.0
    test_loss_count = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        iter_test = iter(loader)
        for _ in range(len(loader)):
            data = next(iter_test)
            inputs = data[0].to(args.device)
            labels = data[1].to(args.device)

            outputs = netC(netB(netF(inputs)))
            loss_val = criterion(outputs, labels)

            bs = inputs.size(0)
            test_loss_sum += loss_val.item() * bs
            test_loss_count += bs

            if start_test:
                all_output = outputs.float().cpu()
                all_label = labels.float().cpu()
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_label = torch.cat((all_label, labels.float().cpu()), 0)

    all_output = nn.Softmax(dim=1)(all_output)
    _, predict = torch.max(all_output, 1)
    accuracy = torch.sum(torch.squeeze(predict).float() == all_label).item() / float(all_label.size()[0])
    mean_ent = torch.mean(loss.Entropy(all_output)).cpu().data.item()
    avg_loss = test_loss_sum / max(test_loss_count, 1)

    return accuracy * 100, mean_ent, avg_loss


def build_model(args):
    if args.net[0:3] == "res":
        netF = network.ResBase(res_name=args.net).to(args.device)
    elif args.net[0:3] == "vgg":
        netF = network.VGGBase(vgg_name=args.net).to(args.device)
    else:
        raise ValueError(f"Unsupported net: {args.net}")

    netB = network.feat_bottleneck(
        type=args.classifier,
        feature_dim=netF.in_features,
        bottleneck_dim=args.bottleneck
    ).to(args.device)

    netC = network.feat_classifier(
        type=args.layer,
        class_num=args.class_num,
        bottleneck_dim=args.bottleneck
    ).to(args.device)

    return netF, netB, netC


def train_direct(args):
    dset_loaders = data_load(args)
    netF, netB, netC = build_model(args)

    param_group = []
    learning_rate = args.lr

    for _, v in netF.named_parameters():
        param_group += [{"params": v, "lr": learning_rate * 0.1}]
    for _, v in netB.named_parameters():
        param_group += [{"params": v, "lr": learning_rate}]
    for _, v in netC.named_parameters():
        param_group += [{"params": v, "lr": learning_rate}]

    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_netF = None
    best_netB = None
    best_netC = None

    max_iter = args.max_epoch * len(dset_loaders["train"])
    interval_iter = len(dset_loaders["train"])
    iter_num = 0

    train_loss_history = []
    val_loss_history = []

    netF.train()
    netB.train()
    netC.train()

    criterion = CrossEntropyLabelSmooth(
        num_classes=args.class_num,
        epsilon=args.smooth
    )

    running_train_loss_sum = 0.0
    running_train_loss_count = 0

    while iter_num < max_iter:
        try:
            inputs_train, labels_train = next(iter_train)
        except:
            iter_train = iter(dset_loaders["train"])
            inputs_train, labels_train = next(iter_train)

        if inputs_train.size(0) == 1:
            continue

        iter_num += 1
        lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

        inputs_train = inputs_train.to(args.device)
        labels_train = labels_train.to(args.device)

        outputs_train = netC(netB(netF(inputs_train)))
        classifier_loss = criterion(outputs_train, labels_train)

        optimizer.zero_grad()
        classifier_loss.backward()
        optimizer.step()

        bs = inputs_train.size(0)
        running_train_loss_sum += classifier_loss.item() * bs
        running_train_loss_count += bs

        if iter_num % interval_iter == 0 or iter_num == max_iter:
            netF.eval()
            netB.eval()
            netC.eval()

            acc_val, _, val_loss = cal_acc(dset_loaders["val"], netF, netB, netC, args)
            avg_train_loss = running_train_loss_sum / max(running_train_loss_count, 1)

            train_loss_history.append(avg_train_loss)
            val_loss_history.append(val_loss)

            log_str = (
                "Task: {}, Iter:{}/{}; Val Accuracy = {:.2f}%; "
                "Train Loss = {:.4f}; Val Loss = {:.4f}"
            ).format(args.name, iter_num, max_iter, acc_val, avg_train_loss, val_loss)

            args.out_file.write(log_str + "\n")
            args.out_file.flush()
            print(log_str + "\n")

            if (acc_val > best_val_acc) or (acc_val == best_val_acc and val_loss < best_val_loss):
                best_val_acc = acc_val
                best_val_loss = val_loss
                best_netF = copy.deepcopy(netF.state_dict())
                best_netB = copy.deepcopy(netB.state_dict())
                best_netC = copy.deepcopy(netC.state_dict())

            netF.train()
            netB.train()
            netC.train()

            running_train_loss_sum = 0.0
            running_train_loss_count = 0

    netF.load_state_dict(best_netF)
    netB.load_state_dict(best_netB)
    netC.load_state_dict(best_netC)

    netF.eval()
    netB.eval()
    netC.eval()

    test_acc, _, test_loss = cal_acc(dset_loaders["test"], netF, netB, netC, args)

    if args.issave:
        torch.save(best_netF, osp.join(args.output_dir, "direct_F.pt"))
        torch.save(best_netB, osp.join(args.output_dir, "direct_B.pt"))
        torch.save(best_netC, osp.join(args.output_dir, "direct_C.pt"))

    save_loss_history(args.output_dir, args.savename, train_loss_history, val_loss_history)
    save_loss_curve(args.output_dir, args.savename, train_loss_history, val_loss_history)

    final_log = (
        "Best Val Accuracy = {:.2f}%; Best Val Loss = {:.4f}; "
        "Final Test Accuracy = {:.2f}%; Final Test Loss = {:.4f}"
    ).format(best_val_acc, best_val_loss, test_acc, test_loss)
    args.out_file.write(final_log + "\n")
    args.out_file.flush()
    print(final_log)

    return best_netF, best_netB, best_netC


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Direct scratch training on Office-Home target domain")

    parser.add_argument("--gpu_id", type=str, nargs="?", default="0", help="device id to run")
    parser.add_argument("--cpu", type=str2bool, default=False, help="run on CPU")
    parser.add_argument("--s", type=int, default=0, help="source index only used for naming")
    parser.add_argument("--t", type=int, default=1, help="target index")
    parser.add_argument("--max_epoch", type=int, default=15, help="max epochs")
    parser.add_argument("--batch_size", type=int, default=256, help="batch size")
    parser.add_argument("--worker", type=int, default=4, help="number of workers")
    parser.add_argument("--dset", type=str, default="office-home", choices=["office-home"])
    parser.add_argument("--lr", type=float, default=1e-2, help="learning rate")
    parser.add_argument("--net", type=str, default="resnet50", help="resnet50 / vgg16")
    parser.add_argument("--seed", type=int, default=2020, help="random seed")

    parser.add_argument("--bottleneck", type=int, default=256)
    parser.add_argument("--layer", type=str, default="wn", choices=["linear", "wn"])
    parser.add_argument("--classifier", type=str, default="bn", choices=["ori", "bn"])
    parser.add_argument("--smooth", type=float, default=0.1)

    parser.add_argument(
        "--output",
        type=str,
        default=osp.join(PROJECT_ROOT, "object", "ckps", "direct_scratch"),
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

    SEED = args.seed
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    for i in range(len(names)):
        if i == args.s:
            continue

        args.t = i
        args.domain_dset_path = osp.join(args.data_root, names[args.t] + "_list.txt")

        args.name = names[args.s][0].upper() + names[args.t][0].upper()
        args.output_dir = osp.join(args.output, "office-home", args.name)
        args.savename = "direct_stratified801010"

        os.makedirs(args.output_dir, exist_ok=True)

        args.out_file = open(osp.join(args.output_dir, "log.txt"), "w")
        args.out_file.write(print_args(args) + "\n")
        args.out_file.flush()

        print(f"Running direct scratch on target={names[args.t]}")
        train_direct(args)

        args.out_file.close()