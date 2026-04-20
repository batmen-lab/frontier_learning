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
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

import network
import loss
from data_list import ImageList_idx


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


def save_loss_history(output_dir, savename, loss_history):
    np.savez(
        osp.join(output_dir, f"loss_history_{savename}.npz"),
        loss=np.asarray(loss_history, dtype=np.float32),
    )


def save_loss_curve(output_dir, savename, loss_history):
    if len(loss_history) == 0:
        return
    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(loss_history) + 1), loss_history)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(f"Training Loss ({savename})")
    plt.tight_layout()
    plt.savefig(osp.join(output_dir, f"loss_curve_{savename}.png"), dpi=200)
    plt.close()


def data_load(args):
    dsets = {}
    dset_loaders = {}
    train_bs = args.batch_size

    txt_tar = open(args.t_dset_path).readlines()
    txt_test = open(args.test_dset_path).readlines()

    dsets["target"] = ImageList_idx(txt_tar, transform=image_train())
    dset_loaders["target"] = DataLoader(
        dsets["target"],
        batch_size=train_bs,
        shuffle=True,
        num_workers=args.worker,
        drop_last=False,
    )

    dsets["test"] = ImageList_idx(txt_test, transform=image_test())
    dset_loaders["test"] = DataLoader(
        dsets["test"],
        batch_size=train_bs * 3,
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


def build_C(args):
    netC = network.feat_classifier(
        type="wn",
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


def freeze_all_netF_except_layer4(netF):
    for _, p in netF.named_parameters():
        p.requires_grad = False
    for _, p in netF.layer4.named_parameters():
        p.requires_grad = True


def set_netF_train_mode_layer4_only(netF):
    netF.conv1.eval()
    netF.bn1.eval()
    netF.relu.eval()
    netF.maxpool.eval()
    netF.layer1.eval()
    netF.layer2.eval()
    netF.layer3.eval()
    netF.layer4.train()
    netF.avgpool.eval()


class PPTModel(nn.Module):
    def __init__(
        self,
        source_F,
        source_B,
        source_C,
        target_F,
        target_B,
        target_C,
        alpha_init=0.0,
        beta_init=1.0,
        gamma_init=0.0,
    ):
        super().__init__()
        self.source_F = source_F
        self.source_B = source_B
        self.source_C = source_C

        self.target_F = target_F
        self.target_B = target_B
        self.target_C = target_C

        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(beta_init, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.tensor(gamma_init, dtype=torch.float32))

    def forward(self, x):
        with torch.no_grad():
            source_feat = self.source_B(self.source_F(x))
            yhat = self.source_C(source_feat)

        target_feat = self.target_B(self.target_F(x))
        fx = self.target_C(target_feat)
        logits = self.alpha * fx + self.beta * yhat + self.gamma
        return target_feat, fx, yhat, logits


def cal_acc(loader, model, args):
    start_test = True
    with torch.no_grad():
        iter_test = iter(loader)
        for _ in range(len(loader)):
            data = next(iter_test)
            inputs = data[0].to(args.device)
            labels = data[1]

            _, _, _, outputs = model(inputs)

            if start_test:
                all_output = outputs.float().cpu()
                all_label = labels.float()
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_label = torch.cat((all_label, labels.float()), 0)

    _, predict = torch.max(all_output, 1)
    accuracy = torch.sum(torch.squeeze(predict).float() == all_label).item() / float(all_label.size()[0])
    mean_ent = torch.mean(loss.Entropy(nn.Softmax(dim=1)(all_output))).cpu().data.item()
    return accuracy * 100, mean_ent


def obtain_label(loader, model, args):
    start_test = True
    with torch.no_grad():
        iter_test = iter(loader)
        for _ in range(len(loader)):
            data = next(iter_test)
            inputs = data[0].to(args.device)
            labels = data[1]

            feat, _, _, outputs = model(inputs)

            if start_test:
                all_fea = feat.float().cpu()
                all_output = outputs.float().cpu()
                all_label = labels.float()
                start_test = False
            else:
                all_fea = torch.cat((all_fea, feat.float().cpu()), 0)
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_label = torch.cat((all_label, labels.float()), 0)

    all_output = nn.Softmax(dim=1)(all_output)
    _, predict = torch.max(all_output, 1)

    accuracy = torch.sum(torch.squeeze(predict).float() == all_label).item() / float(all_label.size()[0])

    if args.distance == "cosine":
        all_fea = torch.cat((all_fea, torch.ones(all_fea.size(0), 1)), 1)
        all_fea = (all_fea.t() / torch.norm(all_fea, p=2, dim=1)).t()

    all_fea = all_fea.float().cpu().numpy()
    K = all_output.size(1)
    aff = all_output.float().cpu().numpy()

    for _ in range(2):
        initc = aff.transpose().dot(all_fea)
        initc = initc / (1e-8 + aff.sum(axis=0)[:, None])

        cls_count = np.eye(K)[predict].sum(axis=0)
        labelset = np.where(cls_count > args.threshold)[0]

        dd = cdist(all_fea, initc[labelset], args.distance)
        pred_label = dd.argmin(axis=1)
        predict = labelset[pred_label]

        aff = np.eye(K)[predict]

    acc = np.sum(predict == all_label.float().numpy()) / len(all_fea)
    log_str = "Accuracy = {:.2f}% -> {:.2f}%".format(accuracy * 100, acc * 100)
    args.out_file.write(log_str + "\n")
    args.out_file.flush()
    print(log_str + "\n")

    return predict.astype("int")


def load_source_checkpoint(args, netF, netB, netC):
    f_path = osp.join(args.output_dir_src, "source_F.pt")
    b_path = osp.join(args.output_dir_src, "source_B.pt")
    c_path = osp.join(args.output_dir_src, "source_C.pt")

    netF.load_state_dict(torch.load(f_path, map_location="cpu"))
    netB.load_state_dict(torch.load(b_path, map_location="cpu"))
    netC.load_state_dict(torch.load(c_path, map_location="cpu"))


def build_model(args):
    source_F, source_B = build_F_B(args)
    source_C = build_C(args)
    load_source_checkpoint(args, source_F, source_B, source_C)

    freeze_module(source_F)
    freeze_module(source_B)
    freeze_module(source_C)
    source_F.eval()
    source_B.eval()
    source_C.eval()

    target_F, target_B = build_F_B(args)
    target_C = build_C(args)

    if args.target_init_f == "source":
        target_F.load_state_dict(copy.deepcopy(source_F.state_dict()))
    if args.target_init_b == "source":
        target_B.load_state_dict(copy.deepcopy(source_B.state_dict()))
    if args.target_init_c == "source":
        target_C.load_state_dict(copy.deepcopy(source_C.state_dict()))

    # 改这里：target_F 只训练 layer4
    if args.train_target_f:
        freeze_all_netF_except_layer4(target_F)
    else:
        freeze_module(target_F)

    if args.train_target_b:
        unfreeze_module(target_B)
    else:
        freeze_module(target_B)

    if args.train_target_c:
        unfreeze_module(target_C)
    else:
        freeze_module(target_C)

    model = PPTModel(
        source_F=source_F,
        source_B=source_B,
        source_C=source_C,
        target_F=target_F,
        target_B=target_B,
        target_C=target_C,
        alpha_init=args.alpha_init,
        beta_init=args.beta_init,
        gamma_init=args.gamma_init,
    ).to(args.device)

    return model


def build_optimizer(args, model):
    param_group = []

    c_lr = args.lr * args.lr_decay3
    scalar_lr = c_lr * 10.0

    # 改这里：只把 layer4 放进 optimizer
    if args.train_target_f:
        for _, v in model.target_F.layer4.named_parameters():
            if v.requires_grad:
                param_group += [{"params": v, "lr": args.lr * args.lr_decay1}]

    if args.train_target_b:
        for _, v in model.target_B.named_parameters():
            if v.requires_grad:
                param_group += [{"params": v, "lr": args.lr * args.lr_decay2}]

    if args.train_target_c:
        for _, v in model.target_C.named_parameters():
            if v.requires_grad:
                param_group += [{"params": v, "lr": c_lr}]

    if args.train_alpha:
        param_group += [{"params": [model.alpha], "lr": scalar_lr}]
    if args.train_beta:
        param_group += [{"params": [model.beta], "lr": scalar_lr}]
    if args.train_gamma:
        param_group += [{"params": [model.gamma], "lr": scalar_lr}]

    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)
    return optimizer


def set_train_eval_modes(model, args):
    model.source_F.eval()
    model.source_B.eval()
    model.source_C.eval()

    # 改这里：target_F 只让 layer4 train
    if args.train_target_f:
        set_netF_train_mode_layer4_only(model.target_F)
    else:
        model.target_F.eval()

    if args.train_target_b:
        model.target_B.train()
    else:
        model.target_B.eval()

    if args.train_target_c:
        model.target_C.train()
    else:
        model.target_C.eval()


def train_target(args):
    dset_loaders = data_load(args)
    model = build_model(args)
    optimizer = build_optimizer(args, model)

    max_iter = args.max_epoch * len(dset_loaders["target"])
    interval_iter = max(1, max_iter // args.interval)
    iter_num = 0
    loss_history = []

    set_train_eval_modes(model, args)

    while iter_num < max_iter:
        try:
            inputs_test, _, tar_idx = next(iter_test)
        except:
            iter_test = iter(dset_loaders["target"])
            inputs_test, _, tar_idx = next(iter_test)

        if inputs_test.size(0) == 1:
            continue

        if iter_num % interval_iter == 0 and args.cls_par > 0:
            model.target_F.eval()
            model.target_B.eval()
            model.target_C.eval()
            mem_label = obtain_label(dset_loaders["test"], model, args)
            mem_label = torch.from_numpy(mem_label).to(args.device)
            set_train_eval_modes(model, args)

        inputs_test = inputs_test.to(args.device)

        iter_num += 1
        lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

        _, _, _, outputs_test = model(inputs_test)

        if args.cls_par > 0:
            pred = mem_label[tar_idx]
            classifier_loss = nn.CrossEntropyLoss()(outputs_test, pred)
            classifier_loss *= args.cls_par
        else:
            classifier_loss = torch.tensor(0.0, device=args.device)

        if args.ent:
            softmax_out = nn.Softmax(dim=1)(outputs_test)
            entropy_loss = torch.mean(loss.Entropy(softmax_out))
            if args.gent:
                msoftmax = softmax_out.mean(dim=0)
                gentropy_loss = torch.sum(-msoftmax * torch.log(msoftmax + args.epsilon))
                entropy_loss -= gentropy_loss
            classifier_loss += entropy_loss * args.ent_par

        optimizer.zero_grad()
        classifier_loss.backward()
        optimizer.step()

        loss_history.append(float(classifier_loss.item()))

        if iter_num % interval_iter == 0 or iter_num == max_iter:
            model.target_F.eval()
            model.target_B.eval()
            model.target_C.eval()

            acc_s_te, _ = cal_acc(dset_loaders["test"], model, args)
            log_str = "Task: {}, Iter:{}/{}; Accuracy = {:.2f}%".format(
                args.name, iter_num, max_iter, acc_s_te
            )
            scalar_str = "alpha={:.6f}, beta={:.6f}, gamma={:.6f}".format(
                model.alpha.item(), model.beta.item(), model.gamma.item()
            )
            log_str = log_str + "\n" + scalar_str

            args.out_file.write(log_str + "\n")
            args.out_file.flush()
            print(log_str + "\n")

            set_train_eval_modes(model, args)

    save_loss_history(args.output_dir, args.savename, loss_history)
    save_loss_curve(args.output_dir, args.savename, loss_history)

    if args.issave:
        torch.save(model.target_F.state_dict(), osp.join(args.output_dir, "target_F_" + args.savename + ".pt"))
        torch.save(model.target_B.state_dict(), osp.join(args.output_dir, "target_B_" + args.savename + ".pt"))
        torch.save(model.target_C.state_dict(), osp.join(args.output_dir, "target_C_" + args.savename + ".pt"))
        torch.save(
            {
                "alpha": model.alpha.detach().cpu(),
                "beta": model.beta.detach().cpu(),
                "gamma": model.gamma.detach().cpu(),
            },
            osp.join(args.output_dir, "target_scalar_" + args.savename + ".pt"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PPT-UDA for Office-Home only")

    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--cpu", type=str2bool, default=False)

    parser.add_argument("--s", type=int, default=0)
    parser.add_argument("--max_epoch", type=int, default=15)
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--worker", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2020)

    parser.add_argument("--gent", type=str2bool, default=True)
    parser.add_argument("--ent", type=str2bool, default=True)
    parser.add_argument("--threshold", type=int, default=0)
    parser.add_argument("--cls_par", type=float, default=0.3)
    parser.add_argument("--ent_par", type=float, default=1.0)

    parser.add_argument("--lr_decay1", type=float, default=0.1, help="lr multiplier for layer4")
    parser.add_argument("--lr_decay2", type=float, default=1.0, help="lr multiplier for B")
    parser.add_argument("--lr_decay3", type=float, default=1.0, help="lr multiplier for C")

    parser.add_argument("--bottleneck", type=int, default=256)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--distance", type=str, default="cosine", choices=["euclidean", "cosine"])

    parser.add_argument("--target_init_f", type=str, default="source", choices=["source", "random"])
    parser.add_argument("--target_init_b", type=str, default="source", choices=["source", "random"])
    parser.add_argument("--target_init_c", type=str, default="source", choices=["source", "random"])

    parser.add_argument("--train_target_f", type=str2bool, default=True)
    parser.add_argument("--train_target_b", type=str2bool, default=True)
    parser.add_argument("--train_target_c", type=str2bool, default=True)

    parser.add_argument("--train_alpha", type=str2bool, default=True)
    parser.add_argument("--train_beta", type=str2bool, default=True)
    parser.add_argument("--train_gamma", type=str2bool, default=True)

    parser.add_argument("--alpha_init", type=float, default=0.0)
    parser.add_argument("--beta_init", type=float, default=1.0)
    parser.add_argument("--gamma_init", type=float, default=0.0)

    parser.add_argument(
        "--output",
        type=str,
        default=osp.join(PROJECT_ROOT, "object", "ckps", "ppt_target"),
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

        args.s_dset_path = osp.join(args.data_root, names[args.s] + "_list.txt")
        args.t_dset_path = osp.join(args.data_root, names[t] + "_list.txt")
        args.test_dset_path = osp.join(args.data_root, names[t] + "_list.txt")

        args.output_dir_src = osp.join(args.output_src, "uda", "office-home", names[args.s][0].upper())
        args.output_dir = osp.join(args.output, "uda", "office-home", names[args.s][0].upper() + names[t][0].upper())
        args.name = names[args.s][0].upper() + names[t][0].upper()
        args.savename = "par_" + str(args.cls_par)

        os.makedirs(args.output_dir, exist_ok=True)

        args.out_file = open(osp.join(args.output_dir, "log_" + args.savename + ".txt"), "w")
        args.out_file.write(print_args(args) + "\n")
        args.out_file.flush()

        print(f"Running PPT-UDA: source={names[args.s]} -> target={names[t]}")
        train_target(args)

        args.out_file.close()