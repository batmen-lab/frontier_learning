from __future__ import annotations

import argparse
import json
import copy
from pathlib import Path
from typing import Dict

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, default=None)

    parser.add_argument("--x_src_path", type=str, default=None)
    parser.add_argument("--y_src_path", type=str, default=None)
    parser.add_argument("--x_tgt_path", type=str, default=None)
    parser.add_argument("--y_tgt_path", type=str, default=None)

    parser.add_argument("--out_dir", type=str, default=None)

    parser.add_argument("--hidden1", type=int, default=128)
    parser.add_argument("--hidden2", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune_lr", type=float, default=1e-3)
    parser.add_argument("--finetune_l2sp", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=30)

    parser.add_argument(
        "--ridge_alphas",
        type=float,
        nargs="+",
        default=[1e-2, 1e-1, 1.0, 10.0, 100.0, 500.0, 1000.0, 3000.0],
    )

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gpu_id", type=int, default=0)

    return parser.parse_args()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_latest_file(data_dir: Path, prefix: str) -> Path:
    files = sorted(data_dir.glob(f"{prefix}*.npz"), key=lambda p: p.stat().st_mtime)
    if len(files) == 0:
        raise FileNotFoundError(f"No file found with prefix {prefix} in {data_dir}")
    return files[-1]


def resolve_paths(args) -> Dict[str, Path]:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = Path(args.data_dir) if args.data_dir is not None else project_root / "Datasets" / "sim"

    x_src_path = Path(args.x_src_path) if args.x_src_path else find_latest_file(data_dir, "X_src_")
    y_src_path = Path(args.y_src_path) if args.y_src_path else find_latest_file(data_dir, "Y_src_")
    x_tgt_path = Path(args.x_tgt_path) if args.x_tgt_path else find_latest_file(data_dir, "X_tgt_")
    y_tgt_path = Path(args.y_tgt_path) if args.y_tgt_path else find_latest_file(data_dir, "Y_tgt_")

    return {
        "X_src": x_src_path,
        "Y_src": y_src_path,
        "X_tgt": x_tgt_path,
        "Y_tgt": y_tgt_path,
    }


def load_sim_dataset(paths: Dict[str, Path]) -> dict:
    xs = np.load(paths["X_src"])
    ys = np.load(paths["Y_src"])
    xt = np.load(paths["X_tgt"])
    yt = np.load(paths["Y_tgt"])

    data = {
        "source": {
            "train": {"X": xs["X_src_train"], "y": ys["y_src_train"]},
            "val": {"X": xs["X_src_val"], "y": ys["y_src_val"]},
            "test": {"X": xs["X_src_test"], "y": ys["y_src_test"]},
        },
        "target": {
            "train": {"X": xt["X_tgt_train"], "y": yt["y_tgt_train"]},
            "val": {"X": xt["X_tgt_val"], "y": yt["y_tgt_val"]},
            "test": {"X": xt["X_tgt_test"], "y": yt["y_tgt_test"]},
        },
    }

    return data


def get_active_dims(shared_n: int, domain: str):
    if shared_n == 0:
        source_dims = np.arange(0, 15)
        target_dims = np.arange(15, 30)
    elif shared_n == 10:
        source_dims = np.arange(0, 20)
        target_dims = np.arange(10, 30)
    elif shared_n == 20:
        source_dims = np.arange(0, 25)
        target_dims = np.arange(5, 30)
    elif shared_n == 30:
        source_dims = np.arange(0, 30)
        target_dims = np.arange(0, 30)
    else:
        raise ValueError("shared_n must be one of [0, 10, 20, 30].")

    if domain == "source":
        return source_dims
    if domain == "target":
        return target_dims

    raise ValueError(f"Unknown domain: {domain}")


class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int, hidden1: int = 128, hidden2: int = 128, dropout: float = 0.0):
        super().__init__()

        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
        )

        self.head = nn.Linear(hidden2, 1)

    def forward(self, x, return_feature: bool = False):
        h = self.feature_net(x)
        out = self.head(h).squeeze(-1)

        if return_feature:
            return out, h

        return out


def make_loader(X, y, batch_size: int, shuffle: bool):
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    ds = TensorDataset(X_tensor, y_tensor)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def eval_mlp_loss(model, X, y, device):
    model.eval()

    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        y_tensor = torch.tensor(y, dtype=torch.float32, device=device)

        pred = model(X_tensor)
        loss = torch.mean((pred - y_tensor) ** 2).item()

    return loss


def train_mlp(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    args,
    device,
    lr: float,
    source_state_dict=None,
):
    train_loader = make_loader(X_train, y_train, args.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=args.weight_decay,
    )

    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0

    train_loss_history = []
    val_loss_history = []

    for epoch in range(1, args.epochs + 1):
        model.train()

        epoch_train_loss = 0.0
        n_samples = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)

            if source_state_dict is not None and args.finetune_l2sp > 0:
                l2sp_penalty = 0.0
                for name, param in model.named_parameters():
                    source_param = source_state_dict[name].to(device)
                    l2sp_penalty = l2sp_penalty + torch.sum((param - source_param) ** 2)
                loss = loss + args.finetune_l2sp * l2sp_penalty

            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item() * xb.size(0)
            n_samples += xb.size(0)

        train_loss = epoch_train_loss / n_samples
        val_loss = eval_mlp_loss(model, X_val, y_val, device)

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= args.patience:
            break

    model.load_state_dict(best_state)

    return model, best_val, train_loss_history, val_loss_history


def save_loss_curve(train_loss, val_loss, title, save_path):
    plt.figure(figsize=(6, 4))
    plt.plot(train_loss, label="train")
    plt.plot(val_loss, label="val")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def predict_mlp(model, X, device):
    model.eval()

    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        pred = model(X_tensor).detach().cpu().numpy()

    return pred


def extract_feature(model, X, device):
    model.eval()

    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        _, h = model(X_tensor, return_feature=True)

    return h.detach().cpu().numpy()


def evaluate_regression(y_true, y_pred) -> dict:
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_ensemble_model(alpha: float):
    if float(alpha) == 0.0:
        return LinearRegression()
    return Ridge(alpha=float(alpha))


def fit_best_ensemble(H_train, y_train, H_val, y_val, args):
    alpha_results = {}

    best_alpha = None
    best_val_mse = float("inf")
    best_model = None

    for alpha in args.ridge_alphas:
        model = make_ensemble_model(alpha)
        model.fit(H_train, y_train)

        yhat_val = model.predict(H_val)
        val_mse = mean_squared_error(y_val, yhat_val)

        alpha_results[str(alpha)] = {
            "val_mse": float(val_mse),
        }

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_alpha = float(alpha)
            best_model = model

    return best_model, best_alpha, best_val_mse, alpha_results


def run_one_shared_n(args, paths, data, out_dir: Path, shared_n: int, device):
    source_dims = get_active_dims(shared_n, "source")
    target_dims = get_active_dims(shared_n, "target")

    Xs_train = data["source"]["train"]["X"][:, source_dims]
    ys_train = data["source"]["train"]["y"]

    Xs_val = data["source"]["val"]["X"][:, source_dims]
    ys_val = data["source"]["val"]["y"]

    Xt_train_full = data["target"]["train"]["X"]
    Xt_val_full = data["target"]["val"]["X"]
    Xt_test_full = data["target"]["test"]["X"]

    Xt_train = Xt_train_full[:, target_dims]
    yt_train = data["target"]["train"]["y"]

    Xt_val = Xt_val_full[:, target_dims]
    yt_val = data["target"]["val"]["y"]

    Xt_test = Xt_test_full[:, target_dims]
    yt_test = data["target"]["test"]["y"]

    source_scaler = StandardScaler()
    target_scaler = StandardScaler()

    Xs_train_std = source_scaler.fit_transform(Xs_train)
    Xs_val_std = source_scaler.transform(Xs_val)

    Xt_train_std = target_scaler.fit_transform(Xt_train)
    Xt_val_std = target_scaler.transform(Xt_val)
    Xt_test_std = target_scaler.transform(Xt_test)

    Xt_train_source_std = source_scaler.transform(Xt_train_full[:, source_dims])
    Xt_val_source_std = source_scaler.transform(Xt_val_full[:, source_dims])
    Xt_test_source_std = source_scaler.transform(Xt_test_full[:, source_dims])

    # 1. Source MLP
    source_model = MLPRegressor(
        input_dim=len(source_dims),
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        dropout=args.dropout,
    ).to(device)

    (
        source_model,
        source_best_val,
        source_train_loss,
        source_val_loss,
    ) = train_mlp(
        source_model,
        Xs_train_std,
        ys_train,
        Xs_val_std,
        ys_val,
        args,
        device,
        lr=args.lr,
    )

    # 2. Target direct MLP
    direct_model = MLPRegressor(
        input_dim=len(target_dims),
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        dropout=args.dropout,
    ).to(device)

    (
        direct_model,
        direct_best_val,
        direct_train_loss,
        direct_val_loss,
    ) = train_mlp(
        direct_model,
        Xt_train_std,
        yt_train,
        Xt_val_std,
        yt_val,
        args,
        device,
        lr=args.lr,
    )

    # 3. Finetune MLP
    finetune_model = MLPRegressor(
        input_dim=len(target_dims),
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        dropout=args.dropout,
    ).to(device)

    finetune_init = "source_initialized" if len(source_dims) == len(target_dims) else "target_shape_random_init"

    source_state_for_constraint = None

    if len(source_dims) == len(target_dims):
        finetune_model.load_state_dict(copy.deepcopy(source_model.state_dict()))
        source_state_for_constraint = copy.deepcopy(source_model.state_dict())

    (
        finetune_model,
        finetune_best_val,
        finetune_train_loss,
        finetune_val_loss,
    ) = train_mlp(
        finetune_model,
        Xt_train_std,
        yt_train,
        Xt_val_std,
        yt_val,
        args,
        device,
        lr=args.finetune_lr,
        source_state_dict=source_state_for_constraint,
    )

    loss_dir = out_dir / "loss_curves"
    loss_dir.mkdir(parents=True, exist_ok=True)

    save_loss_curve(
        source_train_loss,
        source_val_loss,
        title=f"source_shared{shared_n}",
        save_path=loss_dir / f"source_shared{shared_n}.png",
    )

    save_loss_curve(
        direct_train_loss,
        direct_val_loss,
        title=f"direct_shared{shared_n}",
        save_path=loss_dir / f"direct_shared{shared_n}.png",
    )

    save_loss_curve(
        finetune_train_loss,
        finetune_val_loss,
        title=f"finetune_shared{shared_n}",
        save_path=loss_dir / f"finetune_shared{shared_n}.png",
    )

    # Individual predictions
    yhat_source_train = predict_mlp(source_model, Xt_train_source_std, device)
    yhat_source_val = predict_mlp(source_model, Xt_val_source_std, device)
    yhat_source_test = predict_mlp(source_model, Xt_test_source_std, device)

    yhat_direct_train = predict_mlp(direct_model, Xt_train_std, device)
    yhat_direct_val = predict_mlp(direct_model, Xt_val_std, device)
    yhat_direct_test = predict_mlp(direct_model, Xt_test_std, device)

    yhat_finetune_train = predict_mlp(finetune_model, Xt_train_std, device)
    yhat_finetune_val = predict_mlp(finetune_model, Xt_val_std, device)
    yhat_finetune_test = predict_mlp(finetune_model, Xt_test_std, device)

    # Hidden features only for direct and finetune
    h_direct_train = extract_feature(direct_model, Xt_train_std, device)
    h_direct_val = extract_feature(direct_model, Xt_val_std, device)
    h_direct_test = extract_feature(direct_model, Xt_test_std, device)

    h_finetune_train = extract_feature(finetune_model, Xt_train_std, device)
    h_finetune_val = extract_feature(finetune_model, Xt_val_std, device)
    h_finetune_test = extract_feature(finetune_model, Xt_test_std, device)

    # Ensemble:
    # source_zeroshot uses yhat only
    # direct and finetune use penultimate hidden features
    H_train = np.concatenate(
        [
            yhat_source_train.reshape(-1, 1),
            h_direct_train,
            h_finetune_train,
        ],
        axis=1,
    )

    H_val = np.concatenate(
        [
            yhat_source_val.reshape(-1, 1),
            h_direct_val,
            h_finetune_val,
        ],
        axis=1,
    )

    H_test = np.concatenate(
        [
            yhat_source_test.reshape(-1, 1),
            h_direct_test,
            h_finetune_test,
        ],
        axis=1,
    )

    print(
        f"[check shared_n={shared_n}] "
        f"yhat_source_train={yhat_source_train.reshape(-1, 1).shape}, "
        f"h_direct_train={h_direct_train.shape}, "
        f"h_finetune_train={h_finetune_train.shape}, "
        f"H_train={H_train.shape}"
    )

    ensemble_model, best_alpha, best_ensemble_val_mse, ensemble_alpha_results = fit_best_ensemble(
        H_train,
        yt_train,
        H_val,
        yt_val,
        args,
    )

    yhat_ensemble_train = ensemble_model.predict(H_train)
    yhat_ensemble_val = ensemble_model.predict(H_val)
    yhat_ensemble_test = ensemble_model.predict(H_test)

    results = {
        "shared_n": shared_n,
        "source_dims_1_indexed": [int(i + 1) for i in source_dims],
        "target_dims_1_indexed": [int(i + 1) for i in target_dims],
        "data_paths": {k: str(v) for k, v in paths.items()},
        "model": {
            "source_model": "MLP trained on source train",
            "direct_model": "MLP trained on target train",
            "finetune_model": f"MLP finetuned on target train; init={finetune_init}",
            "finetune_l2sp": float(args.finetune_l2sp),
            "ensemble_model": "LinearRegression" if best_alpha == 0.0 else "Ridge",
            "ridge_alphas_tried": [float(a) for a in args.ridge_alphas],
            "best_ridge_alpha": float(best_alpha),
            "best_ensemble_val_mse": float(best_ensemble_val_mse),
            "ensemble_alpha_results": ensemble_alpha_results,
            "hidden_dims": [args.hidden1, args.hidden2],
            "feature_dim": {
                "source_zeroshot": 1,
                "target_direct": int(args.hidden2),
                "target_finetune": int(args.hidden2),
            },
            "ensemble_input_dim": int(1 + 2 * args.hidden2),
            "ensemble_features": [
                "source_zeroshot_yhat",
                "target_direct_penultimate_feature",
                "target_finetune_penultimate_feature",
            ],
            "source_best_val_mse": float(source_best_val),
            "direct_best_val_mse": float(direct_best_val),
            "finetune_best_val_mse": float(finetune_best_val),
        },
        "loss_curve_paths": {
            "source": str(loss_dir / f"source_shared{shared_n}.png"),
            "direct": str(loss_dir / f"direct_shared{shared_n}.png"),
            "finetune": str(loss_dir / f"finetune_shared{shared_n}.png"),
        },
        "target_train": {
            "source_zeroshot": evaluate_regression(yt_train, yhat_source_train),
            "target_direct": evaluate_regression(yt_train, yhat_direct_train),
            "target_finetune": evaluate_regression(yt_train, yhat_finetune_train),
            "frontier_learning": evaluate_regression(yt_train, yhat_ensemble_train),
        },
        "target_val": {
            "source_zeroshot": evaluate_regression(yt_val, yhat_source_val),
            "target_direct": evaluate_regression(yt_val, yhat_direct_val),
            "target_finetune": evaluate_regression(yt_val, yhat_finetune_val),
            "frontier_learning": evaluate_regression(yt_val, yhat_ensemble_val),
        },
        "target_test": {
            "source_zeroshot": evaluate_regression(yt_test, yhat_source_test),
            "target_direct": evaluate_regression(yt_test, yhat_direct_test),
            "target_finetune": evaluate_regression(yt_test, yhat_finetune_test),
            "frontier_learning": evaluate_regression(yt_test, yhat_ensemble_test),
        },
    }

    result_path = out_dir / f"mlp_frontier_learning_results_shared{shared_n}.json"
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)

    print("=" * 80)
    print(f"MLP frontier learning simulation | shared_n = {shared_n}")
    print("=" * 80)
    print(f"source dims: {[int(i + 1) for i in source_dims]}")
    print(f"target dims: {[int(i + 1) for i in target_dims]}")
    print(f"finetune init: {finetune_init}")
    print(f"ensemble input dim: {H_train.shape[1]}")
    print(f"best ensemble alpha: {best_alpha}")

    print("\nTarget test results:")
    for method, metrics in results["target_test"].items():
        print(
            f"  {method:20s} "
            f"MSE={metrics['mse']:.6f} "
            f"RMSE={metrics['rmse']:.6f} "
            f"MAE={metrics['mae']:.6f} "
            f"R2={metrics['r2']:.6f}"
        )

    print(f"\nSaved results to: {result_path}")

    return results


def main():
    args = parse_args()
    set_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu_id}")
    else:
        device = torch.device("cpu")

    paths = resolve_paths(args)
    data = load_sim_dataset(paths)

    project_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_dir) if args.out_dir else project_root / "results_frontier_learning_mlp_sim"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\nData paths:")
    for k, v in paths.items():
        print(f"  {k}: {v}")
    print(f"\nDevice: {device}")
    print(f"Ridge alphas tried: {args.ridge_alphas}")
    print("Ensemble design: [source yhat] + [direct hidden] + [finetune hidden]")

    all_results = {}

    for shared_n in [0, 10, 20, 30]:
        results = run_one_shared_n(args, paths, data, out_dir, shared_n, device)
        all_results[f"shared_{shared_n}"] = results

    all_result_path = out_dir / "mlp_frontier_learning_results_all_shared.json"
    with open(all_result_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("=" * 80)
    print(f"Saved all shared_n results to: {all_result_path}")


if __name__ == "__main__":
    main()