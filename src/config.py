# config.py
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExperimentConfig:


    mimic_root = "/content/drive/MyDrive/2026_frontier_learning/Datasets/mimiciv/3.1"


    #toy n:
    n : int = 10000
    # -------------------------
    # X distribution
    # X ~ N(x_mean, x_std^2) with Toeplitz correlation
    # -------------------------
    d: int = 20
    x_mean: float = 1.0
    x_std: float = 0.3
    cov_matrix_coeff: float = 0.5

    # -------------------------
    # Noise
    # eps ~ N(0, noise_std^2)
    # -------------------------
    noise_std: float = 0.1
    n_rep: int = 100
    # -------------------------
    # Label shift values
    # y_target = a * f_source(X) + b + eps
    # -------------------------
    shift_coefficient: float = 1.0
    eta: float = 0.0

    #data saving tag
    cov_tag: str = "Toeplitz"
    generate_func_tag: str = "sqmulsum"


# MLPConfig

    n_rep_mlp: int = 10

    # data sizes per replication
    n_source: int = 10000
    n_target: int = 10000

    # split sizes (by counts)
    n_source_train: int = 8000
    n_source_val: int = 1000
    n_source_test: int = 1000

    n_target_train: int = 1000
    n_target_val: int = 4500
    n_target_test: int = 4500

    # save paths
    data_dir: Path = Path("datas")
    result_path: Path = Path("Results")
    source_ckpt_dir: Path = Path("source_checkpoints")

    input_dim: int = 20
    hidden_dim: int = 64
    depth: int = 16
    output_dim: int = 1


    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 256
    epochs: int = 300

    # freeze (representation)
    freeze_m_layers: int = 0


    min_delta: float = 0.0
    restore_best: bool = True
    verbose_every: int = 10

    warmup_beta_epochs: int = 50


    transfer_noise_ratio: float = 0.05



    frontier_learning_lr_base: float = 1e-3
    frontier_learning_lr_scalars: float = 1e-2
    use_muon: bool = False



from dataclasses import dataclass
from pathlib import Path

@dataclass
class RealDataConfighmp2toibd200:
    data_root: Path = Path("Datasets")

    source_name: str = "hmp2"
    target_name: str = "ibd200"

    # split sizes by counts
    n_source_train: int = 0
    n_source_val: int = 0
    n_source_test: int = 0

    n_target_train: int = 0
    n_target_val: int = 0
    n_target_test: int = 0

    # reproducibility
    seed: int = 0
    n_rep: int = 1

    # model/training hyperparams
    input_dim: int = 0
    hidden_dim: int = 128
    depth: int = 8
    output_dim: int = 1

    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    epochs: int = 200
    freeze_m_layers: int = 0

    # Frontier Learning
    frontier_learning_init_alpha: float = 0.0
    frontier_learning_init_beta: float = 1.0
    frontier_learning_init_gamma: float = 0.0
    frontier_learning_lr_base: float = 1e-3
    frontier_learning_lr_scalars: float = 1e-2

    # lora
    lora_r: int = 4
    lora_alpha: float = 8.0
    lora_dropout: float = 0.0

    # training control
    min_delta: float = 0.0
    restore_best: bool = True
    verbose_every: int = 10

    # paths
    source_ckpt_dir: str = "source_checkpoints_real"
    target_ckpt_dir: str = "target_checkpoints_real"
    loss_hist_dir: str = "loss_hist_real"
    result_dir: str = "real_result"

    frontier_learning_init_method: str = "logistic"
    frontier_learning_init_use_abs: bool = False
    # frontier_learning_init_beta_vec: list[float] = field(
    #     default_factory=lambda: [1 / 3, 1 / 3, 1 / 3]
    # )
