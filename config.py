from dataclasses import dataclass


@dataclass
class Config:
    fs: int = 6400
    duration: float = 0.2
    n_points: int = 1280
    n_classes: int = 27
    samples_per_class: int = 2000
    snr_min: float = 0.0
    snr_max: float = 40.0

    k_imf: int = 8
    vmd_alpha: float = 2500.0
    vmd_mode: str = "fast"  # fast | iterative
    vmd_order: int = 4

    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    min_lr: float = 1e-5
    epochs: int = 40
    patience: int = 8
    lambda_domain: float = 0.01
    domain_warmup_epochs: int = 15
    grl_max: float = 0.06
    grl_ramp_epochs: int = 40
    aux_cls_weight: float = 0.25
    hidden_dim: int = 128
    dropout: float = 0.2
    domain_ramp_epochs: int = 30
    grl_start: float = 0.0
    use_focal_loss: bool = True
    focal_gamma: float = 1.5
    ema_decay: float = 0.999
    use_class_weight: bool = True
    seed: int = 42

    data_dir: str = "data/processed"
    ckpt_path: str = "checkpoints/best.pt"
    log_dir: str = "runs/pqd"
    feature_cache_tag: str = "v2"
    strong_domain_shift: bool = True
    train_snr_min: float = 10.0
    train_snr_max: float = 40.0
    test_snr_min: float = 0.0
    test_snr_max: float = 20.0
    val_target_snr_min: float = 0.0
    val_target_snr_max: float = 20.0


CFG = Config()
