from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class TrainingConfig:
    data_path: Path = Path("data/ta_feng_all_months_merged.csv")
    output_dir: Path = Path("artifacts/genrec")

    device: str = "cuda"
    seed: int = 42

    # Data and sequence controls.
    min_baskets_per_user: int = 3
    max_history_items: int = 1024
    max_target_items: int = 100
    max_baskets: int = 256
    batch_size: int = 64
    num_workers: int = 0

    # Paper-inspired knobs.
    mask_ratio: float = 0.2
    beam_size: int = 5
    gen_k: int = 10
    decoder_loss_weight: float = 1.0

    # Model hyperparameters.
    d_model: int = 64
    n_heads: int = 4
    n_enc_layers: int = 2
    n_dec_layers: int = 2
    d_ff: int = 512
    dropout: float = 0.1

    # Optimizer and schedule.
    epochs: int = 25
    warmup_epochs: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0

    # Runtime options.
    to_compile: bool = True
    fused: bool = True
