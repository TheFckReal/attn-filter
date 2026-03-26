import argparse
from pathlib import Path

from genrec.config import TrainingConfig
from genrec.trainer import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GenRec-style next-basket model.")
    parser.add_argument("--data-path", type=Path, default=Path("data/ta_feng_all_months_merged.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/genrec"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-fused", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainingConfig(
        data_path=args.data_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device,
        to_compile=not args.no_compile,
        fused=not args.no_fused,
    )
    run_training(cfg)


if __name__ == "__main__":
    main()
