import argparse
from pathlib import Path

from genrec.config import TrainingConfig
from genrec.trainer import run_training
from genrec.config import TrainingConfig

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GenRec-style next-basket model.")
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-fused", action="store_true")
    return parser.parse_args()


def main() -> None:
    cfg = TrainingConfig()
    args = parse_args()
    cfg = TrainingConfig(
        data_path=args.data_path if args.data_path is not None else cfg.data_path,
        output_dir=args.output_dir if args.output_dir is not None else cfg.output_dir,
        epochs=args.epochs if args.epochs is not None else cfg.epochs,
        batch_size=args.batch_size if args.batch_size is not None else cfg.batch_size,
        learning_rate=args.lr if args.lr is not None else cfg.learning_rate,
        device=args.device if args.device is not None else cfg.device,
        to_compile=not args.no_compile if args.no_compile is not None else cfg.to_compile,
        fused=not args.no_fused if args.no_fused is not None else cfg.fused,
    )
    print("Start with config:")
    print(cfg)
    print("Running training...")
    run_training(cfg)
    print("Training completed.")


if __name__ == "__main__":
    main()
