import argparse
from pathlib import Path

from genrec.config import TrainingConfig
from genrec.trainer import run_training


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
    parser.add_argument(
        "--pretrained-path",
        type=Path,
        help="Path to a state_dict (e.g. from identity pretraining) to warm-start from.",
    )
    parser.add_argument(
        "--pretrained-strict",
        action="store_true",
        help="Require an exact key match when loading pretrained weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainingConfig()

    updates: dict = {}
    if args.data_path is not None:
        updates["data_path"] = args.data_path
    if args.output_dir is not None:
        updates["output_dir"] = args.output_dir
    if args.epochs is not None:
        updates["epochs"] = args.epochs
    if args.batch_size is not None:
        updates["batch_size"] = args.batch_size
    if args.lr is not None:
        updates["learning_rate"] = args.lr
    if args.device is not None:
        updates["device"] = args.device
    if args.no_compile:
        updates["to_compile"] = False
    if args.no_fused:
        updates["fused"] = False
    if args.pretrained_path is not None:
        updates["pretrained_path"] = args.pretrained_path
    if args.pretrained_strict:
        updates["pretrained_strict"] = True

    from dataclasses import replace
    cfg = replace(cfg, **updates)

    print("Start with config:")
    print(cfg)
    print("Running training...")
    run_training(cfg)
    print("Training completed.")


if __name__ == "__main__":
    main()
