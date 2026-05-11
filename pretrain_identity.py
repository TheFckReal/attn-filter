"""Identity pretraining for the GenRec transformer.

The goal is to *reliably train every item embedding*.  Instead of the
usual next-basket supervision (where most items never appear as a
target), the decoder is asked to reconstruct the flat list of unique
items already present in the encoder input.  Every item id fed to the
encoder is therefore also a target, so gradient flows into its row of
``item_emb`` from both the encoder path and the tied output projection
(``proj(out) @ item_emb.weight[1:V+1].T``).

No augmentations are used.  Examples are built from ``build_datasets``
exactly as in the main trainer, but the targets are replaced with
identity targets.

Run from ``attn-filter/``:

    python pretrain_identity.py --data-path data/ta_feng_all_months_merged.csv \
                                --output-dir artifacts/identity_pretrain \
                                --epochs 10
"""

from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard.writer import SummaryWriter
from tqdm.auto import tqdm

from filter_model import GenRec
from genrec.config import TrainingConfig
from genrec.data import GenRecCollator, Sample, SequenceExample, build_datasets


# ---------------------------------------------------------------------------
# Dataset with identity targets
# ---------------------------------------------------------------------------


class IdentityDataset(Dataset):
    """Identity-target dataset: target = unique items from the history.

    For every :class:`SequenceExample` the dataset flattens the history
    into ``(item_ids, basket_ids)`` exactly like ``GenRecDataset`` does,
    truncates it to ``max_history_items`` / ``max_baskets``, then sets
    the target to the unique items of that flattened history in the
    order of first appearance (at most ``max_target_items``).  The
    decoder input is the standard teacher-forced sequence
    ``[bos, tgt_1, ..., tgt_{K-1}]``.

    Parameters
    ----------
    examples : list[SequenceExample]
        Source examples.  ``example.target`` is ignored here.
    bos_id : int
        Begin-of-sequence token id used at decoder position 0.
    max_history_items : int
        Maximum flat history length ``N``.
    max_target_items : int
        Maximum decoder sequence length ``K``.
    max_baskets : int
        Maximum number of distinct baskets kept in the history.
    include_target_in_input : bool, optional
        If ``True``, the gold future basket (``example.target``) is
        appended to the history as one extra basket before flattening.
        Useful for maximising coverage of every item embedding during
        pretraining.  Defaults to ``True``.
    """

    def __init__(
        self,
        examples: list[SequenceExample],
        bos_id: int,
        max_history_items: int,
        max_target_items: int,
        max_baskets: int,
        include_target_in_input: bool = True,
    ) -> None:
        self.examples = examples
        self.bos_id = bos_id
        self.max_history_items = max_history_items
        self.max_target_items = max_target_items
        self.max_baskets = max_baskets
        self.include_target_in_input = include_target_in_input

    def __len__(self) -> int:
        return len(self.examples)

    def _truncate_history(
        self, history: list[list[int]]
    ) -> tuple[list[int], list[int]]:
        history = history[-self.max_baskets :]

        flat_items: list[int] = []
        flat_baskets: list[int] = []
        for basket_idx, basket in enumerate(history, start=1):
            flat_items.extend(basket)
            flat_baskets.extend([basket_idx] * len(basket))

        if len(flat_items) > self.max_history_items:
            start = len(flat_items) - self.max_history_items
            flat_items = flat_items[start:]
            flat_baskets = flat_baskets[start:]
            remap: dict[int, int] = {}
            remapped: list[int] = []
            next_id = 1
            for b_id in flat_baskets:
                if b_id not in remap:
                    remap[b_id] = next_id
                    next_id += 1
                remapped.append(remap[b_id])
            flat_baskets = remapped

        return flat_items, flat_baskets

    def __getitem__(self, idx: int) -> Sample:
        ex = self.examples[idx]
        history: list[list[int]] = [list(b) for b in ex.history]
        if self.include_target_in_input and ex.target:
            history.append(list(ex.target))

        item_ids, basket_ids = self._truncate_history(history)

        seen: set[int] = set()
        target: list[int] = []
        for it in item_ids:
            if it <= 0 or it in seen:
                continue
            seen.add(it)
            target.append(it)
            if len(target) >= self.max_target_items:
                break

        decoder_input_ids = [0] * len(target)
        if target:
            decoder_input_ids[0] = self.bos_id
            for i in range(len(target) - 1):
                decoder_input_ids[i + 1] = target[i]

        return Sample(
            item_ids=item_ids,
            basket_ids=basket_ids,
            tgt_ids=target,
            decoder_input_ids=decoder_input_ids,
            out_of_stock=[],
        )


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PretrainConfig:
    data_path: Path = Path("data/ta_feng_all_months_merged.csv")
    output_dir: Path = Path("artifacts/identity_pretrain")

    device: str = "cuda"
    seed: int = 42

    min_baskets_per_user: int = 3
    max_history_items: int = 1024
    max_target_items: int = 256
    max_baskets: int = 256
    batch_size: int = 128
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    include_target_in_input: bool = True

    d_model: int = 128
    n_heads: int = 4
    n_enc_layers: int = 3
    n_dec_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.2

    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    max_grad_norm: float | None = 1.0

    to_compile: bool = False
    fused: bool = True
    use_amp: bool = True


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(name)
    return torch.device("cpu")


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def _reconstruction_loss(
    model: GenRec,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    H_I, H_B, item_pad_mask, basket_pad_mask = model.encode(
        batch["item_ids"], batch["basket_ids"], batch["item_mask"]
    )
    logits = model.decode(
        batch["decoder_input_ids"],
        H_I,
        H_B,
        item_pad_mask,
        basket_pad_mask,
        tgt_pad_mask=batch["decoder_input_ids"].eq(0),
    )
    shifted = batch["tgt_ids"] - 1
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        shifted.reshape(-1),
        ignore_index=-1,
    )


def _build_config_for_data(cfg: PretrainConfig) -> TrainingConfig:
    return TrainingConfig(
        data_path=cfg.data_path,
        seed=cfg.seed,
        min_baskets_per_user=cfg.min_baskets_per_user,
        max_history_items=cfg.max_history_items,
        max_target_items=cfg.max_target_items,
        max_baskets=cfg.max_baskets,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
    )


def _embedding_coverage(
    model: GenRec,
    num_items: int,
    device: torch.device,
) -> float:
    """Fraction of real item embedding rows whose norm is > 0.

    A crude but useful proxy for "did gradient reach this row at all?".
    Rows initialised from ``N(0, 0.02)`` and untouched will still have a
    non-zero norm, so this is meaningful mainly as a sanity check for
    degenerate embeddings (e.g. an accidentally zeroed row).
    """
    weight = model.item_embedding.item_emb.weight.detach()
    norms = weight[1 : num_items + 1].norm(dim=1)
    return float((norms > 0).float().mean().item())


def _embedding_grad_coverage(model: GenRec, num_items: int) -> float:
    """Fraction of real item embedding rows with non-zero accumulated gradient."""
    grad = model.item_embedding.item_emb.weight.grad
    if grad is None:
        return 0.0
    norms = grad[1 : num_items + 1].norm(dim=1)
    return float((norms > 0).float().mean().item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Identity pretraining for GenRec.")
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device", type=str)
    parser.add_argument("--max-target-items", type=int)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-fused", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--no-include-target",
        action="store_true",
        help="Do not append the gold target basket to the encoder input.",
    )
    return parser.parse_args()


def _cfg_from_args(args: argparse.Namespace) -> PretrainConfig:
    cfg = PretrainConfig()
    updates: dict[str, Any] = {}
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
    if args.max_target_items is not None:
        updates["max_target_items"] = args.max_target_items
    if args.no_compile:
        updates["to_compile"] = False
    if args.no_fused:
        updates["fused"] = False
    if args.no_amp:
        updates["use_amp"] = False
    if args.no_include_target:
        updates["include_target_in_input"] = False
    return replace(cfg, **updates)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def run_pretraining(cfg: PretrainConfig) -> dict[str, float]:
    _set_seed(cfg.seed)
    device = _resolve_device(cfg.device)

    print(f"Loading data from {cfg.data_path} …")
    bundle = build_datasets(_build_config_for_data(cfg))
    print(
        f"Dataset ready: {bundle.num_items} items | "
        f"train={len(bundle.train_dataset)} val={len(bundle.val_dataset)} "
        f"test={len(bundle.test_dataset)}"
    )

    train_ds = IdentityDataset(
        examples=bundle.train_dataset.examples,
        bos_id=bundle.bos_id,
        max_history_items=cfg.max_history_items,
        max_target_items=cfg.max_target_items,
        max_baskets=cfg.max_baskets,
        include_target_in_input=cfg.include_target_in_input,
    )
    val_ds = IdentityDataset(
        examples=bundle.val_dataset.examples,
        bos_id=bundle.bos_id,
        max_history_items=cfg.max_history_items,
        max_target_items=cfg.max_target_items,
        max_baskets=cfg.max_baskets,
        include_target_in_input=cfg.include_target_in_input,
    )

    collator = GenRecCollator(max_target_items=cfg.max_target_items)
    dl_kwargs: dict[str, Any] = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        collate_fn=collator,
        pin_memory=cfg.pin_memory and cfg.num_workers > 0,
        persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **dl_kwargs)

    model = GenRec(
        num_items=bundle.num_items,
        num_baskets=cfg.max_baskets,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_enc_layers=cfg.n_enc_layers,
        n_dec_layers=cfg.n_dec_layers,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
        max_len=cfg.max_history_items,
        bos_id=bundle.bos_id,
        mask_id=bundle.mask_id,
    ).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Device: {device} | epochs: {cfg.epochs} | batch_size: {cfg.batch_size}")
    if cfg.to_compile:
        print("Compiling model with torch.compile …")
        model = cast(GenRec, torch.compile(model))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        fused=cfg.fused,
    )

    use_amp = cfg.use_amp and device.type == "cuda"
    amp_dtype = torch.float16
    amp_ctx = torch.amp.autocast(device.type, dtype=amp_dtype) if use_amp else None  # type: ignore[attr-defined]
    scaler = torch.amp.GradScaler(device.type) if use_amp else None  # type: ignore[attr-defined]

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = cfg.output_dir / "best.pt"
    last_path = cfg.output_dir / "last.pt"
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(log_dir=str(cfg.output_dir / "tb_logs" / run_name))

    covered_items: set[int] = set()
    global_step = 0
    best_val = float("inf")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"pretrain {epoch}/{cfg.epochs}", leave=False)
        for batch in pbar:
            batch = _to_device(batch, device)

            unique_ids = torch.unique(batch["tgt_ids"])
            for it in unique_ids.tolist():
                if it > 0:
                    covered_items.add(it)

            fwd_ctx = amp_ctx if amp_ctx is not None else nullcontext()
            with fwd_ctx:
                loss = _reconstruction_loss(model, batch)

            optimizer.zero_grad()
            grad_norm: torch.Tensor | None = None
            if scaler is not None:
                scaler.scale(loss).backward()
                if cfg.max_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if cfg.max_grad_norm is not None:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

            running_loss += loss.item()
            global_step += 1
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                covered=f"{len(covered_items)}/{bundle.num_items}",
            )

            if global_step % 50 == 0:
                writer.add_scalar("train/loss_step", loss.item(), global_step)
                if grad_norm is not None:
                    writer.add_scalar("train/grad_norm", grad_norm.item(), global_step)

        train_loss = running_loss / max(len(train_loader), 1)

        model.eval()
        val_loss_sum = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="val", leave=False):
                batch = _to_device(batch, device)
                ctx = amp_ctx if amp_ctx is not None else nullcontext()
                with ctx:
                    val_loss = _reconstruction_loss(model, batch)
                val_loss_sum += val_loss.item()
                n_val_batches += 1
        val_loss = val_loss_sum / max(n_val_batches, 1)

        emb_nonzero = _embedding_coverage(model, bundle.num_items, device)

        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"covered_items={len(covered_items)}/{bundle.num_items} "
            f"emb_norm_nonzero_frac={emb_nonzero:.4f}"
        )
        writer.add_scalar("train/loss_epoch", train_loss, epoch)
        writer.add_scalar("val/loss_epoch", val_loss, epoch)
        writer.add_scalar("coverage/items_seen_as_target", len(covered_items), epoch)
        writer.add_scalar("coverage/emb_norm_nonzero_frac", emb_nonzero, epoch)

        torch.save(model.state_dict(), last_path)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_path)

    writer.close()

    summary = {
        "best_val_loss": best_val,
        "covered_items": len(covered_items),
        "num_items": bundle.num_items,
        "coverage_fraction": len(covered_items) / max(bundle.num_items, 1),
    }
    metrics_path = cfg.output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Pretraining done:", json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    args = parse_args()
    cfg = _cfg_from_args(args)
    print("Pretrain config:", cfg)
    run_pretraining(cfg)


if __name__ == "__main__":
    main()
