from __future__ import annotations

import json
import random
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from filter_model import GenRec

from .config import TrainingConfig
from .data import DatasetBundle, GenRecCollator, build_datasets
from .metrics import retrieval_metrics_at_k


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_name: str) -> torch.device:
    if device_name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_name)
    return torch.device("cpu")


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def _decoder_loss(
    model: GenRec,
    H_I: torch.Tensor,
    H_B: torch.Tensor,
    item_pad_mask: torch.Tensor,
    basket_pad_mask: torch.Tensor,
    tgt_ids: torch.Tensor,
    decoder_prefix_len: torch.Tensor,
) -> torch.Tensor:
    if not torch.any(tgt_ids > 0):
        return torch.zeros((), device=tgt_ids.device)
    dec_input = model.build_decoder_inputs(tgt_ids, decoder_prefix_len=decoder_prefix_len)
    logits = model.decode(
        dec_input,
        H_I,
        H_B,
        item_pad_mask,
        basket_pad_mask,
        tgt_pad_mask=dec_input.eq(0),
    )
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_ids.reshape(-1), ignore_index=0)


def _evaluate(
    model: GenRec,
    loader: DataLoader,
    device: torch.device,
    gen_k: int,
    beam_size: int,
) -> dict[str, float]:
    model.eval()
    preds: list[torch.Tensor] = []
    tgts: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="eval", leave=False):
            batch = _to_device(batch, device)
            forbidden = batch.get("out_of_stock")
            if forbidden is not None and forbidden.numel() == 0:
                forbidden = None
            pred = model.generate(
                item_ids=batch["item_ids"],
                basket_ids=batch["basket_ids"],
                item_mask=batch["item_mask"],
                K=gen_k,
                beam_size=beam_size,
                forbidden_ids=forbidden,
            )
            preds.append(pred.cpu())
            tgts.append(batch["tgt_ids"].cpu())

    if not preds:
        return {
            "hit_rate@5": 0.0,
            "recall@5": 0.0,
            "ndcg@5": 0.0,
            "hit_rate@10": 0.0,
            "recall@10": 0.0,
            "ndcg@10": 0.0,
        }

    pred_all = torch.cat(preds, dim=0)
    tgt_all = torch.cat(tgts, dim=0)
    metrics_5 = retrieval_metrics_at_k(pred_all, tgt_all, k=5)
    metrics_10 = retrieval_metrics_at_k(pred_all, tgt_all, k=min(10, gen_k))
    return {
        "hit_rate@5": metrics_5["hit_rate"],
        "recall@5": metrics_5["recall"],
        "ndcg@5": metrics_5["ndcg"],
        "hit_rate@10": metrics_10["hit_rate"],
        "recall@10": metrics_10["recall"],
        "ndcg@10": metrics_10["ndcg"],
    }


def _build_loaders(cfg: TrainingConfig, bundle: DatasetBundle) -> tuple[DataLoader, DataLoader, DataLoader]:
    collator = GenRecCollator(max_target_items=cfg.max_target_items)
    train_loader = DataLoader(
        bundle.train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        bundle.val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        bundle.test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collator,
    )
    return train_loader, val_loader, test_loader


def run_training(cfg: TrainingConfig) -> dict[str, float]:
    _set_seed(cfg.seed)
    device = _resolve_device(cfg.device)

    print(f"Loading data from {cfg.data_path} …")
    bundle = build_datasets(cfg)
    print(
        f"Dataset ready: {bundle.num_items} items | "
        f"train={len(bundle.train_dataset)} val={len(bundle.val_dataset)} test={len(bundle.test_dataset)}"
    )
    train_loader, val_loader, test_loader = _build_loaders(cfg, bundle)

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
        amsgrad=True,
        fused=cfg.fused,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=0.0)
    best_val = -1.0
    best_path = cfg.output_dir / "best.pt"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"train {epoch}/{cfg.epochs}", leave=False)
        for batch in pbar:
            batch = _to_device(batch, device)
            H_I, H_B, item_pad_mask, basket_pad_mask = model.encode(
                batch["item_ids"], batch["basket_ids"], batch["item_mask"]
            )
            dec_loss = _decoder_loss(
                model,
                H_I,
                H_B,
                item_pad_mask=item_pad_mask,
                basket_pad_mask=basket_pad_mask,
                tgt_ids=batch["tgt_ids"],
                decoder_prefix_len=batch["decoder_prefix_len"],
            )
            loss = cfg.decoder_loss_weight * dec_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                dec=f"{dec_loss.item():.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.6f}",
            )
        scheduler.step()

        train_loss = running_loss / max(len(train_loader), 1)
        val_metrics = _evaluate(model, val_loader, device=device, gen_k=cfg.gen_k, beam_size=cfg.beam_size)
        score = val_metrics["recall@10"] + val_metrics["ndcg@10"]
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"val_hit_rate@10={val_metrics['hit_rate@10']:.4f} "
            f"val_recall@10={val_metrics['recall@10']:.4f} val_ndcg@10={val_metrics['ndcg@10']:.4f}"
        )
        if score > best_val:
            best_val = score
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_metrics = _evaluate(model, test_loader, device=device, gen_k=cfg.gen_k, beam_size=cfg.beam_size)
    print("test:", json.dumps(test_metrics, ensure_ascii=False))

    metrics_path = cfg.output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)
    return test_metrics
