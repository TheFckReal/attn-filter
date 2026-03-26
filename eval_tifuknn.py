"""
Evaluate TIFU-KNN on the same train/val/test split as GenRec.

Out-of-stock items are zeroed out in the score vector before top-K selection,
matching the forbidden_ids filtering used in GenRec's beam search.

Usage:
    python eval_tifuknn.py [--data-path PATH] [--split {val,test}]
                           [--k 10] [--n-neighbors 300]
                           [--within-decay 0.9] [--group-decay 0.7]
                           [--alpha 0.7] [--group-size 7]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from tqdm.auto import tqdm

from TIFUKNN import temporal_decay_sum_history
from genrec.config import TrainingConfig
from genrec.data import SequenceExample, build_datasets
from genrec.metrics import retrieval_metrics_at_k


# ---------------------------------------------------------------------------
# Data conversion
# ---------------------------------------------------------------------------


def _to_tifuknn_format(examples: list[SequenceExample]) -> dict[int, list]:
    """
    Wrap each example's history in TIFU-KNN sentinel format:
        data[idx] = [ [-1], basket_0, basket_1, ..., basket_T-1, [-1] ]
    The first and last [-1] are start/end markers consumed by
    ``temporal_decay_sum_history`` (which slices vec_list[1:-1]).
    """
    return {
        idx: [[-1]] + [list(b) for b in ex.history] + [[-1]]
        for idx, ex in enumerate(examples)
    }


def _history_matrix(
    examples: list[SequenceExample],
    num_items: int,
    group_size: int,
    within_decay_rate: float,
    group_decay_rate: float,
) -> np.ndarray:
    """Return a float32 matrix [N, num_items+1] of temporal-decay history vectors."""
    output_size = num_items + 1
    data = _to_tifuknn_format(examples)
    key_set = list(data.keys())
    hist_dict = temporal_decay_sum_history(
        data, key_set, output_size, group_size, within_decay_rate, group_decay_rate
    )
    return np.stack([hist_dict[k] for k in key_set], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_tifuknn(
    train_examples: list[SequenceExample],
    eval_examples: list[SequenceExample],
    num_items: int,
    gen_k: int = 10,
    n_neighbors: int = 300,
    within_decay_rate: float = 0.9,
    group_decay_rate: float = 0.7,
    alpha: float = 0.7,
    group_size: int = 7,
) -> dict[str, float]:
    """
    Run TIFU-KNN inference on *eval_examples* and return retrieval metrics.

    Parameters
    ----------
    train_examples : list[SequenceExample]
        Pool of users used to build the KNN index (their histories only).
    eval_examples : list[SequenceExample]
        Examples to predict for.  Each has ``.out_of_stock`` and ``.target``.
    num_items : int
        Vocabulary size (padding id = 0 excluded).
    gen_k : int
        Number of items to recommend.
    n_neighbors : int
        KNN neighbourhood size.
    within_decay_rate : float
        Temporal decay applied within baskets (r in the paper).
    group_decay_rate : float
        Temporal decay applied across basket groups (g in the paper).
    alpha : float
        Blending weight: alpha * user_vec + (1-alpha) * neighbour_mean.
    group_size : int
        Number of temporal groups to partition the basket history into.
    """
    output_size = num_items + 1  # index 0 = padding

    print("Computing training history vectors…")
    train_mat = _history_matrix(
        train_examples, num_items, group_size, within_decay_rate, group_decay_rate
    )

    print("Computing eval history vectors…")
    eval_mat = _history_matrix(
        eval_examples, num_items, group_size, within_decay_rate, group_decay_rate
    )

    actual_k = min(n_neighbors, len(train_mat))
    print(f"Running KNN  (n_neighbors={actual_k}, metric=cosine)…")
    nbrs = NearestNeighbors(n_neighbors=actual_k, algorithm="brute", metric="cosine")
    nbrs.fit(train_mat)
    _, indices = nbrs.kneighbors(eval_mat)  # [N_eval, actual_k]

    preds_rows: list[list[int]] = []
    tgts_rows: list[list[int]] = []

    for i, ex in enumerate(tqdm(eval_examples, desc="Predicting")):
        # Merge user history with neighbour aggregate
        neighbour_mean = train_mat[indices[i]].mean(axis=0)  # [output_size]
        score_vec = alpha * eval_mat[i] + (1.0 - alpha) * neighbour_mean

        # Suppress padding slot and OOS items
        score_vec[0] = -np.inf
        for oos_id in ex.out_of_stock:
            if 0 < oos_id < output_size:
                score_vec[oos_id] = -np.inf

        top_k = np.argsort(score_vec)[::-1][:gen_k].tolist()
        preds_rows.append(top_k)
        tgts_rows.append(list(ex.target))

    # Build tensors for retrieval_metrics_at_k
    preds_tensor = torch.tensor(preds_rows, dtype=torch.long)  # [N, gen_k]

    max_tgt = max(len(t) for t in tgts_rows)
    tgts_tensor = torch.zeros(len(tgts_rows), max_tgt, dtype=torch.long)
    for i, tgt in enumerate(tgts_rows):
        tgts_tensor[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)

    m5 = retrieval_metrics_at_k(preds_tensor, tgts_tensor, k=5)
    m10 = retrieval_metrics_at_k(preds_tensor, tgts_tensor, k=min(10, gen_k))
    return {
        "hit_rate@5": m5["hit_rate"],
        "recall@5": m5["recall"],
        "ndcg@5": m5["ndcg"],
        "hit_rate@10": m10["hit_rate"],
        "recall@10": m10["recall"],
        "ndcg@10": m10["ndcg"],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate TIFU-KNN baseline.")
    p.add_argument("--data-path", type=Path, default=Path("data/ta_feng_all_months_merged.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/tifuknn"))
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--k", type=int, default=10, help="Number of items to recommend.")
    p.add_argument("--n-neighbors", type=int, default=300)
    p.add_argument("--within-decay", type=float, default=0.9)
    p.add_argument("--group-decay", type=float, default=0.7)
    p.add_argument("--alpha", type=float, default=0.7)
    p.add_argument("--group-size", type=int, default=7)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg = TrainingConfig(data_path=args.data_path)
    print("Building datasets…")
    bundle = build_datasets(cfg)

    eval_examples = (
        bundle.val_dataset.examples
        if args.split == "val"
        else bundle.test_dataset.examples
    )
    train_examples = bundle.train_dataset.examples

    print(
        f"Split={args.split}  "
        f"train={len(train_examples)}  eval={len(eval_examples)}  "
        f"num_items={bundle.num_items}"
    )

    metrics = evaluate_tifuknn(
        train_examples=train_examples,
        eval_examples=eval_examples,
        num_items=bundle.num_items,
        gen_k=args.k,
        n_neighbors=args.n_neighbors,
        within_decay_rate=args.within_decay,
        group_decay_rate=args.group_decay,
        alpha=args.alpha,
        group_size=args.group_size,
    )

    print(f"\n=== TIFU-KNN ({args.split}) ===")
    for key, val in metrics.items():
        print(f"  {key}: {val:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"metrics_{args.split}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
