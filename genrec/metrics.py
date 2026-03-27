import torch
from torchmetrics.retrieval import RetrievalHitRate, RetrievalNormalizedDCG, RetrievalRecall


def _build_retrieval_inputs(
    pred: torch.Tensor,
    target: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    preds_flat: list[float] = []
    target_flat: list[bool] = []
    indexes_flat: list[int] = []

    query_idx = 0
    for pred_row, target_row in zip(pred, target):
        target_items = set(target_row[target_row > 0].tolist())
        if not target_items:
            continue

        # Deduplicate while preserving rank order.
        seen: set[int] = set()
        ranked_items: list[int] = []
        for item in pred_row[:k].tolist():
            if item not in seen:
                seen.add(item)
                ranked_items.append(item)
        # Monotonic scores preserve model rank for torchmetrics retrieval API.
        for rank, item in enumerate(ranked_items):
            preds_flat.append(float(k - rank))
            target_flat.append(item in target_items)
            indexes_flat.append(query_idx)

        # Add unretrieved positives with very low scores to account for FN in recall.
        missing_positives = target_items - set(ranked_items)
        for _ in missing_positives:
            preds_flat.append(-1e9)
            target_flat.append(True)
            indexes_flat.append(query_idx)

        query_idx += 1

    if not preds_flat:
        empty = torch.empty(0)
        return empty, empty.to(dtype=torch.bool), empty.to(dtype=torch.long)

    preds_tensor = torch.tensor(preds_flat, dtype=torch.float)
    target_tensor = torch.tensor(target_flat, dtype=torch.bool)
    indexes_tensor = torch.tensor(indexes_flat, dtype=torch.long)
    return preds_tensor, target_tensor, indexes_tensor


def retrieval_metrics_at_k(pred: torch.Tensor, target: torch.Tensor, k: int) -> dict[str, float]:
    preds_flat, target_flat, indexes_flat = _build_retrieval_inputs(pred=pred, target=target, k=k)
    if preds_flat.numel() == 0:
        return {"hit_rate": 0.0, "recall": 0.0, "ndcg": 0.0}

    hit_rate_metric = RetrievalHitRate(top_k=k, empty_target_action="skip")
    recall_metric = RetrievalRecall(top_k=k, empty_target_action="skip")
    ndcg_metric = RetrievalNormalizedDCG(top_k=k, empty_target_action="skip")

    hit_rate = hit_rate_metric(preds_flat, target_flat, indexes=indexes_flat).item()
    recall = recall_metric(preds_flat, target_flat, indexes=indexes_flat).item()
    ndcg = ndcg_metric(preds_flat, target_flat, indexes=indexes_flat).item()
    return {"hit_rate": hit_rate, "recall": recall, "ndcg": ndcg}
