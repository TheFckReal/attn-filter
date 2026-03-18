import random
from typing import Sequence

def item_masking(
    history: Sequence[list[int]],
    mask_token_id: int,
    mask_ratio: float,
) -> tuple[list[list[int]], list[list[int]]]:
    masked_history: list[list[int]] = []
    labels: list[list[int]] = []
    for basket in history:
        out_basket: list[int] = []
        out_labels: list[int] = []
        for item in basket:
            if random.random() < mask_ratio:
                out_basket.append(mask_token_id)
                out_labels.append(item)
            else:
                out_basket.append(item)
                out_labels.append(0)
        masked_history.append(out_basket)
        labels.append(out_labels)
    return masked_history, labels

def next_basket_masking(
    history: Sequence[list[int]],
) -> tuple[list[list[int]], list[list[int]]]:
    # This augmentation keeps history unchanged and applies no item-level masking.
    labels = [[0 for _ in basket] for basket in history]
    return [list(basket) for basket in history], labels


def basket_cropping(
    history: Sequence[list[int]],
    min_keep: int = 1,
) -> list[list[int]]:
    if len(history) <= min_keep:
        return [list(basket) for basket in history]
    start_idx = random.randint(0, len(history) - min_keep)
    return [list(basket) for basket in history[start_idx:]]


def basket_reversing(
    history: Sequence[list[int]],
) -> list[list[int]]:
    return [list(basket) for basket in reversed(history)]
