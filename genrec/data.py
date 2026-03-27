from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypedDict

import polars as pl
import torch
from torch.utils.data import Dataset

from .augmentations import basket_cropping, basket_reversing, item_masking
from .config import TrainingConfig


@dataclass(slots=True)
class SequenceExample:
    history: list[list[int]]
    target: list[int]
    out_of_stock: list[int]


@dataclass(slots=True)
class DatasetBundle:
    train_dataset: "GenRecDataset"
    val_dataset: "GenRecDataset"
    test_dataset: "GenRecDataset"
    num_items: int
    bos_id: int
    mask_id: int


class Sample(TypedDict):
    item_ids: list[int]
    basket_ids: list[int]
    tgt_ids: list[int]
    decoder_input_ids: list[int]
    out_of_stock: list[int]


def _parse_sequences(
    csv_path: Path,
    min_baskets_per_user: int,
) -> tuple[
    dict[str, list[list[str]]],  # user_sequences
    dict[str, list[str]],        # user_dates: per-basket transaction date per user
    dict[str, list[str]],        # oos_by_date: out-of-stock product string IDs per date
]:
    df = pl.read_csv(csv_path)
    required_cols = {"TRANSACTION_DT", "CUSTOMER_ID", "PRODUCT_ID"}
    missing = required_cols - set(df.columns)
    if missing:
        missing_cols = ", ".join(sorted(missing))
        raise ValueError(f"CSV must contain columns: {missing_cols}")

    df = df.with_columns(
        pl.col("TRANSACTION_DT").str.to_date("%m/%d/%Y"),
        pl.col("CUSTOMER_ID").cast(pl.Utf8),
        pl.col("PRODUCT_ID").cast(pl.Utf8),
    ).drop_nulls(subset=["TRANSACTION_DT", "CUSTOMER_ID", "PRODUCT_ID"])

    # Out-of-stock per date: cross-join all (date, product) pairs then
    # anti-join against actual transactions to find what was NOT sold that day.
    date_product_df = (
        df.select("TRANSACTION_DT").unique()
        .join(df.select("PRODUCT_ID").unique(), how="cross")
    )
    sold_pairs = df.select("TRANSACTION_DT", "PRODUCT_ID").unique()
    oos_per_date = (
        date_product_df
        .join(sold_pairs, on=["TRANSACTION_DT", "PRODUCT_ID"], how="anti")
        .group_by("TRANSACTION_DT")
        .agg(pl.col("PRODUCT_ID").alias("oos"))
    )
    oos_by_date: dict[str, list[str]] = {}
    for row in oos_per_date.iter_rows(named=True):
        oos_by_date[str(row["TRANSACTION_DT"])] = [str(p) for p in row["oos"]]

    # Per-user basket sequences; sort so baskets are in chronological order.
    baskets_per_day = (
        df.group_by(["CUSTOMER_ID", "TRANSACTION_DT"])
        .agg(pl.col("PRODUCT_ID").unique().sort())
        .sort(["CUSTOMER_ID", "TRANSACTION_DT"])
    )

    sequences = baskets_per_day.group_by("CUSTOMER_ID").agg(
        pl.col("PRODUCT_ID"), pl.col("TRANSACTION_DT")
    )

    user_sequences: dict[str, list[list[str]]] = {}
    user_dates: dict[str, list[str]] = {}
    for row in sequences.iter_rows(named=True):
        baskets: list[list[str]] = [list(b) for b in row["PRODUCT_ID"]]
        dates: list[str] = [str(d) for d in row["TRANSACTION_DT"]]
        if len(baskets) >= min_baskets_per_user:
            uid = str(row["CUSTOMER_ID"])
            user_sequences[uid] = baskets
            user_dates[uid] = dates

    return user_sequences, user_dates, oos_by_date


def _build_popularity_and_vocab(
    user_sequences: dict[str, list[list[str]]],
) -> tuple[dict[str, int], dict[str, int]]:
    popularity: dict[str, int] = {}
    for baskets in user_sequences.values():
        train_baskets = baskets[:-2]
        for basket in train_baskets:
            for product in basket:
                popularity[product] = popularity.get(product, 0) + 1

    # Stable order: by popularity desc then product id asc for tie-break.
    sorted_products = sorted(popularity, key=lambda x: (-popularity[x], x))
    product_to_id = {product: idx + 1 for idx, product in enumerate(sorted_products)}
    return popularity, product_to_id


def _sort_and_encode_basket(
    basket: list[str],
    product_to_id: dict[str, int],
    popularity: dict[str, int],
) -> list[int]:
    known = [item for item in basket if item in product_to_id]
    known.sort(key=lambda x: (-popularity.get(x, 0), x))
    return [product_to_id[item] for item in known]


def _encode_oos(
    date: str,
    oos_by_date: dict[str, list[str]],
    product_to_id: dict[str, int],
) -> list[int]:
    """Return encoded OOS ids for *date*, keeping only known products."""
    return [product_to_id[p] for p in oos_by_date.get(date, []) if p in product_to_id]


def _build_examples(
    user_sequences: dict[str, list[list[str]]],
    product_to_id: dict[str, int],
    popularity: dict[str, int],
    user_dates: dict[str, list[str]],
    oos_by_date: dict[str, list[str]],
) -> tuple[list[SequenceExample], list[SequenceExample], list[SequenceExample]]:
    train_examples: list[SequenceExample] = []
    val_examples: list[SequenceExample] = []
    test_examples: list[SequenceExample] = []

    for uid, baskets in user_sequences.items():
        dates = user_dates.get(uid, [""] * len(baskets))

        # Encode baskets while keeping the corresponding transaction date.
        pairs: list[tuple[str, list[int]]] = []
        for date_str, basket in zip(dates, baskets):
            enc = _sort_and_encode_basket(basket, product_to_id, popularity)
            if enc:
                pairs.append((str(date_str), enc))

        if len(pairs) < 3:
            continue

        n = len(pairs)
        enc_dates = [d for d, _ in pairs]
        encoded = [e for _, e in pairs]

        # Keep split semantics aligned with notebook build_dataset():
        # train targets: t in [1, n - val - test] == range(1, n-2) for val=test=1.
        for t in range(1, n - 2):
            history = [list(b) for b in encoded[:t]]
            target = list(encoded[t])
            train_oos = _encode_oos(enc_dates[t], oos_by_date, product_to_id)
            if history and target:
                train_examples.append(
                    SequenceExample(history=history, target=target, out_of_stock=train_oos)
                )

        val_history = [list(b) for b in encoded[: n - 2]]
        val_target = list(encoded[n - 2])
        val_oos = _encode_oos(enc_dates[n - 2], oos_by_date, product_to_id)

        test_history = [list(b) for b in encoded[:-1]]
        test_target = list(encoded[n - 1])
        test_oos = _encode_oos(enc_dates[n - 1], oos_by_date, product_to_id)

        if val_history and val_target:
            val_examples.append(
                SequenceExample(history=val_history, target=val_target, out_of_stock=val_oos)
            )
        if test_history and test_target:
            test_examples.append(
                SequenceExample(history=test_history, target=test_target, out_of_stock=test_oos)
            )

    return train_examples, val_examples, test_examples


class GenRecDataset(Dataset):
    def __init__(
        self,
        examples: list[SequenceExample],
        bos_id: int,
        mask_id: int,
        max_history_items: int,
        max_target_items: int,
        max_baskets: int,
        split: str,
        mask_ratio: float,
    ):
        self.examples = examples
        self.bos_id = bos_id
        self.mask_id = mask_id
        self.max_history_items = max_history_items
        self.max_target_items = max_target_items
        self.max_baskets = max_baskets
        self.split = split
        self.mask_ratio = mask_ratio
        self._augmentations: list[Callable[[SequenceExample], Sample]] = [
            self._sample_base,
            self._sample_item_masking,
            self._sample_next_basket_masking,
            self._sample_basket_cropping,
            self._sample_basket_reversing,
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def _aug_basket_cropping(self, history: list[list[int]]) -> list[list[int]]:
        return basket_cropping(history, min_keep=1)

    def _aug_basket_reversing(self, history: list[list[int]]) -> list[list[int]]:
        return basket_reversing(history)

    def _teacher_forced_decoder_input(self, target: list[int]) -> list[int]:
        if not target:
            return []
        dec = [0] * len(target)
        dec[0] = self.bos_id
        for i in range(len(target) - 1):
            dec[i + 1] = target[i]
        return dec

    def _fully_masked_decoder_input(self, target: list[int]) -> list[int]:
        if not target:
            return []
        dec = [self.mask_id] * len(target)
        dec[0] = self.bos_id
        return dec

    def _truncate_history(
        self,
        history: list[list[int]],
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
            # Re-map basket ids to contiguous [1..T] after truncation.
            uniq = {}
            remapped = []
            next_id = 1
            for basket_id in flat_baskets:
                if basket_id not in uniq:
                    uniq[basket_id] = next_id
                    next_id += 1
                remapped.append(uniq[basket_id])
            flat_baskets = remapped

        return flat_items, flat_baskets

    def _make_sample(
        self,
        history: list[list[int]],
        target: list[int],
        out_of_stock: list[int],
        decoder_input_ids: list[int],
    ) -> Sample:
        item_ids, basket_ids = self._truncate_history(history)
        return {
            "item_ids": item_ids,
            "basket_ids": basket_ids,
            "tgt_ids": target,
            "decoder_input_ids": decoder_input_ids,
            "out_of_stock": out_of_stock,
        }

    def _sample_base(self, ex: SequenceExample) -> Sample:
        history = [list(basket) for basket in ex.history]
        target = list(ex.target[: self.max_target_items])
        return self._make_sample(
            history=history,
            target=target,
            out_of_stock=list(ex.out_of_stock),
            decoder_input_ids=self._teacher_forced_decoder_input(target),
        )

    def _sample_item_masking(self, ex: SequenceExample) -> Sample:
        history = [list(basket) for basket in ex.history]
        masked_history, _ = item_masking(history, mask_token_id=self.mask_id, mask_ratio=self.mask_ratio)
        target = list(ex.target[: self.max_target_items])
        return self._make_sample(
            history=masked_history,
            target=target,
            out_of_stock=list(ex.out_of_stock),
            decoder_input_ids=self._teacher_forced_decoder_input(target),
        )

    def _sample_next_basket_masking(self, ex: SequenceExample) -> Sample:
        history = [list(basket) for basket in ex.history]
        target = list(ex.target[: self.max_target_items])
        return self._make_sample(
            history=history,
            target=target,
            out_of_stock=list(ex.out_of_stock),
            decoder_input_ids=self._fully_masked_decoder_input(target),
        )

    def _sample_basket_cropping(self, ex: SequenceExample) -> Sample:
        history = [list(basket) for basket in ex.history]
        cropped = self._aug_basket_cropping(history)
        target = list(ex.target[: self.max_target_items])
        return self._make_sample(
            history=cropped,
            target=target,
            out_of_stock=list(ex.out_of_stock),
            decoder_input_ids=self._teacher_forced_decoder_input(target),
        )

    def _sample_basket_reversing(self, ex: SequenceExample) -> Sample:
        full_sequence = [list(basket) for basket in ex.history] + [list(ex.target)]
        reversed_sequence = self._aug_basket_reversing(full_sequence)
        reversed_history = reversed_sequence[:-1]
        reversed_target = list(reversed_sequence[-1][: self.max_target_items])
        return self._make_sample(
            history=reversed_history,
            target=reversed_target,
            out_of_stock=[],
            decoder_input_ids=self._teacher_forced_decoder_input(reversed_target),
        )

    def __getitem__(
        self, idx: int
    ) -> list[Sample] | Sample:
        ex = self.examples[idx]

        if self.split == "train":
            return [aug_fn(ex) for aug_fn in self._augmentations]

        return self._sample_base(ex)


class GenRecCollator:
    def __init__(self, max_target_items: int):
        self.max_target_items = max_target_items

    def __call__(
        self,
        batch: list[list[Sample] | Sample],
    ) -> dict[str, torch.Tensor]:
        # Train items are lists of 5 dicts (one per augmentation); val/test are plain dicts.
        # Flatten everything into one list of samples.
        flat: list[Sample] = []
        for item in batch:
            if isinstance(item, list):
                flat.extend(item)
            else:
                flat.append(item)

        B = len(flat)
        max_n = max((len(x["item_ids"]) for x in flat), default=1)
        max_k = self.max_target_items  # fixed across all batches
        max_oos = max((len(x["out_of_stock"]) for x in flat), default=0)

        item_ids = torch.zeros((B, max_n), dtype=torch.long)
        basket_ids = torch.zeros((B, max_n), dtype=torch.long)
        tgt_ids = torch.zeros((B, max_k), dtype=torch.long)
        decoder_input_ids = torch.zeros((B, max_k), dtype=torch.long)
        out_of_stock = torch.zeros((B, max_oos), dtype=torch.long)

        for i, row in enumerate(flat):
            n = len(row["item_ids"])
            k = min(len(row["tgt_ids"]), max_k)
            if n:
                item_ids[i, :n] = torch.tensor(row["item_ids"], dtype=torch.long)
                basket_ids[i, :n] = torch.tensor(row["basket_ids"], dtype=torch.long)
            if k:
                tgt_ids[i, :k] = torch.tensor(row["tgt_ids"][:k], dtype=torch.long)
            d = min(len(row["decoder_input_ids"]), max_k)
            if d:
                decoder_input_ids[i, :d] = torch.tensor(row["decoder_input_ids"][:d], dtype=torch.long)
            o = len(row["out_of_stock"])
            if o:
                out_of_stock[i, :o] = torch.tensor(row["out_of_stock"], dtype=torch.long)

        item_mask = item_ids.eq(0)
        return {
            "item_ids": item_ids,
            "basket_ids": basket_ids,
            "item_mask": item_mask,
            "tgt_ids": tgt_ids,
            "decoder_input_ids": decoder_input_ids,
            "out_of_stock": out_of_stock,
        }


def build_datasets(cfg: TrainingConfig) -> DatasetBundle:
    user_sequences, user_dates, oos_by_date = _parse_sequences(
        cfg.data_path, min_baskets_per_user=cfg.min_baskets_per_user
    )
    popularity, product_to_id = _build_popularity_and_vocab(user_sequences)
    train_ex, val_ex, test_ex = _build_examples(
        user_sequences, product_to_id, popularity, user_dates, oos_by_date
    )

    num_items = len(product_to_id)
    bos_id = num_items + 1
    mask_id = num_items + 2

    train_dataset = GenRecDataset(
        examples=train_ex,
        bos_id=bos_id,
        mask_id=mask_id,
        max_history_items=cfg.max_history_items,
        max_target_items=cfg.max_target_items,
        max_baskets=cfg.max_baskets,
        split="train",
        mask_ratio=cfg.mask_ratio,
    )
    val_dataset = GenRecDataset(
        examples=val_ex,
        bos_id=bos_id,
        mask_id=mask_id,
        max_history_items=cfg.max_history_items,
        max_target_items=cfg.max_target_items,
        max_baskets=cfg.max_baskets,
        split="val",
        mask_ratio=cfg.mask_ratio,
    )
    test_dataset = GenRecDataset(
        examples=test_ex,
        bos_id=bos_id,
        mask_id=mask_id,
        max_history_items=cfg.max_history_items,
        max_target_items=cfg.max_target_items,
        max_baskets=cfg.max_baskets,
        split="test",
        mask_ratio=cfg.mask_ratio,
    )
    return DatasetBundle(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        num_items=num_items,
        bos_id=bos_id,
        mask_id=mask_id,
    )
