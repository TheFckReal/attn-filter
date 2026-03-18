## GenRec Training Pipeline

This project contains a paper-inspired training setup for
**Generative Next-Basket Recommendation (GenRec, RecSys 2023)**.

### Modules

- `model.py` - GenRec architecture:
  - item + position + whole-basket embeddings
  - item-level and basket-level Transformer encoders
  - autoregressive decoder with dual cross-attention
  - beam-search generation
  - masked-item prediction head for encoder objective
- `genrec/config.py` - training hyperparameters
- `genrec/augmentations.py` - item/basket augmentations:
  - item masking
  - next-basket masking
  - basket cropping
  - basket reversing
- `genrec/data.py` - CSV preprocessing, popularity sorting, dataset/collator
- `genrec/metrics.py` - retrieval metrics via `torchmetrics` (`HitRate@K`, `Recall@K`, `NDCG@K`)
- `genrec/trainer.py` - train/validation/test loops and metrics
- `main.py` - CLI entrypoint

### Run

```bash
python main.py --data-path data/ta_feng_all_months_merged.csv --epochs 5 --batch-size 64 --device cuda
```

Outputs:

- best model checkpoint: `artifacts/genrec/best.pt`
- test metrics: `artifacts/genrec/metrics.json`
