# Recommendation Ranking

An implicit-feedback recommendation project with an ALS baseline, ranking metrics, and synthetic evaluation data.

## What is included

- **Synthetic implicit interactions** — generated from latent user and item factors.
- **Implicit ALS** — alternating least squares with confidence weighting for observed interactions.
- **Ranking evaluation** — precision@k, recall@k, and NDCG@k with per-user holdout.
- **Popularity baseline** — direct comparison against non-personalized recommendations.
- **Unit tests** — standard-library `unittest` checks for splits, model training, and metrics.

## Demo results

Running `python demo.py` on 200 users and 80 items (10% holdout, k=10):

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Implicit ALS | 0.0340 | 0.1700 | 0.0913 |
| Popularity baseline | 0.0290 | 0.1467 | 0.0781 |

ALS improves recall@10 by about 16% relative to the popularity baseline on this synthetic dataset.

## Run it

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python demo.py
```

## Files

- `recsys/als.py` — interaction generation, train/test split, and ALS.
- `recsys/metrics.py` — ranking metrics.
- `tests/` — unit tests.
- `demo.py` — ALS versus popularity baseline.


---
Part of [Zane Mansour's portfolio](https://zane-mansour.github.io).
