# Predictive Analytics & Temporal Feature Engineering Workbench

This repository is a production-style workbench for building predictive models the way senior ML engineers do in regulated or high-stakes settings: every feature is point-in-time safe, validation is chronological, and reported metrics come only from running the real benchmark script. Hiring managers can open the Next.js demo to see leaky versus leak-free scores, feature-family lift, SHAP drivers, and a dollar ROI slider without trusting hand-waved numbers.

## What it solves

Offline ML scores inflate when random splits and full-history target encoding peek at the future. This workbench makes that failure mode measurable, then ships the leak-free alternative across three verticals:

1. **Supply chain / retail demand forecasting** — multi-horizon lags, rolling and EWMA volatility, Fourier calendar encodings, promo × lead-time interactions, quantile prediction intervals.
2. **Customer churn and retention** — RFM velocity ratios, usage-decay slopes, tenure-normalized hazard features, out-of-fold Bayesian target encoding.
3. **Healthcare operations risk (appointment no-show)** — point-in-time patient history aggregations, appointment lead-time splines, clinic congestion and day-of-week utilization.

## Integrity rules

- **No fabricated metrics.** README tables, JSON under `web/public/data/`, and the web UI all read numbers produced by `python -m benchmarks.run_all`.
- **Strict temporal splits.** Train / valid / test are chronological; OOF encoders never see the validation fold labels.
- **Clear data provenance.** Public downloads are preferred when reachable. If a download fails or no compact redistribution-friendly source is available, a seeded generator is used and labeled `synthetic_fallback` in the artifact.

## Quick start

```bash
# Python 3.11+
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run leak-free benchmarks (writes web/public/data/*.json)
python -m benchmarks.run_all

# Tests + lint
ruff check src benchmarks tests
pytest

# Web demo
cd web && npm install && npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Toggle industry tabs, leaky vs leak-free, ablation, SHAP, and the ROI slider.

## Package layout

```
src/workbench/
  data/           # public loaders + seeded generators
  features/       # as-of splitter, OOF encoding, vertical feature families
  models/         # LightGBM/sklearn train, calibration, metrics
  explain/        # SHAP + decision-threshold ROI
  evaluation/     # leaky vs leak-free + feature ablation
  verticals/      # end-to-end runners
benchmarks/run_all.py
web/              # Next.js demo (Vercel-ready)
tests/            # includes leakage regression tests
```

## How metrics are produced

`python -m benchmarks.run_all` for each vertical:

1. Loads data (public when possible, otherwise seeded fallback).
2. Builds point-in-time features (shifted lags / expanding history).
3. Runs **leaky vs leak-free** comparison.
4. Runs **feature-family ablation**: raw → +temporal → +interaction/OOF → +calibration.
5. Fits the full leak-free model, computes **SHAP**, and writes an **ROI curve** from real holdout scores.
6. Writes `web/public/data/{vertical}.json` and `index.json`.

Re-run the script after code changes before quoting any number. Do not hand-edit metric fields in the JSON.

## Benchmark snapshot

Numbers below are copied verbatim from `web/public/data/index.json` after
`python -m benchmarks.run_all` (strict temporal holdout, leak-free full model).
Re-run the script before treating any figure as current.

| Vertical | Data source | Task | Holdout metrics (from artifacts) |
| --- | --- | --- | --- |
| Supply chain | `synthetic_fallback` (seeded demand panel, clearly labeled) | regression | RMSE **9.3913**, MAE **7.2279**, 80% interval coverage **0.7831**, pinball q10 **1.6554** / q90 **1.7710** (n=2808) |
| Churn | `public_ibm_telco` (IBM Telco Customer Churn public mirror) | classification | ROC-AUC **0.7365**, PR-AUC **0.7240**, Brier **0.2535** (n=1409) |
| Healthcare | `synthetic_fallback` (seeded no-show panel, clearly labeled) | classification | ROC-AUC **0.5985**, PR-AUC **0.3276**, Brier **0.1849** (n=800) |

Source of truth for the web demo: `web/public/data/{vertical}.json` and `index.json`.

## Leaky vs leak-free

| Protocol | Split | Target encoding |
| --- | --- | --- |
| Leak-free | Chronological train/valid/test | Expanding-window OOF Bayesian means |
| Leaky | Shuffled random 80/20 | Full-history means including future labels |

Inflation (`leaky − leak_free`) is stored per metric inside each vertical artifact.

## Tests and CI

- `tests/test_asof_leakage.py` — proves lags and patient history exclude current / future labels.
- `tests/test_encoding_oof.py` — proves OOF encodings do not recover a row's own label for unique categories.
- GitHub Actions (`.github/workflows/ci.yml`): Python 3.11 and 3.12 (`ruff`, `pytest`, benchmarks), plus `web` `npm ci && npm run lint && npm run build`.

## License

MIT
