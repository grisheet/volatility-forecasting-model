# Changelog

## 0.3.0 — Evaluation and research report

- Added matched-origin QLIKE, volatility MAE and RMSE, per-model coverage, Spearman ranking, and calibration summaries.
- Added uncertainty intervals for paired losses on the exchange-session grid and a development-only high-volatility threshold.
- Added subgroup evaluation, GARCH fit summaries, data-quality exports, rolling loss plots, and a self-contained HTML report.
- Added tests for metric arithmetic, target tampering, future-independent regime thresholds, and report reproducibility.

## 0.2.0 — Walk-forward models

- Added fitted rolling variance, EWMA, and Gaussian GARCH models with forecasts, diagnostics, and versioned JSON state.
- Added a point-in-time runner with weekly GARCH parameter refits, daily state updates, and explicit gap and fit failure handling.
- Added annualized forward realized variance labels with development and holdout boundary checks.
- Added checksummed forecast, target, refit, and model state artifacts, plus a seeded synthetic demo.
- Added tests for forecast and label alignment, model equations, state round-trips, and future-data invariance.

## 0.1.0 — Data foundation

- Added a Python 3.12 project with a locked development environment and checks for Linux and macOS.
- Added ingestion for normalized daily closes, cash distributions, and split ratios with explicit source metadata and checksums.
- Added exchange-session alignment, adjacent-session log total returns, missing-data statuses, and large-return flags.
- Added typed Parquet snapshots, coverage and provenance manifests, and a reproducible synthetic demo.
- Documented the research protocol and the limits of reconstructed historical data.
