# Volatility Forecasting Model

An educational research project for forecasting future realized equity volatility. It compares rolling historical variance, EWMA, and Gaussian GARCH(1,1) in a chronological walk-forward run. The research config covers SPY, AAPL, MSFT, JPM, and XOM. The evaluation generates an offline report with matched-sample scores, calibration, and market-regime diagnostics. A seeded synthetic demo exercises the workflow without credentials or external data.

## Reproduce the report

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the project root. The project selects Python 3.12. In VS Code, select `.venv/bin/python` after syncing. In a managed cloud shell with a read-only home directory, set writable cache paths first.

```bash
export UV_CACHE_DIR=/workspace/.volatility-uv-cache
export MPLCONFIGDIR=/workspace/.volatility-mpl-cache
export XDG_CACHE_HOME=/workspace/.volatility-xdg-cache
```

```bash
uv sync --locked
demo="artifacts/walk-forward-$(date +%Y%m%d-%H%M%S)"
uv run --locked python scripts/make_synthetic_study.py --output "$demo/inputs"
uv run --locked volatility ingest \
  --input "$demo/inputs/prices.csv" \
  --source-metadata "$demo/inputs/source.toml" \
  --config "$demo/inputs/study.toml" \
  --output "$demo/snapshot"
uv run --locked volatility forecast \
  --snapshot "$demo/snapshot" \
  --config "$demo/inputs/study.toml" \
  --output "$demo/run"
uv run --locked volatility report \
  --snapshot "$demo/snapshot" \
  --run "$demo/run" \
  --config "$demo/inputs/study.toml" \
  --output "$demo/report"
```

The forecast command reports 2,232 forecast rows and 744 target rows across two synthetic symbols and three horizons. Of the targets, 636 are available for evaluation. The remaining windows cross the development/holdout boundary or end beyond the sample. On the validated Linux run, 318 holdout asset–origin–horizon rows had a valid target and all three forecasts. Optimizer results can vary across platforms. This simulation tests the pipeline and provides no evidence of performance on market data.

Open `$demo/report/report.html` in a browser. The HTML contains its figures and can be viewed offline. Keep the adjacent CSV files to inspect the plotted values and model coverage. The forecast run writes `forecasts.parquet`, `targets.parquet`, `garch_refits.json`, `model_states.json`, the forecast config, and a checksummed manifest. See [model and output definitions](docs/methodology.md).

## Run the data demo

The smaller ingestion fixture demonstrates split, dividend, and missing-bar behavior.

```bash
uv run --locked volatility ingest \
  --input tests/fixtures/synthetic-prices.csv \
  --source-metadata tests/fixtures/synthetic-source.toml \
  --config tests/fixtures/synthetic-study.toml \
  --output "artifacts/ingest-$(date +%Y%m%d-%H%M%S)"
```

The demo uses synthetic observations for two fictional symbols. It emits a JSON event to stderr and the following summary to stdout.

```json
{"bars": 11, "data_kind": "synthetic", "expected_rows": 12, "large_returns": 0, "missing_bars": 1, "symbols": 2, "valid_returns": 8}
```

The output contains an unmodified copy of the inputs, an [audit manifest](docs/data-sources.md#snapshot-layout), and typed observations in Parquet. The manifest records the missing DEMO_A bar on December 2, 2024 and the invalid adjacent-session return on December 3. Pick a new output directory for another ingestion. Existing snapshots are preserved.

## Use licensed market data

Supply a normalized CSV and matching provenance TOML using the [input contract](docs/data-sources.md). Keep local data under `data/` and outputs under `artifacts/`. These paths are ignored by Git. The default research config covers January 2010 through December 2025. The current pipeline needs no credentials or network calls once its dependencies are installed.

```bash
uv run --locked volatility ingest \
  --input data/research-prices.csv \
  --source-metadata data/research-source.toml \
  --config configs/research.toml \
  --output artifacts/research-snapshot
uv run --locked volatility forecast \
  --snapshot artifacts/research-snapshot \
  --config configs/research.toml \
  --output artifacts/research-run
uv run --locked volatility report \
  --snapshot artifacts/research-snapshot \
  --run artifacts/research-run \
  --config configs/research.toml \
  --output artifacts/research-report
```

No licensed market-data snapshot or provider adapter ships with this milestone. Confirm usage rights and source field semantics before preparing a real-data snapshot. See the [methodology](docs/methodology.md) for the return calculation, timing assumptions, and planned evaluation.

## Checks

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy src tests scripts
uv run --locked pytest -W error
```

CI runs the same checks and a synthetic CLI demo on Linux and macOS. Tests cover corporate-action arithmetic, exchange holidays and early closes, daylight saving time, data and metadata rejection, missing observations, artifact integrity, forward target alignment, weekly refits, GARCH failures and recovery, model state round-trips, invariance to future data changes, score arithmetic, evaluation linkage, calibrated-bin ties, and offline report generation.

This project is for educational research. It provides no investment advice or lending decisions and does not place trades. The [MIT License](LICENSE) applies to the repository's code and synthetic fixtures. External datasets are governed by their own terms.
