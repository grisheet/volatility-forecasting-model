"""Generate explicitly synthetic prices for a deterministic walk-forward demo."""

import argparse
import csv
import hashlib
import io
import math
from datetime import date
from pathlib import Path
from random import Random

from volatility_forecasting.data.calendar import session_closes

START = date(2022, 1, 1)
END = date(2023, 6, 30)
SEED = 7
SYMBOLS = ("SIM_A", "SIM_B")

STUDY = """[study]
symbols = ["SIM_A", "SIM_B"]
start = 2022-01-01
end = 2023-06-30
large_return_threshold = 0.35

[forecast]
development_start = 2023-01-03
holdout_start = 2023-04-03
end = 2023-06-30
horizons = [1, 5, 21]
rolling_window = 21
ewma_decay = 0.94
ewma_initialization = 21
garch_window = 126

[evaluation]
benchmark_symbol = "SIM_A"
regime_window = 21
regime_quantile = 0.75
variance_floor = 1e-8
rolling_window = 20
hac_min_lag = 5
inference_min_count = 40
calibration_bins = 5

[[evaluation.stress_windows]]
name = "Synthetic example window"
start = 2023-05-01
end = 2023-05-31
"""


def simulated_prices() -> bytes:
    random = Random(SEED)
    sessions = session_closes(START, END)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("session", "symbol", "close", "cash_distribution", "split_ratio"))
    for symbol, initial_price, omega in zip(
        SYMBOLS, (100, 80), (0.000005, 0.00001), strict=True
    ):
        price = float(initial_price)
        variance = omega / (1 - 0.10 - 0.85)
        for session in sessions:
            daily_return = random.gauss(0, 1) * math.sqrt(variance)
            price *= math.exp(daily_return)
            writer.writerow((session.isoformat(), symbol, f"{price:.10f}", 0, 1))
            variance = omega + 0.10 * daily_return**2 + 0.85 * variance
    return stream.getvalue().encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="new local demo input directory"
    )
    output = parser.parse_args().output
    output.mkdir(parents=True)
    prices = simulated_prices()
    digest = hashlib.sha256(prices).hexdigest()
    (output / "prices.csv").write_bytes(prices)
    (output / "study.toml").write_text(STUDY, encoding="utf-8")
    (output / "source.toml").write_text(
        f"""schema_version = 1
data_kind = "synthetic"
source = "Seeded Gaussian GARCH simulation"
source_reference = "scripts/make_synthetic_study.py (seed {SEED})"
terms_reference = "Repository MIT license"
retrieved_at = 2023-06-30T21:00:00Z
requested_start = {START.isoformat()}
requested_end = {END.isoformat()}
currency = "USD"
price_basis = "unadjusted_close_with_cash_and_splits"
sha256 = "{digest}"

[identifiers]
SIM_A = "SIM_A"
SIM_B = "SIM_B"
""",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
