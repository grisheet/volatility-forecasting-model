# Data input and provenance

Milestone 1 accepts a local, user-supplied CSV from a source whose terms and field definitions the user can verify. The repository includes a synthetic example for testing. No live feed, raw vendor data, or independently verified corporate-action history is bundled. A candidate provider should only be enabled after checking access terms, coverage, and action semantics against official records where available.

## Normalized CSV

Use a UTF-8 CSV with the following exact header and one row per symbol and exchange session. Row order is irrelevant. Dates correspond to the New York exchange session, including dates on which the market closes early.

```csv
session,symbol,close,cash_distribution,split_ratio
```

| Field | Definition |
|---|---|
| `session` | Exchange session label as `YYYY-MM-DD`. Map timestamped source records to the session using the provider's time convention before writing the CSV. |
| `symbol` | Study symbol in `[study].symbols`. Record the upstream identifier in the source TOML. |
| `close` | Positive regular-session closing price in USD per share as traded on that date. Historical prices must use their original share basis. A vendor column named “Close” can still be split-adjusted. Verify the field semantics before using it. |
| `cash_distribution` | Nonnegative USD cash amount per end-of-session share attributable to the session's ex-date. Enter `0` when the source confirms no cash distribution. Use the ex-date rather than the record or payment date. |
| `split_ratio` | Positive number of new shares per old share effective for that session. Use `1` for no split, `2` for a two-for-one split, and `0.5` for a one-for-two reverse split. |

For simultaneous cash and split events, normalize the distribution to USD per share on the post-split basis. This contract supports cash distributions and ordinary forward and reverse splits. Resolve unsupported events such as spinoffs, rights offerings, and symbol identity changes with a verified data-preparation policy before using affected observations. Missing action history cannot be inferred from an absent vendor field. Keep a record of any upstream adjustments in the source preparation notes.

The pipeline rejects invalid fields, duplicate bars, unexpected or entirely absent study symbols, dates outside the study window, and dates outside the exchange calendar. Represent missing price bars by omitting rows. The pipeline creates their dated grid entries with null values and suppresses returns that would span a gap. A large adjusted return is flagged for review and remains available as an observation. The flag alone cannot identify a bad price, a missing action, or a real move.

## Source TOML

Start from [the complete synthetic example](../tests/fixtures/synthetic-source.toml). Use `data_kind = "market"` for real observations. Supply all fields below.

| Field | Required contents |
|---|---|
| `schema_version` | Integer `1`. |
| `data_kind` | `market` or `synthetic`. |
| `source`, `source_reference` | Provider or publisher name and stable URL or dataset reference. Keep credentials and signed URLs out of this file. |
| `terms_reference` | Applicable terms, license URL or documented entitlement. This is a provenance declaration, not a check of redistribution rights. |
| `retrieved_at` | Unquoted UTC TOML timestamp for source retrieval, on or after the last scheduled session close in the requested window. For multiple inputs, retain their individual retrieval records and use the timestamp of the newest retrieval here. Synthetic fixtures use an explicitly fictional timestamp. |
| `requested_start`, `requested_end` | Inclusive unquoted dates matching the study config. These record what was requested. Actual per-symbol coverage is in the manifest. |
| `currency` | `USD`. |
| `price_basis` | `unadjusted_close_with_cash_and_splits`. This declares the input price and action basis. |
| `sha256` | SHA-256 of the exact normalized CSV bytes, including line endings. Verify with `shasum -a 256 data/research-prices.csv` on macOS or `sha256sum data/research-prices.csv` on Linux. |
| `[identifiers]` | Exactly one distinct upstream identifier per study symbol. |

Retain original provider files and their checksums locally when permitted. The CLI snapshots the normalized CSV supplied by the user, so the generated manifest cannot establish what an upstream endpoint returned. For market data, keep vendor field definitions and normalization steps with the retained source records.

## Snapshot layout

```text
snapshot/
├── manifest.json
├── observations.parquet
├── prices.csv
├── source.toml
└── study.toml
```

`manifest.json` records the input and output hashes, software versions, calendar, source declarations, and coverage by symbol. Coverage includes first and last observed dates, missing sessions, dates whose return was suppressed after a gap, and large-return flags. `observations.parquet` contains one row per configured symbol and scheduled session, ordered by configured symbol and then session. `session` is a date and `session_close_utc` is a UTC timestamp. Parquet schema metadata records the data kind and the input CSV hash. The price, action, and return columns are numeric and nullable. `return_status` can be `ok`, `no_previous_session`, `missing_bar`, or `missing_previous_bar`. `large_return` is null wherever a return is unavailable.

The output directory must be new. The CLI stages the snapshot in the destination's parent and publishes the directory only after validation and writing succeed. The hashes detect byte changes. They do not authenticate vendor data or enforce filesystem immutability.
