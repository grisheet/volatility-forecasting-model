"""Publish an offline HTML report with supporting CSV tables and hashes."""

import csv
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

from jinja2 import Environment, StrictUndefined

from volatility_forecasting.data.source import sha256
from volatility_forecasting.evaluation.analysis import Analysis, analyze
from volatility_forecasting.evaluation.charts import render_charts
from volatility_forecasting.evaluation.config import EvaluationConfig
from volatility_forecasting.evaluation.inputs import load_evaluation
from volatility_forecasting.forecast_run import write_json


@dataclass(frozen=True, slots=True)
class ReportSummary:
    data_kind: str
    assets: int
    score_rows: int
    holdout_matched_origin_horizons: int
    calibration_rows: int
    rolling_rows: int


def run_report(
    snapshot: Path, run: Path, config_path: Path, output: Path
) -> ReportSummary:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"report destination already exists: {output}")
    raw = config_path.read_bytes()
    config = EvaluationConfig.parse(raw)
    data = load_evaluation(snapshot, run)
    result = analyze(data, config)
    matched = sum(
        row.matched
        for row in result.scores
        if row.group.period == "holdout"
        and row.group.segment == "all"
        and row.model == "rolling"
    )
    summary = ReportSummary(
        data.panel.data_kind,
        len(data.panel.series),
        len(result.scores),
        matched,
        len(result.bins),
        len(result.rolling),
    )
    charts = render_charts(result)
    environment = Environment(autoescape=True, undefined=StrictUndefined)
    environment.filters["number"] = format_number
    template = environment.from_string(
        files("volatility_forecasting.evaluation")
        .joinpath("report.html.j2")
        .read_text("utf-8")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".evaluation-", dir=output.parent) as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        write_tables(stage, result, data.refits, data.coverage, data.panel.data_kind)
        (stage / "evaluation.toml").write_bytes(raw)
        (stage / "report.html").write_text(
            template.render(
                summary=summary,
                result=result,
                config=config,
                charts=charts,
                forecast=data.forecast_config,
                holdout=[
                    row
                    for row in result.scores
                    if row.group.period == "holdout" and row.group.segment == "all"
                ],
                subgroups=[
                    row
                    for row in result.scores
                    if row.group.period == "holdout" and row.group.segment != "all"
                ],
                coverage=data.coverage,
                run_hash=data.run_manifest_sha256,
                snapshot_hash=data.panel.manifest_sha256,
            ),
            encoding="utf-8",
        )
        write_json(
            stage / "manifest.json",
            {
                "schema_version": 1,
                "summary": asdict(summary),
                "snapshot_manifest_sha256": data.panel.manifest_sha256,
                "forecast_manifest_sha256": data.run_manifest_sha256,
                "regime_development_origins": result.development_regime_origins,
                "regime_threshold_pct": result.threshold_pct,
                "software": {
                    name: version(name)
                    for name in (
                        "volatility-forecasting-model",
                        "numpy",
                        "scipy",
                        "jinja2",
                        "matplotlib",
                    )
                },
                "sha256": {
                    path.name: sha256(path.read_bytes())
                    for path in sorted(stage.iterdir())
                },
            },
        )
        stage.rename(output)
    return summary


def format_number(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


GROUP_COLUMNS = ("symbol", "horizon", "period", "segment")


def flatten(rows: Iterable[dict[str, object]]) -> Iterator[dict[str, object]]:
    for row in rows:
        group = row.pop("group")
        assert isinstance(group, dict)
        yield {**group, **row}


def write_tables(
    path: Path,
    result: Analysis,
    refits: list[dict[str, object]],
    coverage: dict[str, object],
    data_kind: str,
) -> None:
    def export(
        filename: str, rows: Iterable[dict[str, object]], columns: tuple[str, ...]
    ) -> None:
        labeled = ({"data_kind": data_kind, **row} for row in rows)
        write_csv(path / filename, labeled, ("data_kind", *columns))

    export(
        "scores.csv",
        flatten(asdict(row) for row in result.scores),
        GROUP_COLUMNS,
    )
    export(
        "calibration.csv",
        (
            {**asdict(group), "model": model, **asdict(entry)}
            for group, model, entry in result.bins
        ),
        (
            *GROUP_COLUMNS,
            "model",
            "bin",
            "count",
            "mean_forecast_variance",
            "mean_realized_variance",
        ),
    )
    export(
        "rolling_loss.csv",
        flatten(asdict(row) for row in result.rolling),
        (*GROUP_COLUMNS, "origin", "model", "matched", "qlike"),
    )
    export("garch_refits.csv", refits, ("symbol", "origin", "period", "status"))
    export(
        "garch_summary.csv",
        (asdict(row) for row in result.refits),
        (
            "symbol",
            "period",
            "attempted",
            "failed",
            "near_boundary",
            "median_persistence",
            "median_residual_acf1",
            "median_squared_residual_acf1",
        ),
    )

    quality_rows: list[dict[str, object]] = []
    for symbol, audit in coverage.items():
        if not isinstance(audit, dict):
            raise ValueError("invalid symbol coverage in snapshot")
        for flag in (
            "missing_sessions",
            "returns_after_missing_bar",
            "large_return_sessions",
        ):
            days = audit.get(flag)
            if not isinstance(days, list):
                raise ValueError("invalid quality flags in snapshot")
            quality_rows.extend(
                {"symbol": symbol, "session": day, "flag": flag} for day in days
            )
    export("data_quality.csv", quality_rows, ("symbol", "session", "flag"))


def write_csv(
    path: Path, rows: Iterable[dict[str, object]], columns: tuple[str, ...]
) -> None:
    collected = list(rows)
    header = dict.fromkeys(columns)
    for row in collected:
        header.update(dict.fromkeys(row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(header), lineterminator="\n")
        writer.writeheader()
        writer.writerows(collected)
