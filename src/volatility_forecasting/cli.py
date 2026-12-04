"""Command-line entry point for the research pipeline."""

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from volatility_forecasting.data.snapshot import ingest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="volatility", description="Reproducible equity volatility research"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "ingest", help="validate prices and write a local snapshot"
    )
    command.add_argument(
        "--input", required=True, type=Path, help="normalized price CSV"
    )
    command.add_argument(
        "--source-metadata", required=True, type=Path, help="source TOML"
    )
    command.add_argument("--config", required=True, type=Path, help="study TOML")
    command.add_argument(
        "--output", required=True, type=Path, help="new snapshot directory"
    )
    forecast = commands.add_parser(
        "forecast",
        help="run walk-forward forecasts and build separate realized targets",
    )
    forecast.add_argument(
        "--snapshot", required=True, type=Path, help="validated ingestion snapshot"
    )
    forecast.add_argument(
        "--config", required=True, type=Path, help="TOML with a [forecast] section"
    )
    forecast.add_argument(
        "--output", required=True, type=Path, help="new forecast directory"
    )
    report = commands.add_parser(
        "report", help="evaluate a run and write an offline report"
    )
    report.add_argument(
        "--snapshot", required=True, type=Path, help="original ingestion snapshot"
    )
    report.add_argument(
        "--run", required=True, type=Path, help="forecast run directory"
    )
    report.add_argument(
        "--config", required=True, type=Path, help="TOML with [evaluation] settings"
    )
    report.add_argument(
        "--output", required=True, type=Path, help="new report directory"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger = logging.getLogger("volatility")
    logger.setLevel(logging.INFO)
    try:
        if args.command == "ingest":
            summary = asdict(
                ingest(args.input, args.source_metadata, args.config, args.output)
            )
        elif args.command == "forecast":
            from volatility_forecasting.forecast_run import run_forecast

            summary = asdict(run_forecast(args.snapshot, args.config, args.output))
        else:
            from volatility_forecasting.evaluation.report import run_report

            summary = asdict(
                run_report(args.snapshot, args.run, args.config, args.output)
            )
    except (OSError, ValueError) as exc:
        logger.error(json.dumps({"event": f"{args.command}_failed", "error": str(exc)}))
        return 1

    event = {
        "ingest": "snapshot_written",
        "forecast": "forecast_written",
        "report": "report_written",
    }[args.command]
    logger.info(json.dumps({"event": event, "path": str(args.output)}))
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
