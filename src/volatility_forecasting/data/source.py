"""Source metadata and exact input-byte verification."""

import hashlib
import re
import tomllib
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal, cast

from volatility_forecasting.config import StudyConfig, require_date

PRICE_BASIS = "unadjusted_close_with_cash_and_splits"


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    data_kind: Literal["market", "synthetic"]
    source: str
    source_reference: str
    terms_reference: str
    retrieved_at: datetime
    requested_start: date
    requested_end: date
    currency: str
    price_basis: str
    sha256: str
    identifiers: dict[str, str]

    @classmethod
    def parse(
        cls, raw: bytes, csv_bytes: bytes, config: StudyConfig
    ) -> "SourceMetadata":
        fields = tomllib.loads(raw.decode("utf-8"))
        version = fields.get("schema_version")
        if type(version) is not int or version != 1:
            raise ValueError("source metadata schema_version must be 1")

        kind = fields.get("data_kind")
        if kind not in ("market", "synthetic"):
            raise ValueError("data_kind must be market or synthetic")
        retrieved_at = fields.get("retrieved_at")
        if not isinstance(
            retrieved_at, datetime
        ) or retrieved_at.utcoffset() != timedelta(0):
            raise ValueError("retrieved_at must be an unquoted UTC TOML timestamp")
        start = require_date(fields.get("requested_start"), "requested_start")
        end = require_date(fields.get("requested_end"), "requested_end")
        if (start, end) != (config.start, config.end):
            raise ValueError(
                "source requested range must match study.start and study.end"
            )

        currency = require_text(fields.get("currency"), "currency")
        if currency != "USD":
            raise ValueError("currency must be USD for the US study")
        price_basis = require_text(fields.get("price_basis"), "price_basis")
        if price_basis != PRICE_BASIS:
            raise ValueError(f"price_basis must be {PRICE_BASIS}")
        digest = require_text(fields.get("sha256"), "sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest != sha256(csv_bytes):
            raise ValueError("source sha256 does not match the exact input CSV bytes")

        identifiers = fields.get("identifiers")
        if not isinstance(identifiers, dict) or set(identifiers) != set(config.symbols):
            raise ValueError(
                "source [identifiers] must contain exactly the study symbols"
            )
        source_ids = {
            symbol: require_text(identifiers[symbol], f"identifiers.{symbol}")
            for symbol in config.symbols
        }
        if len(set(source_ids.values())) != len(source_ids):
            raise ValueError("source identifiers must be distinct")

        return cls(
            cast(Literal["market", "synthetic"], kind),
            require_text(fields.get("source"), "source"),
            require_text(fields.get("source_reference"), "source_reference"),
            require_text(fields.get("terms_reference"), "terms_reference"),
            retrieved_at,
            start,
            end,
            currency,
            price_basis,
            digest,
            source_ids,
        )


def require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value.strip()


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()
