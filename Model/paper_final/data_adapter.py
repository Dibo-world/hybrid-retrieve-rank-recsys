"""Retailrocket input adapter for paper_final (events, inventory, and category history)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

if __package__:
    from .progress import ProgressReporter
else:
    from progress import ProgressReporter


CANONICAL_COLUMNS = ["event_id", "timestamp", "user_id", "item_id", "event_type"]
ALLOWED_EVENTS = {"view", "addtocart", "transaction"}
PROPERTY_COLUMNS = ["timestamp", "item_id", "property", "value"]
RAW_PROPERTY_COLUMNS = ["timestamp", "itemid", "property", "value"]
INVENTORY_COLUMNS = [
    "timestamp",
    "item_id",
    "available",
    "availability_status",
    "raw_value",
    "source_file",
    "source_row_index",
]
CATEGORY_COLUMNS = [
    "timestamp",
    "item_id",
    "category_id",
    "raw_value",
    "source_file",
    "source_row_index",
]


def _require_columns(frame: pd.DataFrame, required: Iterable[str], source: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(missing)}")


def _integer_values(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.notna() & np.isfinite(numeric)
    valid &= numeric.eq(np.floor(numeric))
    valid &= numeric.ge(np.iinfo(np.int64).min) & numeric.le(np.iinfo(np.int64).max)
    result = pd.Series(pd.NA, index=values.index, dtype="Int64")
    result.loc[valid] = numeric.loc[valid].astype("int64")
    return result, valid


def _availability(value: object) -> tuple[object, str]:
    if pd.isna(value):
        return pd.NA, "unknown"
    text = str(value).strip().lower()
    if text in {"true", "yes", "available"}:
        return 1, "available"
    if text in {"false", "no", "unavailable"}:
        return 0, "unavailable"
    number = pd.to_numeric(text, errors="coerce")
    if pd.notna(number) and np.isfinite(number) and number in (0, 1):
        available = int(number)
        return available, "available" if available else "unavailable"
    return pd.NA, "unknown"


@dataclass(frozen=True)
class RetailrocketAdapter:
    """Load Retailrocket files and convert them to the canonical data contract."""

    raw_dir: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_dir", Path(self.raw_dir))

    def load_events(
        self, progress: ProgressReporter | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        path = self.raw_dir / "events.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Retailrocket events file not found: {path}")
        if progress is not None:
            progress.detail(f"Reading {path.name}.")
        source = pd.read_csv(
            path,
            dtype={"visitorid": "string", "itemid": "string", "event": "string"},
        )
        _require_columns(source, ["timestamp", "visitorid", "itemid", "event"], str(path))

        frame = pd.DataFrame(
            {
                "event_id": np.arange(len(source), dtype=np.int64),
                "timestamp": source["timestamp"],
                "user_id": source["visitorid"],
                "item_id": source["itemid"],
                "event_type": source["event"].astype("string").str.strip().str.lower(),
            }
        )
        reasons: list[list[str]] = [[] for _ in range(len(frame))]
        for column, label in (
            ("timestamp", "timestamp"),
            ("user_id", "user_id"),
            ("item_id", "item_id"),
        ):
            parsed, valid = _integer_values(frame[column])
            missing = frame[column].isna() | frame[column].astype("string").str.strip().eq("")
            for position in np.flatnonzero(missing.to_numpy()):
                reasons[int(position)].append(f"missing_{label}")
            for position in np.flatnonzero((~missing & ~valid).to_numpy()):
                reasons[int(position)].append(f"invalid_{label}")
            frame[column] = parsed

        missing_event = frame["event_type"].isna() | frame["event_type"].str.strip().eq("")
        unsupported_event = ~missing_event & ~frame["event_type"].isin(ALLOWED_EVENTS)
        for position in np.flatnonzero(missing_event.to_numpy()):
            reasons[int(position)].append("missing_event_type")
        for position in np.flatnonzero(unsupported_event.to_numpy()):
            reasons[int(position)].append("unsupported_event_type")

        invalid_mask = pd.Series([bool(reason) for reason in reasons], index=frame.index)
        invalid = frame.loc[invalid_mask].copy()
        invalid["invalid_reason"] = pd.Series(
            ["|".join(reasons[position]) for position in np.flatnonzero(invalid_mask.to_numpy())],
            index=invalid.index,
            dtype="string",
        )
        return frame[CANONICAL_COLUMNS].copy(), invalid

    def load_properties(
        self, progress: ProgressReporter | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        parts: list[pd.DataFrame] = []
        for part_number in (1, 2):
            path = self.raw_dir / f"item_properties_part{part_number}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Retailrocket properties file not found: {path}")
            if progress is not None:
                progress.update(
                    part_number - 1,
                    2,
                    f"Reading {path.name}",
                )
            part = pd.read_csv(path, dtype={"property": "string", "value": "string"})
            _require_columns(part, RAW_PROPERTY_COLUMNS, str(path))
            part = part[RAW_PROPERTY_COLUMNS].rename(columns={"itemid": "item_id"}).copy()
            part["source_file"] = path.name
            part["source_row_index"] = np.arange(len(part), dtype=np.int64)
            part["_source_order"] = len(parts) * (1 << 60) + part["source_row_index"]
            parts.append(part)
            if progress is not None:
                progress.update(part_number, 2, f"Loaded {path.name} ({len(part)} rows)")

        combined = pd.concat(parts, ignore_index=True)
        timestamp, timestamp_valid = _integer_values(combined["timestamp"])
        item_id, item_valid = _integer_values(combined["item_id"])
        property_value = combined["property"].astype("string").str.strip().str.lower()
        missing = (
            combined["timestamp"].isna()
            | combined["item_id"].isna()
            | combined["property"].isna()
            | combined["value"].isna()
            | combined["property"].astype("string").str.strip().eq("")
            | combined["value"].astype("string").str.strip().eq("")
        )
        valid = timestamp_valid & item_valid & ~missing
        invalid = combined.loc[~valid, PROPERTY_COLUMNS + ["source_file", "source_row_index"]].copy()
        invalid["invalid_reason"] = np.where(
            missing.loc[~valid],
            "missing_property_field",
            "invalid_timestamp_or_item_id",
        )

        clean = combined.loc[valid].copy()
        clean["timestamp"] = timestamp.loc[valid].astype("int64")
        clean["item_id"] = item_id.loc[valid].astype("int64")
        clean["property"] = property_value.loc[valid]
        clean["value"] = clean["value"].astype("string").str.strip()
        clean = clean.sort_values(["timestamp", "_source_order"], kind="stable").reset_index(
            drop=True
        )
        return clean, invalid

    @staticmethod
    def extract_inventory(properties: pd.DataFrame) -> pd.DataFrame:
        available = properties.loc[properties["property"].eq("available")].copy()
        parsed = [_availability(value) for value in available["value"]]
        if parsed:
            values, statuses = zip(*parsed)
        else:
            values, statuses = (), ()
        result = pd.DataFrame(
            {
                "timestamp": available["timestamp"].to_numpy(dtype=np.int64),
                "item_id": available["item_id"].to_numpy(dtype=np.int64),
                "available": pd.array(values, dtype="Int64"),
                "availability_status": statuses,
                "raw_value": available["value"].astype("string").to_numpy(),
                "source_file": available["source_file"].to_numpy(),
                "source_row_index": available["source_row_index"].to_numpy(dtype=np.int64),
                "_source_order": available["_source_order"].to_numpy(dtype=np.int64),
            },
            columns=INVENTORY_COLUMNS + ["_source_order"],
        )
        return (
            result.sort_values(["timestamp", "_source_order"], kind="stable")
            .drop(columns="_source_order")
            .reset_index(drop=True)
        )

    @staticmethod
    def extract_categories(properties: pd.DataFrame) -> pd.DataFrame:
        categories = properties.loc[properties["property"].eq("categoryid")].copy()
        category_id, valid = _integer_values(categories["value"])
        result = categories.loc[valid].copy()
        result["category_id"] = category_id.loc[valid].astype("int64")
        result = result.rename(columns={"value": "raw_value"})
        return (
            result[CATEGORY_COLUMNS + ["_source_order"]]
            .sort_values(["timestamp", "_source_order"], kind="stable")
            .drop(columns="_source_order")
            .reset_index(drop=True)
        )
