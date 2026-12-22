"""Deterministic preprocessing, k-core filtering, and 70-10-20 chronological split."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from .data_adapter import CANONICAL_COLUMNS, RetailrocketAdapter
    from .progress import ProgressReporter
else:
    from data_adapter import CANONICAL_COLUMNS, RetailrocketAdapter
    from progress import ProgressReporter


SPLIT_CONFIGS = {
    "70-10-20": (0.7, 0.1, 0.2),
}
DEFAULT_SPLIT_CONFIG = "70-10-20"
PREPROCESS_STAGE_VERSION = 2
STAT_COLUMNS = [
    "dataset",
    "run_id",
    "split_config",
    "stage",
    "previous_stage",
    "partition",
    "interaction_total",
    "view_count",
    "addtocart_count",
    "transaction_count",
    "view_ratio",
    "addtocart_ratio",
    "transaction_ratio",
    "removed_interaction_count",
    "removed_interaction_ratio",
    "unique_user_count",
    "unique_item_count",
    "removed_unique_user_count",
    "removed_unique_user_ratio",
    "removed_unique_item_count",
    "removed_unique_item_ratio",
    "unique_user_item_pairs",
    "density",
    "sparsity",
    "avg_interactions_per_user",
    "avg_interactions_per_item",
    "median_interactions_per_user",
    "median_interactions_per_item",
    "partition_ratio",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_code(code_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(code_dir).glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _find_config_mismatches(
    actual: Any,
    expected: Any,
    prefix: str = "",
) -> list[str]:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [prefix or "<root>"]
        mismatches: list[str] = []
        for key, expected_value in expected.items():
            path = f"{prefix}.{key}" if prefix else key
            if key not in actual:
                mismatches.append(path)
            else:
                mismatches.extend(
                    _find_config_mismatches(actual[key], expected_value, path)
                )
        return mismatches
    return [] if actual == expected else [prefix or "<root>"]


def _verify_reusable_artifact_directory(
    output_dir: Path,
    *,
    config_filename: str,
    stage: str,
    expected_fields: dict[str, Any],
    allowed_additional_roots: tuple[Path, ...] = (),
) -> bool:
    """Return true only for a complete output directory matching inputs and config."""
    if not output_dir.exists():
        return False
    if not output_dir.is_dir():
        raise FileExistsError(
            f"{stage} output path exists but is not a directory: {output_dir}"
        )

    config_path = output_dir / config_filename
    if not config_path.is_file():
        raise FileExistsError(
            f"{stage} output is incomplete; missing {config_filename}: {output_dir}"
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"{stage} output has an unreadable {config_filename}: {config_path}"
        ) from error
    config.setdefault("stage_version", 1)

    mismatches = _find_config_mismatches(config, expected_fields)
    if mismatches:
        fields = ", ".join(mismatches)
        raise FileExistsError(
            f"{stage} output exists but does not match this run ({fields}); "
            f"preserving existing output; use a new run_id/seed for changed settings: "
            f"{output_dir}"
        )

    artifacts = config.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise FileExistsError(
            f"{stage} output is incomplete; artifact hashes are missing: {output_dir}"
        )
    expected_paths: set[str] = set()
    for relative_name, expected_hash in artifacts.items():
        relative_path = Path(relative_name)
        if (
            relative_path.is_absolute()
            or not relative_path.parts
            or any(part in {".", ".."} for part in relative_path.parts)
        ):
            raise ValueError(
                f"{stage} output contains an unsafe artifact path: {relative_name}"
            )
        artifact_path = output_dir / relative_path
        if not artifact_path.is_file():
            raise FileExistsError(
                f"{stage} output is incomplete; missing artifact: {artifact_path}"
            )
        if not isinstance(expected_hash, str) or sha256_file(artifact_path) != expected_hash:
            raise ValueError(
                f"{stage} artifact hash mismatch; refusing to reuse: {artifact_path}"
            )
        expected_paths.add(str(relative_path))

    actual_paths = {
        str(path.relative_to(output_dir))
        for path in output_dir.rglob("*")
        if path.is_file() and path != config_path
    }
    missing_paths = expected_paths.difference(actual_paths)
    additional_paths = actual_paths.difference(expected_paths)
    invalid_additional_paths = [
        path
        for path in additional_paths
        if not any(
            Path(path).parts[: len(root.parts)] == root.parts
            for root in allowed_additional_roots
        )
    ]
    if missing_paths or invalid_additional_paths:
        unexpected = sorted(missing_paths.union(invalid_additional_paths))
        raise FileExistsError(
            f"{stage} output file set is incomplete or unexpected "
            f"({', '.join(unexpected[:5])}): {output_dir}"
        )
    return True


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def _publish_run_directory(
    temp_path: Path,
    final_dir: Path,
    progress: ProgressReporter | None = None,
) -> None:
    if final_dir.exists():
        raise FileExistsError(
            f"Run directory already exists; choose a new run_id: {final_dir}"
        )
    retry_deadline = time.monotonic() + 15.0
    retry_count = 0
    while True:
        try:
            os.replace(temp_path, final_dir)
            return
        except PermissionError:
            remaining = retry_deadline - time.monotonic()
            if remaining <= 0:
                break
            retry_count += 1
            if progress is not None:
                progress.detail(
                    f"Publish is locked; retry {retry_count} after 0.5s."
                )
            time.sleep(min(0.5, remaining))

    if progress is not None:
        progress.detail("Folder rename stayed locked for 15s; falling back to copy.")
    try:
        final_dir.mkdir()
    except FileExistsError:
        raise FileExistsError(
            f"Run directory appeared during publish; existing output was preserved: {final_dir}"
        )
    copy_count = 0
    copy_total = sum(1 for path in temp_path.rglob("*") if path.is_file())

    def copy_with_progress(source: str, target: str) -> str:
        nonlocal copy_count
        copied_path = shutil.copy2(source, target)
        copy_count += 1
        if progress is not None:
            progress.detail(
                f"Fallback copied file {copy_count}/{copy_total}: {Path(source).name}"
            )
        return copied_path

    try:
        shutil.copytree(
            temp_path,
            final_dir,
            dirs_exist_ok=True,
            copy_function=copy_with_progress,
        )
    except OSError:
        shutil.rmtree(final_dir, ignore_errors=True)
        raise
    shutil.rmtree(temp_path, ignore_errors=True)
    if progress is not None:
        progress.detail("Copied output to the final run directory.")


def iterative_k_core(
    events: pd.DataFrame,
    k: int = 3,
    progress: ProgressReporter | None = None,
) -> tuple[pd.DataFrame, int]:
    """Repeat event-row user/item degree filtering until it reaches a fixed point."""
    if k < 1:
        raise ValueError("k-core threshold must be at least 1")
    current = events.copy()
    rounds = 0
    while not current.empty:
        rows_before = len(current)
        user_counts = current.groupby("user_id", sort=False).size()
        item_counts = current.groupby("item_id", sort=False).size()
        keep = current["user_id"].isin(user_counts[user_counts >= k].index)
        keep &= current["item_id"].isin(item_counts[item_counts >= k].index)
        if bool(keep.all()):
            if progress is not None:
                progress.detail(
                    f"K-core converged after {rounds} removal rounds; "
                    f"{rows_before} interactions remain."
                )
            return current.reset_index(drop=True), rounds
        current = current.loc[keep].copy()
        rounds += 1
        if progress is not None:
            progress.detail(
                f"K-core round {rounds}: {rows_before} -> {len(current)} interactions."
            )
    if progress is not None:
        progress.detail(f"K-core removed all interactions after {rounds} rounds.")
    return current.reset_index(drop=True), rounds


def chronological_partitions(
    events: pd.DataFrame, ratios: tuple[float, float, float]
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    if len(ratios) != 3 or any(ratio <= 0 for ratio in ratios):
        raise ValueError("Split ratios must contain three positive values")
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must sum to 1")
    ordered = events.sort_values(["timestamp", "event_id"], kind="stable").reset_index(
        drop=True
    )
    if len(ordered) < 3:
        raise ValueError(
            "At least three interactions are required for nonempty train/validation/test splits"
        )
    train_end = min(max(int(len(ordered) * ratios[0]), 1), len(ordered) - 2)
    validation_end = min(
        max(int(len(ordered) * (ratios[0] + ratios[1])), train_end + 1),
        len(ordered) - 1,
    )
    boundaries = (0, train_end, validation_end, len(ordered))
    names = ("train", "validation", "test")
    partitions = {
        name: ordered.iloc[boundaries[index] : boundaries[index + 1]]
        .copy()
        .reset_index(drop=True)
        for index, name in enumerate(names)
    }
    if any(partition.empty for partition in partitions.values()):
        raise ValueError("Split boundary calculation produced an empty partition")

    metadata = {
        "target_ratios": {
            name: ratio for name, ratio in zip(names, ratios)
        },
        "actual_ratios": {
            name: len(partitions[name]) / len(ordered) for name in names
        },
        "boundary_indices": {
            "train_end_exclusive": train_end,
            "validation_end_exclusive": validation_end,
            "total_rows": len(ordered),
        },
        "partitions": {
            name: {
                "row_count": len(partition),
                "start_timestamp": int(partition["timestamp"].min()),
                "end_timestamp": int(partition["timestamp"].max()),
                "start_timestamp_utc": pd.to_datetime(
                    int(partition["timestamp"].min()), unit="ms", utc=True
                ).isoformat(),
                "end_timestamp_utc": pd.to_datetime(
                    int(partition["timestamp"].max()), unit="ms", utc=True
                ).isoformat(),
                "start_event_id": int(partition.iloc[0]["event_id"]),
                "end_event_id": int(partition.iloc[-1]["event_id"]),
            }
            for name, partition in partitions.items()
        },
    }
    return partitions, metadata


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _statistics_row(
    frame: pd.DataFrame,
    *,
    dataset: str,
    run_id: str,
    split_config: str,
    stage: str,
    previous_stage: str | None,
    previous: pd.DataFrame | None,
    partition: str | None = None,
    partition_ratio: float | None = None,
) -> dict[str, Any]:
    total = len(frame)
    event_counts = frame["event_type"].value_counts() if total else pd.Series(dtype="int64")
    users = int(frame["user_id"].nunique())
    items = int(frame["item_id"].nunique())
    pairs = int(frame[["user_id", "item_id"]].drop_duplicates().shape[0]) if total else 0
    density = _ratio(pairs, users * items)
    row: dict[str, Any] = {
        "dataset": dataset,
        "run_id": run_id,
        "split_config": split_config,
        "stage": stage,
        "previous_stage": previous_stage,
        "partition": partition,
        "interaction_total": total,
        "view_count": int(event_counts.get("view", 0)),
        "addtocart_count": int(event_counts.get("addtocart", 0)),
        "transaction_count": int(event_counts.get("transaction", 0)),
        "view_ratio": _ratio(int(event_counts.get("view", 0)), total),
        "addtocart_ratio": _ratio(int(event_counts.get("addtocart", 0)), total),
        "transaction_ratio": _ratio(int(event_counts.get("transaction", 0)), total),
        "removed_interaction_count": None,
        "removed_interaction_ratio": None,
        "unique_user_count": users,
        "unique_item_count": items,
        "removed_unique_user_count": None,
        "removed_unique_user_ratio": None,
        "removed_unique_item_count": None,
        "removed_unique_item_ratio": None,
        "unique_user_item_pairs": pairs,
        "density": density,
        "sparsity": None if density is None else 1.0 - density,
        "avg_interactions_per_user": _ratio(total, users),
        "avg_interactions_per_item": _ratio(total, items),
        "median_interactions_per_user": (
            float(frame.groupby("user_id").size().median()) if total else None
        ),
        "median_interactions_per_item": (
            float(frame.groupby("item_id").size().median()) if total else None
        ),
        "partition_ratio": partition_ratio,
    }
    if previous is not None:
        removed_interactions = len(previous) - total
        previous_users = int(previous["user_id"].nunique())
        previous_items = int(previous["item_id"].nunique())
        removed_users = previous_users - users
        removed_items = previous_items - items
        row.update(
            removed_interaction_count=removed_interactions,
            removed_interaction_ratio=_ratio(removed_interactions, len(previous)),
            removed_unique_user_count=removed_users,
            removed_unique_user_ratio=_ratio(removed_users, previous_users),
            removed_unique_item_count=removed_items,
            removed_unique_item_ratio=_ratio(removed_items, previous_items),
        )
    return row


def _run_id(k_core: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"paper_final_70-10-20_k{k_core}_{stamp}"


def preprocess_retailrocket(
    raw_dir: Path,
    processed_root: Path,
    *,
    run_id: str | None = None,
    k_core: int = 3,
    split_config: str = DEFAULT_SPLIT_CONFIG,
) -> Path:
    if split_config not in SPLIT_CONFIGS:
        raise ValueError(
            f"Unsupported split_config {split_config!r}; expected one of {tuple(SPLIT_CONFIGS)}"
        )
    raw_dir = Path(raw_dir).resolve()
    processed_root = Path(processed_root).resolve()
    run_id = run_id or _run_id(k_core)
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    if k_core < 1:
        raise ValueError("k_core must be at least 1")
    final_dir = processed_root / run_id
    active_splits = {split_config: SPLIT_CONFIGS[split_config]}

    adapter = RetailrocketAdapter(raw_dir)
    progress = ProgressReporter(total_steps=9)
    input_files = [
        raw_dir / "events.csv",
        raw_dir / "item_properties_part1.csv",
        raw_dir / "item_properties_part2.csv",
    ]
    for path in input_files:
        if not path.is_file():
            raise FileNotFoundError(f"required preprocessing input not found: {path}")
    current_input_hashes = {path.name: sha256_file(path) for path in input_files}
    current_input_hash = hashlib.sha256(
        "".join(current_input_hashes[path.name] for path in input_files).encode()
    ).hexdigest()
    current_config_hash = hashlib.sha256(
        json.dumps(
            {"k_core": k_core, "split_configs": active_splits},
            sort_keys=True,
        ).encode()
    ).hexdigest()

    if final_dir.exists():
        if not _verify_reusable_artifact_directory(
            final_dir,
            config_filename="manifest.json",
            stage="Preprocess",
            expected_fields={
                "dataset": "retailrocket",
                "run_id": run_id,
                "phase": "preprocess",
                "stage_version": PREPROCESS_STAGE_VERSION,
                "k_core": {
                    "threshold": k_core,
                    "count_basis": "interaction_event_rows",
                },
                "input_files": {
                    name: {"sha256": digest}
                    for name, digest in current_input_hashes.items()
                },
                "split_configs": {
                    split_name: {"directory": f"split_{split_name}"}
                    for split_name in active_splits
                },
            },
            allowed_additional_roots=(
                *(
                    Path(f"split_{split_name}") / stage_name
                    for split_name in active_splits
                    for stage_name in (
                        "retrieve",
                        "rank",
                        "model_comparison",
                        "inventory",
                        "final_test",
                        "sensitivity",
                    )
                ),
                Path("reports"),
                Path("figures"),
                Path("tables"),
                Path("complete.json"),
                Path("run_config.json"),
                Path("commands.jsonl"),
            ),
        ):
            raise RuntimeError("Preprocess output unexpectedly disappeared")
        status_path = final_dir / "stage_status.csv"
        status = pd.read_csv(status_path)
        if (
            len(status) != 1
            or status.iloc[0].get("stage") != "preprocess"
            or status.iloc[0].get("status") != "done"
            or status.iloc[0].get("input_hash") != current_input_hash
            or status.iloc[0].get("config_hash") != current_config_hash
        ):
            raise ValueError(
                f"Preprocess stage status does not match current inputs/config: {status_path}"
            )
        print(f"Reusing verified Preprocess artifacts: {final_dir}")
        return final_dir

    with progress.task("Load interaction events and validate canonical fields"):
        raw_events, invalid_events = adapter.load_events(progress)
        progress.detail(f"Read {len(raw_events)} event rows.")
    with progress.task("Load item property history"):
        properties, invalid_properties = adapter.load_properties(progress)
        progress.detail(
            f"Read {len(properties)} valid property rows; "
            f"{len(invalid_properties)} invalid rows recorded."
        )

    with progress.task("Remove invalid fields, duplicates, and unsupported events"):
        missing_mask = invalid_events["invalid_reason"].map(
            lambda reason: any(
                marker in str(reason) for marker in ("missing_", "invalid_")
            )
        ).astype(bool)
        missing_rows = invalid_events.loc[missing_mask]
        invalid_event_rows = invalid_events.loc[~missing_mask]
        missing_removed = raw_events.drop(index=missing_rows.index).reset_index(
            drop=True
        )
        duplicate_mask = missing_removed.duplicated(
            ["timestamp", "user_id", "item_id", "event_type"], keep="first"
        )
        duplicate_events = missing_removed.loc[duplicate_mask].copy()
        duplicates_removed = (
            missing_removed.loc[~duplicate_mask].copy().reset_index(drop=True)
        )
        valid_events = (
            duplicates_removed.loc[
                duplicates_removed["event_type"].isin({"view", "addtocart", "transaction"})
            ]
            .copy()
            .reset_index(drop=True)
        )
        valid_events["timestamp"] = valid_events["timestamp"].astype("int64")
        valid_events["user_id"] = valid_events["user_id"].astype("int64")
        valid_events["item_id"] = valid_events["item_id"].astype("int64")
        progress.detail(
            f"Retained {len(valid_events)} valid events; removed "
            f"{len(missing_rows)} invalid-field rows and {len(duplicate_events)} duplicates."
        )

    with progress.task(f"Apply iterative event-row K-core k={k_core}"):
        filtered, core_rounds = iterative_k_core(valid_events, k_core, progress)
    filtered = filtered[CANONICAL_COLUMNS].copy()
    if filtered.empty:
        raise ValueError(
            "K-core removed every interaction; check the input data and threshold"
        )

    with progress.task("Extract item availability and category histories"):
        inventory = adapter.extract_inventory(properties)
        categories = adapter.extract_categories(properties)
        progress.detail(
            f"Extracted {len(inventory)} inventory changes and "
            f"{len(categories)} category assignments."
        )

    processed_root.mkdir(parents=True, exist_ok=True)
    temp_path = Path(tempfile.mkdtemp(prefix=f".{run_id}.", dir=processed_root))
    try:
        statistics: list[dict[str, Any]] = []
        stages = [
            ("raw_loaded", raw_events, None, None),
            ("missing_removed", missing_removed, "raw_loaded", raw_events),
            ("duplicates_removed", duplicates_removed, "missing_removed", missing_removed),
            ("valid_events", valid_events, "duplicates_removed", duplicates_removed),
            (f"kcore_k{k_core}", filtered, "valid_events", valid_events),
        ]
        split_metadata: dict[str, Any] = {}
        for split_name, ratios in active_splits.items():
            with progress.task(f"Create chronological {split_name} split and statistics"):
                for stage, frame, previous_stage, previous in stages:
                    statistics.append(
                        _statistics_row(
                            frame,
                            dataset="retailrocket",
                            run_id=run_id,
                            split_config=split_name,
                            stage=stage,
                            previous_stage=previous_stage,
                            previous=previous,
                        )
                    )
                partitions, metadata = chronological_partitions(filtered, ratios)
                split_dir_name = f"split_{split_name}"
                split_dir = temp_path / split_dir_name
                split_dir.mkdir()
                for index, (name, partition_frame) in enumerate(
                    partitions.items(), start=1
                ):
                    progress.update(
                        index,
                        len(partitions),
                        f"Preparing {split_name} {name} CSV ({len(partition_frame)} rows)",
                    )
                    _write_csv(
                        partition_frame[CANONICAL_COLUMNS], split_dir / f"{name}.csv"
                    )
                    statistics.append(
                        _statistics_row(
                            partition_frame,
                            dataset="retailrocket",
                            run_id=run_id,
                            split_config=split_name,
                            stage=f"split_{name}",
                            previous_stage=f"kcore_k{k_core}",
                            previous=None,
                            partition=name,
                            partition_ratio=len(partition_frame) / len(filtered),
                        )
                    )
                split_metadata[split_name] = {
                    "directory": split_dir_name,
                    **metadata,
                    "inventory_snapshot": "created by the inventory evaluation stage",
                }

        stats_frame = pd.DataFrame(statistics, columns=STAT_COLUMNS)
        with progress.task("Write intermediate data, audits, inventory/category history, and statistics"):
            output_frames = [
                (raw_events, "01_raw_loaded.csv"),
                (missing_removed, "02_missing_removed.csv"),
                (duplicate_events, "duplicate_events.csv"),
                (duplicates_removed, "03_duplicates_removed.csv"),
                (valid_events, "04_valid_events.csv"),
                (filtered, f"05_kcore_k{k_core}.csv"),
                (
                    pd.concat(
                        [missing_rows, invalid_event_rows], ignore_index=True
                    ).sort_values("event_id", kind="stable"),
                    "invalid_events.csv",
                ),
                (invalid_properties, "invalid_properties.csv"),
                (inventory, "inventory_history.csv"),
                (categories, "category_history.csv"),
                (stats_frame, "preprocessing_statistics.csv"),
            ]
            for index, (frame, filename) in enumerate(output_frames, start=1):
                progress.update(index, len(output_frames), f"Writing {filename}")
                _write_csv(frame, temp_path / filename)

        with progress.task("Hash inputs and record code/config provenance"):
            input_hashes: dict[str, dict[str, str]] = {}
            for index, path in enumerate(input_files, start=1):
                progress.update(index, len(input_files), f"Hashing input {path.name}")
                input_hashes[path.name] = {
                    "path": str(path),
                    "sha256": sha256_file(path),
                }
            input_hash = hashlib.sha256(
                "".join(input_hashes[path.name]["sha256"] for path in input_files).encode()
            ).hexdigest()
            config_hash = hashlib.sha256(
                json.dumps(
                    {"k_core": k_core, "split_configs": active_splits},
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            code_dir = Path(__file__).resolve().parent
            code_hash = sha256_code(code_dir)
            created_at = datetime.now(timezone.utc).isoformat()
            _write_csv(
                pd.DataFrame(
                    [
                        {
                            "stage": "preprocess",
                            "status": "done",
                            "code_hash": code_hash,
                            "input_hash": input_hash,
                            "config_hash": config_hash,
                            "completed_at_utc": created_at,
                        }
                    ]
                ),
                temp_path / "stage_status.csv",
            )

        with progress.task("Hash output artifacts and write final run manifest"):
            output_files = sorted(
                path for path in temp_path.rglob("*") if path.is_file()
            )
            artifact_hashes: dict[str, str] = {}
            for index, path in enumerate(output_files, start=1):
                relative_path = str(path.relative_to(temp_path))
                progress.update(
                    index,
                    len(output_files),
                    f"Hashing artifact {relative_path}",
                )
                artifact_hashes[relative_path] = sha256_file(path)
            manifest = {
                "dataset": "retailrocket",
                "run_id": run_id,
                "created_at_utc": created_at,
                "phase": "preprocess",
                "stage_version": PREPROCESS_STAGE_VERSION,
                "k_core": {
                    "threshold": k_core,
                    "count_basis": "interaction_event_rows",
                    "iterations": core_rounds,
                },
                "property_counts": {
                    "inventory_rows": int(len(inventory)),
                    "category_rows": int(len(categories)),
                },
                "split_configs": split_metadata,
                "input_files": input_hashes,
                "code_sha256": code_hash,
                "environment": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                },
                "artifacts": artifact_hashes,
            }
            (temp_path / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
            _publish_run_directory(temp_path, final_dir, progress)
    finally:
        if temp_path.exists():
            shutil.rmtree(temp_path, ignore_errors=True)

    return final_dir
