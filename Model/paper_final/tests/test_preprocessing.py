"""Tests for Stage 1 preprocessing (70-10-20 split, K-core=3, category & inventory extraction)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from preprocessing import preprocess_retailrocket


def test_preprocessing_extracts_category_and_inventory_without_if(
    synthetic_retailrocket_raw_dir: Path, tmp_path: Path
) -> None:
    processed_root = tmp_path / "processed"
    run_dir = preprocess_retailrocket(
        raw_dir=synthetic_retailrocket_raw_dir,
        processed_root=processed_root,
        run_id="prep_test",
        k_core=3,
    )

    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "category_history.csv").is_file()
    assert (run_dir / "inventory_history.csv").is_file()
    assert (run_dir / "split_70-10-20" / "train.csv").is_file()
    assert (run_dir / "split_70-10-20" / "validation.csv").is_file()
    assert (run_dir / "split_70-10-20" / "test.csv").is_file()

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_text = json.dumps(manifest).lower()
    assert "isolation" not in manifest_text
    assert list(manifest["split_configs"].keys()) == ["70-10-20"]

    train_df = pd.read_csv(run_dir / "split_70-10-20" / "train.csv")
    val_df = pd.read_csv(run_dir / "split_70-10-20" / "validation.csv")
    test_df = pd.read_csv(run_dir / "split_70-10-20" / "test.csv")
    assert int(train_df["timestamp"].max()) <= int(val_df["timestamp"].min())
    assert int(val_df["timestamp"].max()) <= int(test_df["timestamp"].min())

    cat_df = pd.read_csv(run_dir / "category_history.csv")
    assert not cat_df.empty
    assert set(["timestamp", "item_id", "category_id"]).issubset(cat_df.columns)
