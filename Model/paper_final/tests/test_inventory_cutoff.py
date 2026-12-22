"""Tests for Stage 4b Cutoff Snapshot Inventory evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from inventory import build_cutoff_inventory_snapshot, run_inventory_evaluation
from model_comparison import run_model_comparison
from preprocessing import preprocess_retailrocket
from rank import run_ranking
from retrieve import run_retrieval


def test_cutoff_snapshot_strict_timestamp_and_gamma_sweep(
    synthetic_retailrocket_raw_dir: Path, tmp_path: Path, fast_pipeline_config: dict
) -> None:
    processed_root = tmp_path / "processed"
    run_dir = preprocess_retailrocket(
        raw_dir=synthetic_retailrocket_raw_dir,
        processed_root=processed_root,
        run_id="inv_test",
        k_core=3,
    )
    ret_cfg = fast_pipeline_config["retrieve"]
    rk_cfg = fast_pipeline_config["rank"]
    run_retrieval(
        processed_root=processed_root,
        run_id="inv_test",
        split_config="70-10-20",
        seed=42,
        factors=ret_cfg["factors"],
        als_iterations=ret_cfg["als_iterations"],
        bpr_epochs=ret_cfg["bpr_epochs"],
        bpr_min_epochs=ret_cfg["bpr_min_epochs"],
        bpr_patience=ret_cfg["bpr_patience"],
        bpr_batch_size=ret_cfg["bpr_batch_size"],
        score_fusion_alpha=ret_cfg["score_fusion_alpha"],
        active_retrieval_config=ret_cfg["active_retrieval"],
        device="cpu",
    )
    run_ranking(
        processed_root=processed_root,
        run_id="inv_test",
        split_config="70-10-20",
        seed=42,
        graph_variant="graph_ui_item_category",
        embedding_dim=rk_cfg["embedding_dim"],
        layers=rk_cfg["layers"],
        max_epochs=rk_cfg["max_epochs"],
        min_epochs=rk_cfg["min_epochs"],
        patience=rk_cfg["patience"],
        batch_size=rk_cfg["batch_size"],
        negative_count=rk_cfg["negative_count"],
        fusion_ret_weight=0.5,
        device="cpu",
    )
    run_model_comparison(
        processed_root=processed_root,
        run_id="inv_test",
        split_config="70-10-20",
        seed=42,
        graph_variant="graph_ui_item_category",
        active_retrieval_config=ret_cfg["active_retrieval"],
        fusion_config=fast_pipeline_config["fusion"],
    )
    inv_dir = run_inventory_evaluation(
        processed_root=processed_root,
        run_id="inv_test",
        split_config="70-10-20",
        seed=42,
        graph_variant="graph_ui_item_category",
        active_retrieval_config=ret_cfg["active_retrieval"],
        fusion_config=fast_pipeline_config["fusion"],
        inventory_config=fast_pipeline_config["inventory"],
    )

    cfg = json.loads((inv_dir / "model_config.json").read_text(encoding="utf-8"))
    assert cfg["inventory_mode"] == "cutoff_snapshot"
    assert cfg["cutoffs_and_non_leakage"]["val_cutoff_non_leaky"] is True
    assert cfg["cutoffs_and_non_leakage"]["test_cutoff_non_leaky"] is True

    val_sens = pd.read_csv(inv_dir / "inventory_validation_sensitivity_metrics.csv")
    assert set(val_sens["setting_label"]) == {
        "OFF",
        "gamma=0.5",
        "gamma=1",
        "gamma=1.5",
        "gamma=2",
    }
    paired = pd.read_csv(inv_dir / "paired_inventory_metrics.csv")
    assert "in_stock_rate" in set(paired["metric"])
