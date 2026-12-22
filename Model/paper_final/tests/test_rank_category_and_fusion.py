"""Tests for the fixed UI+Category LightGCN graph and 1:1 fusion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import preprocess_retailrocket
from rank import (
    _ndcg_at_50,
    _latest_train_categories,
    resolve_fusion_ret_weight,
    resolve_graph_variant,
    run_ranking,
)
from retrieve import run_retrieval


def test_latest_train_categories_blocks_future_leakage(
    synthetic_retailrocket_raw_dir: Path, tmp_path: Path
) -> None:
    processed_root = tmp_path / "processed"
    run_dir = preprocess_retailrocket(
        raw_dir=synthetic_retailrocket_raw_dir,
        processed_root=processed_root,
        run_id="cat_leak",
        k_core=3,
    )
    train_df = pd.read_csv(run_dir / "split_70-10-20" / "train.csv")
    cat_df = pd.read_csv(run_dir / "category_history.csv")
    train_cutoff = int(train_df["timestamp"].max())
    latest = _latest_train_categories(
        cat_df, np.sort(train_df["item_id"].unique()), train_cutoff
    )
    assert not latest.empty
    assert int(latest["timestamp"].max()) <= train_cutoff
    assert (latest["category_id"] < 99900).all()


def test_validation_checkpoint_metric_uses_warm_users_only() -> None:
    ranked = pd.DataFrame(
        {
            "user_id": [1],
            "item_id": [10],
            "rank": [1],
        }
    )
    truth = {1: {10}, 2: {20}}

    assert _ndcg_at_50(ranked, truth) == 0.5
    assert _ndcg_at_50(ranked, truth, user_ids=np.array([1], dtype=np.int64)) == 1.0


def test_rank_uses_only_ui_category_graph(
    synthetic_retailrocket_raw_dir: Path, tmp_path: Path, fast_pipeline_config: dict
) -> None:
    assert resolve_fusion_ret_weight(fast_pipeline_config) == 0.5
    assert resolve_fusion_ret_weight({"fusion": {"fusion_ret_weight": 0.7}}) == 0.7
    assert resolve_graph_variant(fast_pipeline_config) == "graph_ui_item_category"

    processed_root = tmp_path / "processed"
    preprocess_retailrocket(
        raw_dir=synthetic_retailrocket_raw_dir,
        processed_root=processed_root,
        run_id="rank_test",
        k_core=3,
    )
    ret_cfg = fast_pipeline_config["retrieve"]
    rk_cfg = fast_pipeline_config["rank"]
    run_retrieval(
        processed_root=processed_root,
        run_id="rank_test",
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
    rank_dir = run_ranking(
        processed_root=processed_root,
        run_id="rank_test",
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
    rank_cfg = json.loads((rank_dir / "model_config.json").read_text(encoding="utf-8"))
    assert rank_cfg["graph_variant"] == "graph_ui_item_category"
    assert rank_cfg["graph_stats"]["item_category_edges"] > 0
    assert rank_cfg["selection"]["selection_metric"] == "warm_users_ndcg_at_50"
    assert rank_cfg["selection"]["selection_scope"] == "warm_users"
    assert rank_cfg["selection"]["test_used_for_selection"] is False
    assert not (rank_dir.parent.parent / "graph_ui_only").exists()
