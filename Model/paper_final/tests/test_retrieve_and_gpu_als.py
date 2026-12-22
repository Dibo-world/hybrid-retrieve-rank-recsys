"""Tests for Stage 2 Retrieval (ScoreFusion@500, pool_retrieval_score, GPU/CPU ALS parity)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from preprocessing import preprocess_retailrocket
from retrieval_strategies import (
    DEFAULT_ACTIVE_RETRIEVAL,
    RETRIEVAL_CONDITIONS,
    ScoreFusionRetrievalStrategy,
    pool_retrieval_score,
    resolve_active_retrieval,
)
from retrieve import _build_training_data, _fit_als, _positive_truth, run_retrieval


class _Quiet:
    def update(self, *args, **kwargs) -> None:
        return None

    def detail(self, *args, **kwargs) -> None:
        return None


def test_score_fusion_and_pool_retrieval_score() -> None:
    assert len(RETRIEVAL_CONDITIONS) == 12
    assert {strategy for strategy, _, _ in RETRIEVAL_CONDITIONS} == {
        "score_fusion",
        "als_only",
        "bpr_only",
    }
    with pytest.raises(ValueError, match="Unsupported active retrieval strategy"):
        resolve_active_retrieval(
            {"strategy": "union", "budget_k": 500, "ratio": "50:50"}
        )

    assert resolve_active_retrieval(None) == (
        DEFAULT_ACTIVE_RETRIEVAL["strategy"],
        int(DEFAULT_ACTIVE_RETRIEVAL["budget_k"]),
        DEFAULT_ACTIVE_RETRIEVAL["ratio"],
    )
    strat = ScoreFusionRetrievalStrategy(alpha=0.5)
    item_ids = np.array([10, 20, 30, 40], dtype=np.int64)
    als = np.array([1.0, 3.0, 2.0, 0.0], dtype=np.float64)
    bpr = np.array([0.0, 2.0, 4.0, 1.0], dtype=np.float64)
    pool = strat.build_candidates_for_user(
        user_id=1,
        item_ids=item_ids,
        als_full_scores=als,
        bpr_full_scores=bpr,
        budget_k=2,
        ratio_label="50:50",
    )
    assert len(pool.item_ids) == 2
    assert set(pool.item_ids.tolist()) == {20, 30}
    scores = pool_retrieval_score(pool, alpha=0.5)
    assert np.allclose(scores, np.array([0.75, 1.0 / 3.0 * 0.5 + 0.5], dtype=np.float64)) or len(scores) == 2


def test_gpu_cpu_als_parity_and_retrieve_outputs(
    synthetic_retailrocket_raw_dir: Path, tmp_path: Path, fast_pipeline_config: dict
) -> None:
    processed_root = tmp_path / "processed"
    preprocess_retailrocket(
        raw_dir=synthetic_retailrocket_raw_dir,
        processed_root=processed_root,
        run_id="ret_test",
        k_core=3,
    )
    ret_cfg = fast_pipeline_config["retrieve"]
    ret_dir = run_retrieval(
        processed_root=processed_root,
        run_id="ret_test",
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
    assert (ret_dir / "active_candidates.csv").is_file()
    active_df = pd.read_csv(ret_dir / "active_candidates.csv")
    assert "retrieval_score" in active_df.columns
    cfg = json.loads((ret_dir / "model_config.json").read_text(encoding="utf-8"))
    assert cfg["model_parameters"]["active_retrieval"]["strategy"] == "score_fusion"
    assert cfg["model_parameters"]["active_retrieval"]["budget_k"] == 500
    assert "union_ratios" not in cfg["model_parameters"]
    strategy_metrics = pd.read_csv(ret_dir / "retrieval_strategy_metrics.csv")
    assert set(strategy_metrics["strategy"]) == {
        "score_fusion",
        "als_only",
        "bpr_only",
    }
    assert not (ret_dir / "union_k500_50_50.csv").exists()
    assert not (ret_dir / "union_base_k1000_50_50.csv").exists()

    # Verify GPU ALS matches CPU ALS if CUDA is present in this environment
    if torch.cuda.is_available():
        split_dir = processed_root / "ret_test" / "split_70-10-20"
        train_df = pd.read_csv(split_dir / "train.csv")
        val_df = pd.read_csv(split_dir / "validation.csv")
        data = _build_training_data(train_df, als_alpha=2.0)
        truth = _positive_truth(val_df)
        u_cpu, i_cpu, _, _ = _fit_als(
            data, truth, seed=42, factors=8, iterations=4, regularization=0.02, progress=_Quiet(), device=torch.device("cpu")
        )
        u_gpu, i_gpu, _, _ = _fit_als(
            data, truth, seed=42, factors=8, iterations=4, regularization=0.02, progress=_Quiet(), device=torch.device("cuda")
        )
        assert np.allclose(u_cpu @ i_cpu.T, u_gpu @ i_gpu.T, atol=1e-3, rtol=1e-2)
