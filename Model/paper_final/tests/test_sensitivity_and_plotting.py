"""Tests for Exp 3 expanded 8-panel OFAT sensitivity, IEEE DPI 600 plots, and table exports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from artifacts import verify_run_artifacts
from evaluation import run_final_test_evaluation
from inventory import run_inventory_evaluation
from model_comparison import run_model_comparison
from plotting import generate_all_plots_and_tables
from preprocessing import preprocess_retailrocket
from rank import run_ranking
from retrieve import run_retrieval
from sensitivity import run_ofat_sensitivity


def test_sensitivity_and_ieee_plotting_outputs(
    synthetic_retailrocket_raw_dir: Path, tmp_path: Path, fast_pipeline_config: dict
) -> None:
    processed_root = tmp_path / "processed"
    preprocess_retailrocket(
        raw_dir=synthetic_retailrocket_raw_dir,
        processed_root=processed_root,
        run_id="plot_test",
        k_core=3,
    )
    ret_cfg = fast_pipeline_config["retrieve"]
    rk_cfg = fast_pipeline_config["rank"]
    for seed in (42, 43):
        run_retrieval(
            processed_root=processed_root,
            run_id="plot_test",
            split_config="70-10-20",
            seed=seed,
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
            run_id="plot_test",
            split_config="70-10-20",
            seed=seed,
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
            run_id="plot_test",
            split_config="70-10-20",
            seed=seed,
            graph_variant="graph_ui_item_category",
            active_retrieval_config=ret_cfg["active_retrieval"],
            fusion_config=fast_pipeline_config["fusion"],
        )
        run_inventory_evaluation(
            processed_root=processed_root,
            run_id="plot_test",
            split_config="70-10-20",
            seed=seed,
            graph_variant="graph_ui_item_category",
            active_retrieval_config=ret_cfg["active_retrieval"],
            fusion_config=fast_pipeline_config["fusion"],
            inventory_config=fast_pipeline_config["inventory"],
        )
        run_final_test_evaluation(
            processed_root=processed_root,
            run_id="plot_test",
            split_config="70-10-20",
            seed=seed,
            graph_variant="graph_ui_item_category",
            active_retrieval_config=ret_cfg["active_retrieval"],
            fusion_config=fast_pipeline_config["fusion"],
        )

    sens_dir = run_ofat_sensitivity(
        processed_root=processed_root,
        run_id="plot_test",
        split_config="70-10-20",
        pipeline_config=fast_pipeline_config,
        graph_variant="graph_ui_item_category",
        device="cpu",
    )
    assert (sens_dir / "tuned_pipeline_config.json").is_file()
    ofat_best = pd.read_csv(sens_dir / "ofat_best_summary.csv")
    assert len(ofat_best) == 8
    assert set(ofat_best["param_name"]) == {
        "als_factors",
        "als_alpha",
        "als_regularization",
        "gnn_embedding_dim",
        "gnn_layers",
        "gnn_learning_rate",
        "ensemble_alpha",
        "fusion_ret_weight",
    }

    reports_dir = verify_run_artifacts(
        processed_root=processed_root,
        run_id="plot_test",
        split_config="70-10-20",
        seeds=(42, 43),
        graph_variant="graph_ui_item_category",
    )
    assert not (reports_dir / "category_ablation_summary.csv").exists()
    assert (reports_dir / "ofat_sensitivity_summary.csv").is_file()
    retrieval_summary = pd.read_csv(reports_dir / "retrieval_hybrid_summary.csv")
    assert "union" not in set(retrieval_summary["strategy"])

    out = generate_all_plots_and_tables(
        processed_root=processed_root,
        run_id="plot_test",
        split_config="70-10-20",
        primary_k=50,
        sensitivity_k=50,
        plot_inventory_k_curve=True,
    )
    fig_names = {p.name for p in out["figures"]}
    for expected in (
        "fig2_model_comparison.png",
        "fig2_model_comparison.pdf",
        "fig3_sensitivity_grid.png",
        "fig3_sensitivity_grid.pdf",
        "fig4_topk_tradeoff.png",
        "fig4_topk_tradeoff.pdf",
        "fig5_component_ablation.png",
        "fig5_component_ablation.pdf",
        "fig6_inventory_analysis.png",
        "fig6_inventory_analysis.pdf",
        "fig6b_inventory_k_curve.png",
        "fig6b_inventory_k_curve.pdf",
    ):
        assert expected in fig_names

    # Ensure Hit Ratio and raw underscores are excluded from publication tables
    for tbl in out["tables"]:
        text = tbl.read_text(encoding="utf-8")
        assert "hit_ratio" not in text.lower()
        assert "hit ratio" not in text.lower()
        assert "_" not in (tbl.read_text(encoding="utf-8").splitlines()[0] if tbl.suffix == ".csv" else "")
