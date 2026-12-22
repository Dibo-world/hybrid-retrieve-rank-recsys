"""Unified CLI entry point for Model/paper_final."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

if __package__:
    from .artifacts import verify_run_artifacts
    from .evaluation import run_final_test_evaluation
    from .inventory import run_inventory_evaluation
    from .model_comparison import run_model_comparison
    from .plotting import generate_all_plots_and_tables
    from .preprocessing import DEFAULT_SPLIT_CONFIG, preprocess_retailrocket
    from .rank import DEFAULT_GRAPH_VARIANT, GRAPH_VARIANTS, run_ranking
    from .retrieve import run_retrieval
    from .runner import (
        DEFAULT_PIPELINE_CONFIG_PATH,
        DEFAULT_PROCESSED_ROOT,
        DEFAULT_RAW_DIR,
        DEFAULT_RUN_ID,
        load_pipeline_config,
        run_all,
    )
    from .sensitivity import run_ofat_sensitivity
else:
    from artifacts import verify_run_artifacts
    from evaluation import run_final_test_evaluation
    from inventory import run_inventory_evaluation
    from model_comparison import run_model_comparison
    from plotting import generate_all_plots_and_tables
    from preprocessing import DEFAULT_SPLIT_CONFIG, preprocess_retailrocket
    from rank import DEFAULT_GRAPH_VARIANT, GRAPH_VARIANTS, run_ranking
    from retrieve import run_retrieval
    from runner import (
        DEFAULT_PIPELINE_CONFIG_PATH,
        DEFAULT_PROCESSED_ROOT,
        DEFAULT_RAW_DIR,
        DEFAULT_RUN_ID,
        load_pipeline_config,
        run_all,
    )
    from sensitivity import run_ofat_sensitivity


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paper_final",
        description="Paper-final Retailrocket recommendation pipeline (ScoreFusion@500 + LightGCN + 1:1 Fusion + Cutoff Snapshot).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # preprocess
    p_prep = sub.add_parser("preprocess", help="Run Stage 1 preprocessing (70-10-20 split + history extraction).")
    p_prep.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p_prep.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    p_prep.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p_prep.add_argument("--k-core", type=int, default=3)

    # retrieve
    p_ret = sub.add_parser("retrieve", help="Run Stage 2 ALS/BPR training and ScoreFusion@500 candidate generation.")
    p_ret.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    p_ret.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p_ret.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    p_ret.add_argument("--seed", type=int, default=42)
    p_ret.add_argument("--config", type=Path, default=DEFAULT_PIPELINE_CONFIG_PATH)
    p_ret.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))

    # rank
    p_rank = sub.add_parser("rank", help="Run Stage 3 LightGCN InfoNCE ranker.")
    p_rank.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    p_rank.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p_rank.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    p_rank.add_argument("--seed", type=int, default=42)
    p_rank.add_argument("--graph-variant", default=None, choices=GRAPH_VARIANTS)
    p_rank.add_argument("--config", type=Path, default=DEFAULT_PIPELINE_CONFIG_PATH)
    p_rank.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))

    # model-comparison
    p_mc = sub.add_parser("model-comparison", help="Run validation 5-model comparison & ablation checks.")
    p_mc.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    p_mc.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p_mc.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    p_mc.add_argument("--seed", type=int, default=42)
    p_mc.add_argument("--graph-variant", default=None, choices=GRAPH_VARIANTS)
    p_mc.add_argument("--config", type=Path, default=DEFAULT_PIPELINE_CONFIG_PATH)

    # inventory-eval
    p_inv = sub.add_parser("inventory-eval", help="Run Stage 4b Cutoff Snapshot inventory evaluation.")
    p_inv.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    p_inv.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p_inv.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    p_inv.add_argument("--seed", type=int, default=42)
    p_inv.add_argument("--graph-variant", default=None, choices=GRAPH_VARIANTS)
    p_inv.add_argument("--config", type=Path, default=DEFAULT_PIPELINE_CONFIG_PATH)

    # final-test
    p_ft = sub.add_parser("final-test", help="Run locked-selection Final-Test evaluation once.")
    p_ft.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    p_ft.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p_ft.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    p_ft.add_argument("--seed", type=int, default=42)
    p_ft.add_argument("--graph-variant", default=None, choices=GRAPH_VARIANTS)
    p_ft.add_argument("--config", type=Path, default=DEFAULT_PIPELINE_CONFIG_PATH)

    # sensitivity
    p_sens = sub.add_parser("sensitivity", help="Run Exp 3 Validation OFAT 8-panel hyperparameter sensitivity.")
    p_sens.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    p_sens.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p_sens.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    p_sens.add_argument("--graph-variant", default=None, choices=GRAPH_VARIANTS)
    p_sens.add_argument("--config", type=Path, default=DEFAULT_PIPELINE_CONFIG_PATH)
    p_sens.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))

    # verify-artifacts
    p_ver = sub.add_parser("verify-artifacts", help="Verify stage SHA-256 integrity and build cross-seed reports.")
    p_ver.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    p_ver.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p_ver.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    p_ver.add_argument("--seeds", nargs="+", type=int, default=None)
    p_ver.add_argument("--graph-variant", default=DEFAULT_GRAPH_VARIANT, choices=GRAPH_VARIANTS)

    # plot
    p_plot = sub.add_parser("plot", help="Generate IEEE Access DPI 600 Figures 2-6 and CSV/LaTeX tables.")
    p_plot.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    p_plot.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p_plot.add_argument("--split-config", default=DEFAULT_SPLIT_CONFIG)
    p_plot.add_argument("--primary-k", type=int, default=50)
    p_plot.add_argument("--sensitivity-k", type=int, default=50)
    p_plot.add_argument("--scope", default="warm_users", choices=("warm_users", "all_users"))
    p_plot.add_argument("--protocol", default="shared_candidate", choices=("shared_candidate", "all_catalog"))
    p_plot.add_argument("--plot-inventory-k-curve", action="store_true")

    # run-all
    p_all = sub.add_parser("run-all", help="Execute full end-to-end paper_final pipeline.")
    p_all.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p_all.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    p_all.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p_all.add_argument("--config", type=Path, default=DEFAULT_PIPELINE_CONFIG_PATH)
    p_all.add_argument("--split-config", default=None)
    p_all.add_argument("--seeds", nargs="+", type=int, default=None)
    p_all.add_argument("--graph-variant", default=None, choices=GRAPH_VARIANTS)
    p_all.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p_all.add_argument("--with-sensitivity", action="store_true")
    p_all.add_argument("--skip-plot", action="store_true")
    p_all.add_argument("--primary-k", type=int, default=50)
    p_all.add_argument("--sensitivity-k", type=int, default=50)
    p_all.add_argument("--scope", default="warm_users", choices=("warm_users", "all_users"))
    p_all.add_argument("--protocol", default="shared_candidate", choices=("shared_candidate", "all_catalog"))
    p_all.add_argument("--plot-inventory-k-curve", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "preprocess":
        preprocess_retailrocket(
            raw_dir=args.raw_dir,
            processed_root=args.processed_root,
            run_id=args.run_id,
            k_core=args.k_core,
        )
        return 0

    if args.command == "retrieve":
        cfg = load_pipeline_config(args.config)
        rc = cfg["retrieve"]
        run_retrieval(
            processed_root=args.processed_root,
            run_id=args.run_id,
            split_config=args.split_config,
            seed=args.seed,
            factors=int(rc.get("factors", 128)),
            als_iterations=int(rc.get("als_iterations", 256)),
            als_alpha=float(rc.get("als_alpha", 2.0)),
            als_regularization=float(rc.get("als_regularization", 0.02)),
            bpr_epochs=int(rc.get("bpr_epochs", 128)),
            bpr_min_epochs=int(rc.get("bpr_min_epochs", 20)),
            bpr_patience=int(rc.get("bpr_patience", 10)),
            bpr_batch_size=int(rc.get("bpr_batch_size", 65536)),
            bpr_learning_rate=float(rc.get("bpr_learning_rate", 0.001)),
            bpr_regularization=float(rc.get("bpr_regularization", 0.03)),
            bpr_negative_sampler=str(rc.get("bpr_negative_sampler", "popularity")),
            score_fusion_alpha=float(rc.get("score_fusion_alpha", 0.5)),
            active_retrieval_config=rc.get("active_retrieval"),
            device=args.device,
        )
        return 0

    if args.command == "rank":
        cfg = load_pipeline_config(args.config)
        rk = cfg["rank"]
        gv = args.graph_variant or str(rk.get("graph_variant", DEFAULT_GRAPH_VARIANT))
        w_ret = float(cfg["fusion"].get("fusion_ret_weight", 0.5))
        run_ranking(
            processed_root=args.processed_root,
            run_id=args.run_id,
            split_config=args.split_config,
            seed=args.seed,
            graph_variant=gv,
            embedding_dim=int(rk.get("embedding_dim", 64)),
            layers=int(rk.get("layers", 3)),
            edge_dropout=float(rk.get("edge_dropout", 0.1)),
            learning_rate=float(rk.get("learning_rate", 0.001)),
            batch_size=int(rk.get("batch_size", 8192)),
            max_epochs=int(rk.get("max_epochs", 200)),
            min_epochs=int(rk.get("min_epochs", 20)),
            patience=int(rk.get("patience", 30)),
            negative_count=int(rk.get("negative_count", 32)),
            temperature=float(rk.get("temperature", 0.2)),
            fusion_ret_weight=w_ret,
            device=args.device,
        )
        return 0

    if args.command == "model-comparison":
        cfg = load_pipeline_config(args.config)
        gv = args.graph_variant or str(cfg["rank"].get("graph_variant", DEFAULT_GRAPH_VARIANT))
        run_model_comparison(
            processed_root=args.processed_root,
            run_id=args.run_id,
            split_config=args.split_config,
            seed=args.seed,
            graph_variant=gv,
            active_retrieval_config=cfg["retrieve"].get("active_retrieval"),
            fusion_config=cfg["fusion"],
            score_fusion_alpha=float(cfg["retrieve"].get("score_fusion_alpha", 0.5)),
        )
        return 0

    if args.command == "inventory-eval":
        cfg = load_pipeline_config(args.config)
        gv = args.graph_variant or str(cfg["rank"].get("graph_variant", DEFAULT_GRAPH_VARIANT))
        run_inventory_evaluation(
            processed_root=args.processed_root,
            run_id=args.run_id,
            split_config=args.split_config,
            seed=args.seed,
            graph_variant=gv,
            active_retrieval_config=cfg["retrieve"].get("active_retrieval"),
            fusion_config=cfg["fusion"],
            inventory_config=cfg["inventory"],
            score_fusion_alpha=float(cfg["retrieve"].get("score_fusion_alpha", 0.5)),
        )
        return 0

    if args.command == "final-test":
        cfg = load_pipeline_config(args.config)
        gv = args.graph_variant or str(cfg["rank"].get("graph_variant", DEFAULT_GRAPH_VARIANT))
        run_final_test_evaluation(
            processed_root=args.processed_root,
            run_id=args.run_id,
            split_config=args.split_config,
            seed=args.seed,
            graph_variant=gv,
            active_retrieval_config=cfg["retrieve"].get("active_retrieval"),
            fusion_config=cfg["fusion"],
            score_fusion_alpha=float(cfg["retrieve"].get("score_fusion_alpha", 0.5)),
        )
        return 0

    if args.command == "sensitivity":
        cfg = load_pipeline_config(args.config)
        gv = args.graph_variant or str(cfg["rank"].get("graph_variant", DEFAULT_GRAPH_VARIANT))
        run_ofat_sensitivity(
            processed_root=args.processed_root,
            run_id=args.run_id,
            split_config=args.split_config,
            pipeline_config=cfg,
            graph_variant=gv,
            device=args.device,
        )
        return 0

    if args.command == "verify-artifacts":
        verify_run_artifacts(
            processed_root=args.processed_root,
            run_id=args.run_id,
            split_config=args.split_config,
            seeds=args.seeds,
            graph_variant=args.graph_variant,
        )
        return 0

    if args.command == "plot":
        generate_all_plots_and_tables(
            processed_root=args.processed_root,
            run_id=args.run_id,
            split_config=args.split_config,
            primary_k=args.primary_k,
            sensitivity_k=args.sensitivity_k,
            scope=args.scope,
            protocol=args.protocol,
            plot_inventory_k_curve=args.plot_inventory_k_curve,
        )
        return 0

    if args.command == "run-all":
        run_all(
            raw_dir=args.raw_dir,
            processed_root=args.processed_root,
            run_id=args.run_id,
            config_path=args.config,
            split_config=args.split_config,
            seeds=args.seeds,
            graph_variant=args.graph_variant,
            device=args.device,
            with_sensitivity=args.with_sensitivity,
            skip_plot=args.skip_plot,
            primary_k=args.primary_k,
            sensitivity_k=args.sensitivity_k,
            scope=args.scope,
            protocol=args.protocol,
            plot_inventory_k_curve=args.plot_inventory_k_curve,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
