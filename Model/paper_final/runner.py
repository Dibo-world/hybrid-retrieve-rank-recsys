"""End-to-end Python orchestrator for the paper_final experimental pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

if __package__:
    from .artifacts import verify_run_artifacts
    from .evaluation import run_final_test_evaluation
    from .inventory import run_inventory_evaluation
    from .model_comparison import _read_json, run_model_comparison
    from .plotting import generate_all_plots_and_tables
    from .preprocessing import DEFAULT_SPLIT_CONFIG, preprocess_retailrocket
    from .rank import (
        DEFAULT_FUSION_RET_WEIGHT,
        DEFAULT_GRAPH_VARIANT,
        GRAPH_VARIANTS,
        resolve_fusion_ret_weight,
        resolve_graph_variant,
        run_ranking,
    )
    from .retrieval_strategies import SCORE_FUSION_ALPHA
    from .retrieve import (
        ALS_ALPHA,
        ALS_REGULARIZATION,
        BPR_LEARNING_RATE,
        BPR_REGULARIZATION,
        run_retrieval,
    )
    from .sensitivity import run_ofat_sensitivity
else:
    from artifacts import verify_run_artifacts
    from evaluation import run_final_test_evaluation
    from inventory import run_inventory_evaluation
    from model_comparison import _read_json, run_model_comparison
    from plotting import generate_all_plots_and_tables
    from preprocessing import DEFAULT_SPLIT_CONFIG, preprocess_retailrocket
    from rank import (
        DEFAULT_FUSION_RET_WEIGHT,
        DEFAULT_GRAPH_VARIANT,
        GRAPH_VARIANTS,
        resolve_fusion_ret_weight,
        resolve_graph_variant,
        run_ranking,
    )
    from retrieval_strategies import SCORE_FUSION_ALPHA
    from retrieve import (
        ALS_ALPHA,
        ALS_REGULARIZATION,
        BPR_LEARNING_RATE,
        BPR_REGULARIZATION,
        run_retrieval,
    )
    from sensitivity import run_ofat_sensitivity


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "retailrocket" / "raw"
DEFAULT_PROCESSED_ROOT = REPO_ROOT / "data" / "retailrocket" / "paper_final_submission"
DEFAULT_RUN_ID = "final"
DEFAULT_PIPELINE_CONFIG_PATH = Path(__file__).resolve().parent / "pipeline_config.json"

REQUIRED_CONFIG_KEYS = (
    "k_core",
    "split_configs",
    "seeds",
    "retrieve",
    "rank",
    "fusion",
    "inventory",
)


def load_pipeline_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate pipeline_config.json parameters."""
    path = Path(config_path) if config_path is not None else DEFAULT_PIPELINE_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline config not found: {path}")
    config = _read_json(path)
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(
            f"Pipeline config is missing required keys: {', '.join(missing)}"
        )
    if int(config["k_core"]) < 1:
        raise ValueError("Pipeline config k_core must be at least 1")
    return config


def run_all(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    processed_root: Path | str = DEFAULT_PROCESSED_ROOT,
    run_id: str | None = None,
    *,
    config_path: Path | str | None = None,
    split_config: str | None = None,
    seeds: Sequence[int] | None = None,
    graph_variant: str | None = None,
    device: str = "auto",
    with_sensitivity: bool = False,
    skip_plot: bool = False,
    primary_k: int = 50,
    sensitivity_k: int = 50,
    scope: str = "warm_users",
    protocol: str = "shared_candidate",
    plot_inventory_k_curve: bool = False,
) -> dict[str, Any]:
    """Execute the full paper_final pipeline cleanly from preprocessing to plots/tables."""
    cfg = load_pipeline_config(config_path)
    resolved_run_id = run_id or DEFAULT_RUN_ID
    resolved_split = split_config or str((cfg.get("split_configs") or [DEFAULT_SPLIT_CONFIG])[0])
    resolved_seeds = [int(s) for s in (seeds if seeds is not None else cfg["seeds"])]
    resolved_graph = (
        graph_variant
        if graph_variant is not None
        else resolve_graph_variant(cfg)
    )
    if resolved_graph not in GRAPH_VARIANTS:
        raise ValueError(f"Unsupported graph_variant: {resolved_graph}")

    ret_cfg = cfg["retrieve"]
    rank_cfg = cfg["rank"]
    fusion_cfg = cfg["fusion"]
    inv_cfg = cfg["inventory"]
    score_fusion_alpha = float(ret_cfg.get("score_fusion_alpha", SCORE_FUSION_ALPHA))
    fusion_ret_weight = resolve_fusion_ret_weight(fusion_cfg)

    started = time.perf_counter()
    stage_timings: list[dict[str, Any]] = []

    def _record(stage: str, elapsed: float, extra: dict[str, Any] | None = None) -> None:
        stage_timings.append(
            {
                "stage": stage,
                "elapsed_seconds": float(elapsed),
                **(extra or {}),
            }
        )

    t0 = time.perf_counter()
    run_dir = preprocess_retailrocket(
        raw_dir=Path(raw_dir),
        processed_root=Path(processed_root),
        run_id=resolved_run_id,
        k_core=int(cfg["k_core"]),
        split_config=resolved_split,
    )
    _record("preprocess", time.perf_counter() - t0)

    rank_kwargs = {
        "embedding_dim": int(rank_cfg.get("embedding_dim", 64)),
        "layers": int(rank_cfg.get("layers", 3)),
        "edge_dropout": float(rank_cfg.get("edge_dropout", 0.1)),
        "learning_rate": float(rank_cfg.get("learning_rate", 0.001)),
        "batch_size": int(rank_cfg.get("batch_size", 8192)),
        "max_epochs": int(rank_cfg.get("max_epochs", 200)),
        "min_epochs": int(rank_cfg.get("min_epochs", 20)),
        "patience": int(rank_cfg.get("patience", 30)),
        "negative_count": int(rank_cfg.get("negative_count", 32)),
        "temperature": float(rank_cfg.get("temperature", 0.2)),
        "fusion_ret_weight": fusion_ret_weight,
        "device": device,
    }

    for seed in resolved_seeds:
        t0 = time.perf_counter()
        run_retrieval(
            processed_root=Path(processed_root),
            run_id=resolved_run_id,
            split_config=resolved_split,
            seed=seed,
            factors=int(ret_cfg.get("factors", 128)),
            als_iterations=int(ret_cfg.get("als_iterations", 256)),
            als_alpha=float(ret_cfg.get("als_alpha", ALS_ALPHA)),
            als_regularization=float(ret_cfg.get("als_regularization", ALS_REGULARIZATION)),
            bpr_epochs=int(ret_cfg.get("bpr_epochs", 128)),
            bpr_min_epochs=int(ret_cfg.get("bpr_min_epochs", 20)),
            bpr_patience=int(ret_cfg.get("bpr_patience", 10)),
            bpr_batch_size=int(ret_cfg.get("bpr_batch_size", 65536)),
            bpr_learning_rate=float(ret_cfg.get("bpr_learning_rate", BPR_LEARNING_RATE)),
            bpr_regularization=float(ret_cfg.get("bpr_regularization", BPR_REGULARIZATION)),
            bpr_negative_sampler=str(ret_cfg.get("bpr_negative_sampler", "popularity")),
            score_fusion_alpha=score_fusion_alpha,
            active_retrieval_config=ret_cfg.get("active_retrieval"),
            device=device,
        )
        _record("retrieve", time.perf_counter() - t0, {"seed": seed})

        t0 = time.perf_counter()
        run_ranking(
            processed_root=Path(processed_root),
            run_id=resolved_run_id,
            split_config=resolved_split,
            seed=seed,
            graph_variant=resolved_graph,
            **rank_kwargs,
        )
        _record("rank", time.perf_counter() - t0, {"seed": seed, "graph_variant": resolved_graph})

        t0 = time.perf_counter()
        run_model_comparison(
            processed_root=Path(processed_root),
            run_id=resolved_run_id,
            split_config=resolved_split,
            seed=seed,
            graph_variant=resolved_graph,
            active_retrieval_config=ret_cfg.get("active_retrieval"),
            fusion_config=fusion_cfg,
            score_fusion_alpha=score_fusion_alpha,
        )
        _record("model_comparison", time.perf_counter() - t0, {"seed": seed})

        t0 = time.perf_counter()
        run_inventory_evaluation(
            processed_root=Path(processed_root),
            run_id=resolved_run_id,
            split_config=resolved_split,
            seed=seed,
            graph_variant=resolved_graph,
            active_retrieval_config=ret_cfg.get("active_retrieval"),
            fusion_config=fusion_cfg,
            inventory_config=inv_cfg,
            score_fusion_alpha=score_fusion_alpha,
        )
        _record("inventory_eval", time.perf_counter() - t0, {"seed": seed})

        t0 = time.perf_counter()
        run_final_test_evaluation(
            processed_root=Path(processed_root),
            run_id=resolved_run_id,
            split_config=resolved_split,
            seed=seed,
            graph_variant=resolved_graph,
            active_retrieval_config=ret_cfg.get("active_retrieval"),
            fusion_config=fusion_cfg,
            score_fusion_alpha=score_fusion_alpha,
        )
        _record("final_test", time.perf_counter() - t0, {"seed": seed})

    if with_sensitivity:
        t0 = time.perf_counter()
        run_ofat_sensitivity(
            processed_root=Path(processed_root),
            run_id=resolved_run_id,
            split_config=resolved_split,
            pipeline_config=cfg,
            graph_variant=resolved_graph,
            device=device,
        )
        _record("sensitivity", time.perf_counter() - t0)

    t0 = time.perf_counter()
    reports_dir = verify_run_artifacts(
        processed_root=Path(processed_root),
        run_id=resolved_run_id,
        split_config=resolved_split,
        seeds=resolved_seeds,
        graph_variant=resolved_graph,
    )
    _record("verify_artifacts", time.perf_counter() - t0)

    plot_result: dict[str, list[Path]] = {"figures": [], "tables": []}
    if not skip_plot:
        t0 = time.perf_counter()
        plot_result = generate_all_plots_and_tables(
            processed_root=Path(processed_root),
            run_id=resolved_run_id,
            split_config=resolved_split,
            primary_k=primary_k,
            sensitivity_k=sensitivity_k,
            scope=scope,
            protocol=protocol,
            plot_inventory_k_curve=plot_inventory_k_curve,
        )
        _record("plot", time.perf_counter() - t0)

    log_payload = {
        "run_id": resolved_run_id,
        "split_config": resolved_split,
        "seeds": resolved_seeds,
        "graph_variant": resolved_graph,
        "total_elapsed_seconds": time.perf_counter() - started,
        "stage_timings": stage_timings,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (reports_dir / "pipeline_execution_log.json").write_text(
        json.dumps(log_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "run_id": resolved_run_id,
        "run_dir": run_dir,
        "reports_dir": reports_dir,
        "figures": plot_result["figures"],
        "tables": plot_result["tables"],
    }
