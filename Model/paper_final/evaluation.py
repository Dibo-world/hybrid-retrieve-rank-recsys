"""Locked-selection Final-Test evaluation stage for paper_final."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from .candidate_analysis import (
        SOURCE_CANDIDATE_K,
        compute_all_retrieval_pools_for_users,
        evaluate_retrieval_conditions,
    )
    from .inventory import INVENTORY_STAGE_VERSION, _manifest_artifact_hash
    from .model_comparison import (
        K_VALUES,
        MAX_K,
        MODEL_NAMES,
        PROTOCOLS,
        RANKING_METRICS,
        _load_embeddings,
        _normalized,
        _positive_truth,
        _rank_items,
        _read_json,
        _verify_declared_artifact,
        evaluate_five_model_protocols,
        evaluate_fusion_component_ablation,
        evaluate_retrieval_hybrid_ablation,
        resolve_als_bpr_weights,
    )
    from .preprocessing import (
        DEFAULT_SPLIT_CONFIG,
        PREPROCESS_STAGE_VERSION,
        SPLIT_CONFIGS,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from .progress import ProgressReporter
    from .rank import (
        DEFAULT_FUSION_RET_WEIGHT,
        DEFAULT_GRAPH_VARIANT,
        GRAPH_VARIANTS,
        LOSS_NAME,
        RANK_STAGE_VERSION,
        resolve_fusion_ret_weight,
        resolve_graph_variant,
    )
    from .retrieval_strategies import (
        SCORE_FUSION_ALPHA,
        pool_retrieval_score,
        resolve_active_retrieval,
    )
    from .retrieve import RETRIEVE_STAGE_VERSION
else:
    from candidate_analysis import (
        SOURCE_CANDIDATE_K,
        compute_all_retrieval_pools_for_users,
        evaluate_retrieval_conditions,
    )
    from inventory import INVENTORY_STAGE_VERSION, _manifest_artifact_hash
    from model_comparison import (
        K_VALUES,
        MAX_K,
        MODEL_NAMES,
        PROTOCOLS,
        RANKING_METRICS,
        _load_embeddings,
        _normalized,
        _positive_truth,
        _rank_items,
        _read_json,
        _verify_declared_artifact,
        evaluate_five_model_protocols,
        evaluate_fusion_component_ablation,
        evaluate_retrieval_hybrid_ablation,
        resolve_als_bpr_weights,
    )
    from preprocessing import (
        DEFAULT_SPLIT_CONFIG,
        PREPROCESS_STAGE_VERSION,
        SPLIT_CONFIGS,
        _publish_run_directory,
        _verify_reusable_artifact_directory,
        sha256_code,
        sha256_file,
    )
    from progress import ProgressReporter
    from rank import (
        DEFAULT_FUSION_RET_WEIGHT,
        DEFAULT_GRAPH_VARIANT,
        GRAPH_VARIANTS,
        LOSS_NAME,
        RANK_STAGE_VERSION,
        resolve_fusion_ret_weight,
        resolve_graph_variant,
    )
    from retrieval_strategies import (
        SCORE_FUSION_ALPHA,
        pool_retrieval_score,
        resolve_active_retrieval,
    )
    from retrieve import RETRIEVE_STAGE_VERSION


FINAL_TEST_STAGE_VERSION = 3
WIDE_METRICS = (*RANKING_METRICS, "coverage")
TOPK_RUNTIME_KS = tuple(range(10, 201, 10))
TIMING_COLUMNS = (
    "stage",
    "started_at_utc",
    "finished_at_utc",
    "elapsed_seconds",
    "device",
    "seed",
    "split_config",
    "model",
    "loss",
    "ablation",
)


def _build_wide_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame()
    group_cols = ["comparison_protocol", "model", "scope"]
    wide_rows: list[dict[str, Any]] = []
    for (_, _, _), group in metrics_df.groupby(group_cols, sort=True):
        first = group.iloc[0]
        record: dict[str, Any] = {
            "dataset": first["dataset"],
            "run_id": first["run_id"],
            "experiment_phase": first["experiment_phase"],
            "split_config": first["split_config"],
            "evaluation_split": first["evaluation_split"],
            "seed": int(first["seed"]),
            "comparison_protocol": first["comparison_protocol"],
            "model": first["model"],
            "loss": first["loss"],
            "graph_variant": first["graph_variant"],
            "scope": first["scope"],
            "inventory_enabled": bool(first["inventory_enabled"]),
            "gamma": float(first["gamma"]),
            "candidate_recall": float(first["candidate_recall"]),
            "mean_candidate_count": float(first["mean_candidate_count"]),
            "mean_active_candidate_count": float(first["mean_active_candidate_count"]),
            "experiment_config_sha256": first["experiment_config_sha256"],
        }
        by_k = {int(row["k"]): row for _, row in group.iterrows()}
        for cutoff in K_VALUES:
            k_row = by_k[cutoff]
            for metric in WIDE_METRICS:
                record[f"{metric}_at_{cutoff}"] = float(k_row[metric])
        wide_rows.append(record)
    return pd.DataFrame(wide_rows)


def _assemble_timing_rows(
    *,
    split_config: str,
    seed: int,
    graph_variant: str,
    retrieve_config: dict[str, Any],
    rank_config: dict[str, Any],
    mc_config: dict[str, Any],
    inv_config: dict[str, Any],
    eval_started_utc: str,
    eval_finished_utc: str,
    eval_elapsed: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    ret_ts = str(retrieve_config.get("created_at_utc", ""))
    ret_env = retrieve_config.get("environment", {})
    ret_dev = str(ret_env.get("device", "cpu"))
    als_dev = str(ret_env.get("als_device", ret_dev))
    ret_timings = retrieve_config.get("timing_seconds", {})
    rows.extend(
        [
            {
                "stage": "train_als",
                "started_at_utc": "",
                "finished_at_utc": ret_ts,
                "elapsed_seconds": float(ret_timings.get("als_fit_and_checkpoint_selection", 0.0)),
                "device": als_dev,
                "seed": seed,
                "split_config": split_config,
                "model": "ALS",
                "loss": "",
                "ablation": "",
            },
            {
                "stage": "train_bpr",
                "started_at_utc": "",
                "finished_at_utc": ret_ts,
                "elapsed_seconds": float(ret_timings.get("bpr_fit_and_early_stopping", 0.0)),
                "device": ret_dev,
                "seed": seed,
                "split_config": split_config,
                "model": "BPR",
                "loss": "",
                "ablation": "",
            },
            {
                "stage": "retrieve_score_fusion_build",
                "started_at_utc": "",
                "finished_at_utc": ret_ts,
                "elapsed_seconds": float(
                    ret_timings.get("score_fusion_candidate_build_seconds", 0.0)
                ),
                "device": "cpu",
                "seed": seed,
                "split_config": split_config,
                "model": "ALS+BPR",
                "loss": "",
                "ablation": "score_fusion",
            },
            {
                "stage": "retrieve_total_candidate_stage",
                "started_at_utc": "",
                "finished_at_utc": ret_ts,
                "elapsed_seconds": float(
                    ret_timings.get("validation_candidate_generation_and_csv", 0.0)
                ),
                "device": "cpu",
                "seed": seed,
                "split_config": split_config,
                "model": "ALS+BPR",
                "loss": "",
                "ablation": "score_fusion_and_controls",
            },
        ]
    )
    rk_timings = rank_config.get("timing", rank_config.get("timing_seconds", {}))
    rk_total = rk_timings.get("total_seconds")
    if rk_total is None:
        rk_total = sum(float(v) for v in rk_timings.values())
    rows.append(
        {
            "stage": "train_gnn",
            "started_at_utc": "",
            "finished_at_utc": str(
                rank_config.get("created_at_utc", rank_config.get("generated_at", ""))
            ),
            "elapsed_seconds": float(rk_total),
            "device": str(rank_config.get("environment", {}).get("device", "cpu")),
            "seed": seed,
            "split_config": split_config,
            "model": "LightGCN",
            "loss": LOSS_NAME,
            "ablation": graph_variant,
        }
    )
    mc_timings = mc_config.get("timing_seconds", {})
    rows.append(
        {
            "stage": "model_comparison",
            "started_at_utc": "",
            "finished_at_utc": str(mc_config.get("created_at_utc", "")),
            "elapsed_seconds": float(
                mc_timings.get("total_seconds", mc_timings.get("evaluation_and_comparison", 0.0))
            ),
            "device": "cpu",
            "seed": seed,
            "split_config": split_config,
            "model": "all_5_models",
            "loss": LOSS_NAME,
            "ablation": "validation_comparison",
        }
    )
    inv_timings = inv_config.get("timing_seconds", {})
    inv_ts = str(inv_config.get("created_at_utc", ""))
    rows.extend(
        [
            {
                "stage": "inventory_cutoff_on",
                "started_at_utc": "",
                "finished_at_utc": inv_ts,
                "elapsed_seconds": float(inv_timings.get("test_cutoff_on_eval_seconds", 0.0)),
                "device": "cpu",
                "seed": seed,
                "split_config": split_config,
                "model": "Hybrid",
                "loss": LOSS_NAME,
                "ablation": "cutoff_snapshot_on",
            },
            {
                "stage": "inventory_total",
                "started_at_utc": "",
                "finished_at_utc": inv_ts,
                "elapsed_seconds": float(inv_timings.get("total_inventory_evaluation", 0.0)),
                "device": "cpu",
                "seed": seed,
                "split_config": split_config,
                "model": "Hybrid",
                "loss": LOSS_NAME,
                "ablation": "cutoff_snapshot",
            },
        ]
    )
    rows.append(
        {
            "stage": "final_test",
            "started_at_utc": eval_started_utc,
            "finished_at_utc": eval_finished_utc,
            "elapsed_seconds": float(eval_elapsed),
            "device": "cpu",
            "seed": seed,
            "split_config": split_config,
            "model": "all_5_models",
            "loss": LOSS_NAME,
            "ablation": "final_test",
        }
    )
    return pd.DataFrame(rows, columns=list(TIMING_COLUMNS))


def _load_upstream_for_final_test(
    processed_root: Path,
    run_id: str,
    split_config: str,
    seed: int,
    graph_variant: str = DEFAULT_GRAPH_VARIANT,
) -> dict[str, Any]:
    run_dir = processed_root / run_id
    split_dir = run_dir / f"split_{split_config}"
    retrieve_dir = split_dir / "retrieve" / f"seed_{seed}"
    rank_dir = split_dir / "rank" / LOSS_NAME / graph_variant / f"seed_{seed}"
    mc_dir = split_dir / "model_comparison" / f"seed_{seed}"
    inv_dir = split_dir / "inventory" / f"seed_{seed}"

    manifest_path = run_dir / "manifest.json"
    inv_history_path = run_dir / "inventory_history.csv"
    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    test_path = split_dir / "test.csv"
    retrieve_config_path = retrieve_dir / "model_config.json"
    rank_config_path = rank_dir / "model_config.json"
    mc_config_path = mc_dir / "model_config.json"
    inv_config_path = inv_dir / "model_config.json"

    for path in (
        manifest_path,
        inv_history_path,
        train_path,
        validation_path,
        test_path,
        retrieve_config_path,
        rank_config_path,
        mc_config_path,
        inv_config_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"required Final test evaluation input not found: {path}"
            )

    manifest = _read_json(manifest_path)
    if (
        manifest.get("dataset") != "retailrocket"
        or manifest.get("run_id") != run_id
        or manifest.get("stage_version", 1) != PREPROCESS_STAGE_VERSION
    ):
        raise ValueError("preprocessing manifest identity/version does not match")

    manifest_hash = sha256_file(manifest_path)
    inv_history_hash = sha256_file(inv_history_path)
    train_hash = sha256_file(train_path)
    val_hash = sha256_file(validation_path)
    test_hash = sha256_file(test_path)

    for parts, actual_hash, label in (
        (("inventory_history.csv",), inv_history_hash, "inventory_history.csv"),
        ((f"split_{split_config}", "train.csv"), train_hash, "train.csv"),
        ((f"split_{split_config}", "validation.csv"), val_hash, "validation.csv"),
        ((f"split_{split_config}", "test.csv"), test_hash, "test.csv"),
    ):
        expected_hash = _manifest_artifact_hash(manifest, *parts)
        if not expected_hash or actual_hash != expected_hash:
            raise ValueError(f"{label} hash differs from preprocessing manifest")

    retrieve_config = _read_json(retrieve_config_path)
    rank_config = _read_json(rank_config_path)
    mc_config = _read_json(mc_config_path)
    inv_config = _read_json(inv_config_path)

    if retrieve_config.get("stage_version", 1) != RETRIEVE_STAGE_VERSION:
        raise ValueError("Retrieve artifact stage version mismatch")
    if rank_config.get("stage_version", 1) != RANK_STAGE_VERSION:
        raise ValueError("Rank artifact stage version mismatch")
    if rank_config.get("graph_variant") != graph_variant:
        raise ValueError("Rank graph_variant does not match requested final_test graph_variant")
    if rank_config.get("selection", {}).get("test_used_for_selection") is not False:
        raise ValueError("Rank checkpoint selection used test data")
    mc_sel = mc_config.get("selection", mc_config.get("selection_rule", {}))
    if mc_sel.get("test_used_for_selection") is not False:
        raise ValueError("Model comparison selection used test data")
    if inv_config.get("stage_version", 1) != INVENTORY_STAGE_VERSION:
        raise ValueError("Inventory artifact stage version mismatch")
    if inv_config.get("selection_rule", {}).get("test_used_for_selection") is not False:
        raise ValueError("Inventory evaluation selection used test data")

    retrieve_files = {
        fn: _verify_declared_artifact(retrieve_dir, retrieve_config, fn)
        for fn in (
            "active_candidates.csv",
            "als_user_embeddings.csv",
            "als_item_embeddings.csv",
            "bpr_user_embeddings.csv",
            "bpr_item_embeddings.csv",
        )
    }
    rank_files = {
        fn: _verify_declared_artifact(rank_dir, rank_config, fn)
        for fn in ("user_embeddings.csv", "item_embeddings.csv", "edges.csv", "node_counts.csv")
    }
    for fn in (
        "inventory_user_metrics.csv",
        "inventory_per_user_metrics.csv",
        "paired_inventory_metrics.csv",
        "inventory_validation_sensitivity_metrics.csv",
    ):
        _verify_declared_artifact(inv_dir, inv_config, fn)

    input_hashes = {
        "preprocessing_manifest.json": manifest_hash,
        "inventory_history.csv": inv_history_hash,
        "train.csv": train_hash,
        "validation.csv": val_hash,
        "test.csv": test_hash,
        "retrieve_model_config.json": sha256_file(retrieve_config_path),
        "rank_model_config.json": sha256_file(rank_config_path),
        "model_comparison_model_config.json": sha256_file(mc_config_path),
        "inventory_model_config.json": sha256_file(inv_config_path),
    }

    return {
        "output_dir": split_dir / "final_test" / f"seed_{seed}",
        "train_path": train_path,
        "test_path": test_path,
        "retrieve_config": retrieve_config,
        "retrieve_files": retrieve_files,
        "rank_config": rank_config,
        "rank_files": rank_files,
        "mc_config": mc_config,
        "inv_config": inv_config,
        "input_hashes": input_hashes,
    }


def benchmark_topk_runtime(
    *,
    dataset: str,
    run_id: str,
    split_config: str,
    seed: int,
    warm_users: list[int],
    active_pools_by_user: dict[int, Any],
    gnn_user_emb: np.ndarray,
    gnn_item_emb: np.ndarray,
    user_catalog: np.ndarray,
    fusion_ret_weight: float = DEFAULT_FUSION_RET_WEIGHT,
    score_fusion_alpha: float = SCORE_FUSION_ALPHA,
    repeats: int = 3,
) -> pd.DataFrame:
    """Measure Top-K extraction/sorting runtime per K (K=10..200) for Exp 4."""
    w_ret = float(fusion_ret_weight)
    w_gnn = 1.0 - w_ret
    warm_arr = np.asarray(warm_users, dtype=np.int64)
    warm_idx = np.searchsorted(user_catalog, warm_arr)

    user_scores: list[tuple[np.ndarray, np.ndarray]] = []
    for u_pos, uid in enumerate(warm_users):
        pool = active_pools_by_user.get(uid)
        if pool is None or len(pool.item_ids) == 0:
            continue
        gnn_raw = gnn_item_emb[pool.catalog_indices] @ gnn_user_emb[int(warm_idx[u_pos])]
        ret_raw = pool_retrieval_score(pool, alpha=score_fusion_alpha)
        fused = w_ret * _normalized(ret_raw) + w_gnn * _normalized(gnn_raw)
        user_scores.append((pool.item_ids, fused))

    rows: list[dict[str, Any]] = []
    n_active = len(user_scores)
    for cutoff in TOPK_RUNTIME_KS:
        pass_times: list[float] = []
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            for items, scores in user_scores:
                _ = _rank_items(items, scores, cutoff)
            pass_times.append(time.perf_counter() - t0)
        mean_sec = float(np.mean(pass_times))
        rows.append(
            {
                "dataset": dataset,
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "k": cutoff,
                "warm_user_count": n_active,
                "runtime_seconds": mean_sec,
                "ms_per_user": (mean_sec * 1000.0 / n_active) if n_active else 0.0,
            }
        )
    return pd.DataFrame.from_records(rows)


def run_final_test_evaluation(
    processed_root: Path | str,
    run_id: str,
    split_config: str = DEFAULT_SPLIT_CONFIG,
    seed: int = 42,
    graph_variant: str | None = None,
    active_retrieval_config: dict[str, Any] | None = None,
    fusion_config: dict[str, Any] | None = None,
    score_fusion_alpha: float = SCORE_FUSION_ALPHA,
) -> Path:
    """Evaluate locked models, retrieval conditions, Stage 4a fusion & Top-K runtime on test.csv."""
    if split_config not in SPLIT_CONFIGS:
        raise ValueError(
            f"Unsupported split_config {split_config!r}; expected one of {tuple(SPLIT_CONFIGS)}"
        )
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    resolved_graph_variant = (
        graph_variant
        if graph_variant is not None
        else resolve_graph_variant(fusion_config)
    )
    if resolved_graph_variant not in GRAPH_VARIANTS:
        raise ValueError(f"Unsupported graph_variant: {resolved_graph_variant}")

    active_strategy, active_budget_k, active_ratio = resolve_active_retrieval(
        active_retrieval_config
    )
    active_tuple = (active_strategy, active_ratio, active_budget_k)
    fusion_ret_weight = resolve_fusion_ret_weight(fusion_config)
    als_bpr_weights = resolve_als_bpr_weights(
        fusion_config, score_fusion_alpha=score_fusion_alpha
    )

    processed_root = Path(processed_root)
    upstream = _load_upstream_for_final_test(
        processed_root, run_id, split_config, seed, graph_variant=resolved_graph_variant
    )
    output_dir: Path = upstream["output_dir"]

    static_expected_fields = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "split_config": split_config,
        "seed": seed,
        "phase": "final_test",
        "experiment_phase": "paper_final",
        "stage_version": FINAL_TEST_STAGE_VERSION,
        "evaluation_split": "test",
        "graph_variant": resolved_graph_variant,
        "protocols": list(PROTOCOLS),
        "models": list(MODEL_NAMES),
        "cutoffs": list(K_VALUES),
        "scopes": ["all_users", "warm_users"],
        "active_retrieval": {
            "strategy": active_strategy,
            "budget_k": active_budget_k,
            "ratio": active_ratio,
        },
        "fixed_weights": {
            "fusion_ret_weight": float(fusion_ret_weight),
            "fusion_gnn_weight": float(1.0 - fusion_ret_weight),
            "als_bpr": {
                "w_als": als_bpr_weights[0],
                "w_bpr": als_bpr_weights[1],
                "w_gnn": 0.0,
            },
        },
        "inventory_enabled": False,
        "inputs": upstream["input_hashes"],
    }
    if output_dir.exists():
        if not _verify_reusable_artifact_directory(
            output_dir,
            config_filename="model_config.json",
            stage="Final test evaluation",
            expected_fields=static_expected_fields,
        ):
            raise RuntimeError("Final test output unexpectedly disappeared")
        print(f"Reusing verified Final test artifacts: {output_dir}")
        return output_dir

    progress = ProgressReporter(total_steps=5)
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    code_hash = sha256_code(Path(__file__).resolve().parent)

    run_config = {
        **static_expected_fields,
        "selection_rule": {
            "source_stage": "model_comparison (validation-only)",
            "test_used_for_selection": False,
            "test_executed_once_with_locked_selection": True,
            "no_refit_on_validation": True,
        },
        "code_sha256": code_hash,
    }
    canonical_config = json.dumps(
        run_config, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    experiment_config_sha256 = hashlib.sha256(canonical_config).hexdigest()

    with progress.task("Load train and test interactions"):
        train = pd.read_csv(upstream["train_path"], usecols=["user_id"])
        warm_user_set = set(map(int, train["user_id"].unique()))
        test = pd.read_csv(
            upstream["test_path"],
            usecols=["timestamp", "user_id", "item_id", "event_type"],
        )
        truth = _positive_truth(test, "test.csv")
        evaluation_users = sorted(truth)
        warm_users = [uid for uid in evaluation_users if uid in warm_user_set]
        if not warm_users:
            raise ValueError("test.csv contains no positive warm users")

    with progress.task("Load verified Retrieve and Rank embeddings"):
        ret_files = upstream["retrieve_files"]
        rank_files = upstream["rank_files"]
        als_u_ids, als_u_emb = _load_embeddings(
            ret_files["als_user_embeddings.csv"], "user_id", "factor_"
        )
        als_i_ids, als_i_emb = _load_embeddings(
            ret_files["als_item_embeddings.csv"], "item_id", "factor_"
        )
        _, bpr_u_emb = _load_embeddings(
            ret_files["bpr_user_embeddings.csv"], "user_id", "factor_"
        )
        _, bpr_i_emb = _load_embeddings(
            ret_files["bpr_item_embeddings.csv"], "item_id", "factor_"
        )
        _, gnn_u_emb = _load_embeddings(
            rank_files["user_embeddings.csv"], "user_id", "embedding_"
        )
        _, gnn_i_emb = _load_embeddings(
            rank_files["item_embeddings.csv"], "item_id", "embedding_"
        )

    with progress.task("Compute test retrieval pools and candidate diagnostics"):
        warm_arr = np.asarray(warm_users, dtype=np.int64)
        warm_idx = np.searchsorted(als_u_ids, warm_arr)
        pool_bundle = compute_all_retrieval_pools_for_users(
            warm_user_ids=warm_arr,
            warm_user_indices=warm_idx,
            item_ids=als_i_ids,
            als_user_factors=als_u_emb,
            als_item_factors=als_i_emb,
            bpr_user_factors=bpr_u_emb,
            bpr_item_factors=bpr_i_emb,
            source_k=SOURCE_CANDIDATE_K,
            score_fusion_alpha=score_fusion_alpha,
            on_batch=lambda cur, tot: progress.update(
                cur, tot, "Scoring test retrieval candidates"
            ),
        )
        cond_pools = pool_bundle["condition_pools"]
        cand_comp_df, cand_jaccard_df, cand_cov_df = evaluate_retrieval_conditions(
            dataset="retailrocket",
            run_id=run_id,
            split_config=split_config,
            evaluation_split="test",
            seed=seed,
            truth=truth,
            warm_user_ids=warm_arr,
            item_ids=als_i_ids,
            als_top_indices=pool_bundle["als_top_indices"],
            bpr_top_indices=pool_bundle["bpr_top_indices"],
            condition_pools=cond_pools,
            active_retrieval=active_tuple,
        )
        active_pools_by_user = {
            int(pool.user_id): pool for pool in cond_pools[active_tuple]
        }

    with progress.task("Evaluate 5 models under all_catalog and shared_candidate on test"):
        mc_df, per_user_df = evaluate_five_model_protocols(
            dataset="retailrocket",
            run_id=run_id,
            experiment_phase="paper_final",
            split_config=split_config,
            evaluation_split="test",
            seed=seed,
            truth=truth,
            warm_user_set=warm_user_set,
            user_catalog=als_u_ids,
            catalog_ids=als_i_ids,
            als_user_emb=als_u_emb,
            als_item_emb=als_i_emb,
            bpr_user_emb=bpr_u_emb,
            bpr_item_emb=bpr_i_emb,
            gnn_user_emb=gnn_u_emb,
            gnn_item_emb=gnn_i_emb,
            active_pools_by_user=active_pools_by_user,
            graph_variant=resolved_graph_variant,
            fusion_ret_weight=fusion_ret_weight,
            als_bpr_weights=als_bpr_weights,
            score_fusion_alpha=score_fusion_alpha,
            experiment_config_sha256=experiment_config_sha256,
        )
        wide_df = _build_wide_metrics(mc_df)

    with progress.task("Evaluate retrieval conditions, Fusion ablation & Top-K runtime on test"):
        ret_hybrid_df, ret_hybrid_per_user_df = evaluate_retrieval_hybrid_ablation(
            dataset="retailrocket",
            run_id=run_id,
            split_config=split_config,
            evaluation_split="test",
            seed=seed,
            truth=truth,
            warm_user_set=warm_user_set,
            user_catalog=als_u_ids,
            catalog_ids=als_i_ids,
            gnn_user_emb=gnn_u_emb,
            gnn_item_emb=gnn_i_emb,
            condition_pools=cond_pools,
            fusion_ret_weight=fusion_ret_weight,
            score_fusion_alpha=score_fusion_alpha,
            active_retrieval=active_tuple,
        )
        fusion_ablation_df, fusion_pu_df = evaluate_fusion_component_ablation(
            dataset="retailrocket",
            run_id=run_id,
            split_config=split_config,
            evaluation_split="test",
            seed=seed,
            truth=truth,
            warm_user_set=warm_user_set,
            user_catalog=als_u_ids,
            catalog_ids=als_i_ids,
            gnn_user_emb=gnn_u_emb,
            gnn_item_emb=gnn_i_emb,
            active_pools_by_user=active_pools_by_user,
            fusion_ret_weight=fusion_ret_weight,
            score_fusion_alpha=score_fusion_alpha,
        )
        topk_runtime_df = benchmark_topk_runtime(
            dataset="retailrocket",
            run_id=run_id,
            split_config=split_config,
            seed=seed,
            warm_users=warm_users,
            active_pools_by_user=active_pools_by_user,
            gnn_user_emb=gnn_u_emb,
            gnn_item_emb=gnn_i_emb,
            user_catalog=als_u_ids,
            fusion_ret_weight=fusion_ret_weight,
            score_fusion_alpha=score_fusion_alpha,
        )

    elapsed = time.perf_counter() - started
    finished_utc = datetime.now(timezone.utc).isoformat()
    timing_df = _assemble_timing_rows(
        split_config=split_config,
        seed=seed,
        graph_variant=resolved_graph_variant,
        retrieve_config=upstream["retrieve_config"],
        rank_config=upstream["rank_config"],
        mc_config=upstream["mc_config"],
        inv_config=upstream["inv_config"],
        eval_started_utc=started_utc,
        eval_finished_utc=finished_utc,
        eval_elapsed=elapsed,
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
    )
    try:
        frames_to_write = (
            ("metrics.csv", mc_df),
            ("metrics_wide.csv", wide_df),
            ("per_user_metrics_at_50.csv", per_user_df),
            ("retrieval_metrics.csv", cand_comp_df),
            ("candidate_jaccard_per_user.csv", cand_jaccard_df),
            ("test_retrieval_user_coverage.csv", cand_cov_df),
            ("retrieval_hybrid_ablation.csv", ret_hybrid_df),
            ("retrieval_hybrid_per_user_at_50.csv", ret_hybrid_per_user_df),
            ("fusion_component_ablation.csv", fusion_ablation_df),
            ("fusion_component_per_user_at_50.csv", fusion_pu_df),
            ("topk_runtime.csv", topk_runtime_df),
            ("timing_metrics.csv", timing_df),
        )
        for filename, frame in frames_to_write:
            frame.to_csv(
                temp_dir / filename,
                index=False,
                lineterminator="\n",
                float_format="%.9g",
            )
        artifacts = {path.name: sha256_file(path) for path in sorted(temp_dir.glob("*.csv"))}
        final_config = {
            **run_config,
            "experiment_config_sha256": experiment_config_sha256,
            "timing_seconds": {"total_seconds": elapsed},
            "artifacts": artifacts,
            "created_at_utc": finished_utc,
        }
        (temp_dir / "model_config.json").write_text(
            json.dumps(final_config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _publish_run_directory(temp_dir, output_dir, progress)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    print(
        f"Final test evaluation seed={seed} ({resolved_graph_variant}) finished in "
        f"{elapsed:.1f}s -> {output_dir}"
    )
    return output_dir
