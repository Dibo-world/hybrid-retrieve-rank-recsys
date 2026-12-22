"""Validation-only OFAT hyperparameter sensitivity analysis (Exp 3 / Fig. 3 2x4 grid)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

if __package__:
    from .model_comparison import (
        K_VALUES,
        MAX_K,
        RANKING_METRICS,
        _load_embeddings,
        _normalized,
        _positive_truth,
        _rank_items,
        _read_json,
        _verify_declared_artifact,
        aggregate_entity_metrics,
        compute_ranking_metrics_for_entity,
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
        _build_training_graph,
        _fit_ranker,
        resolve_fusion_ret_weight,
        resolve_graph_variant,
    )
    from .retrieval_strategies import (
        SCORE_FUSION_ALPHA,
        candidate_pools_to_frame,
        get_retrieval_strategy,
        pool_retrieval_score,
        resolve_active_retrieval,
    )
    from .retrieve import (
        ALS_ALPHA,
        ALS_REGULARIZATION,
        FACTORS,
        RETRIEVE_STAGE_VERSION,
        _build_training_data,
        _fit_als,
        _resolve_device,
    )
else:
    from model_comparison import (
        K_VALUES,
        MAX_K,
        RANKING_METRICS,
        _load_embeddings,
        _normalized,
        _positive_truth,
        _rank_items,
        _read_json,
        _verify_declared_artifact,
        aggregate_entity_metrics,
        compute_ranking_metrics_for_entity,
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
        _build_training_graph,
        _fit_ranker,
        resolve_fusion_ret_weight,
        resolve_graph_variant,
    )
    from retrieval_strategies import (
        SCORE_FUSION_ALPHA,
        candidate_pools_to_frame,
        get_retrieval_strategy,
        pool_retrieval_score,
        resolve_active_retrieval,
    )
    from retrieve import (
        ALS_ALPHA,
        ALS_REGULARIZATION,
        FACTORS,
        RETRIEVE_STAGE_VERSION,
        _build_training_data,
        _fit_als,
        _resolve_device,
    )


SENSITIVITY_STAGE_VERSION = 2
DEFAULT_EDGE_DROPOUT = 0.1
WEIGHT_SWEEP_PARAMS = {"ensemble_alpha", "fusion_ret_weight"}

OFAT_PARAMETER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "param_name": "als_factors",
        "panel_order": 1,
        "group": "ALS",
        "display_label": "ALS Factors",
        "config_section": "retrieve",
        "config_key": "factors",
        "value_type": "int",
        "default_values": (16, 32, 64, 128, 256),
    },
    {
        "param_name": "als_alpha",
        "panel_order": 2,
        "group": "ALS",
        "display_label": "ALS Alpha",
        "config_section": "retrieve",
        "config_key": "als_alpha",
        "value_type": "float",
        "default_values": (0.5, 1.0, 1.5, 2.0, 4.0, 8.0),
    },
    {
        "param_name": "als_regularization",
        "panel_order": 3,
        "group": "ALS",
        "display_label": "ALS Regularization",
        "config_section": "retrieve",
        "config_key": "als_regularization",
        "value_type": "float",
        "default_values": (0.01, 0.02, 0.03, 0.1, 0.3),
    },
    {
        "param_name": "gnn_embedding_dim",
        "panel_order": 4,
        "group": "GNN",
        "display_label": "GNN Embedding Dim",
        "config_section": "rank",
        "config_key": "embedding_dim",
        "value_type": "int",
        "default_values": (8, 16, 32, 64, 128),
    },
    {
        "param_name": "gnn_layers",
        "panel_order": 5,
        "group": "GNN",
        "display_label": "GNN Layers",
        "config_section": "rank",
        "config_key": "layers",
        "value_type": "int",
        "default_values": (1, 2, 3, 4),
    },
    {
        "param_name": "gnn_learning_rate",
        "panel_order": 6,
        "group": "GNN",
        "display_label": "GNN Learning Rate",
        "config_section": "rank",
        "config_key": "learning_rate",
        "value_type": "float",
        "default_values": (0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05),
    },
    {
        "param_name": "ensemble_alpha",
        "panel_order": 7,
        "group": "Retrieve",
        "display_label": "Ensemble \u03b1 (ALS+BPR)",
        "config_section": "retrieve",
        "config_key": "score_fusion_alpha",
        "value_type": "float",
        "default_values": (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0),
    },
    {
        "param_name": "fusion_ret_weight",
        "panel_order": 8,
        "group": "Fusion",
        "display_label": "Fusion Weight (Ret vs GNN)",
        "config_section": "fusion",
        "config_key": "fusion_ret_weight",
        "value_type": "float",
        "default_values": (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0),
    },
)


class _NoOpProgress:
    def update(self, current: int, total: int, message: str = "") -> None:
        return None

    def detail(self, message: str) -> None:
        return None


def _format_param_value(val: Any, value_type: str) -> str:
    if value_type == "int":
        return str(int(val))
    return f"{float(val):g}"


def _values_equal(a: Any, b: Any, value_type: str) -> bool:
    if value_type == "int":
        return int(a) == int(b)
    return bool(np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12))


def _sensitivity_env(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": device.type,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def _load_seed_base_context(
    run_dir: Path,
    split_dir: Path,
    run_id: str,
    split_config: str,
    seed: int,
    graph_variant: str,
) -> dict[str, Any]:
    retrieve_dir = split_dir / "retrieve" / f"seed_{seed}"
    rank_dir = split_dir / "rank" / LOSS_NAME / graph_variant / f"seed_{seed}"
    ret_cfg_path = retrieve_dir / "model_config.json"
    rank_cfg_path = rank_dir / "model_config.json"
    for p in (ret_cfg_path, rank_cfg_path):
        if not p.is_file():
            raise FileNotFoundError(
                f"Base artifact required for sensitivity not found: {p}"
            )
    retrieve_cfg = _read_json(ret_cfg_path)
    rank_cfg = _read_json(rank_cfg_path)
    if retrieve_cfg.get("stage_version", 1) != RETRIEVE_STAGE_VERSION:
        raise ValueError("Retrieve artifact stage_version mismatch")
    if rank_cfg.get("stage_version", 1) != RANK_STAGE_VERSION:
        raise ValueError("Rank artifact stage_version mismatch")
    if rank_cfg.get("graph_variant") != graph_variant:
        raise ValueError("Rank graph_variant mismatch for sensitivity")
    if rank_cfg.get("selection", {}).get("test_used_for_selection") is not False:
        raise ValueError("Rank selection used test data")

    for fn in (
        "active_candidates.csv",
        "als_user_embeddings.csv",
        "als_item_embeddings.csv",
        "bpr_user_embeddings.csv",
        "bpr_item_embeddings.csv",
    ):
        _verify_declared_artifact(retrieve_dir, retrieve_cfg, fn)
    for fn in ("user_embeddings.csv", "item_embeddings.csv"):
        _verify_declared_artifact(rank_dir, rank_cfg, fn)

    als_users, als_user_emb = _load_embeddings(
        retrieve_dir / "als_user_embeddings.csv", "user_id", "factor_"
    )
    als_items, als_item_emb = _load_embeddings(
        retrieve_dir / "als_item_embeddings.csv", "item_id", "factor_"
    )
    bpr_users, bpr_user_emb = _load_embeddings(
        retrieve_dir / "bpr_user_embeddings.csv", "user_id", "factor_"
    )
    bpr_items, bpr_item_emb = _load_embeddings(
        retrieve_dir / "bpr_item_embeddings.csv", "item_id", "factor_"
    )
    gnn_users, gnn_user_emb = _load_embeddings(
        rank_dir / "user_embeddings.csv", "user_id", "embedding_"
    )
    gnn_items, gnn_item_emb = _load_embeddings(
        rank_dir / "item_embeddings.csv", "item_id", "embedding_"
    )
    if not (
        np.array_equal(als_users, bpr_users)
        and np.array_equal(als_users, gnn_users)
        and np.array_equal(als_items, bpr_items)
        and np.array_equal(als_items, gnn_items)
    ):
        raise ValueError(f"Retrieve/Rank entity IDs misaligned for seed {seed}")

    candidates_df = pd.read_csv(retrieve_dir / "active_candidates.csv")
    return {
        "seed": int(seed),
        "retrieve_dir": retrieve_dir,
        "rank_dir": rank_dir,
        "retrieve_config": retrieve_cfg,
        "rank_config": rank_cfg,
        "retrieve_config_sha256": sha256_file(ret_cfg_path),
        "rank_config_sha256": sha256_file(rank_cfg_path),
        "user_ids": als_users,
        "item_ids": als_items,
        "als_user_emb": als_user_emb,
        "als_item_emb": als_item_emb,
        "bpr_user_emb": bpr_user_emb,
        "bpr_item_emb": bpr_item_emb,
        "gnn_user_emb": gnn_user_emb,
        "gnn_item_emb": gnn_item_emb,
        "active_candidates": candidates_df,
    }


def _evaluate_candidates_on_validation(
    *,
    candidates_df: pd.DataFrame,
    truth: Mapping[int, set[int]],
    evaluation_users: list[int],
    warm_users: list[int],
    user_catalog: np.ndarray,
    item_catalog: np.ndarray,
    gnn_user_emb: np.ndarray,
    gnn_item_emb: np.ndarray,
    catalog_size: int,
    fusion_ret_weight: float,
    ensemble_alpha: float = SCORE_FUSION_ALPHA,
) -> tuple[dict[str, dict[int, dict[str, float]]], float]:
    """Score active candidate pools with Stage 4a 1:1 Ret+GNN fusion on Validation."""
    grouped_candidates: dict[int, pd.DataFrame] = {}
    if not candidates_df.empty:
        for uid, group in candidates_df.groupby("user_id", sort=False):
            grouped_candidates[int(uid)] = group

    w_ret = float(fusion_ret_weight)
    w_gnn = 1.0 - w_ret
    empty_arr = np.empty(0, dtype=np.int64)
    ranked_by_user: dict[int, np.ndarray] = {uid: empty_arr for uid in evaluation_users}
    cand_recalls: dict[int, float] = {uid: 0.0 for uid in evaluation_users}

    warm_arr = np.asarray(warm_users, dtype=np.int64)
    warm_indices = np.searchsorted(user_catalog, warm_arr)
    for row_idx, user_id in enumerate(warm_users):
        u_idx = int(warm_indices[row_idx])
        group = grouped_candidates.get(user_id)
        if group is None or group.empty:
            continue
        p_items = group["item_id"].to_numpy(dtype=np.int64)
        p_ret = pool_retrieval_score(group, alpha=ensemble_alpha)
        item_idx = np.searchsorted(item_catalog, p_items)
        p_gnn = (gnn_item_emb[item_idx] @ gnn_user_emb[u_idx]).astype(np.float64)
        fused = w_ret * _normalized(p_ret) + w_gnn * _normalized(p_gnn)
        ranked_by_user[user_id] = _rank_items(p_items, fused, MAX_K)
        relevant = truth[user_id]
        cand_recalls[user_id] = len(relevant.intersection(map(int, p_items))) / len(relevant)

    entity_metrics = {
        uid: compute_ranking_metrics_for_entity(ranked_by_user[uid], truth[uid], K_VALUES)
        for uid in evaluation_users
    }
    scopes = {"all_users": evaluation_users, "warm_users": warm_users}
    out: dict[str, dict[int, dict[str, float]]] = {}
    for scope_name, scope_users in scopes.items():
        out[scope_name] = aggregate_entity_metrics(
            entity_metrics,
            ranked_by_user,
            scope_users,
            catalog_size,
            cutoffs=K_VALUES,
            candidate_recalls=cand_recalls,
        )
    warm_cand_recall = (
        float(np.mean([cand_recalls[uid] for uid in warm_users])) if warm_users else 0.0
    )
    return out, warm_cand_recall


def _build_active_pool_df_from_factors(
    *,
    warm_users: list[int],
    user_catalog: np.ndarray,
    item_catalog: np.ndarray,
    als_user_emb: np.ndarray,
    als_item_emb: np.ndarray,
    bpr_user_emb: np.ndarray,
    bpr_item_emb: np.ndarray,
    strategy_name: str,
    budget_k: int,
    ratio_label: str,
    score_fusion_alpha: float,
    batch_size: int = 128,
) -> pd.DataFrame:
    strategy = get_retrieval_strategy(strategy_name, alpha=score_fusion_alpha)
    warm_arr = np.asarray(warm_users, dtype=np.int64)
    warm_indices = np.searchsorted(user_catalog, warm_arr)
    pools = []
    for start in range(0, len(warm_arr), batch_size):
        end = min(start + batch_size, len(warm_arr))
        u_idx = warm_indices[start:end]
        als_batch = als_user_emb[u_idx] @ als_item_emb.T
        bpr_batch = bpr_user_emb[u_idx] @ bpr_item_emb.T
        for offset in range(end - start):
            uid = int(warm_arr[start + offset])
            pools.append(
                strategy.build_candidates_for_user(
                    user_id=uid,
                    item_ids=item_catalog,
                    als_full_scores=als_batch[offset],
                    bpr_full_scores=bpr_batch[offset],
                    budget_k=budget_k,
                    ratio_label=ratio_label,
                )
            )
    return candidate_pools_to_frame(pools)


def _summarize_ofat_metrics(ofat_df: pd.DataFrame) -> pd.DataFrame:
    if ofat_df.empty:
        return pd.DataFrame()
    grouped = (
        ofat_df.groupby(
            [
                "panel_order",
                "param_group",
                "param_name",
                "param_label",
                "value_order",
                "param_value",
                "is_base_value",
                "is_selected_best",
                "scope",
                "k",
            ],
            sort=True,
        )
        .agg(
            seed_count=("seed", "nunique"),
            ndcg_mean=("ndcg", "mean"),
            ndcg_std=("ndcg", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            mrr_mean=("mrr", "mean"),
            coverage_mean=("coverage", "mean"),
        )
        .reset_index()
    )
    for col in ("ndcg_std", "recall_std"):
        grouped[col] = grouped[col].fillna(0.0)
    return grouped


def run_ofat_sensitivity(
    processed_root: Path | str,
    run_id: str,
    *,
    split_config: str = DEFAULT_SPLIT_CONFIG,
    pipeline_config: Mapping[str, Any] | None = None,
    graph_variant: str | None = None,
    device: str = "auto",
) -> Path:
    """Run Validation-only expanded 8-panel OFAT hyperparameter sensitivity (Exp 3 / Fig. 3)."""
    if split_config not in SPLIT_CONFIGS:
        raise ValueError(f"Unsupported split_config: {split_config!r}")
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")

    cfg = deepcopy(dict(pipeline_config or {}))
    sens_cfg = dict(cfg.get("sensitivity", {}))
    resolved_graph_variant = (
        graph_variant
        if graph_variant is not None
        else resolve_graph_variant(cfg)
    )
    if resolved_graph_variant not in GRAPH_VARIANTS:
        raise ValueError(f"Unsupported graph_variant: {resolved_graph_variant}")

    retrain_seeds = [int(s) for s in sens_cfg.get("seeds", [42])]
    weight_seeds = [int(s) for s in sens_cfg.get("weight_seeds", [42, 43, 44])]
    all_needed_seeds = sorted(set(retrain_seeds) | set(weight_seeds))

    run_dir = Path(processed_root) / run_id
    split_dir = run_dir / f"split_{split_config}"
    manifest_path = run_dir / "manifest.json"
    train_path = split_dir / "train.csv"
    val_path = split_dir / "validation.csv"
    cat_path = run_dir / "category_history.csv"
    for req in (manifest_path, train_path, val_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required input not found: {req}")
    if resolved_graph_variant == "graph_ui_item_category" and not cat_path.is_file():
        raise FileNotFoundError(f"category_history.csv not found: {cat_path}")

    manifest = _read_json(manifest_path)
    if manifest.get("stage_version", 1) != PREPROCESS_STAGE_VERSION:
        raise ValueError("Preprocessing manifest stage_version mismatch")

    seed_contexts = {
        seed: _load_seed_base_context(
            run_dir, split_dir, run_id, split_config, seed, resolved_graph_variant
        )
        for seed in all_needed_seeds
    }

    ret_cfg = cfg.get("retrieve", {})
    rank_cfg = cfg.get("rank", {})
    base_ret_cfg = seed_contexts[all_needed_seeds[0]]["retrieve_config"].get("model_parameters", {})
    base_rank_cfg = seed_contexts[all_needed_seeds[0]]["rank_config"].get("model_parameters", {})

    ret_base = {
        "factors": int(ret_cfg.get("factors", base_ret_cfg.get("factors", FACTORS))),
        "als_iterations": int(
            ret_cfg.get("als_iterations", base_ret_cfg.get("als_iterations", 256))
        ),
        "als_alpha": float(
            ret_cfg.get("als_alpha", base_ret_cfg.get("als_alpha", ALS_ALPHA))
        ),
        "als_regularization": float(
            ret_cfg.get(
                "als_regularization",
                base_ret_cfg.get("als_regularization", ALS_REGULARIZATION),
            )
        ),
        "score_fusion_alpha": float(
            ret_cfg.get(
                "score_fusion_alpha",
                base_ret_cfg.get("score_fusion_alpha", SCORE_FUSION_ALPHA),
            )
        ),
    }
    rank_base = {
        "embedding_dim": int(
            rank_cfg.get("embedding_dim", base_rank_cfg.get("embedding_dim", 64))
        ),
        "layers": int(rank_cfg.get("layers", base_rank_cfg.get("layers", 3))),
        "edge_dropout": float(
            rank_cfg.get("edge_dropout", base_rank_cfg.get("edge_dropout", DEFAULT_EDGE_DROPOUT))
        ),
        "learning_rate": float(
            rank_cfg.get("learning_rate", base_rank_cfg.get("learning_rate", 0.001))
        ),
        "batch_size": int(rank_cfg.get("batch_size", base_rank_cfg.get("batch_size", 8192))),
        "max_epochs": int(rank_cfg.get("max_epochs", base_rank_cfg.get("max_epochs", 200))),
        "min_epochs": int(rank_cfg.get("min_epochs", base_rank_cfg.get("min_epochs", 20))),
        "patience": int(rank_cfg.get("patience", base_rank_cfg.get("patience", 30))),
        "negative_count": int(
            rank_cfg.get(
                "negative_count", base_rank_cfg.get("loss", {}).get("negative_count", 32)
            )
        ),
        "temperature": float(
            rank_cfg.get(
                "temperature", base_rank_cfg.get("loss", {}).get("temperature", 0.2)
            )
        ),
    }
    active_strategy, active_budget_k, active_ratio = resolve_active_retrieval(
        ret_cfg.get("active_retrieval")
    )
    base_fusion_ret_weight = resolve_fusion_ret_weight(cfg)

    param_grids = {
        spec["param_name"]: list(sens_cfg.get(spec["param_name"], spec["default_values"]))
        for spec in OFAT_PARAMETER_SPECS
    }
    base_param_values: dict[str, Any] = {
        "als_factors": ret_base["factors"],
        "als_alpha": ret_base["als_alpha"],
        "als_regularization": ret_base["als_regularization"],
        "gnn_embedding_dim": rank_base["embedding_dim"],
        "gnn_layers": rank_base["layers"],
        "gnn_learning_rate": rank_base["learning_rate"],
        "ensemble_alpha": ret_base["score_fusion_alpha"],
        "fusion_ret_weight": base_fusion_ret_weight,
    }

    resolved_device = _resolve_device(device)
    code_hash = sha256_code(Path(__file__).resolve().parent)
    input_hashes: dict[str, Any] = {
        "preprocessing_manifest.json": sha256_file(manifest_path),
        "train.csv": sha256_file(train_path),
        "validation.csv": sha256_file(val_path),
        "seed_configs": {
            str(s): {
                "retrieve": seed_contexts[s]["retrieve_config_sha256"],
                "rank": seed_contexts[s]["rank_config_sha256"],
            }
            for s in all_needed_seeds
        },
    }
    if resolved_graph_variant == "graph_ui_item_category":
        input_hashes["category_history.csv"] = sha256_file(cat_path)

    static_expected_fields = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "split_config": split_config,
        "phase": "sensitivity",
        "experiment_phase": "paper_final",
        "stage_version": SENSITIVITY_STAGE_VERSION,
        "evaluation_split": "validation",
        "graph_variant": resolved_graph_variant,
        "retrain_seeds": retrain_seeds,
        "weight_seeds": weight_seeds,
        "base_parameters": {
            "retrieve": ret_base,
            "rank": rank_base,
            "fusion_ret_weight": float(base_fusion_ret_weight),
            "active_retrieval": {
                "strategy": active_strategy,
                "budget_k": active_budget_k,
                "ratio": active_ratio,
            },
        },
        "param_grids": param_grids,
        "inputs": input_hashes,
    }
    signature_sha = hashlib.sha256(
        json.dumps(static_expected_fields, sort_keys=True).encode("utf-8")
    ).hexdigest()

    output_dir = split_dir / "sensitivity"
    if output_dir.exists():
        if not _verify_reusable_artifact_directory(
            output_dir,
            config_filename="model_config.json",
            stage="OFAT Sensitivity",
            expected_fields=static_expected_fields,
        ):
            raise RuntimeError("Sensitivity output unexpectedly disappeared")
        print(f"Reusing verified OFAT Sensitivity artifacts: {output_dir}")
        return output_dir

    # Checkpoint resume cache (in case an expensive retrain was interrupted mid-sweep)
    resume_cache_dir = split_dir / ".sensitivity_resume_cache"
    resume_cache_path = resume_cache_dir / f"{signature_sha[:16]}.csv"
    resume_cache_dir.mkdir(parents=True, exist_ok=True)
    completed_keys: set[tuple[str, str, int]] = set()
    rows: list[dict[str, Any]] = []
    if resume_cache_path.is_file():
        cached_df = pd.read_csv(resume_cache_path)
        if not cached_df.empty:
            for row in cached_df.to_dict(orient="records"):
                rows.append(row)
                completed_keys.add(
                    (str(row["param_name"]), str(row["param_value"]), int(row["seed"]))
                )
            print(f"Resumed {len(completed_keys)} cached OFAT runs from {resume_cache_path}")

    progress = ProgressReporter(total_steps=len(OFAT_PARAMETER_SPECS) + 2)
    overall_started = time.perf_counter()
    noop_progress = _NoOpProgress()

    with progress.task("Precompute Validation base caches for OFAT sensitivity"):
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        cat_df = (
            pd.read_csv(cat_path)
            if resolved_graph_variant == "graph_ui_item_category"
            else None
        )
        truth = _positive_truth(val_df, "validation.csv")
        evaluation_users = sorted(truth)
        warm_user_set = set(map(int, train_df["user_id"].unique()))
        warm_users = [uid for uid in evaluation_users if uid in warm_user_set]
        catalog_size = len(seed_contexts[all_needed_seeds[0]]["item_ids"])

        precomputed_per_seed: dict[int, dict[str, Any]] = {}
        for seed in all_needed_seeds:
            ctx = seed_contexts[seed]
            base_scopes, base_cand_recall = _evaluate_candidates_on_validation(
                candidates_df=ctx["active_candidates"],
                truth=truth,
                evaluation_users=evaluation_users,
                warm_users=warm_users,
                user_catalog=ctx["user_ids"],
                item_catalog=ctx["item_ids"],
                gnn_user_emb=ctx["gnn_user_emb"],
                gnn_item_emb=ctx["gnn_item_emb"],
                catalog_size=catalog_size,
                fusion_ret_weight=base_fusion_ret_weight,
                ensemble_alpha=ret_base["score_fusion_alpha"],
            )
            precomputed_per_seed[seed] = {
                "warm_users": warm_users,
                "base_scopes": base_scopes,
                "base_cand_recall": base_cand_recall,
            }

        base_training_data = (
            _build_training_data(train_df, als_alpha=ret_base["als_alpha"])
            if retrain_seeds
            else None
        )
        base_graph = (
            _build_training_graph(
                train_df,
                category_history=cat_df,
                graph_variant=resolved_graph_variant,
            )
            if retrain_seeds
            else None
        )

    def _append_metric_rows(
        *,
        spec: Mapping[str, Any],
        val_order: int,
        param_value: Any,
        seed: int,
        scopes_metrics: Mapping[str, Mapping[int, Mapping[str, float]]],
        runtime_seconds: float,
        used_base_cache: bool,
    ) -> list[dict[str, Any]]:
        base_val = base_param_values[spec["param_name"]]
        is_base = _values_equal(param_value, base_val, spec["value_type"])
        val_str = _format_param_value(param_value, spec["value_type"])
        batch_rows: list[dict[str, Any]] = []
        for scope_name, by_k in scopes_metrics.items():
            for cutoff in K_VALUES:
                m = by_k[cutoff]
                payload: dict[str, Any] = {
                    "dataset": "retailrocket",
                    "run_id": run_id,
                    "split_config": split_config,
                    "evaluation_split": "validation",
                    "panel_order": int(spec["panel_order"]),
                    "param_group": spec["group"],
                    "param_name": spec["param_name"],
                    "param_label": spec["display_label"],
                    "value_order": int(val_order),
                    "param_value": val_str,
                    "is_base_value": bool(is_base),
                    "seed": int(seed),
                    "scope": scope_name,
                    "k": int(cutoff),
                    "used_base_cache": bool(used_base_cache),
                    "runtime_seconds": float(runtime_seconds),
                    "candidate_recall": float(m["candidate_recall"]),
                    "coverage": float(m["coverage"]),
                }
                for metric_name in RANKING_METRICS:
                    payload[metric_name] = float(m[metric_name])
                batch_rows.append(payload)
        rows.extend(batch_rows)
        return batch_rows

    for spec in OFAT_PARAMETER_SPECS:
        pname = spec["param_name"]
        values = param_grids[pname]
        base_val = base_param_values[pname]
        target_seeds = weight_seeds if pname in WEIGHT_SWEEP_PARAMS else retrain_seeds

        with progress.task(f"OFAT sweep: {spec['display_label']} ({len(values)} values)"):
            for v_idx, raw_val in enumerate(values, start=1):
                is_base = _values_equal(raw_val, base_val, spec["value_type"])
                val_key = _format_param_value(raw_val, spec["value_type"])
                for seed in target_seeds:
                    if (pname, val_key, int(seed)) in completed_keys:
                        progress.detail(
                            f"{pname}={val_key} (seed={seed}): resumed from cache"
                        )
                        continue
                    ctx = seed_contexts[seed]
                    warm_list = precomputed_per_seed[seed]["warm_users"]
                    started = time.perf_counter()

                    if is_base:
                        scopes_metrics = precomputed_per_seed[seed]["base_scopes"]
                        used_cache = True

                    elif pname == "fusion_ret_weight":
                        scopes_metrics, _ = _evaluate_candidates_on_validation(
                            candidates_df=ctx["active_candidates"],
                            truth=truth,
                            evaluation_users=evaluation_users,
                            warm_users=warm_list,
                            user_catalog=ctx["user_ids"],
                            item_catalog=ctx["item_ids"],
                            gnn_user_emb=ctx["gnn_user_emb"],
                            gnn_item_emb=ctx["gnn_item_emb"],
                            catalog_size=catalog_size,
                            fusion_ret_weight=float(raw_val),
                            ensemble_alpha=ret_base["score_fusion_alpha"],
                        )
                        used_cache = False

                    elif pname == "ensemble_alpha":
                        cand_df = _build_active_pool_df_from_factors(
                            warm_users=warm_list,
                            user_catalog=ctx["user_ids"],
                            item_catalog=ctx["item_ids"],
                            als_user_emb=ctx["als_user_emb"],
                            als_item_emb=ctx["als_item_emb"],
                            bpr_user_emb=ctx["bpr_user_emb"],
                            bpr_item_emb=ctx["bpr_item_emb"],
                            strategy_name=active_strategy,
                            budget_k=active_budget_k,
                            ratio_label=active_ratio,
                            score_fusion_alpha=float(raw_val),
                        )
                        scopes_metrics, _ = _evaluate_candidates_on_validation(
                            candidates_df=cand_df,
                            truth=truth,
                            evaluation_users=evaluation_users,
                            warm_users=warm_list,
                            user_catalog=ctx["user_ids"],
                            item_catalog=ctx["item_ids"],
                            gnn_user_emb=ctx["gnn_user_emb"],
                            gnn_item_emb=ctx["gnn_item_emb"],
                            catalog_size=catalog_size,
                            fusion_ret_weight=base_fusion_ret_weight,
                            ensemble_alpha=float(raw_val),
                        )
                        used_cache = False

                    elif pname in {"als_factors", "als_alpha", "als_regularization"}:
                        data = (
                            _build_training_data(train_df, als_alpha=float(raw_val))
                            if pname == "als_alpha"
                            else base_training_data
                        )
                        assert data is not None
                        als_u, als_i, _, _ = _fit_als(
                            data,
                            truth,
                            seed=seed,
                            factors=int(raw_val) if pname == "als_factors" else ret_base["factors"],
                            iterations=ret_base["als_iterations"],
                            regularization=(
                                float(raw_val)
                                if pname == "als_regularization"
                                else ret_base["als_regularization"]
                            ),
                            progress=noop_progress,
                            device=resolved_device,
                        )
                        cand_df = _build_active_pool_df_from_factors(
                            warm_users=warm_list,
                            user_catalog=data.user_ids,
                            item_catalog=data.item_ids,
                            als_user_emb=als_u,
                            als_item_emb=als_i,
                            bpr_user_emb=ctx["bpr_user_emb"],
                            bpr_item_emb=ctx["bpr_item_emb"],
                            strategy_name=active_strategy,
                            budget_k=active_budget_k,
                            ratio_label=active_ratio,
                            score_fusion_alpha=ret_base["score_fusion_alpha"],
                        )
                        scopes_metrics, _ = _evaluate_candidates_on_validation(
                            candidates_df=cand_df,
                            truth=truth,
                            evaluation_users=evaluation_users,
                            warm_users=warm_list,
                            user_catalog=data.user_ids,
                            item_catalog=data.item_ids,
                            gnn_user_emb=ctx["gnn_user_emb"],
                            gnn_item_emb=ctx["gnn_item_emb"],
                            catalog_size=catalog_size,
                            fusion_ret_weight=base_fusion_ret_weight,
                            ensemble_alpha=ret_base["score_fusion_alpha"],
                        )
                        used_cache = False

                    else:
                        assert base_graph is not None
                        emb_dim = (
                            int(raw_val)
                            if pname == "gnn_embedding_dim"
                            else rank_base["embedding_dim"]
                        )
                        n_layers = (
                            int(raw_val) if pname == "gnn_layers" else rank_base["layers"]
                        )
                        gnn_lr = (
                            float(raw_val)
                            if pname == "gnn_learning_rate"
                            else rank_base["learning_rate"]
                        )
                        embeddings, _, _, _ = _fit_ranker(
                            base_graph,
                            ctx["active_candidates"],
                            truth,
                            seed=seed,
                            embedding_dim=emb_dim,
                            layers=n_layers,
                            edge_dropout=rank_base["edge_dropout"],
                            learning_rate=gnn_lr,
                            batch_size=rank_base["batch_size"],
                            max_epochs=rank_base["max_epochs"],
                            min_epochs=rank_base["min_epochs"],
                            patience=rank_base["patience"],
                            negative_count=rank_base["negative_count"],
                            temperature=rank_base["temperature"],
                            fusion_ret_weight=base_fusion_ret_weight,
                            ensemble_alpha=ret_base["score_fusion_alpha"],
                            device=resolved_device,
                            progress=noop_progress,
                        )
                        u_cnt = len(base_graph.user_ids)
                        i_cnt = len(base_graph.item_ids)
                        gnn_u = embeddings[:u_cnt]
                        gnn_i = embeddings[u_cnt : u_cnt + i_cnt]
                        scopes_metrics, _ = _evaluate_candidates_on_validation(
                            candidates_df=ctx["active_candidates"],
                            truth=truth,
                            evaluation_users=evaluation_users,
                            warm_users=warm_list,
                            user_catalog=base_graph.user_ids,
                            item_catalog=base_graph.item_ids,
                            gnn_user_emb=gnn_u,
                            gnn_item_emb=gnn_i,
                            catalog_size=catalog_size,
                            fusion_ret_weight=base_fusion_ret_weight,
                            ensemble_alpha=ret_base["score_fusion_alpha"],
                        )
                        used_cache = False

                    elapsed = time.perf_counter() - started
                    progress.detail(
                        f"{pname}={val_key} (seed={seed}, cached={used_cache}): "
                        f"warm Val NDCG@50={scopes_metrics['warm_users'][50]['ndcg']:.6f}, "
                        f"Recall@50={scopes_metrics['warm_users'][50]['recall']:.6f} "
                        f"({elapsed:.1f}s)"
                    )
                    new_rows = _append_metric_rows(
                        spec=spec,
                        val_order=v_idx,
                        param_value=raw_val,
                        seed=seed,
                        scopes_metrics=scopes_metrics,
                        runtime_seconds=elapsed,
                        used_base_cache=used_cache,
                    )
                    pd.DataFrame(new_rows).to_csv(
                        resume_cache_path,
                        mode="a",
                        header=not resume_cache_path.exists(),
                        index=False,
                        lineterminator="\n",
                        float_format="%.9g",
                    )
                    completed_keys.add((pname, val_key, int(seed)))

    ofat_df = (
        pd.DataFrame(rows)
        .sort_values(["panel_order", "value_order", "seed", "scope", "k"], kind="stable")
        .reset_index(drop=True)
    )

    best_summary_rows: list[dict[str, Any]] = []
    tuned_cfg = deepcopy(cfg)
    tuned_cfg.setdefault("retrieve", {})
    tuned_cfg.setdefault("rank", {})
    tuned_cfg.setdefault("fusion", {})
    for spec in OFAT_PARAMETER_SPECS:
        pname = spec["param_name"]
        sub = ofat_df.loc[
            (ofat_df["param_name"] == pname)
            & (ofat_df["scope"] == "warm_users")
            & (ofat_df["k"] == 50)
        ]
        agg = (
            sub.groupby(["value_order", "param_value", "is_base_value"], sort=True)
            .agg(
                seed_count=("seed", "nunique"),
                ndcg_at_50_mean=("ndcg", "mean"),
                ndcg_at_50_std=("ndcg", "std"),
                recall_at_50_mean=("recall", "mean"),
                recall_at_50_std=("recall", "std"),
                coverage_at_50_mean=("coverage", "mean"),
            )
            .reset_index()
        )
        agg["ndcg_at_50_std"] = agg["ndcg_at_50_std"].fillna(0.0)
        agg["recall_at_50_std"] = agg["recall_at_50_std"].fillna(0.0)
        base_row = agg.loc[agg["is_base_value"]]
        base_ndcg = (
            float(base_row["ndcg_at_50_mean"].iloc[0])
            if not base_row.empty
            else float(agg["ndcg_at_50_mean"].iloc[0])
        )
        agg = agg.sort_values(
            ["ndcg_at_50_mean", "is_base_value", "value_order"],
            ascending=[False, False, True],
            kind="stable",
        )
        best_row = agg.iloc[0]
        best_val_str = str(best_row["param_value"])
        typed_best = (
            int(float(best_val_str))
            if spec["value_type"] == "int"
            else float(best_val_str)
        )
        tuned_cfg[spec["config_section"]][spec["config_key"]] = typed_best
        best_ndcg = float(best_row["ndcg_at_50_mean"])
        best_summary_rows.append(
            {
                "panel_order": int(spec["panel_order"]),
                "param_group": spec["group"],
                "param_name": pname,
                "param_label": spec["display_label"],
                "base_value": _format_param_value(
                    base_param_values[pname], spec["value_type"]
                ),
                "selected_best_value": best_val_str,
                "changed_from_base": not bool(best_row["is_base_value"]),
                "seed_count": int(best_row["seed_count"]),
                "base_val_ndcg_at_50": base_ndcg,
                "best_val_ndcg_at_50": best_ndcg,
                "delta_ndcg_at_50": best_ndcg - base_ndcg,
                "best_val_recall_at_50": float(best_row["recall_at_50_mean"]),
                "best_val_coverage_at_50": float(best_row["coverage_at_50_mean"]),
            }
        )

    best_summary_df = pd.DataFrame(best_summary_rows)
    best_lookup = {
        str(r["param_name"]): str(r["selected_best_value"])
        for _, r in best_summary_df.iterrows()
    }
    ofat_df["is_selected_best"] = [
        str(row["param_value"]) == best_lookup.get(str(row["param_name"]), "")
        for _, row in ofat_df.iterrows()
    ]
    summary_df = _summarize_ofat_metrics(ofat_df)

    with progress.task("Write OFAT sensitivity CSV outputs & tuned_pipeline_config.json"):
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(
            tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
        )
        try:
            for filename, frame in (
                ("ofat_sensitivity_metrics.csv", ofat_df),
                ("ofat_sensitivity_summary.csv", summary_df),
                ("ofat_best_summary.csv", best_summary_df),
            ):
                frame.to_csv(
                    temp_dir / filename,
                    index=False,
                    lineterminator="\n",
                    float_format="%.9g",
                )
            (temp_dir / "tuned_pipeline_config.json").write_text(
                json.dumps(tuned_cfg, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            artifacts = {
                path.name: sha256_file(path)
                for path in sorted(temp_dir.iterdir())
                if path.is_file()
            }
            config = {
                **static_expected_fields,
                "cutoffs": list(K_VALUES),
                "selection_rule": {
                    "selection_split": "validation",
                    "selection_metric": "warm_users_ndcg_at_50",
                    "test_used_for_selection": False,
                    "no_refit_on_validation": True,
                },
                "environment": _sensitivity_env(resolved_device),
                "timing_seconds": {"total_seconds": time.perf_counter() - overall_started},
                "code_sha256": code_hash,
                "artifacts": artifacts,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            config_canonical = json.dumps(
                config, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
            config["experiment_config_sha256"] = hashlib.sha256(
                config_canonical
            ).hexdigest()
            (temp_dir / "model_config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            _publish_run_directory(temp_dir, output_dir, progress)
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    return output_dir
