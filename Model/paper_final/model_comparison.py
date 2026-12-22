"""Validation-only model comparison, retrieval-budget diagnostics, and fusion ablations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
        DEFAULT_ACTIVE_RETRIEVAL,
        RETRIEVAL_CONDITIONS,
        SCORE_FUSION_ALPHA,
        UserCandidatePool,
        allocate_budget,
        pool_retrieval_score,
        resolve_active_retrieval,
    )
    from .retrieve import POSITIVE_EVENTS, RETRIEVE_STAGE_VERSION
else:
    from candidate_analysis import (
        SOURCE_CANDIDATE_K,
        compute_all_retrieval_pools_for_users,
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
        DEFAULT_ACTIVE_RETRIEVAL,
        RETRIEVAL_CONDITIONS,
        SCORE_FUSION_ALPHA,
        UserCandidatePool,
        allocate_budget,
        pool_retrieval_score,
        resolve_active_retrieval,
    )
    from retrieve import POSITIVE_EVENTS, RETRIEVE_STAGE_VERSION


MODEL_COMPARISON_STAGE_VERSION = 3
K_VALUES = (5, 10, 20, *range(30, 201, 10))
MAX_K = max(K_VALUES)
PROTOCOLS = ("all_catalog", "shared_candidate")
MODEL_NAMES = ("ALS", "BPR", "LightGCN", "ALS+BPR", "Hybrid")
RANKING_METRICS = ("ndcg", "recall", "precision", "hit_ratio", "mrr", "map")
METRIC_COLUMNS = (*RANKING_METRICS, "coverage", "candidate_recall")
DEFAULT_ALS_BPR_WEIGHTS = (0.5, 0.5)

_DISCOUNTS = 1.0 / np.log2(np.arange(2, MAX_K + 2, dtype=np.float64))
_IDEAL_DCG_CUMSUM = np.concatenate(([0.0], np.cumsum(_DISCOUNTS)))

RETRIEVE_EMBEDDINGS = {
    "ALS": ("als_user_embeddings.csv", "als_item_embeddings.csv"),
    "BPR": ("bpr_user_embeddings.csv", "bpr_item_embeddings.csv"),
}
RANK_REQUIRED_ARTIFACTS = (
    "user_embeddings.csv",
    "item_embeddings.csv",
    "candidate_scores_base.csv",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_declared_artifact(directory: Path, config: Mapping[str, Any], filename: str) -> Path:
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"declared artifact not found: {path}")
    expected_sha = config.get("artifacts", {}).get(filename)
    if expected_sha and sha256_file(path) != expected_sha:
        raise ValueError(f"artifact SHA-256 mismatch for {path}")
    return path


def _load_embeddings(path: Path, id_column: str, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    if id_column not in frame.columns:
        raise ValueError(f"{path} is missing ID column {id_column!r}")
    emb_cols = [col for col in frame.columns if col.startswith(prefix)]
    if not emb_cols:
        raise ValueError(f"{path} contains no embedding columns starting with {prefix!r}")
    ordered = frame.sort_values(id_column, kind="stable").reset_index(drop=True)
    ids = ordered[id_column].to_numpy(dtype=np.int64)
    if np.any(np.diff(ids) <= 0):
        raise ValueError(f"{path} IDs are not strictly increasing/unique")
    values = ordered[emb_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains non-finite embeddings")
    return ids, values


def _validate_pair_frame(frame: pd.DataFrame, source: str) -> None:
    required = {"user_id", "item_id", "als_score", "bpr_score"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing required columns: {sorted(missing)}")
    for column in ("user_id", "item_id"):
        values = frame[column].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{source} has invalid {column} values")
    if frame.duplicated(["user_id", "item_id"]).any():
        raise ValueError(f"{source} contains duplicate user-item pairs")


def _positive_truth(frame: pd.DataFrame, source: str = "split") -> dict[int, set[int]]:
    positives = frame.loc[frame["event_type"].isin(POSITIVE_EVENTS)]
    if positives.empty:
        raise ValueError(f"{source} contains no addtocart/transaction positives")
    return {
        int(user_id): set(map(int, group["item_id"].unique()))
        for user_id, group in positives.groupby("user_id", sort=True)
    }


def _normalized(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if not len(arr):
        return arr.copy()
    low = float(arr.min())
    span = float(arr.max() - low)
    if span <= 0.0:
        return np.zeros(len(arr), dtype=np.float64)
    return (arr - low) / span


def _rank_items(item_ids: np.ndarray, scores: np.ndarray, limit: int = MAX_K) -> np.ndarray:
    if len(item_ids) != len(scores):
        raise ValueError("item IDs and scores must have equal length")
    if not len(item_ids):
        return np.empty(0, dtype=np.int64)
    if not np.isfinite(scores).all():
        raise ValueError("ranking scores contain non-finite values")
    order = np.lexsort((item_ids, -np.asarray(scores, dtype=np.float64)))
    return item_ids[order[: min(limit, len(order))]].astype(np.int64)


def resolve_als_bpr_weights(
    fusion_config: Mapping[str, Any] | None = None,
    *,
    score_fusion_alpha: float | None = None,
) -> tuple[float, float]:
    """Return fixed (w_als, w_bpr) weights summing to 1.0."""
    if fusion_config is not None:
        block = fusion_config.get("als_bpr_weights", fusion_config)
        if isinstance(block, Mapping) and "w_als" in block and "w_bpr" in block:
            weights = (float(block["w_als"]), float(block["w_bpr"]))
            if any(w < 0.0 for w in weights) or not np.isclose(sum(weights), 1.0):
                raise ValueError(
                    f"ALS+BPR weights must be nonnegative and sum to 1.0, got {weights}"
                )
            return weights
    if score_fusion_alpha is not None:
        alpha = float(score_fusion_alpha)
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"score_fusion_alpha must be in [0, 1], got {alpha}")
        return (alpha, 1.0 - alpha)
    return DEFAULT_ALS_BPR_WEIGHTS


def compute_ranking_metrics_for_entity(
    ranked_items: np.ndarray,
    relevant: set[int] | frozenset[int],
    cutoffs: tuple[int, ...] = K_VALUES,
) -> dict[int, dict[str, float]]:
    """Compute user-level or event-query-level ranking metrics across cutoffs via cumsum."""
    if not relevant:
        raise ValueError("evaluation truth must contain at least one relevant item")
    count = len(ranked_items)
    if count == 0:
        return {
            cutoff: {metric: 0.0 for metric in RANKING_METRICS}
            for cutoff in cutoffs
        }

    hits = np.fromiter(
        (int(item_id) in relevant for item_id in ranked_items),
        dtype=np.float64,
        count=count,
    )
    cum_hits = np.cumsum(hits)
    cum_dcg = np.cumsum(hits * _DISCOUNTS[:count])
    has_hit = bool(cum_hits[-1] > 0.0)
    if has_hit:
        first_hit = int(np.flatnonzero(hits)[0])
        positions = np.arange(1, count + 1, dtype=np.float64)
        cum_prec_at_hits = np.cumsum((cum_hits * hits) / positions)
    else:
        first_hit = count + 1
        cum_prec_at_hits = np.zeros(count, dtype=np.float64)

    relevant_count = len(relevant)
    metrics_by_k: dict[int, dict[str, float]] = {}
    for cutoff in cutoffs:
        if cutoff < 1 or cutoff > MAX_K:
            raise ValueError(f"cutoff must be between 1 and {MAX_K}: {cutoff}")
        limit = min(cutoff, count)
        index = limit - 1
        hit_total = float(cum_hits[index])
        ideal_dcg = float(_IDEAL_DCG_CUMSUM[min(relevant_count, cutoff)])
        ndcg = float(cum_dcg[index] / ideal_dcg) if ideal_dcg > 0.0 else 0.0
        recall = hit_total / relevant_count
        precision = hit_total / cutoff
        hit_ratio = 1.0 if hit_total > 0.0 else 0.0
        mrr = 1.0 / (first_hit + 1) if first_hit < cutoff else 0.0
        map_score = (
            float(cum_prec_at_hits[index] / min(relevant_count, cutoff))
            if has_hit
            else 0.0
        )
        metrics_by_k[cutoff] = {
            "ndcg": ndcg,
            "recall": recall,
            "precision": precision,
            "hit_ratio": hit_ratio,
            "mrr": mrr,
            "map": map_score,
        }
    return metrics_by_k


def aggregate_entity_metrics(
    entity_metrics: Mapping[Any, Mapping[int, Mapping[str, float]]],
    top_items_by_entity: Mapping[Any, np.ndarray],
    scope_entity_ids: Sequence[Any],
    catalog_size: int,
    *,
    cutoffs: tuple[int, ...] = K_VALUES,
    candidate_recalls: Mapping[Any, float] | None = None,
) -> dict[int, dict[str, float]]:
    """Aggregate per-entity ranking metrics and catalog coverage over a scope."""
    entity_count = len(scope_entity_ids)
    aggregated: dict[int, dict[str, float]] = {}
    candidate_recall_mean = (
        float(np.mean([candidate_recalls[entity_id] for entity_id in scope_entity_ids]))
        if candidate_recalls is not None and entity_count
        else 0.0
    )
    for cutoff in cutoffs:
        totals = {metric: 0.0 for metric in RANKING_METRICS}
        covered_items: set[int] = set()
        for entity_id in scope_entity_ids:
            metrics = entity_metrics[entity_id][cutoff]
            for metric in RANKING_METRICS:
                totals[metric] += float(metrics[metric])
            covered_items.update(map(int, top_items_by_entity[entity_id][:cutoff]))
        row = {
            metric: totals[metric] / entity_count if entity_count else 0.0
            for metric in RANKING_METRICS
        }
        row["coverage"] = len(covered_items) / catalog_size if catalog_size > 0 else 0.0
        if candidate_recalls is not None:
            row["candidate_recall"] = candidate_recall_mean
        aggregated[cutoff] = row
    return aggregated


def evaluate_five_model_protocols(
    *,
    dataset: str,
    run_id: str,
    experiment_phase: str,
    split_config: str,
    evaluation_split: str,
    seed: int,
    truth: Mapping[int, set[int] | frozenset[int]],
    warm_user_set: set[int],
    user_catalog: np.ndarray,
    catalog_ids: np.ndarray,
    als_user_emb: np.ndarray,
    als_item_emb: np.ndarray,
    bpr_user_emb: np.ndarray,
    bpr_item_emb: np.ndarray,
    gnn_user_emb: np.ndarray,
    gnn_item_emb: np.ndarray,
    active_pools_by_user: Mapping[int, UserCandidatePool],
    graph_variant: str = DEFAULT_GRAPH_VARIANT,
    fusion_ret_weight: float = DEFAULT_FUSION_RET_WEIGHT,
    als_bpr_weights: tuple[float, float] = DEFAULT_ALS_BPR_WEIGHTS,
    score_fusion_alpha: float = SCORE_FUSION_ALPHA,
    experiment_config_sha256: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all 5 models under all_catalog & shared_candidate with 1:1 Ret+GNN fusion."""
    evaluation_users = sorted(map(int, truth))
    warm_users = [uid for uid in evaluation_users if uid in warm_user_set]
    scopes = {"all_users": evaluation_users, "warm_users": warm_users}
    catalog_size = len(catalog_ids)
    empty_arr = np.empty(0, dtype=np.int64)
    rankings: dict[str, dict[str, dict[int, np.ndarray]]] = {
        protocol: {
            model_name: {uid: empty_arr for uid in evaluation_users}
            for model_name in MODEL_NAMES
        }
        for protocol in PROTOCOLS
    }
    candidate_counts: dict[str, dict[int, int]] = {
        protocol: {uid: 0 for uid in evaluation_users} for protocol in PROTOCOLS
    }
    candidate_recalls: dict[str, dict[int, float]] = {
        protocol: {uid: 0.0 for uid in evaluation_users} for protocol in PROTOCOLS
    }
    active_cand_counts = {uid: 0 for uid in evaluation_users}
    active_cand_recalls = {uid: 0.0 for uid in evaluation_users}

    warm_arr = np.asarray(warm_users, dtype=np.int64)
    warm_indices = np.searchsorted(user_catalog, warm_arr)
    if len(warm_arr) and (
        (warm_indices >= len(user_catalog)).any()
        or not np.array_equal(user_catalog[warm_indices], warm_arr)
    ):
        raise ValueError("Warm evaluation users are missing from training user catalog")

    w_ret = float(fusion_ret_weight)
    w_gnn = 1.0 - w_ret
    w2_als, w2_bpr = als_bpr_weights
    cat_int_set = set(map(int, catalog_ids))

    for row, user_id in enumerate(warm_users):
        u_idx = int(warm_indices[row])
        relevant = truth[user_id]
        als_cat = als_item_emb @ als_user_emb[u_idx]
        bpr_cat = bpr_item_emb @ bpr_user_emb[u_idx]
        gnn_cat = gnn_item_emb @ gnn_user_emb[u_idx]

        # all_catalog protocol
        rankings["all_catalog"]["ALS"][user_id] = _rank_items(catalog_ids, als_cat, MAX_K)
        rankings["all_catalog"]["BPR"][user_id] = _rank_items(catalog_ids, bpr_cat, MAX_K)
        rankings["all_catalog"]["LightGCN"][user_id] = _rank_items(catalog_ids, gnn_cat, MAX_K)
        als_cat_n = _normalized(als_cat)
        bpr_cat_n = _normalized(bpr_cat)
        rankings["all_catalog"]["ALS+BPR"][user_id] = _rank_items(
            catalog_ids, w2_als * als_cat_n + w2_bpr * bpr_cat_n, MAX_K
        )
        candidate_counts["all_catalog"][user_id] = catalog_size
        candidate_recalls["all_catalog"][user_id] = (
            len(relevant.intersection(cat_int_set)) / len(relevant)
        )

        pool = active_pools_by_user.get(user_id)
        if pool is None or len(pool.item_ids) == 0:
            continue
        p_idx = pool.catalog_indices
        p_items = pool.item_ids
        p_als = pool.als_scores
        p_bpr = pool.bpr_scores
        p_gnn = gnn_cat[p_idx].astype(np.float64)

        p_als_n = _normalized(p_als)
        p_bpr_n = _normalized(p_bpr)
        p_ret_n = _normalized(pool_retrieval_score(pool, alpha=score_fusion_alpha))
        p_gnn_n = _normalized(p_gnn)

        # shared_candidate protocol
        rankings["shared_candidate"]["ALS"][user_id] = _rank_items(p_items, p_als, MAX_K)
        rankings["shared_candidate"]["BPR"][user_id] = _rank_items(p_items, p_bpr, MAX_K)
        rankings["shared_candidate"]["LightGCN"][user_id] = _rank_items(p_items, p_gnn, MAX_K)
        rankings["shared_candidate"]["ALS+BPR"][user_id] = _rank_items(
            p_items, w2_als * p_als_n + w2_bpr * p_bpr_n, MAX_K
        )
        hybrid_ranked = _rank_items(
            p_items, w_ret * p_ret_n + w_gnn * p_gnn_n, MAX_K
        )
        rankings["shared_candidate"]["Hybrid"][user_id] = hybrid_ranked
        rankings["all_catalog"]["Hybrid"][user_id] = hybrid_ranked

        c_count = len(p_items)
        c_recall = len(relevant.intersection(map(int, p_items))) / len(relevant)
        candidate_counts["shared_candidate"][user_id] = c_count
        candidate_recalls["shared_candidate"][user_id] = c_recall
        active_cand_counts[user_id] = c_count
        active_cand_recalls[user_id] = c_recall

    metric_rows: list[dict[str, Any]] = []
    per_user_rows: list[dict[str, Any]] = []

    for protocol in PROTOCOLS:
        for model_name in MODEL_NAMES:
            model_loss = LOSS_NAME if model_name in ("LightGCN", "Hybrid") else ""
            model_graph = graph_variant if model_name in ("LightGCN", "Hybrid") else ""
            if protocol == "all_catalog" and model_name != "Hybrid":
                c_counts = candidate_counts["all_catalog"]
                c_recalls = candidate_recalls["all_catalog"]
            else:
                c_counts = active_cand_counts
                c_recalls = active_cand_recalls

            per_entity = {
                uid: compute_ranking_metrics_for_entity(
                    rankings[protocol][model_name][uid], truth[uid]
                )
                for uid in evaluation_users
            }

            for scope, scope_users in scopes.items():
                agg = aggregate_entity_metrics(
                    per_entity,
                    rankings[protocol][model_name],
                    scope_users,
                    catalog_size,
                    cutoffs=K_VALUES,
                    candidate_recalls=c_recalls,
                )
                mean_cand = (
                    float(np.mean([c_counts[u] for u in scope_users]))
                    if scope_users
                    else 0.0
                )
                mean_pool = (
                    float(np.mean([active_cand_counts[u] for u in scope_users]))
                    if scope_users
                    else 0.0
                )
                for cutoff in K_VALUES:
                    vals = agg[cutoff]
                    metric_rows.append(
                        {
                            "dataset": dataset,
                            "run_id": run_id,
                            "experiment_phase": experiment_phase,
                            "split_config": split_config,
                            "evaluation_split": evaluation_split,
                            "seed": seed,
                            "comparison_protocol": protocol,
                            "model": model_name,
                            "loss": model_loss,
                            "graph_variant": model_graph,
                            "ablation": "",
                            "scope": scope,
                            "inventory_enabled": False,
                            "gamma": 1.0,
                            "k": cutoff,
                            "user_count": len(scope_users),
                            "ndcg": vals["ndcg"],
                            "recall": vals["recall"],
                            "precision": vals["precision"],
                            "hit_ratio": vals["hit_ratio"],
                            "mrr": vals["mrr"],
                            "map": vals["map"],
                            "coverage": vals["coverage"],
                            "candidate_recall": vals["candidate_recall"],
                            "mean_candidate_count": mean_cand,
                            "mean_active_candidate_count": mean_pool,
                            "experiment_config_sha256": experiment_config_sha256,
                        }
                    )

                for uid in scope_users:
                    m50 = per_entity[uid][50]
                    cov50 = (
                        len(set(map(int, rankings[protocol][model_name][uid][:50])))
                        / catalog_size
                        if catalog_size > 0
                        else 0.0
                    )
                    per_user_rows.append(
                        {
                            "dataset": dataset,
                            "run_id": run_id,
                            "experiment_phase": experiment_phase,
                            "split_config": split_config,
                            "evaluation_split": evaluation_split,
                            "seed": seed,
                            "comparison_protocol": protocol,
                            "model": model_name,
                            "loss": model_loss,
                            "graph_variant": model_graph,
                            "ablation": "",
                            "scope": scope,
                            "inventory_enabled": False,
                            "gamma": 1.0,
                            "k": 50,
                            "user_id": uid,
                            "is_warm_user": uid in warm_user_set,
                            "positive_count": len(truth[uid]),
                            "candidate_count": c_counts[uid],
                            "candidate_recall": c_recalls[uid],
                            "ndcg": m50["ndcg"],
                            "recall": m50["recall"],
                            "precision": m50["precision"],
                            "hit_ratio": m50["hit_ratio"],
                            "mrr": m50["mrr"],
                            "map": m50["map"],
                            "coverage": cov50,
                        }
                    )

    return pd.DataFrame.from_records(metric_rows), pd.DataFrame.from_records(per_user_rows)


def evaluate_retrieval_hybrid_ablation(
    *,
    dataset: str,
    run_id: str,
    split_config: str,
    evaluation_split: str,
    seed: int,
    truth: Mapping[int, set[int] | frozenset[int]],
    warm_user_set: set[int],
    user_catalog: np.ndarray,
    catalog_ids: np.ndarray,
    gnn_user_emb: np.ndarray,
    gnn_item_emb: np.ndarray,
    condition_pools: Mapping[tuple[str, str, int], Sequence[UserCandidatePool]],
    fusion_ret_weight: float = DEFAULT_FUSION_RET_WEIGHT,
    score_fusion_alpha: float = SCORE_FUSION_ALPHA,
    active_retrieval: tuple[str, str, int] = (
        str(DEFAULT_ACTIVE_RETRIEVAL["strategy"]),
        str(DEFAULT_ACTIVE_RETRIEVAL["ratio"]),
        int(DEFAULT_ACTIVE_RETRIEVAL["budget_k"]),
    ),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate the fixed-weight 1:1 Hybrid across supported retrieval conditions."""
    evaluation_users = sorted(map(int, truth))
    warm_users = [uid for uid in evaluation_users if uid in warm_user_set]
    scopes = {"all_users": evaluation_users, "warm_users": warm_users}
    catalog_size = len(catalog_ids)
    warm_arr = np.asarray(warm_users, dtype=np.int64)
    warm_user_index_lookup = {
        int(u): int(idx)
        for u, idx in zip(warm_arr, np.searchsorted(user_catalog, warm_arr))
    }

    gnn_full_by_user: dict[int, np.ndarray] = {
        uid: (gnn_item_emb @ gnn_user_emb[u_idx]).astype(np.float64)
        for uid, u_idx in warm_user_index_lookup.items()
    }

    w_ret = float(fusion_ret_weight)
    w_gnn = 1.0 - w_ret
    ablation_rows: list[dict[str, Any]] = []
    per_user_rows: list[dict[str, Any]] = []
    empty_arr = np.empty(0, dtype=np.int64)

    for strategy, ratio_label, budget_k in RETRIEVAL_CONDITIONS:
        cond = (strategy, ratio_label, budget_k)
        k_als, k_bpr = allocate_budget(budget_k, ratio_label)
        is_active = cond == active_retrieval
        pool_by_user = {int(p.user_id): p for p in condition_pools.get(cond, [])}

        ranked_by_user: dict[int, np.ndarray] = {}
        cand_counts: dict[int, int] = {}
        cand_recalls: dict[int, float] = {}
        per_entity: dict[int, dict[int, dict[str, float]]] = {}

        for uid in evaluation_users:
            rel = truth[uid]
            pool = pool_by_user.get(uid)
            if pool is None or len(pool.item_ids) == 0 or uid not in gnn_full_by_user:
                ranked_items = empty_arr
                c_count = 0
                c_recall = 0.0
            else:
                p_gnn = gnn_full_by_user[uid][pool.catalog_indices]
                p_ret = pool_retrieval_score(pool, alpha=score_fusion_alpha)
                fused = w_ret * _normalized(p_ret) + w_gnn * _normalized(p_gnn)
                ranked_items = _rank_items(pool.item_ids, fused, MAX_K)
                c_count = len(pool.item_ids)
                c_recall = len(rel.intersection(map(int, pool.item_ids))) / len(rel)

            ranked_by_user[uid] = ranked_items
            cand_counts[uid] = c_count
            cand_recalls[uid] = c_recall
            per_entity[uid] = compute_ranking_metrics_for_entity(ranked_items, rel)

            m50 = per_entity[uid][50]
            cov50 = (
                len(set(map(int, ranked_items[:50]))) / catalog_size
                if catalog_size > 0
                else 0.0
            )
            per_user_rows.append(
                {
                    "dataset": dataset,
                    "run_id": run_id,
                    "split_config": split_config,
                    "evaluation_split": evaluation_split,
                    "seed": seed,
                    "strategy": strategy,
                    "ratio_label": ratio_label,
                    "budget_k": budget_k,
                    "k_als": k_als,
                    "k_bpr": k_bpr,
                    "is_active_retrieval": bool(is_active),
                    "user_id": uid,
                    "is_warm_user": uid in warm_user_set,
                    "positive_count": len(rel),
                    "candidate_count": c_count,
                    "candidate_recall": c_recall,
                    "k": 50,
                    "ndcg": m50["ndcg"],
                    "recall": m50["recall"],
                    "precision": m50["precision"],
                    "hit_ratio": m50["hit_ratio"],
                    "mrr": m50["mrr"],
                    "map": m50["map"],
                    "coverage": cov50,
                }
            )

        for scope, scope_users in scopes.items():
            agg = aggregate_entity_metrics(
                per_entity,
                ranked_by_user,
                scope_users,
                catalog_size,
                cutoffs=K_VALUES,
                candidate_recalls=cand_recalls,
            )
            mean_cand = (
                float(np.mean([cand_counts[u] for u in scope_users]))
                if scope_users
                else 0.0
            )
            for cutoff in K_VALUES:
                vals = agg[cutoff]
                ablation_rows.append(
                    {
                        "dataset": dataset,
                        "run_id": run_id,
                        "split_config": split_config,
                        "evaluation_split": evaluation_split,
                        "seed": seed,
                        "strategy": strategy,
                        "ratio_label": ratio_label,
                        "budget_k": budget_k,
                        "k_als": k_als,
                        "k_bpr": k_bpr,
                        "is_active_retrieval": bool(is_active),
                        "scope": scope,
                        "k": cutoff,
                        "user_count": len(scope_users),
                        "mean_candidate_count": mean_cand,
                        "candidate_recall": vals["candidate_recall"],
                        "ndcg": vals["ndcg"],
                        "recall": vals["recall"],
                        "precision": vals["precision"],
                        "hit_ratio": vals["hit_ratio"],
                        "mrr": vals["mrr"],
                        "map": vals["map"],
                        "coverage": vals["coverage"],
                    }
                )

    return pd.DataFrame.from_records(ablation_rows), pd.DataFrame.from_records(per_user_rows)


def evaluate_fusion_component_ablation(
    *,
    dataset: str,
    run_id: str,
    split_config: str,
    evaluation_split: str,
    seed: int,
    truth: Mapping[int, set[int] | frozenset[int]],
    warm_user_set: set[int],
    user_catalog: np.ndarray,
    catalog_ids: np.ndarray,
    gnn_user_emb: np.ndarray,
    gnn_item_emb: np.ndarray,
    active_pools_by_user: Mapping[int, UserCandidatePool],
    fusion_ret_weight: float = DEFAULT_FUSION_RET_WEIGHT,
    score_fusion_alpha: float = SCORE_FUSION_ALPHA,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare Stage 4a fusion component ablations on the identical active candidate pool."""
    evaluation_users = sorted(map(int, truth))
    warm_users = [uid for uid in evaluation_users if uid in warm_user_set]
    scopes = {"all_users": evaluation_users, "warm_users": warm_users}
    catalog_size = len(catalog_ids)
    warm_arr = np.asarray(warm_users, dtype=np.int64)
    warm_u_idx = {
        int(u): int(idx)
        for u, idx in zip(warm_arr, np.searchsorted(user_catalog, warm_arr))
    }

    w_locked = float(fusion_ret_weight)
    fusion_specs: tuple[tuple[str, str, float], ...] = (
        ("lightgcn_only", "LightGCN Only (0.0, 1.0)", 0.0),
        ("als_bpr", "ALS+BPR Only (1.0, 0.0)", 1.0),
        ("ret_07_gnn_03", "Ret 0.7 + GNN 0.3", 0.7),
        (
            "hybrid_locked",
            f"Hybrid ({w_locked:g}:{1.0 - w_locked:g})",
            w_locked,
        ),
    )

    gnn_pool_cache: dict[int, np.ndarray] = {}
    ret_norm_cache: dict[int, np.ndarray] = {}
    cand_recalls: dict[int, float] = {}
    for uid in evaluation_users:
        rel = truth[uid]
        pool = active_pools_by_user.get(uid)
        if pool is None or len(pool.item_ids) == 0 or uid not in warm_u_idx:
            cand_recalls[uid] = 0.0
            continue
        cand_recalls[uid] = len(rel.intersection(map(int, pool.item_ids))) / len(rel)
        gnn_raw = gnn_item_emb[pool.catalog_indices] @ gnn_user_emb[warm_u_idx[uid]]
        ret_raw = pool_retrieval_score(pool, alpha=score_fusion_alpha)
        ret_norm_cache[uid] = _normalized(ret_raw)
        gnn_pool_cache[uid] = _normalized(gnn_raw)

    empty_arr = np.empty(0, dtype=np.int64)
    agg_rows: list[dict[str, Any]] = []
    per_user_rows: list[dict[str, Any]] = []

    for fusion_key, fusion_label, w_ret in fusion_specs:
        w_gnn = 1.0 - w_ret
        wa = score_fusion_alpha * w_ret
        wb = (1.0 - score_fusion_alpha) * w_ret
        ranked_by_user: dict[int, np.ndarray] = {}
        per_entity: dict[int, dict[int, dict[str, float]]] = {}
        for uid in evaluation_users:
            rel = truth[uid]
            pool = active_pools_by_user.get(uid)
            if pool is None or len(pool.item_ids) == 0 or uid not in gnn_pool_cache:
                ranked = empty_arr
            else:
                fused = w_ret * ret_norm_cache[uid] + w_gnn * gnn_pool_cache[uid]
                ranked = _rank_items(pool.item_ids, fused, MAX_K)
            ranked_by_user[uid] = ranked
            per_entity[uid] = compute_ranking_metrics_for_entity(ranked, rel)

            m50 = per_entity[uid][50]
            cov50 = (
                len(set(map(int, ranked[:50]))) / catalog_size if catalog_size > 0 else 0.0
            )
            per_user_rows.append(
                {
                    "dataset": dataset,
                    "run_id": run_id,
                    "split_config": split_config,
                    "evaluation_split": evaluation_split,
                    "seed": seed,
                    "fusion_variant": fusion_key,
                    "fusion_label": fusion_label,
                    "w_ret": float(w_ret),
                    "w_als": float(wa),
                    "w_bpr": float(wb),
                    "w_gnn": float(w_gnn),
                    "user_id": uid,
                    "is_warm_user": uid in warm_user_set,
                    "positive_count": len(rel),
                    "candidate_recall": cand_recalls[uid],
                    "k": 50,
                    "ndcg": m50["ndcg"],
                    "recall": m50["recall"],
                    "precision": m50["precision"],
                    "hit_ratio": m50["hit_ratio"],
                    "mrr": m50["mrr"],
                    "map": m50["map"],
                    "coverage": cov50,
                }
            )

        for scope, scope_users in scopes.items():
            agg = aggregate_entity_metrics(
                per_entity,
                ranked_by_user,
                scope_users,
                catalog_size,
                cutoffs=K_VALUES,
                candidate_recalls=cand_recalls,
            )
            for cutoff in K_VALUES:
                vals = agg[cutoff]
                agg_rows.append(
                    {
                        "dataset": dataset,
                        "run_id": run_id,
                        "split_config": split_config,
                        "evaluation_split": evaluation_split,
                        "seed": seed,
                        "fusion_variant": fusion_key,
                        "fusion_label": fusion_label,
                        "w_ret": float(w_ret),
                        "w_als": float(wa),
                        "w_bpr": float(wb),
                        "w_gnn": float(w_gnn),
                        "scope": scope,
                        "k": cutoff,
                        "user_count": len(scope_users),
                        "candidate_recall": vals["candidate_recall"],
                        "ndcg": vals["ndcg"],
                        "recall": vals["recall"],
                        "precision": vals["precision"],
                        "hit_ratio": vals["hit_ratio"],
                        "mrr": vals["mrr"],
                        "map": vals["map"],
                        "coverage": vals["coverage"],
                    }
                )

    return pd.DataFrame.from_records(agg_rows), pd.DataFrame.from_records(per_user_rows)


def _load_upstream_for_validation(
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

    manifest_path = run_dir / "manifest.json"
    retrieve_config_path = retrieve_dir / "model_config.json"
    rank_config_path = rank_dir / "model_config.json"
    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"

    for path in (
        manifest_path,
        retrieve_config_path,
        rank_config_path,
        train_path,
        validation_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"required Model comparison input not found: {path}")

    manifest = _read_json(manifest_path)
    retrieve_config = _read_json(retrieve_config_path)
    rank_config = _read_json(rank_config_path)

    if (
        manifest.get("dataset") != "retailrocket"
        or manifest.get("run_id") != run_id
        or manifest.get("stage_version", 1) != PREPROCESS_STAGE_VERSION
    ):
        raise ValueError("preprocessing manifest identity/version does not match")
    if (
        retrieve_config.get("dataset") != "retailrocket"
        or retrieve_config.get("run_id") != run_id
        or retrieve_config.get("split_config") != split_config
        or retrieve_config.get("seed") != seed
        or retrieve_config.get("stage_version", 1) != RETRIEVE_STAGE_VERSION
    ):
        raise ValueError("Retrieve config identity/version does not match")
    if (
        rank_config.get("dataset") != "retailrocket"
        or rank_config.get("run_id") != run_id
        or rank_config.get("split_config") != split_config
        or rank_config.get("seed") != seed
        or rank_config.get("loss") != LOSS_NAME
        or rank_config.get("graph_variant") != graph_variant
        or rank_config.get("stage_version", 1) != RANK_STAGE_VERSION
    ):
        raise ValueError("Rank config identity/version does not match")
    if rank_config.get("selection", {}).get("test_used_for_selection") is not False:
        raise ValueError("Rank checkpoint selection used test data")

    retrieve_inputs = retrieve_config.get("training_inputs", {}).get("sha256", {})
    if retrieve_inputs.get("preprocessing_manifest.json") != sha256_file(manifest_path):
        raise ValueError("preprocessing manifest hash differs from Retrieve config")
    for filename, path in (("train.csv", train_path), ("validation.csv", validation_path)):
        if retrieve_inputs.get(filename) != sha256_file(path):
            raise ValueError(f"{filename} hash differs from Retrieve config")

    required_retrieve_files = [
        "active_candidates.csv",
        *(filename for pair in RETRIEVE_EMBEDDINGS.values() for filename in pair),
    ]
    retrieve_files = {
        filename: _verify_declared_artifact(retrieve_dir, retrieve_config, filename)
        for filename in required_retrieve_files
    }
    rank_files = {
        filename: _verify_declared_artifact(rank_dir, rank_config, filename)
        for filename in RANK_REQUIRED_ARTIFACTS
    }

    active_candidates = pd.read_csv(retrieve_files["active_candidates.csv"])
    _validate_pair_frame(active_candidates, "active_candidates.csv")

    train = pd.read_csv(train_path, usecols=["user_id"])
    validation = pd.read_csv(validation_path, usecols=["user_id", "item_id", "event_type"])
    truth = _positive_truth(validation, "validation.csv")
    warm_user_set = set(map(int, train["user_id"].unique()))

    als_user_ids, als_user_emb = _load_embeddings(
        retrieve_files["als_user_embeddings.csv"], "user_id", "factor_"
    )
    als_item_ids, als_item_emb = _load_embeddings(
        retrieve_files["als_item_embeddings.csv"], "item_id", "factor_"
    )
    bpr_user_ids, bpr_user_emb = _load_embeddings(
        retrieve_files["bpr_user_embeddings.csv"], "user_id", "factor_"
    )
    bpr_item_ids, bpr_item_emb = _load_embeddings(
        retrieve_files["bpr_item_embeddings.csv"], "item_id", "factor_"
    )
    gnn_user_ids, gnn_user_emb = _load_embeddings(
        rank_files["user_embeddings.csv"], "user_id", "embedding_"
    )
    gnn_item_ids, gnn_item_emb = _load_embeddings(
        rank_files["item_embeddings.csv"], "item_id", "embedding_"
    )
    if not (
        np.array_equal(als_user_ids, bpr_user_ids)
        and np.array_equal(als_user_ids, gnn_user_ids)
    ):
        raise ValueError("ALS, BPR, and LightGCN user catalogs differ")
    if not (
        np.array_equal(als_item_ids, bpr_item_ids)
        and np.array_equal(als_item_ids, gnn_item_ids)
    ):
        raise ValueError("ALS, BPR, and LightGCN item catalogs differ")
    if not warm_user_set.issubset(set(map(int, als_user_ids))):
        raise ValueError("Embeddings are missing train users")

    return {
        "run_dir": run_dir,
        "split_dir": split_dir,
        "retrieve_dir": retrieve_dir,
        "rank_dir": rank_dir,
        "manifest_path": manifest_path,
        "retrieve_config_path": retrieve_config_path,
        "rank_config_path": rank_config_path,
        "train_path": train_path,
        "validation_path": validation_path,
        "retrieve_config": retrieve_config,
        "rank_config": rank_config,
        "truth": truth,
        "warm_user_set": warm_user_set,
        "user_catalog": als_user_ids,
        "catalog_ids": als_item_ids,
        "als_user_emb": als_user_emb,
        "als_item_emb": als_item_emb,
        "bpr_user_emb": bpr_user_emb,
        "bpr_item_emb": bpr_item_emb,
        "gnn_user_emb": gnn_user_emb,
        "gnn_item_emb": gnn_item_emb,
    }


def run_model_comparison(
    processed_root: Path | str,
    run_id: str,
    split_config: str = DEFAULT_SPLIT_CONFIG,
    seed: int = 42,
    graph_variant: str | None = None,
    active_retrieval_config: dict[str, Any] | None = None,
    fusion_config: dict[str, Any] | None = None,
    score_fusion_alpha: float = SCORE_FUSION_ALPHA,
) -> Path:
    """Compare model baselines, retrieval budgets, and Stage 4a fusion variants on validation.csv."""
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
    upstream = _load_upstream_for_validation(
        processed_root, run_id, split_config, seed, graph_variant=resolved_graph_variant
    )
    truth = upstream["truth"]
    evaluation_users = sorted(truth)
    warm_user_set = upstream["warm_user_set"]
    warm_users = [uid for uid in evaluation_users if uid in warm_user_set]
    if not warm_users:
        raise ValueError("validation has no positive warm users")

    retrieve_cfg = upstream["retrieve_config"]
    rank_cfg = upstream["rank_config"]
    input_hashes = {
        "train.csv": sha256_file(upstream["train_path"]),
        "validation.csv": sha256_file(upstream["validation_path"]),
        "preprocessing_manifest.json": sha256_file(upstream["manifest_path"]),
        "retrieve_model_config.json": sha256_file(upstream["retrieve_config_path"]),
        "rank_model_config.json": sha256_file(upstream["rank_config_path"]),
        "retrieve_artifacts": {
            filename: retrieve_cfg["artifacts"][filename]
            for filename in (
                "active_candidates.csv",
                *(filename for pair in RETRIEVE_EMBEDDINGS.values() for filename in pair),
            )
        },
        "rank_artifacts": {
            filename: rank_cfg["artifacts"][filename]
            for filename in RANK_REQUIRED_ARTIFACTS
        },
    }

    output_dir = upstream["split_dir"] / "model_comparison" / f"seed_{seed}"
    code_hash = sha256_code(Path(__file__).resolve().parent)
    static_expected_fields = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "split_config": split_config,
        "seed": seed,
        "phase": "model_comparison",
        "experiment_phase": "paper_final",
        "stage_version": MODEL_COMPARISON_STAGE_VERSION,
        "evaluation_split": "validation",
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
        "inputs": input_hashes,
    }
    if output_dir.exists():
        if not _verify_reusable_artifact_directory(
            output_dir,
            config_filename="model_config.json",
            stage="Model comparison",
            expected_fields=static_expected_fields,
        ):
            raise RuntimeError("Model comparison output unexpectedly disappeared")
        print(f"Reusing verified Model comparison artifacts: {output_dir}")
        return output_dir

    progress = ProgressReporter(total_steps=4)
    started = time.perf_counter()

    with progress.task("Build validation retrieval candidate pools"):
        warm_user_ids = np.asarray(warm_users, dtype=np.int64)
        warm_user_indices = np.searchsorted(upstream["user_catalog"], warm_user_ids)
        pool_bundle = compute_all_retrieval_pools_for_users(
            warm_user_ids=warm_user_ids,
            warm_user_indices=warm_user_indices,
            item_ids=upstream["catalog_ids"],
            als_user_factors=upstream["als_user_emb"],
            als_item_factors=upstream["als_item_emb"],
            bpr_user_factors=upstream["bpr_user_emb"],
            bpr_item_factors=upstream["bpr_item_emb"],
            source_k=SOURCE_CANDIDATE_K,
            score_fusion_alpha=score_fusion_alpha,
        )
        cond_pools = pool_bundle["condition_pools"]
        active_pools_by_user = {
            int(pool.user_id): pool for pool in cond_pools[active_tuple]
        }

    run_config = {
        **static_expected_fields,
        "selection": {
            "selected_loss": LOSS_NAME,
            "selected_graph_variant": resolved_graph_variant,
            "no_refit_on_validation": True,
            "test_used_for_selection": False,
        },
        "code_sha256": code_hash,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    experiment_config_sha256 = hashlib.sha256(
        json.dumps(run_config, sort_keys=True).encode("utf-8")
    ).hexdigest()

    with progress.task("Evaluate 5 models under All-Catalog & Shared-Candidate protocols"):
        metrics_df, per_user_df = evaluate_five_model_protocols(
            dataset="retailrocket",
            run_id=run_id,
            experiment_phase="paper_final",
            split_config=split_config,
            evaluation_split="validation",
            seed=seed,
            truth=truth,
            warm_user_set=warm_user_set,
            user_catalog=upstream["user_catalog"],
            catalog_ids=upstream["catalog_ids"],
            als_user_emb=upstream["als_user_emb"],
            als_item_emb=upstream["als_item_emb"],
            bpr_user_emb=upstream["bpr_user_emb"],
            bpr_item_emb=upstream["bpr_item_emb"],
            gnn_user_emb=upstream["gnn_user_emb"],
            gnn_item_emb=upstream["gnn_item_emb"],
            active_pools_by_user=active_pools_by_user,
            graph_variant=resolved_graph_variant,
            fusion_ret_weight=fusion_ret_weight,
            als_bpr_weights=als_bpr_weights,
            score_fusion_alpha=score_fusion_alpha,
            experiment_config_sha256=experiment_config_sha256,
        )

    with progress.task("Evaluate retrieval conditions & Stage 4a fusion components"):
        ret_ablation_df, ret_per_user_df = evaluate_retrieval_hybrid_ablation(
            dataset="retailrocket",
            run_id=run_id,
            split_config=split_config,
            evaluation_split="validation",
            seed=seed,
            truth=truth,
            warm_user_set=warm_user_set,
            user_catalog=upstream["user_catalog"],
            catalog_ids=upstream["catalog_ids"],
            gnn_user_emb=upstream["gnn_user_emb"],
            gnn_item_emb=upstream["gnn_item_emb"],
            condition_pools=cond_pools,
            fusion_ret_weight=fusion_ret_weight,
            score_fusion_alpha=score_fusion_alpha,
            active_retrieval=active_tuple,
        )
        fusion_ablation_df, fusion_per_user_df = evaluate_fusion_component_ablation(
            dataset="retailrocket",
            run_id=run_id,
            split_config=split_config,
            evaluation_split="validation",
            seed=seed,
            truth=truth,
            warm_user_set=warm_user_set,
            user_catalog=upstream["user_catalog"],
            catalog_ids=upstream["catalog_ids"],
            gnn_user_emb=upstream["gnn_user_emb"],
            gnn_item_emb=upstream["gnn_item_emb"],
            active_pools_by_user=active_pools_by_user,
            fusion_ret_weight=fusion_ret_weight,
            score_fusion_alpha=score_fusion_alpha,
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_path = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
    )
    try:
        with progress.task("Write model comparison CSV outputs & verified manifest"):
            metrics_df.to_csv(temp_path / "metrics.csv", index=False, lineterminator="\n")
            per_user_df.to_csv(
                temp_path / "per_user_metrics_at_50.csv", index=False, lineterminator="\n"
            )
            ret_ablation_df.to_csv(
                temp_path / "retrieval_hybrid_ablation.csv", index=False, lineterminator="\n"
            )
            ret_per_user_df.to_csv(
                temp_path / "retrieval_hybrid_per_user_at_50.csv",
                index=False,
                lineterminator="\n",
            )
            fusion_ablation_df.to_csv(
                temp_path / "fusion_component_ablation.csv", index=False, lineterminator="\n"
            )
            fusion_per_user_df.to_csv(
                temp_path / "fusion_component_per_user_at_50.csv",
                index=False,
                lineterminator="\n",
            )

            artifact_paths = sorted(path for path in temp_path.rglob("*") if path.is_file())
            artifact_hashes = {path.name: sha256_file(path) for path in artifact_paths}
            final_config = {
                **run_config,
                "experiment_config_sha256": experiment_config_sha256,
                "timing_seconds": {"total_seconds": time.perf_counter() - started},
                "artifacts": artifact_hashes,
            }
            (temp_path / "model_config.json").write_text(
                json.dumps(final_config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            _publish_run_directory(temp_path, output_dir)
    finally:
        if temp_path.exists():
            shutil.rmtree(temp_path, ignore_errors=True)

    print(
        f"Model comparison seed={seed} ({resolved_graph_variant}) finished in "
        f"{time.perf_counter() - started:.1f}s -> {output_dir}"
    )
    return output_dir
