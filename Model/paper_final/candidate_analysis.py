"""Candidate generation and retrieval metrics for ScoreFusion and single-source controls."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from .retrieval_strategies import (
        BUDGET_K_VALUES,
        DEFAULT_ACTIVE_RETRIEVAL,
        RETRIEVAL_CONDITIONS,
        SCORE_FUSION_ALPHA,
        ScoreFusionRetrievalStrategy,
        SingleSourceRetrievalStrategy,
        UserCandidatePool,
        allocate_budget,
        top_k_catalog_indices,
        write_candidate_pool_csv,
    )
else:
    from retrieval_strategies import (
        BUDGET_K_VALUES,
        DEFAULT_ACTIVE_RETRIEVAL,
        RETRIEVAL_CONDITIONS,
        SCORE_FUSION_ALPHA,
        ScoreFusionRetrievalStrategy,
        SingleSourceRetrievalStrategy,
        UserCandidatePool,
        allocate_budget,
        top_k_catalog_indices,
        write_candidate_pool_csv,
    )


CANDIDATE_K_VALUES = BUDGET_K_VALUES
DEFAULT_CANDIDATE_K = 500
SOURCE_CANDIDATE_K = max(CANDIDATE_K_VALUES)  # 2000


def rank_factor_candidates(
    user_ids: np.ndarray,
    user_indices: np.ndarray,
    user_factors: np.ndarray,
    item_ids: np.ndarray,
    item_factors: np.ndarray,
    k: int,
    batch_size: int = 128,
    on_batch: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic per-user Top-K catalog indices and scores."""
    if k < 1:
        raise ValueError("candidate K must be at least 1")
    if batch_size < 1:
        raise ValueError("candidate scoring batch_size must be at least 1")
    if len(user_ids) != len(user_indices):
        raise ValueError("user_ids and user_indices must have equal length")
    if user_factors.ndim != 2 or item_factors.ndim != 2:
        raise ValueError("user and item factors must be two-dimensional")
    if user_factors.shape[1] != item_factors.shape[1]:
        raise ValueError("user and item factor dimensions must match")
    if len(item_ids) != len(item_factors) or len(item_ids) == 0:
        raise ValueError("item_ids must match a non-empty item factor matrix")
    if len(user_indices) and (
        user_indices.min() < 0 or user_indices.max() >= len(user_factors)
    ):
        raise ValueError("user index is outside the factor matrix")

    top_k = min(int(k), len(item_ids))
    ranked_indices = np.empty((len(user_ids), top_k), dtype=np.int32)
    ranked_scores = np.empty((len(user_ids), top_k), dtype=np.float32)
    total_batches = max(1, (len(user_ids) + batch_size - 1) // batch_size)
    for batch_number, start in enumerate(range(0, len(user_ids), batch_size), start=1):
        end = min(start + batch_size, len(user_ids))
        scores = user_factors[user_indices[start:end]] @ item_factors.T
        if not np.isfinite(scores).all():
            raise ValueError("non-finite scores encountered while generating candidates")
        for offset, row_scores in enumerate(scores):
            selected = top_k_catalog_indices(row_scores, item_ids, top_k)
            row = start + offset
            ranked_indices[row] = selected
            ranked_scores[row] = row_scores[selected].astype(np.float32)
        if on_batch is not None:
            on_batch(batch_number, total_batches)
    return ranked_indices, ranked_scores


def validation_recall_at_k(
    candidate_indices: np.ndarray,
    item_ids: np.ndarray,
    validation_truth: Mapping[int, set[int]],
    warm_user_ids: np.ndarray,
    k: int,
) -> float:
    """Macro Candidate Recall, with cold validation users contributing zero."""
    if not validation_truth:
        return 0.0
    warm_row = {int(user_id): row for row, user_id in enumerate(warm_user_ids)}
    count = min(int(k), candidate_indices.shape[1]) if len(candidate_indices) else 0
    recall_sum = 0.0
    for user_id, relevant in validation_truth.items():
        row = warm_row.get(int(user_id))
        if row is None or count == 0:
            continue
        predicted = set(map(int, item_ids[candidate_indices[row, :count]]))
        recall_sum += len(predicted.intersection(relevant)) / len(relevant)
    return recall_sum / len(validation_truth)


def _write_source_candidates(
    path: Path,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    candidate_indices: np.ndarray,
    candidate_scores: np.ndarray,
    chunk_users: int = 2048,
) -> None:
    first_chunk = True
    ranks = np.arange(1, candidate_indices.shape[1] + 1, dtype=np.int32)
    for start in range(0, len(user_ids), chunk_users):
        end = min(start + chunk_users, len(user_ids))
        indices = candidate_indices[start:end]
        frame = pd.DataFrame(
            {
                "user_id": np.repeat(user_ids[start:end], indices.shape[1]),
                "item_id": item_ids[indices].reshape(-1),
                "rank": np.tile(ranks, end - start),
                "score": candidate_scores[start:end].reshape(-1),
            }
        )
        frame.to_csv(
            path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
            lineterminator="\n",
            float_format="%.9g",
        )
        first_chunk = False
    if first_chunk:
        pd.DataFrame(columns=["user_id", "item_id", "rank", "score"]).to_csv(
            path, index=False, lineterminator="\n"
        )


def compute_all_retrieval_pools_for_users(
    warm_user_ids: np.ndarray,
    warm_user_indices: np.ndarray,
    item_ids: np.ndarray,
    als_user_factors: np.ndarray,
    als_item_factors: np.ndarray,
    bpr_user_factors: np.ndarray,
    bpr_item_factors: np.ndarray,
    *,
    source_k: int = SOURCE_CANDIDATE_K,
    score_fusion_alpha: float = SCORE_FUSION_ALPHA,
    batch_size: int = 128,
    on_batch: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Score full catalog in batches once and extract Top-source_k ALS, BPR, and ScoreFusion."""
    top_k = min(int(source_k), len(item_ids))
    n_users = len(warm_user_ids)
    als_top_indices = np.empty((n_users, top_k), dtype=np.int32)
    als_top_scores = np.empty((n_users, top_k), dtype=np.float32)
    bpr_top_indices = np.empty((n_users, top_k), dtype=np.int32)
    bpr_top_scores = np.empty((n_users, top_k), dtype=np.float32)
    sf_top_indices = np.empty((n_users, top_k), dtype=np.int32)
    sf_top_scores = np.empty((n_users, top_k), dtype=np.float64)

    sf_strategy = ScoreFusionRetrievalStrategy(alpha=score_fusion_alpha)
    source_candidate_build_seconds = 0.0
    score_fusion_build_seconds = 0.0
    comparison_pool_build_seconds = 0.0

    all_condition_pools: dict[tuple[str, str, int], list[UserCandidatePool]] = {
        cond: [] for cond in RETRIEVAL_CONDITIONS
    }
    als_only_strategy = SingleSourceRetrievalStrategy("als_only")
    bpr_only_strategy = SingleSourceRetrievalStrategy("bpr_only")

    total_batches = max(1, (n_users + batch_size - 1) // batch_size)
    for batch_number, start in enumerate(range(0, n_users, batch_size), start=1):
        end = min(start + batch_size, n_users)
        u_idx = warm_user_indices[start:end]
        als_scores_batch = als_user_factors[u_idx] @ als_item_factors.T
        bpr_scores_batch = bpr_user_factors[u_idx] @ bpr_item_factors.T
        if not np.isfinite(als_scores_batch).all() or not np.isfinite(bpr_scores_batch).all():
            raise ValueError("Non-finite ALS/BPR scores encountered during retrieval")

        for offset in range(end - start):
            row = start + offset
            uid = int(warm_user_ids[row])
            als_row = als_scores_batch[offset]
            bpr_row = bpr_scores_batch[offset]

            t0 = time.perf_counter()
            a_top = top_k_catalog_indices(als_row, item_ids, top_k)
            b_top = top_k_catalog_indices(bpr_row, item_ids, top_k)
            als_top_indices[row] = a_top
            als_top_scores[row] = als_row[a_top].astype(np.float32)
            bpr_top_indices[row] = b_top
            bpr_top_scores[row] = bpr_row[b_top].astype(np.float32)
            source_candidate_build_seconds += time.perf_counter() - t0

            t1 = time.perf_counter()
            fused_row = sf_strategy.fuse_full_catalog(als_row, bpr_row)
            s_top = top_k_catalog_indices(fused_row, item_ids, top_k)
            sf_top_indices[row] = s_top
            sf_top_scores[row] = fused_row[s_top]
            score_fusion_build_seconds += time.perf_counter() - t1

            t2 = time.perf_counter()
            for strategy, ratio_label, budget_k in RETRIEVAL_CONDITIONS:
                if strategy == "score_fusion":
                    pool = sf_strategy.from_precomputed_top_indices(
                        user_id=uid,
                        item_ids=item_ids,
                        sf_top_indices=s_top,
                        sf_top_scores=sf_top_scores[row],
                        als_top_indices=a_top,
                        bpr_top_indices=b_top,
                        als_full_scores=als_row,
                        bpr_full_scores=bpr_row,
                        budget_k=budget_k,
                        ratio_label=ratio_label,
                    )
                elif strategy == "als_only":
                    pool = als_only_strategy.from_precomputed_top_indices(
                        user_id=uid,
                        item_ids=item_ids,
                        source_top_indices=a_top,
                        als_full_scores=als_row,
                        bpr_full_scores=bpr_row,
                        budget_k=budget_k,
                        ratio_label=ratio_label,
                    )
                elif strategy == "bpr_only":
                    pool = bpr_only_strategy.from_precomputed_top_indices(
                        user_id=uid,
                        item_ids=item_ids,
                        source_top_indices=b_top,
                        als_full_scores=als_row,
                        bpr_full_scores=bpr_row,
                        budget_k=budget_k,
                        ratio_label=ratio_label,
                    )
                else:
                    raise ValueError(f"Unsupported retrieval strategy: {strategy!r}")
                all_condition_pools[(strategy, ratio_label, budget_k)].append(pool)
            comparison_pool_build_seconds += time.perf_counter() - t2

        if on_batch is not None:
            on_batch(batch_number, total_batches)

    return {
        "als_top_indices": als_top_indices,
        "als_top_scores": als_top_scores,
        "bpr_top_indices": bpr_top_indices,
        "bpr_top_scores": bpr_top_scores,
        "sf_top_indices": sf_top_indices,
        "sf_top_scores": sf_top_scores,
        "condition_pools": all_condition_pools,
        "source_candidate_build_seconds": source_candidate_build_seconds,
        "score_fusion_candidate_build_seconds": score_fusion_build_seconds,
        "comparison_pool_build_seconds": comparison_pool_build_seconds,
    }


def evaluate_retrieval_conditions(
    *,
    dataset: str,
    run_id: str,
    split_config: str,
    evaluation_split: str,
    seed: int,
    truth: Mapping[int, set[int]],
    warm_user_ids: np.ndarray,
    item_ids: np.ndarray,
    als_top_indices: np.ndarray,
    bpr_top_indices: np.ndarray,
    condition_pools: Mapping[tuple[str, str, int], Sequence[UserCandidatePool]],
    active_retrieval: tuple[str, str, int] = (
        str(DEFAULT_ACTIVE_RETRIEVAL["strategy"]),
        str(DEFAULT_ACTIVE_RETRIEVAL["ratio"]),
        int(DEFAULT_ACTIVE_RETRIEVAL["budget_k"]),
    ),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute candidate strategy metrics, per-user Jaccard, and user coverage tables."""
    evaluation_users = sorted(map(int, truth))
    warm_row = {int(uid): row for row, uid in enumerate(warm_user_ids)}
    warm_users = [uid for uid in evaluation_users if uid in warm_row]

    pool_item_sets: dict[tuple[str, str, int], dict[int, set[int]]] = {}
    for cond, pools in condition_pools.items():
        item_map: dict[int, set[int]] = {}
        for pool in pools:
            item_map[int(pool.user_id)] = set(map(int, pool.item_ids))
        pool_item_sets[cond] = item_map

    metrics_rows: list[dict[str, Any]] = []
    jaccard_rows: list[dict[str, Any]] = []

    for strategy, ratio_label, budget_k in RETRIEVAL_CONDITIONS:
        cond = (strategy, ratio_label, budget_k)
        k_als, k_bpr = allocate_budget(budget_k, ratio_label)
        cand_map = pool_item_sets.get(cond, {})

        if strategy == "score_fusion":
            comp_k_als, comp_k_bpr = allocate_budget(budget_k, "50:50")
        elif strategy == "als_only":
            comp_k_als, comp_k_bpr = budget_k, 0
        elif strategy == "bpr_only":
            comp_k_als, comp_k_bpr = 0, budget_k
        else:
            raise ValueError(f"Unsupported retrieval strategy: {strategy!r}")

        per_user_j_warm: dict[int, dict[str, Any]] = {}
        als_sets_by_user: dict[int, set[int]] = {}
        bpr_sets_by_user: dict[int, set[int]] = {}

        for uid in warm_users:
            row = warm_row[uid]
            a_set = (
                set(map(int, item_ids[als_top_indices[row, : min(comp_k_als, als_top_indices.shape[1])]]))
                if comp_k_als > 0
                else set()
            )
            b_set = (
                set(map(int, item_ids[bpr_top_indices[row, : min(comp_k_bpr, bpr_top_indices.shape[1])]]))
                if comp_k_bpr > 0
                else set()
            )
            als_sets_by_user[uid] = a_set
            bpr_sets_by_user[uid] = b_set

            inter_count = len(a_set.intersection(b_set))
            source_union_count = len(a_set.union(b_set))
            src_total = len(a_set) + len(b_set)
            j_val = (
                float(inter_count / source_union_count)
                if source_union_count > 0
                else 0.0
            )
            pool_items = cand_map.get(uid, set())

            rec = {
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
                "user_id": uid,
                "is_warm_user": True,
                "candidate_count": len(pool_items),
                "source_sum_count": src_total,
                "intersection_count": inter_count,
                "source_union_count": source_union_count,
                "jaccard": j_val,
            }
            per_user_j_warm[uid] = rec
            jaccard_rows.append(rec)

        for scope, scope_users in (
            ("all_users", evaluation_users),
            ("warm_users", warm_users),
        ):
            recalls: list[float] = []
            cand_counts: list[int] = []
            hit_total = 0
            als_only_hit_total = 0
            bpr_only_hit_total = 0
            both_hit_total = 0
            inter_counts: list[int] = []
            source_union_counts: list[int] = []
            src_sum_total = 0
            jaccards: list[float] = []
            empty_both = 0

            for uid in scope_users:
                rel = truth[uid]
                c_set = cand_map.get(uid, set())
                hits = c_set.intersection(rel)
                recalls.append(len(hits) / len(rel))
                hit_total += len(hits)
                cand_counts.append(len(c_set))

                if uid in warm_row:
                    a_set = als_sets_by_user[uid]
                    b_set = bpr_sets_by_user[uid]
                    a_hits = hits.intersection(a_set)
                    b_hits = hits.intersection(b_set)
                    both_hits = a_hits.intersection(b_hits)
                    als_only_hit_total += len(a_hits - b_hits)
                    bpr_only_hit_total += len(b_hits - a_hits)
                    both_hit_total += len(both_hits)

                    jrec = per_user_j_warm[uid]
                    inter_counts.append(jrec["intersection_count"])
                    source_union_counts.append(jrec["source_union_count"])
                    src_sum_total += jrec["source_sum_count"]
                    if jrec["source_union_count"] > 0:
                        jaccards.append(jrec["jaccard"])
                    else:
                        empty_both += 1
                else:
                    inter_counts.append(0)
                    source_union_counts.append(0)
                    empty_both += 1

            inter_sum = int(sum(inter_counts))
            source_union_sum = int(sum(source_union_counts))
            is_active = cond == active_retrieval
            metrics_rows.append(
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
                    "user_count": len(scope_users),
                    "candidate_recall": float(np.mean(recalls)) if recalls else 0.0,
                    "relevant_item_hit_count": hit_total,
                    "als_only_relevant_item_count": als_only_hit_total,
                    "bpr_only_relevant_item_count": bpr_only_hit_total,
                    "both_relevant_item_count": both_hit_total,
                    "mean_candidate_count": float(np.mean(cand_counts)) if cand_counts else 0.0,
                    "std_candidate_count": float(np.std(cand_counts)) if cand_counts else 0.0,
                    "total_candidate_rows": int(sum(cand_counts)),
                    "mean_intersection_count": float(np.mean(inter_counts)) if inter_counts else 0.0,
                    "duplicate_rate": (
                        float(inter_sum / src_sum_total) if src_sum_total > 0 else 0.0
                    ),
                    "mean_jaccard": float(np.mean(jaccards)) if jaccards else 0.0,
                    "std_jaccard": float(np.std(jaccards, ddof=0)) if jaccards else 0.0,
                    "pooled_jaccard": (
                        float(inter_sum / source_union_sum)
                        if source_union_sum > 0
                        else 0.0
                    ),
                    "empty_both_user_count": empty_both,
                }
            )

    active_map = pool_item_sets.get(active_retrieval, {})
    sf_500_map = pool_item_sets.get(("score_fusion", "50:50", 500), {})
    coverage_rows: list[dict[str, Any]] = []
    for uid in evaluation_users:
        rel = truth[uid]
        is_warm = uid in warm_row
        act_set = active_map.get(uid, set())
        sf_set = sf_500_map.get(uid, set())
        act_hits = len(act_set.intersection(rel))
        sf_hits = len(sf_set.intersection(rel))
        coverage_rows.append(
            {
                "dataset": dataset,
                "run_id": run_id,
                "split_config": split_config,
                "evaluation_split": evaluation_split,
                "seed": seed,
                "user_id": uid,
                "is_warm_user": is_warm,
                "positive_item_count": len(rel),
                "active_candidate_count": len(act_set),
                "active_hit_count": act_hits,
                "active_candidate_recall": act_hits / len(rel),
                "score_fusion_k500_candidate_count": len(sf_set),
                "score_fusion_k500_hit_count": sf_hits,
                "score_fusion_k500_recall": sf_hits / len(rel),
            }
        )

    return (
        pd.DataFrame.from_records(metrics_rows),
        pd.DataFrame.from_records(jaccard_rows),
        pd.DataFrame.from_records(coverage_rows),
    )


def build_retrieve_candidate_artifacts(
    output_dir: Path,
    *,
    dataset: str,
    run_id: str,
    split_config: str,
    seed: int,
    validation_truth: Mapping[int, set[int]],
    user_ids: np.ndarray,
    user_factors_by_model: Mapping[str, np.ndarray],
    item_ids: np.ndarray,
    item_factors_by_model: Mapping[str, np.ndarray],
    active_retrieval: tuple[str, str, int] = (
        str(DEFAULT_ACTIVE_RETRIEVAL["strategy"]),
        str(DEFAULT_ACTIVE_RETRIEVAL["ratio"]),
        int(DEFAULT_ACTIVE_RETRIEVAL["budget_k"]),
    ),
    source_k: int = SOURCE_CANDIDATE_K,
    score_fusion_alpha: float = SCORE_FUSION_ALPHA,
    batch_size: int = 128,
    on_batch: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Write Top-2000 source candidates, active ScoreFusion@500 & comparison pools, and CSVs."""
    if not validation_truth:
        raise ValueError("validation has no addtocart/transaction positive users")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    user_index = {int(uid): idx for idx, uid in enumerate(user_ids)}
    evaluation_users = sorted(map(int, validation_truth))
    warm_users = [uid for uid in evaluation_users if uid in user_index]
    warm_user_ids = np.asarray(warm_users, dtype=np.int64)
    warm_user_indices = np.asarray([user_index[uid] for uid in warm_users], dtype=np.int64)

    pool_bundle = compute_all_retrieval_pools_for_users(
        warm_user_ids=warm_user_ids,
        warm_user_indices=warm_user_indices,
        item_ids=item_ids,
        als_user_factors=user_factors_by_model["ALS"],
        als_item_factors=item_factors_by_model["ALS"],
        bpr_user_factors=user_factors_by_model["BPR"],
        bpr_item_factors=item_factors_by_model["BPR"],
        source_k=source_k,
        score_fusion_alpha=score_fusion_alpha,
        batch_size=batch_size,
        on_batch=on_batch,
    )

    _write_source_candidates(
        output_dir / "als_candidates_top2000.csv",
        warm_user_ids,
        item_ids,
        pool_bundle["als_top_indices"],
        pool_bundle["als_top_scores"],
    )
    _write_source_candidates(
        output_dir / "bpr_candidates_top2000.csv",
        warm_user_ids,
        item_ids,
        pool_bundle["bpr_top_indices"],
        pool_bundle["bpr_top_scores"],
    )

    cond_pools = pool_bundle["condition_pools"]
    write_candidate_pool_csv(
        output_dir / "score_fusion_k500_50_50.csv",
        cond_pools[("score_fusion", "50:50", 500)],
    )
    write_candidate_pool_csv(
        output_dir / "score_fusion_k1000_50_50.csv",
        cond_pools[("score_fusion", "50:50", 1000)],
    )
    if active_retrieval not in cond_pools:
        raise ValueError(
            f"active_retrieval {active_retrieval!r} is not in supported retrieval conditions"
        )
    write_candidate_pool_csv(
        output_dir / "active_candidates.csv",
        cond_pools[active_retrieval],
    )

    metrics_df, jaccard_df, coverage_df = evaluate_retrieval_conditions(
        dataset=dataset,
        run_id=run_id,
        split_config=split_config,
        evaluation_split="validation",
        seed=seed,
        truth=validation_truth,
        warm_user_ids=warm_user_ids,
        item_ids=item_ids,
        als_top_indices=pool_bundle["als_top_indices"],
        bpr_top_indices=pool_bundle["bpr_top_indices"],
        condition_pools=cond_pools,
        active_retrieval=active_retrieval,
    )
    metrics_df.to_csv(
        output_dir / "retrieval_strategy_metrics.csv",
        index=False,
        lineterminator="\n",
        float_format="%.9g",
    )
    jaccard_df.to_csv(
        output_dir / "retrieval_jaccard_per_user.csv",
        index=False,
        lineterminator="\n",
        float_format="%.9g",
    )
    coverage_df.to_csv(
        output_dir / "retrieval_user_coverage.csv",
        index=False,
        lineterminator="\n",
        float_format="%.9g",
    )
    return {
        "retrieval_strategy_metrics": metrics_df,
        "retrieval_jaccard_per_user": jaccard_df,
        "retrieval_user_coverage": coverage_df,
        "source_candidate_build_seconds": pool_bundle["source_candidate_build_seconds"],
        "score_fusion_candidate_build_seconds": pool_bundle["score_fusion_candidate_build_seconds"],
        "comparison_pool_build_seconds": pool_bundle["comparison_pool_build_seconds"],
    }
