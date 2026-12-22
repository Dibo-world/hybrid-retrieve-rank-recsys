"""Candidate retrieval strategies used by the paper_final pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np
import pandas as pd


BUDGET_K_VALUES: tuple[int, ...] = (250, 500, 1000, 2000)
SCORE_FUSION_ALPHA: float = 0.5
DEFAULT_ACTIVE_RETRIEVAL: dict[str, Any] = {
    "strategy": "score_fusion",
    "budget_k": 500,
    "ratio": "50:50",
}

RETRIEVAL_SPECS: tuple[tuple[str, str], ...] = (
    ("score_fusion", "50:50"),
    ("als_only", "100:0"),
    ("bpr_only", "0:100"),
)
RETRIEVAL_CONDITIONS: tuple[tuple[str, str, int], ...] = tuple(
    (strategy, ratio_label, budget_k)
    for budget_k in BUDGET_K_VALUES
    for strategy, ratio_label in RETRIEVAL_SPECS
)

CANDIDATE_POOL_COLUMNS = (
    "user_id",
    "item_id",
    "als_score",
    "bpr_score",
    "retrieval_score",
    "in_als_topk",
    "in_bpr_topk",
    "als_rank",
    "bpr_rank",
    "strategy",
    "ratio_label",
    "budget_k",
)


def allocate_budget(budget_k: int, ratio_label: str) -> tuple[int, int]:
    """Return the source budget for a supported score-fusion or single-source pool."""
    budget = int(budget_k)
    if budget < 1:
        raise ValueError(f"budget_k must be positive, got {budget_k}")
    if ratio_label == "100:0":
        return budget, 0
    if ratio_label == "0:100":
        return 0, budget
    if ratio_label == "50:50":
        als_budget = int(round(budget * 0.5))
        return als_budget, budget - als_budget
    raise ValueError(
        f"Unsupported ratio_label {ratio_label!r}; expected '50:50', '100:0', or '0:100'"
    )


def minmax_scores(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize scores to [0, 1]; return zeros when all scores are equal."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite scores encountered during min-max normalization")
    low = float(arr.min())
    spread = float(arr.max() - low)
    if spread == 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - low) / spread


def top_k_catalog_indices(
    scores: np.ndarray,
    item_ids: np.ndarray,
    k: int,
) -> np.ndarray:
    """Return Top-K catalog indices sorted by (-score, item_id)."""
    arr = np.asarray(scores, dtype=np.float64)
    if k < 1:
        raise ValueError("k must be at least 1")
    if arr.ndim != 1 or len(arr) != len(item_ids) or len(arr) == 0:
        raise ValueError("scores and item_ids must be non-empty 1D arrays of equal length")
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite scores encountered while ranking catalog")
    top_k = min(int(k), len(item_ids))
    if top_k == len(item_ids):
        selected = np.arange(len(item_ids), dtype=np.int64)
    else:
        partition = np.argpartition(arr, len(item_ids) - top_k)[len(item_ids) - top_k :]
        threshold = arr[partition].min()
        higher = np.flatnonzero(arr > threshold)
        tied = np.flatnonzero(arr == threshold)
        if len(tied) > 1:
            tied = tied[np.argsort(item_ids[tied], kind="stable")]
        needed = top_k - len(higher)
        selected = np.concatenate((higher, tied[:needed]))
    order = np.lexsort((item_ids[selected], -arr[selected]))
    return selected[order].astype(np.int32)


@dataclass(frozen=True)
class UserCandidatePool:
    """Common candidate schema returned by all retrieval strategies."""

    user_id: int
    catalog_indices: np.ndarray
    item_ids: np.ndarray
    als_scores: np.ndarray
    bpr_scores: np.ndarray
    retrieval_scores: np.ndarray
    in_als_topk: np.ndarray
    in_bpr_topk: np.ndarray
    als_ranks: np.ndarray
    bpr_ranks: np.ndarray
    strategy: str
    ratio_label: str
    budget_k: int
    k_als: int
    k_bpr: int


def pool_retrieval_score(
    pool: UserCandidatePool | pd.DataFrame,
    *,
    alpha: float = SCORE_FUSION_ALPHA,
) -> np.ndarray:
    """Return a clean finite retrieval score vector for Stage 4a hybrid score fusion."""
    if isinstance(pool, pd.DataFrame):
        if pool.empty:
            return np.empty(0, dtype=np.float64)
        if "retrieval_score" in pool.columns and pool["retrieval_score"].notna().all():
            vals = pool["retrieval_score"].to_numpy(dtype=np.float64)
            if np.isfinite(vals).all():
                return vals
        a = float(alpha)
        als_vals = pool["als_score"].to_numpy(dtype=np.float64)
        bpr_vals = pool["bpr_score"].to_numpy(dtype=np.float64)
        return a * minmax_scores(als_vals) + (1.0 - a) * minmax_scores(bpr_vals)

    if len(pool.item_ids) == 0:
        return np.empty(0, dtype=np.float64)
    if pool.strategy == "score_fusion" and np.isfinite(pool.retrieval_scores).all():
        return np.asarray(pool.retrieval_scores, dtype=np.float64)
    if pool.strategy == "als_only":
        return np.asarray(pool.als_scores, dtype=np.float64)
    if pool.strategy == "bpr_only":
        return np.asarray(pool.bpr_scores, dtype=np.float64)
    if np.isfinite(pool.retrieval_scores).all():
        return np.asarray(pool.retrieval_scores, dtype=np.float64)
    a = float(alpha)
    return a * minmax_scores(pool.als_scores) + (1.0 - a) * minmax_scores(pool.bpr_scores)


class BaseRetrievalStrategy(Protocol):
    """Protocol decoupling candidate retrieval strategies from ranking/evaluation."""

    name: str

    def build_candidates_for_user(
        self,
        user_id: int,
        item_ids: np.ndarray,
        als_full_scores: np.ndarray,
        bpr_full_scores: np.ndarray,
        budget_k: int,
        ratio_label: str,
    ) -> UserCandidatePool:
        """Build a deduplicated candidate pool for one warm user."""


class ScoreFusionRetrievalStrategy:
    """Full-catalog min-max score fusion: alpha*minmax(ALS) + (1-alpha)*minmax(BPR)."""

    name = "score_fusion"

    def __init__(self, alpha: float = SCORE_FUSION_ALPHA) -> None:
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"score_fusion alpha must be in [0, 1], got {alpha}")
        self.alpha = float(alpha)

    def fuse_full_catalog(
        self,
        als_full_scores: np.ndarray,
        bpr_full_scores: np.ndarray,
    ) -> np.ndarray:
        """Compute full-catalog combined score identical to FactorScorer.scores()."""
        als_norm = minmax_scores(als_full_scores)
        bpr_norm = minmax_scores(bpr_full_scores)
        return self.alpha * als_norm + (1.0 - self.alpha) * bpr_norm

    def build_candidates_for_user(
        self,
        user_id: int,
        item_ids: np.ndarray,
        als_full_scores: np.ndarray,
        bpr_full_scores: np.ndarray,
        budget_k: int,
        ratio_label: str = "50:50",
    ) -> UserCandidatePool:
        if ratio_label != "50:50":
            raise ValueError("ScoreFusionRetrievalStrategy only supports ratio_label='50:50'")
        fused_full = self.fuse_full_catalog(als_full_scores, bpr_full_scores)
        selected = top_k_catalog_indices(fused_full, item_ids, budget_k)
        k_half_als, k_half_bpr = allocate_budget(budget_k, "50:50")
        als_top = top_k_catalog_indices(als_full_scores, item_ids, k_half_als)
        bpr_top = top_k_catalog_indices(bpr_full_scores, item_ids, k_half_bpr)
        return self.from_precomputed_top_indices(
            user_id=user_id,
            item_ids=item_ids,
            sf_top_indices=selected,
            sf_top_scores=fused_full[selected],
            als_top_indices=als_top,
            bpr_top_indices=bpr_top,
            als_full_scores=als_full_scores,
            bpr_full_scores=bpr_full_scores,
            budget_k=budget_k,
            ratio_label=ratio_label,
        )

    @staticmethod
    def from_precomputed_top_indices(
        *,
        user_id: int,
        item_ids: np.ndarray,
        sf_top_indices: np.ndarray,
        sf_top_scores: np.ndarray,
        als_top_indices: np.ndarray,
        bpr_top_indices: np.ndarray,
        als_full_scores: np.ndarray,
        bpr_full_scores: np.ndarray,
        budget_k: int,
        ratio_label: str = "50:50",
    ) -> UserCandidatePool:
        k_eff = min(int(budget_k), len(sf_top_indices))
        selected = sf_top_indices[:k_eff].astype(np.int32)
        k_half_als, k_half_bpr = allocate_budget(budget_k, "50:50")
        als_slice = als_top_indices[: min(k_half_als, len(als_top_indices))]
        bpr_slice = bpr_top_indices[: min(k_half_bpr, len(bpr_top_indices))]
        als_rank_map = {int(idx): rank for rank, idx in enumerate(als_slice, start=1)}
        bpr_rank_map = {int(idx): rank for rank, idx in enumerate(bpr_slice, start=1)}

        return UserCandidatePool(
            user_id=int(user_id),
            catalog_indices=selected,
            item_ids=item_ids[selected].astype(np.int64),
            als_scores=np.asarray(als_full_scores[selected], dtype=np.float64),
            bpr_scores=np.asarray(bpr_full_scores[selected], dtype=np.float64),
            retrieval_scores=np.asarray(sf_top_scores[:k_eff], dtype=np.float64),
            in_als_topk=np.asarray([int(idx) in als_rank_map for idx in selected], dtype=bool),
            in_bpr_topk=np.asarray([int(idx) in bpr_rank_map for idx in selected], dtype=bool),
            als_ranks=np.asarray([als_rank_map.get(int(idx), 0) for idx in selected], dtype=np.int32),
            bpr_ranks=np.asarray([bpr_rank_map.get(int(idx), 0) for idx in selected], dtype=np.int32),
            strategy="score_fusion",
            ratio_label=ratio_label,
            budget_k=int(budget_k),
            k_als=int(k_half_als),
            k_bpr=int(k_half_bpr),
        )


class SingleSourceRetrievalStrategy:
    """Budget-matched single-retriever control (ALS@K or BPR@K)."""

    def __init__(self, source: str) -> None:
        if source not in {"als_only", "bpr_only"}:
            raise ValueError(f"Unsupported single source strategy: {source!r}")
        self.name = source

    def build_candidates_for_user(
        self,
        user_id: int,
        item_ids: np.ndarray,
        als_full_scores: np.ndarray,
        bpr_full_scores: np.ndarray,
        budget_k: int,
        ratio_label: str | None = None,
    ) -> UserCandidatePool:
        if self.name == "als_only":
            resolved_ratio = ratio_label or "100:0"
            selected = top_k_catalog_indices(als_full_scores, item_ids, budget_k)
            return self.from_precomputed_top_indices(
                user_id=user_id,
                item_ids=item_ids,
                source_top_indices=selected,
                als_full_scores=als_full_scores,
                bpr_full_scores=bpr_full_scores,
                budget_k=budget_k,
                ratio_label=resolved_ratio,
            )
        resolved_ratio = ratio_label or "0:100"
        selected = top_k_catalog_indices(bpr_full_scores, item_ids, budget_k)
        return self.from_precomputed_top_indices(
            user_id=user_id,
            item_ids=item_ids,
            source_top_indices=selected,
            als_full_scores=als_full_scores,
            bpr_full_scores=bpr_full_scores,
            budget_k=budget_k,
            ratio_label=resolved_ratio,
        )

    def from_precomputed_top_indices(
        self,
        *,
        user_id: int,
        item_ids: np.ndarray,
        source_top_indices: np.ndarray,
        als_full_scores: np.ndarray,
        bpr_full_scores: np.ndarray,
        budget_k: int,
        ratio_label: str | None = None,
    ) -> UserCandidatePool:
        k_eff = min(int(budget_k), len(source_top_indices))
        selected = source_top_indices[:k_eff].astype(np.int32)
        ranks = np.arange(1, k_eff + 1, dtype=np.int32)
        zeros = np.zeros(k_eff, dtype=np.int32)
        trues = np.ones(k_eff, dtype=bool)
        falses = np.zeros(k_eff, dtype=bool)
        is_als = self.name == "als_only"
        als_sel = np.asarray(als_full_scores[selected], dtype=np.float64)
        bpr_sel = np.asarray(bpr_full_scores[selected], dtype=np.float64)
        return UserCandidatePool(
            user_id=int(user_id),
            catalog_indices=selected,
            item_ids=item_ids[selected].astype(np.int64),
            als_scores=als_sel,
            bpr_scores=bpr_sel,
            retrieval_scores=als_sel.copy() if is_als else bpr_sel.copy(),
            in_als_topk=trues if is_als else falses,
            in_bpr_topk=falses if is_als else trues,
            als_ranks=ranks if is_als else zeros,
            bpr_ranks=zeros if is_als else ranks,
            strategy=self.name,
            ratio_label=ratio_label or ("100:0" if is_als else "0:100"),
            budget_k=int(budget_k),
            k_als=int(budget_k) if is_als else 0,
            k_bpr=0 if is_als else int(budget_k),
        )


def get_retrieval_strategy(
    strategy_name: str, *, alpha: float = SCORE_FUSION_ALPHA
) -> ScoreFusionRetrievalStrategy | SingleSourceRetrievalStrategy:
    """Return an independent retrieval strategy instance by name."""
    if strategy_name == "score_fusion":
        return ScoreFusionRetrievalStrategy(alpha=alpha)
    if strategy_name in {"als_only", "bpr_only"}:
        return SingleSourceRetrievalStrategy(strategy_name)
    raise ValueError(f"Unknown retrieval strategy: {strategy_name!r}")


def resolve_active_retrieval(
    config: Mapping[str, Any] | None = None,
) -> tuple[str, int, str]:
    """Resolve active (strategy, budget_k, ratio_label) from pipeline configuration."""
    if config is None:
        return (
            str(DEFAULT_ACTIVE_RETRIEVAL["strategy"]),
            int(DEFAULT_ACTIVE_RETRIEVAL["budget_k"]),
            str(DEFAULT_ACTIVE_RETRIEVAL["ratio"]),
        )
    if "strategy" in config and "budget_k" in config:
        block = config
    else:
        block = config.get("retrieve", {}).get("active_retrieval", DEFAULT_ACTIVE_RETRIEVAL)
    strategy = str(block.get("strategy", DEFAULT_ACTIVE_RETRIEVAL["strategy"]))
    budget_k = int(block.get("budget_k", DEFAULT_ACTIVE_RETRIEVAL["budget_k"]))
    ratio_label = str(block.get("ratio", DEFAULT_ACTIVE_RETRIEVAL["ratio"]))
    allocate_budget(budget_k, ratio_label)
    if strategy not in {"score_fusion", "als_only", "bpr_only"}:
        raise ValueError(f"Unsupported active retrieval strategy: {strategy!r}")
    if strategy == "score_fusion" and ratio_label != "50:50":
        raise ValueError("score_fusion active_retrieval requires ratio='50:50'")
    return strategy, budget_k, ratio_label


def candidate_pools_to_frame(pools: list[UserCandidatePool]) -> pd.DataFrame:
    """Serialize a list of UserCandidatePool objects into a canonical DataFrame."""
    if not pools:
        return pd.DataFrame(columns=list(CANDIDATE_POOL_COLUMNS))
    frames: list[pd.DataFrame] = []
    for pool in pools:
        n = len(pool.item_ids)
        if n == 0:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "user_id": np.full(n, pool.user_id, dtype=np.int64),
                    "item_id": pool.item_ids.astype(np.int64),
                    "als_score": pool.als_scores.astype(np.float64),
                    "bpr_score": pool.bpr_scores.astype(np.float64),
                    "retrieval_score": pool.retrieval_scores.astype(np.float64),
                    "in_als_topk": pool.in_als_topk.astype(bool),
                    "in_bpr_topk": pool.in_bpr_topk.astype(bool),
                    "als_rank": pool.als_ranks.astype(np.int32),
                    "bpr_rank": pool.bpr_ranks.astype(np.int32),
                    "strategy": pool.strategy,
                    "ratio_label": pool.ratio_label,
                    "budget_k": int(pool.budget_k),
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=list(CANDIDATE_POOL_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def write_candidate_pool_csv(path: Path, pools: list[UserCandidatePool]) -> None:
    """Write a list of UserCandidatePool objects cleanly to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = candidate_pools_to_frame(pools)
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.9g")
