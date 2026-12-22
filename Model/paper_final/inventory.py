"""Single-mode Cutoff Snapshot User-level inventory evaluation & In-Stock Rate@K."""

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
        resolve_fusion_ret_weight,
        resolve_graph_variant,
    )
    from .retrieval_strategies import (
        SCORE_FUSION_ALPHA,
        get_retrieval_strategy,
        pool_retrieval_score,
        resolve_active_retrieval,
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
        resolve_fusion_ret_weight,
        resolve_graph_variant,
    )
    from retrieval_strategies import (
        SCORE_FUSION_ALPHA,
        get_retrieval_strategy,
        pool_retrieval_score,
        resolve_active_retrieval,
    )


INVENTORY_STAGE_VERSION = 2
INVENTORY_MODE = "cutoff_snapshot"
EVALUATION_UNIT = "user_level"
VALIDATION_GAMMAS = (0.5, 1.0, 1.5, 2.0)
TEST_FIXED_GAMMA = 1.5
PAIRED_PER_USER_KS = (10, 20, 50, 100, 200)
ALLOWED_EVENTS = {"view", "addtocart", "transaction"}
AVAILABILITY_STATUSES = {"available", "unavailable", "unknown"}
INVENTORY_HISTORY_REQUIRED = (
    "timestamp",
    "item_id",
    "available",
    "availability_status",
    "source_file",
    "source_row_index",
)


def _manifest_artifact_hash(manifest: dict[str, Any], *parts: str) -> str | None:
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        return None
    for key in (str(Path(*parts)), "/".join(parts), "\\".join(parts)):
        value = artifacts.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _require_integer_series(series: pd.Series, name: str, source: str) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64)
    if (
        numeric.isna().any()
        or not np.isfinite(values).all()
        or not np.equal(values, np.floor(values)).all()
        or values.min() < np.iinfo(np.int64).min
        or values.max() > np.iinfo(np.int64).max
    ):
        raise ValueError(f"{source} has invalid integer {name} values")
    return numeric.to_numpy(dtype=np.int64)


def prepare_inventory_history(inventory_path: Path) -> pd.DataFrame:
    """Load, validate, and deduplicate item availability history stably."""
    frame = pd.read_csv(
        inventory_path,
        dtype={"availability_status": "string", "source_file": "string"},
    )
    missing = set(INVENTORY_HISTORY_REQUIRED).difference(frame.columns)
    if missing:
        raise ValueError(
            f"inventory_history.csv is missing required columns: {sorted(missing)}"
        )
    if frame.empty:
        return pd.DataFrame(
            {
                "property_timestamp": pd.Series(dtype="int64"),
                "item_id": pd.Series(dtype="int64"),
                "available": pd.Series(dtype="Int64"),
                "availability_status": pd.Series(dtype="object"),
            }
        )

    timestamps = _require_integer_series(
        frame["timestamp"], "timestamp", "inventory_history.csv"
    )
    item_ids = _require_integer_series(
        frame["item_id"], "item_id", "inventory_history.csv"
    )
    source_rows = _require_integer_series(
        frame["source_row_index"], "source_row_index", "inventory_history.csv"
    )
    if frame["source_file"].isna().any():
        raise ValueError("inventory_history.csv contains null source_file values")

    statuses = frame["availability_status"].astype("string").str.strip().str.lower()
    if statuses.isna().any() or not set(statuses.unique()).issubset(
        AVAILABILITY_STATUSES
    ):
        raise ValueError("inventory_history.csv contains unsupported availability_status")

    raw_available = pd.to_numeric(frame["available"], errors="coerce")
    available_values = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    is_available = statuses == "available"
    is_unavailable = statuses == "unavailable"
    is_unknown = statuses == "unknown"
    if (
        raw_available.loc[is_available].notna().any()
        and not raw_available.loc[is_available].dropna().eq(1).all()
    ):
        raise ValueError("inventory_history.csv has inconsistent available=1 status")
    if (
        raw_available.loc[is_unavailable].notna().any()
        and not raw_available.loc[is_unavailable].dropna().eq(0).all()
    ):
        raise ValueError("inventory_history.csv has inconsistent available=0 status")
    if raw_available.loc[is_unknown].notna().any():
        raise ValueError("inventory_history.csv unknown rows must have null available")

    available_values.loc[is_available] = 1
    available_values.loc[is_unavailable] = 0

    cleaned = pd.DataFrame(
        {
            "property_timestamp": timestamps,
            "item_id": item_ids,
            "available": available_values,
            "availability_status": statuses.astype(object),
            "source_file": frame["source_file"].astype(str),
            "source_row_index": source_rows,
        }
    )
    cleaned = cleaned.sort_values(
        ["item_id", "property_timestamp", "source_file", "source_row_index"],
        kind="stable",
    )
    deduplicated = cleaned.drop_duplicates(["item_id", "property_timestamp"], keep="last")
    return (
        deduplicated[
            ["property_timestamp", "item_id", "available", "availability_status"]
        ]
        .sort_values(["property_timestamp", "item_id"], kind="stable")
        .reset_index(drop=True)
    )


def build_cutoff_inventory_snapshot(
    prepared_inventory: pd.DataFrame,
    candidate_item_ids: np.ndarray | list[int],
    cutoff_timestamp: int,
) -> pd.DataFrame:
    """Cutoff Snapshot: latest item availability strictly < cutoff_timestamp."""
    cutoff = int(cutoff_timestamp)
    unique_items = np.unique(np.asarray(candidate_item_ids, dtype=np.int64))
    base = pd.DataFrame(
        {
            "item_id": unique_items,
            "cutoff_timestamp": np.full(len(unique_items), cutoff, dtype=np.int64),
        }
    )
    if base.empty or prepared_inventory.empty:
        base["available"] = pd.Series(pd.NA, index=base.index, dtype="Int64")
        base["availability_status"] = "unknown"
        base["property_timestamp"] = pd.Series(pd.NA, index=base.index, dtype="Int64")
        return base

    eligible = prepared_inventory.loc[
        prepared_inventory["property_timestamp"].lt(cutoff)
        & prepared_inventory["item_id"].isin(unique_items)
    ].copy()
    if eligible.empty:
        base["available"] = pd.Series(pd.NA, index=base.index, dtype="Int64")
        base["availability_status"] = "unknown"
        base["property_timestamp"] = pd.Series(pd.NA, index=base.index, dtype="Int64")
        return base

    latest = (
        eligible.sort_values(["property_timestamp", "item_id"], kind="stable")
        .drop_duplicates(subset=["item_id"], keep="last")
        .loc[:, ["item_id", "available", "availability_status", "property_timestamp"]]
    )
    if (latest["property_timestamp"].to_numpy(dtype=np.int64) >= cutoff).any():
        raise ValueError("Cutoff snapshot inventory leaked timestamp >= cutoff_timestamp")

    merged = base.merge(latest, on="item_id", how="left", validate="one_to_one")
    statuses = merged["availability_status"].fillna("unknown").astype(str)
    unknown_mask = statuses == "unknown"
    avail_col = pd.Series(pd.NA, index=merged.index, dtype="Int64")
    avail_col.loc[statuses == "available"] = 1
    avail_col.loc[statuses == "unavailable"] = 0
    prop_ts_col = merged["property_timestamp"].astype("Int64")
    prop_ts_col.loc[unknown_mask] = pd.NA

    merged["available"] = avail_col
    merged["availability_status"] = statuses.astype(object)
    merged["property_timestamp"] = prop_ts_col
    return merged.sort_values("item_id", kind="stable").reset_index(drop=True)


def apply_inventory_adjustment(
    base_scores: np.ndarray,
    availability_status: np.ndarray,
    *,
    inventory_enabled: bool,
    gamma: float,
) -> np.ndarray:
    """Multiply available items by gamma when enabled; keep unavailable/unknown unchanged."""
    scores = np.asarray(base_scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("base_scores contain non-finite values")
    if not inventory_enabled:
        return scores.copy()
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma must be finite and non-negative")
    statuses = np.asarray(availability_status, dtype=object)
    is_available = statuses == "available"
    return np.where(is_available, scores * float(gamma), scores)


def compute_user_in_stock_rate(
    ranked_items: np.ndarray,
    available_item_set: set[int],
    k: int,
) -> float:
    """Fraction of Top-K recommended items marked available in the cutoff snapshot."""
    top = ranked_items[:k]
    if len(top) == 0:
        return 0.0
    hits = sum(1 for item_id in top if int(item_id) in available_item_set)
    return float(hits / len(top))


def _build_active_candidates_by_user(
    warm_users: list[int],
    user_catalog: np.ndarray,
    catalog_ids: np.ndarray,
    als_users: np.ndarray,
    als_items: np.ndarray,
    bpr_users: np.ndarray,
    bpr_items: np.ndarray,
    gnn_users: np.ndarray,
    gnn_items: np.ndarray,
    active_retrieval: tuple[str, str, int],
    fusion_ret_weight: float = DEFAULT_FUSION_RET_WEIGHT,
    score_fusion_alpha: float = SCORE_FUSION_ALPHA,
    batch_size: int = 128,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Build per-user (item_ids, hybrid_base_scores) via ScoreFusion@K and 1:1 Ret+GNN fusion."""
    if not warm_users:
        return {}
    strategy_name, ratio_label, budget_k = active_retrieval
    strategy = get_retrieval_strategy(strategy_name, alpha=score_fusion_alpha)
    warm_arr = np.asarray(sorted(warm_users), dtype=np.int64)
    user_indices = np.searchsorted(user_catalog, warm_arr)
    if (user_indices >= len(user_catalog)).any() or not np.array_equal(
        user_catalog[user_indices], warm_arr
    ):
        raise ValueError("Warm users are missing from model embedding catalog")

    w_ret = float(fusion_ret_weight)
    w_gnn = 1.0 - w_ret
    candidates_by_user: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for start in range(0, len(warm_arr), batch_size):
        end = min(start + batch_size, len(warm_arr))
        u_idx = user_indices[start:end]
        als_batch = als_users[u_idx] @ als_items.T
        bpr_batch = bpr_users[u_idx] @ bpr_items.T
        gnn_batch = gnn_users[u_idx] @ gnn_items.T
        for offset in range(end - start):
            uid = int(warm_arr[start + offset])
            pool = strategy.build_candidates_for_user(
                user_id=uid,
                item_ids=catalog_ids,
                als_full_scores=als_batch[offset],
                bpr_full_scores=bpr_batch[offset],
                budget_k=budget_k,
                ratio_label=ratio_label,
            )
            ret_raw = pool_retrieval_score(pool, alpha=score_fusion_alpha)
            gnn_pool = gnn_batch[offset][pool.catalog_indices].astype(np.float64)
            base_scores = w_ret * _normalized(ret_raw) + w_gnn * _normalized(gnn_pool)
            order = np.argsort(pool.item_ids, kind="stable")
            candidates_by_user[uid] = (
                pool.item_ids[order].astype(np.int64),
                base_scores[order].astype(np.float64),
            )
    return candidates_by_user


def _evaluate_cutoff_condition(
    *,
    eval_users: Sequence[int],
    truth: Mapping[int, set[int] | frozenset[int]],
    warm_user_set: set[int],
    candidates_by_user: Mapping[int, tuple[np.ndarray, np.ndarray]],
    status_lookup: Mapping[int, str],
    available_item_set: set[int],
    inventory_enabled: bool,
    gamma: float,
) -> tuple[
    dict[int, dict[int, dict[str, float]]],
    dict[int, np.ndarray],
    dict[int, dict[int, float]],
]:
    """Evaluate one (inventory_enabled, gamma) condition across all eval_users."""
    per_user_metrics: dict[int, dict[int, dict[str, float]]] = {}
    top_items_by_user: dict[int, np.ndarray] = {}
    per_user_instock: dict[int, dict[int, float]] = {}
    empty_arr = np.empty(0, dtype=np.int64)

    for uid in eval_users:
        pair = candidates_by_user.get(uid)
        if pair is None or len(pair[0]) == 0 or uid not in warm_user_set:
            ranked_items = empty_arr
        else:
            items, base_scores = pair
            statuses = np.asarray(
                [status_lookup.get(int(it), "unknown") for it in items],
                dtype=object,
            )
            adjusted = apply_inventory_adjustment(
                base_scores,
                statuses,
                inventory_enabled=inventory_enabled,
                gamma=gamma,
            )
            ranked_items = _rank_items(items, adjusted, MAX_K)
        top_items_by_user[uid] = ranked_items
        per_user_metrics[uid] = compute_ranking_metrics_for_entity(
            ranked_items, truth[uid], cutoffs=K_VALUES
        )
        per_user_instock[uid] = {
            cutoff: compute_user_in_stock_rate(ranked_items, available_item_set, cutoff)
            for cutoff in K_VALUES
        }

    return per_user_metrics, top_items_by_user, per_user_instock


def _load_upstream_for_inventory(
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

    manifest_path = run_dir / "manifest.json"
    inventory_history_path = run_dir / "inventory_history.csv"
    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    test_path = split_dir / "test.csv"
    retrieve_config_path = retrieve_dir / "model_config.json"
    rank_config_path = rank_dir / "model_config.json"
    mc_config_path = mc_dir / "model_config.json"

    for path in (
        manifest_path,
        inventory_history_path,
        train_path,
        validation_path,
        test_path,
        retrieve_config_path,
        rank_config_path,
        mc_config_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"required Inventory evaluation input not found: {path}")

    manifest = _read_json(manifest_path)
    if manifest.get("stage_version", 1) != PREPROCESS_STAGE_VERSION:
        raise ValueError("preprocessing stage_version mismatch")
    retrieve_config = _read_json(retrieve_config_path)
    rank_config = _read_json(rank_config_path)
    mc_config = _read_json(mc_config_path)

    inv_history_hash = sha256_file(inventory_history_path)
    expected_inv_hash = _manifest_artifact_hash(manifest, "inventory_history.csv")
    if not expected_inv_hash or inv_history_hash != expected_inv_hash:
        raise ValueError("inventory_history.csv hash differs from preprocessing manifest")

    for split_name in ("train.csv", "validation.csv", "test.csv"):
        p = split_dir / split_name
        expected = _manifest_artifact_hash(manifest, f"split_{split_config}", split_name)
        if not expected or sha256_file(p) != expected:
            raise ValueError(f"{split_name} hash differs from preprocessing manifest")

    mc_sel = mc_config.get("selection", mc_config.get("selection_rule", {}))
    if mc_sel.get("test_used_for_selection") is not False:
        raise ValueError("Model comparison used test data during selection")
    if rank_config.get("graph_variant") != graph_variant:
        raise ValueError(
            f"Rank graph_variant={rank_config.get('graph_variant')!r} != {graph_variant!r}"
        )

    retrieve_files = {
        fn: _verify_declared_artifact(retrieve_dir, retrieve_config, fn)
        for fn in (
            "als_user_embeddings.csv",
            "als_item_embeddings.csv",
            "bpr_user_embeddings.csv",
            "bpr_item_embeddings.csv",
        )
    }
    rank_files = {
        fn: _verify_declared_artifact(rank_dir, rank_config, fn)
        for fn in ("user_embeddings.csv", "item_embeddings.csv")
    }

    als_u_ids, als_u_emb = _load_embeddings(
        retrieve_files["als_user_embeddings.csv"], "user_id", "factor_"
    )
    als_i_ids, als_i_emb = _load_embeddings(
        retrieve_files["als_item_embeddings.csv"], "item_id", "factor_"
    )
    bpr_u_ids, bpr_u_emb = _load_embeddings(
        retrieve_files["bpr_user_embeddings.csv"], "user_id", "factor_"
    )
    bpr_i_ids, bpr_i_emb = _load_embeddings(
        retrieve_files["bpr_item_embeddings.csv"], "item_id", "factor_"
    )
    gnn_u_ids, gnn_u_emb = _load_embeddings(
        rank_files["user_embeddings.csv"], "user_id", "embedding_"
    )
    gnn_i_ids, gnn_i_emb = _load_embeddings(
        rank_files["item_embeddings.csv"], "item_id", "embedding_"
    )

    if not (
        np.array_equal(als_u_ids, bpr_u_ids) and np.array_equal(als_u_ids, gnn_u_ids)
    ):
        raise ValueError("User catalogs differ across ALS, BPR, and LightGCN embeddings")
    if not (
        np.array_equal(als_i_ids, bpr_i_ids) and np.array_equal(als_i_ids, gnn_i_ids)
    ):
        raise ValueError("Item catalogs differ across ALS, BPR, and LightGCN embeddings")

    return {
        "run_dir": run_dir,
        "split_dir": split_dir,
        "manifest_path": manifest_path,
        "inventory_history_path": inventory_history_path,
        "train_path": train_path,
        "validation_path": validation_path,
        "test_path": test_path,
        "retrieve_config_path": retrieve_config_path,
        "rank_config_path": rank_config_path,
        "mc_config_path": mc_config_path,
        "user_catalog": als_u_ids,
        "catalog_ids": als_i_ids,
        "als_user_emb": als_u_emb,
        "als_item_emb": als_i_emb,
        "bpr_user_emb": bpr_u_emb,
        "bpr_item_emb": bpr_i_emb,
        "gnn_user_emb": gnn_u_emb,
        "gnn_item_emb": gnn_i_emb,
    }


def run_inventory_evaluation(
    processed_root: Path | str,
    run_id: str,
    split_config: str = DEFAULT_SPLIT_CONFIG,
    seed: int = 42,
    graph_variant: str | None = None,
    active_retrieval_config: dict[str, Any] | None = None,
    fusion_config: dict[str, Any] | None = None,
    inventory_config: dict[str, Any] | None = None,
    score_fusion_alpha: float = SCORE_FUSION_ALPHA,
) -> Path:
    """Evaluate single-mode Cutoff Snapshot User-level inventory (Val γ sweep & Test OFF/ON)."""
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
    test_gamma = float((inventory_config or {}).get("test_gamma", TEST_FIXED_GAMMA))
    val_gammas = tuple(
        float(g)
        for g in (inventory_config or {}).get("validation_gammas", VALIDATION_GAMMAS)
    )

    processed_root = Path(processed_root)
    upstream = _load_upstream_for_inventory(
        processed_root, run_id, split_config, seed, graph_variant=resolved_graph_variant
    )
    output_dir = upstream["split_dir"] / "inventory" / f"seed_{seed}"

    input_hashes = {
        "preprocessing_manifest.json": sha256_file(upstream["manifest_path"]),
        "inventory_history.csv": sha256_file(upstream["inventory_history_path"]),
        "train.csv": sha256_file(upstream["train_path"]),
        "validation.csv": sha256_file(upstream["validation_path"]),
        "test.csv": sha256_file(upstream["test_path"]),
        "retrieve_model_config.json": sha256_file(upstream["retrieve_config_path"]),
        "rank_model_config.json": sha256_file(upstream["rank_config_path"]),
        "model_comparison_model_config.json": sha256_file(upstream["mc_config_path"]),
    }
    code_hash = sha256_code(Path(__file__).resolve().parent)
    static_expected_fields = {
        "dataset": "retailrocket",
        "run_id": run_id,
        "split_config": split_config,
        "seed": seed,
        "phase": "inventory_eval",
        "experiment_phase": "paper_final",
        "stage_version": INVENTORY_STAGE_VERSION,
        "inventory_mode": INVENTORY_MODE,
        "evaluation_unit": EVALUATION_UNIT,
        "graph_variant": resolved_graph_variant,
        "test_fixed_gamma": test_gamma,
        "validation_gammas": list(val_gammas),
        "active_retrieval": {
            "strategy": active_strategy,
            "budget_k": active_budget_k,
            "ratio": active_ratio,
        },
        "fusion_weights": {
            "w_ret": float(fusion_ret_weight),
            "w_gnn": float(1.0 - fusion_ret_weight),
        },
        "inputs": input_hashes,
    }
    if output_dir.exists():
        if not _verify_reusable_artifact_directory(
            output_dir,
            config_filename="model_config.json",
            stage="Inventory evaluation",
            expected_fields=static_expected_fields,
        ):
            raise RuntimeError("Inventory evaluation output unexpectedly disappeared")
        print(f"Reusing verified Inventory evaluation artifacts: {output_dir}")
        return output_dir

    progress = ProgressReporter(total_steps=4)
    overall_started = time.perf_counter()

    with progress.task("Load interactions and deduplicated inventory history"):
        train_df = pd.read_csv(upstream["train_path"], usecols=["user_id"])
        val_df = pd.read_csv(
            upstream["validation_path"],
            usecols=["timestamp", "user_id", "item_id", "event_type"],
        )
        test_df = pd.read_csv(
            upstream["test_path"],
            usecols=["timestamp", "user_id", "item_id", "event_type"],
        )
        warm_user_set = set(map(int, train_df["user_id"].unique()))
        prepared_inventory = prepare_inventory_history(upstream["inventory_history_path"])
        val_start_timestamp = int(val_df["timestamp"].min())
        test_start_timestamp = int(test_df["timestamp"].min())
        val_truth = _positive_truth(val_df, "validation.csv")
        test_truth = _positive_truth(test_df, "test.csv")
        catalog_ids = upstream["catalog_ids"]
        catalog_size = len(catalog_ids)

    with progress.task("Run Validation Cutoff Snapshot gamma sensitivity (user-level)"):
        val_eval_users = sorted(val_truth)
        val_warm_users = [u for u in val_eval_users if u in warm_user_set]
        val_scopes = {"all_users": val_eval_users, "warm_users": val_warm_users}
        val_candidates_by_user = _build_active_candidates_by_user(
            val_warm_users,
            upstream["user_catalog"],
            catalog_ids,
            upstream["als_user_emb"],
            upstream["als_item_emb"],
            upstream["bpr_user_emb"],
            upstream["bpr_item_emb"],
            upstream["gnn_user_emb"],
            upstream["gnn_item_emb"],
            active_tuple,
            fusion_ret_weight=fusion_ret_weight,
            score_fusion_alpha=score_fusion_alpha,
        )
        val_cand_items = (
            np.unique(np.concatenate([pair[0] for pair in val_candidates_by_user.values()]))
            if val_candidates_by_user
            else np.empty(0, dtype=np.int64)
        )
        val_cutoff_snapshot = build_cutoff_inventory_snapshot(
            prepared_inventory, val_cand_items, val_start_timestamp
        )
        val_status_lookup = {
            int(row["item_id"]): str(row["availability_status"])
            for _, row in val_cutoff_snapshot.iterrows()
        }
        val_avail_set = {
            item_id for item_id, st in val_status_lookup.items() if st == "available"
        }

        val_sens_rows: list[dict[str, Any]] = []
        sens_specs: list[tuple[bool, float]] = [(False, 1.0)] + [
            (True, float(g)) for g in val_gammas
        ]
        for inv_enabled, gamma_val in sens_specs:
            per_u, top_u, instock_u = _evaluate_cutoff_condition(
                eval_users=val_eval_users,
                truth=val_truth,
                warm_user_set=warm_user_set,
                candidates_by_user=val_candidates_by_user,
                status_lookup=val_status_lookup,
                available_item_set=val_avail_set,
                inventory_enabled=inv_enabled,
                gamma=gamma_val,
            )
            for scope, scope_users in val_scopes.items():
                agg = aggregate_entity_metrics(
                    per_u, top_u, scope_users, catalog_size, cutoffs=K_VALUES
                )
                for cutoff in K_VALUES:
                    vals = agg[cutoff]
                    in_stock_mean = (
                        float(np.mean([instock_u[u][cutoff] for u in scope_users]))
                        if scope_users
                        else 0.0
                    )
                    val_sens_rows.append(
                        {
                            "dataset": "retailrocket",
                            "run_id": run_id,
                            "split_config": split_config,
                            "evaluation_split": "validation",
                            "seed": seed,
                            "inventory_mode": INVENTORY_MODE,
                            "evaluation_unit": EVALUATION_UNIT,
                            "inventory_enabled": bool(inv_enabled),
                            "gamma": float(gamma_val),
                            "setting_label": "OFF" if not inv_enabled else f"gamma={gamma_val:g}",
                            "scope": scope,
                            "k": cutoff,
                            "user_count": len(scope_users),
                            "ndcg": vals["ndcg"],
                            "recall": vals["recall"],
                            "precision": vals["precision"],
                            "hit_ratio": vals["hit_ratio"],
                            "mrr": vals["mrr"],
                            "map": vals["map"],
                            "coverage": vals["coverage"],
                            "in_stock_rate": in_stock_mean,
                        }
                    )
        val_sens_df = pd.DataFrame.from_records(val_sens_rows)

    with progress.task("Run Test Cutoff Snapshot paired OFF vs ON (gamma=1.5) evaluation"):
        test_eval_users = sorted(test_truth)
        test_warm_users = [u for u in test_eval_users if u in warm_user_set]
        test_scopes = {"all_users": test_eval_users, "warm_users": test_warm_users}
        test_candidates_by_user = _build_active_candidates_by_user(
            test_warm_users,
            upstream["user_catalog"],
            catalog_ids,
            upstream["als_user_emb"],
            upstream["als_item_emb"],
            upstream["bpr_user_emb"],
            upstream["bpr_item_emb"],
            upstream["gnn_user_emb"],
            upstream["gnn_item_emb"],
            active_tuple,
            fusion_ret_weight=fusion_ret_weight,
            score_fusion_alpha=score_fusion_alpha,
        )
        test_cand_items = (
            np.unique(np.concatenate([pair[0] for pair in test_candidates_by_user.values()]))
            if test_candidates_by_user
            else np.empty(0, dtype=np.int64)
        )
        test_cutoff_snapshot = build_cutoff_inventory_snapshot(
            prepared_inventory, test_cand_items, test_start_timestamp
        )
        test_status_lookup = {
            int(row["item_id"]): str(row["availability_status"])
            for _, row in test_cutoff_snapshot.iterrows()
        }
        test_avail_set = {
            item_id for item_id, st in test_status_lookup.items() if st == "available"
        }

        off_started = time.perf_counter()
        off_per_u, off_top_u, off_instock_u = _evaluate_cutoff_condition(
            eval_users=test_eval_users,
            truth=test_truth,
            warm_user_set=warm_user_set,
            candidates_by_user=test_candidates_by_user,
            status_lookup=test_status_lookup,
            available_item_set=test_avail_set,
            inventory_enabled=False,
            gamma=1.0,
        )
        off_elapsed = time.perf_counter() - off_started

        on_started = time.perf_counter()
        on_per_u, on_top_u, on_instock_u = _evaluate_cutoff_condition(
            eval_users=test_eval_users,
            truth=test_truth,
            warm_user_set=warm_user_set,
            candidates_by_user=test_candidates_by_user,
            status_lookup=test_status_lookup,
            available_item_set=test_avail_set,
            inventory_enabled=True,
            gamma=test_gamma,
        )
        on_elapsed = time.perf_counter() - on_started

        user_metrics_rows: list[dict[str, Any]] = []
        paired_rows: list[dict[str, Any]] = []
        for scope, scope_users in test_scopes.items():
            agg_off = aggregate_entity_metrics(
                off_per_u, off_top_u, scope_users, catalog_size, cutoffs=K_VALUES
            )
            agg_on = aggregate_entity_metrics(
                on_per_u, on_top_u, scope_users, catalog_size, cutoffs=K_VALUES
            )
            for cutoff in K_VALUES:
                in_off = (
                    float(np.mean([off_instock_u[u][cutoff] for u in scope_users]))
                    if scope_users
                    else 0.0
                )
                in_on = (
                    float(np.mean([on_instock_u[u][cutoff] for u in scope_users]))
                    if scope_users
                    else 0.0
                )
                for enabled_flag, g_val, agg_vals, in_rate in (
                    (False, 1.0, agg_off[cutoff], in_off),
                    (True, test_gamma, agg_on[cutoff], in_on),
                ):
                    user_metrics_rows.append(
                        {
                            "dataset": "retailrocket",
                            "run_id": run_id,
                            "split_config": split_config,
                            "evaluation_split": "test",
                            "seed": seed,
                            "inventory_mode": INVENTORY_MODE,
                            "evaluation_unit": EVALUATION_UNIT,
                            "inventory_enabled": enabled_flag,
                            "gamma": float(g_val),
                            "scope": scope,
                            "k": cutoff,
                            "user_count": len(scope_users),
                            "ndcg": agg_vals["ndcg"],
                            "recall": agg_vals["recall"],
                            "precision": agg_vals["precision"],
                            "hit_ratio": agg_vals["hit_ratio"],
                            "mrr": agg_vals["mrr"],
                            "map": agg_vals["map"],
                            "coverage": agg_vals["coverage"],
                            "in_stock_rate": in_rate,
                        }
                    )
                for metric in (*RANKING_METRICS, "coverage", "in_stock_rate"):
                    if metric == "in_stock_rate":
                        v_off = np.asarray(
                            [off_instock_u[u][cutoff] for u in scope_users], dtype=np.float64
                        )
                        v_on = np.asarray(
                            [on_instock_u[u][cutoff] for u in scope_users], dtype=np.float64
                        )
                        off_mean_val = in_off
                        on_mean_val = in_on
                    elif metric == "coverage":
                        cov_off = agg_off[cutoff]["coverage"]
                        cov_on = agg_on[cutoff]["coverage"]
                        v_off = np.array([cov_off], dtype=np.float64)
                        v_on = np.array([cov_on], dtype=np.float64)
                        off_mean_val = cov_off
                        on_mean_val = cov_on
                    else:
                        v_off = np.asarray(
                            [off_per_u[u][cutoff][metric] for u in scope_users],
                            dtype=np.float64,
                        )
                        v_on = np.asarray(
                            [on_per_u[u][cutoff][metric] for u in scope_users],
                            dtype=np.float64,
                        )
                        off_mean_val = float(agg_off[cutoff][metric])
                        on_mean_val = float(agg_on[cutoff][metric])
                    deltas = v_on - v_off
                    paired_rows.append(
                        {
                            "dataset": "retailrocket",
                            "run_id": run_id,
                            "split_config": split_config,
                            "evaluation_split": "test",
                            "seed": seed,
                            "inventory_mode": INVENTORY_MODE,
                            "evaluation_unit": EVALUATION_UNIT,
                            "gamma": float(test_gamma),
                            "scope": scope,
                            "k": cutoff,
                            "metric": metric,
                            "off_mean": off_mean_val,
                            "on_mean": on_mean_val,
                            "delta_mean": float(on_mean_val - off_mean_val),
                            "delta_std": float(deltas.std(ddof=1)) if len(deltas) >= 2 else 0.0,
                            "user_count": len(scope_users),
                        }
                    )

        per_user_rows: list[dict[str, Any]] = []
        for uid in test_eval_users:
            is_warm = uid in warm_user_set
            for cutoff in PAIRED_PER_USER_KS:
                row: dict[str, Any] = {
                    "dataset": "retailrocket",
                    "run_id": run_id,
                    "split_config": split_config,
                    "evaluation_split": "test",
                    "seed": seed,
                    "inventory_mode": INVENTORY_MODE,
                    "evaluation_unit": EVALUATION_UNIT,
                    "gamma": float(test_gamma),
                    "user_id": uid,
                    "is_warm_user": is_warm,
                    "positive_count": len(test_truth[uid]),
                    "k": cutoff,
                    "in_stock_rate_off": off_instock_u[uid][cutoff],
                    "in_stock_rate_on": on_instock_u[uid][cutoff],
                    "in_stock_rate_delta": (
                        on_instock_u[uid][cutoff] - off_instock_u[uid][cutoff]
                    ),
                }
                for metric in RANKING_METRICS:
                    m_off = float(off_per_u[uid][cutoff][metric])
                    m_on = float(on_per_u[uid][cutoff][metric])
                    row[f"{metric}_off"] = m_off
                    row[f"{metric}_on"] = m_on
                    row[f"{metric}_delta"] = m_on - m_off
                per_user_rows.append(row)

        user_metrics_df = pd.DataFrame.from_records(user_metrics_rows)
        paired_df = pd.DataFrame.from_records(paired_rows)
        per_user_df = pd.DataFrame.from_records(per_user_rows)

    total_elapsed = time.perf_counter() - overall_started
    with progress.task("Write Cutoff Snapshot inventory CSV artifacts and manifest"):
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(
            tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
        )
        try:
            frames_to_write = (
                ("inventory_cutoff_snapshot.csv", test_cutoff_snapshot),
                ("inventory_user_metrics.csv", user_metrics_df),
                ("inventory_per_user_metrics.csv", per_user_df),
                ("paired_inventory_metrics.csv", paired_df),
                ("inventory_validation_sensitivity_metrics.csv", val_sens_df),
            )
            for filename, frame in frames_to_write:
                frame.to_csv(
                    temp_dir / filename,
                    index=False,
                    lineterminator="\n",
                    float_format="%.9g",
                )

            artifacts = {
                path.name: sha256_file(path) for path in sorted(temp_dir.glob("*.csv"))
            }
            val_max_prop = (
                int(val_cutoff_snapshot["property_timestamp"].dropna().max())
                if val_cutoff_snapshot["property_timestamp"].notna().any()
                else None
            )
            test_max_prop = (
                int(test_cutoff_snapshot["property_timestamp"].dropna().max())
                if test_cutoff_snapshot["property_timestamp"].notna().any()
                else None
            )
            config = {
                **static_expected_fields,
                "cutoffs": list(K_VALUES),
                "cutoffs_and_non_leakage": {
                    "validation_start_timestamp": val_start_timestamp,
                    "test_start_timestamp": test_start_timestamp,
                    "val_cutoff_max_property_timestamp": val_max_prop,
                    "test_cutoff_max_property_timestamp": test_max_prop,
                    "val_cutoff_non_leaky": (
                        val_max_prop is None or val_max_prop < val_start_timestamp
                    ),
                    "test_cutoff_non_leaky": (
                        test_max_prop is None or test_max_prop < test_start_timestamp
                    ),
                },
                "snapshot_coverage": {
                    "test_candidate_items": int(len(test_cutoff_snapshot)),
                    "test_available_items": int(
                        (test_cutoff_snapshot["availability_status"] == "available").sum()
                    ),
                    "test_unavailable_items": int(
                        (test_cutoff_snapshot["availability_status"] == "unavailable").sum()
                    ),
                    "test_unknown_items": int(
                        (test_cutoff_snapshot["availability_status"] == "unknown").sum()
                    ),
                },
                "selection_rule": {
                    "test_used_for_selection": False,
                    "no_refit_on_validation": True,
                },
                "timing_seconds": {
                    "total_inventory_evaluation": total_elapsed,
                    "test_off_eval_seconds": off_elapsed,
                    "test_cutoff_on_eval_seconds": on_elapsed,
                },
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
