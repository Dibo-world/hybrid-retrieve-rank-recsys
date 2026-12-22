"""Train the fixed UI+Category LightGCN ranker with 1:1 Stage 4a fusion."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import tempfile
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd
import scipy
import torch
import torch.nn.functional as functional

if __package__:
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
    from .retrieval_strategies import (
        SCORE_FUSION_ALPHA,
        minmax_scores,
        pool_retrieval_score,
    )
    from .retrieve import (
        EVENT_WEIGHTS,
        HALF_LIFE_DAYS,
        MILLISECONDS_PER_DAY,
        POSITIVE_EVENTS,
        RETRIEVE_STAGE_VERSION,
        UniformNegativeSampler,
    )
else:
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
    from retrieval_strategies import (
        SCORE_FUSION_ALPHA,
        minmax_scores,
        pool_retrieval_score,
    )
    from retrieve import (
        EVENT_WEIGHTS,
        HALF_LIFE_DAYS,
        MILLISECONDS_PER_DAY,
        POSITIVE_EVENTS,
        RETRIEVE_STAGE_VERSION,
        UniformNegativeSampler,
    )


TRAIN_COLUMNS = ("event_id", "timestamp", "user_id", "item_id", "event_type")
CATEGORY_COLUMNS = ("timestamp", "item_id", "category_id", "source_file", "source_row_index")
LOSS_NAME = "loss_infonce"
DEFAULT_GRAPH_VARIANT = "graph_ui_item_category"
GRAPH_VARIANTS = (DEFAULT_GRAPH_VARIANT,)
LOSS_CONFIGS = {
    "loss_infonce": {"negative_count": 32, "temperature": 0.2},
}
DEFAULT_FUSION_RET_WEIGHT = 0.5
RANK_STAGE_VERSION = 2
CANDIDATE_REQUIRED_COLUMNS = ("user_id", "item_id", "als_score", "bpr_score")
RANKED_COLUMNS = (
    "user_id",
    "item_id",
    "als_score",
    "bpr_score",
    "retrieval_score",
    "gnn_score",
    "als_norm",
    "bpr_norm",
    "ret_norm",
    "gnn_norm",
    "final_score",
    "rank",
)


@dataclass(frozen=True)
class TrainingGraph:
    user_ids: np.ndarray
    item_ids: np.ndarray
    category_ids: np.ndarray
    user_item_pairs: np.ndarray
    item_category_pairs: np.ndarray
    event_users: np.ndarray
    event_items: np.ndarray
    event_weights: np.ndarray
    nodes: pd.DataFrame
    edges: pd.DataFrame
    node_counts: pd.DataFrame
    train_cutoff: int
    category_link_coverage: float


class LightGCN(torch.nn.Module):
    def __init__(self, node_count: int, embedding_dim: int, layers: int) -> None:
        super().__init__()
        self.layers = layers
        self.embedding = torch.nn.Embedding(node_count, embedding_dim)
        torch.nn.init.normal_(self.embedding.weight, std=0.1)

    def propagate(self, adjacency: torch.Tensor) -> torch.Tensor:
        current = self.embedding.weight
        layer_embeddings = [current]
        for _ in range(self.layers):
            current = torch.sparse.mm(adjacency, current)
            layer_embeddings.append(current)
        return torch.stack(layer_embeddings, dim=0).mean(dim=0)


def resolve_graph_variant(config: Mapping[str, Any] | None = None) -> str:
    """Resolve the fixed UI+Category graph structure."""
    if config is None:
        return DEFAULT_GRAPH_VARIANT
    rank_block = config.get("rank", config)
    variant = str(rank_block.get("graph_variant", DEFAULT_GRAPH_VARIANT))
    if variant not in GRAPH_VARIANTS:
        raise ValueError(
            f"graph_variant must be one of {GRAPH_VARIANTS}, got {variant!r}"
        )
    return variant


def resolve_fusion_ret_weight(fusion_config: Mapping[str, Any] | None = None) -> float:
    """Return fixed Stage 4a w_ret weight in [0, 1] for Ret + GNN fusion (default 0.5)."""
    if fusion_config is None:
        return DEFAULT_FUSION_RET_WEIGHT
    block = fusion_config.get("fusion", fusion_config)
    if "fusion_ret_weight" in block:
        w_ret = float(block["fusion_ret_weight"])
    elif "w_ret" in block:
        w_ret = float(block["w_ret"])
    elif "hybrid_weights" in fusion_config and isinstance(
        fusion_config["hybrid_weights"], Mapping
    ):
        hw = fusion_config["hybrid_weights"]
        if "w_ret" in hw:
            w_ret = float(hw["w_ret"])
        elif "w_gnn" in hw:
            w_ret = 1.0 - float(hw["w_gnn"])
        else:
            w_ret = DEFAULT_FUSION_RET_WEIGHT
    else:
        w_ret = DEFAULT_FUSION_RET_WEIGHT
    if not (0.0 <= w_ret <= 1.0):
        raise ValueError(f"fusion_ret_weight must be in [0, 1], got {w_ret}")
    return w_ret


def _validate_interactions(frame: pd.DataFrame, name: str) -> None:
    missing = set(TRAIN_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing canonical columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{name} contains no interactions")
    if frame[list(TRAIN_COLUMNS)].isna().any().any():
        raise ValueError(f"{name} contains null canonical values")
    if not set(frame["event_type"].unique()).issubset(EVENT_WEIGHTS):
        raise ValueError(f"{name} contains unsupported event types")


def _latest_train_categories(
    category_history: pd.DataFrame,
    item_ids: np.ndarray,
    train_cutoff: int,
) -> pd.DataFrame:
    missing = set(CATEGORY_COLUMNS).difference(category_history.columns)
    if missing:
        raise ValueError(
            f"category_history.csv is missing columns: {sorted(missing)}"
        )
    eligible = category_history.loc[
        category_history["item_id"].isin(item_ids)
        & category_history["timestamp"].le(train_cutoff)
    ].copy()
    if eligible.empty:
        return eligible
    return (
        eligible.sort_values(
            ["timestamp", "source_file", "source_row_index"], kind="stable"
        )
        .drop_duplicates("item_id", keep="last")
        .sort_values("item_id", kind="stable")
        .reset_index(drop=True)
    )


def _build_training_graph(
    train: pd.DataFrame,
    category_history: pd.DataFrame | None = None,
    graph_variant: str = DEFAULT_GRAPH_VARIANT,
) -> TrainingGraph:
    if graph_variant not in GRAPH_VARIANTS:
        raise ValueError(f"unsupported graph variant: {graph_variant}")
    _validate_interactions(train, "train.csv")

    user_ids = np.sort(train["user_id"].unique().astype(np.int64))
    item_ids = np.sort(train["item_id"].unique().astype(np.int64))
    user_indices = np.searchsorted(user_ids, train["user_id"].to_numpy(dtype=np.int64))
    item_indices = np.searchsorted(item_ids, train["item_id"].to_numpy(dtype=np.int64))
    event_pairs = np.column_stack((user_indices, item_indices)).astype(np.int64)
    user_item_pairs = np.unique(event_pairs, axis=0)

    train_cutoff = int(train["timestamp"].max())
    behavior_weights = train["event_type"].map(EVENT_WEIGHTS).to_numpy(dtype=np.float64)
    timestamps = train["timestamp"].to_numpy(dtype=np.float64)
    age_days = (float(train_cutoff) - timestamps) / MILLISECONDS_PER_DAY
    decay_weights = behavior_weights * np.power(0.5, age_days / HALF_LIFE_DAYS)
    event_weights = (decay_weights / decay_weights.mean()).astype(np.float32)

    if category_history is None:
        raise ValueError("category_history is required for the UI+Category graph")
    latest_categories = _latest_train_categories(
        category_history, item_ids, train_cutoff
    )
    category_ids = np.sort(
        latest_categories["category_id"].unique().astype(np.int64)
    )
    if len(latest_categories):
        category_indices = np.searchsorted(
            category_ids,
            latest_categories["category_id"].to_numpy(dtype=np.int64),
        )
        category_item_indices = np.searchsorted(
            item_ids, latest_categories["item_id"].to_numpy(dtype=np.int64)
        )
        item_category_pairs = np.column_stack(
            (category_item_indices, category_indices)
        ).astype(np.int64)
    else:
        item_category_pairs = np.empty((0, 2), dtype=np.int64)

    user_count = len(user_ids)
    item_count = len(item_ids)
    category_count = len(category_ids)
    user_nodes = pd.DataFrame(
        {
            "node_id": np.arange(user_count, dtype=np.int64),
            "node_type": "user",
            "entity_id": user_ids,
        }
    )
    item_nodes = pd.DataFrame(
        {
            "node_id": user_count + np.arange(item_count, dtype=np.int64),
            "node_type": "item",
            "entity_id": item_ids,
        }
    )
    category_nodes = pd.DataFrame(
        {
            "node_id": user_count
            + item_count
            + np.arange(category_count, dtype=np.int64),
            "node_type": "category",
            "entity_id": category_ids,
        }
    )
    nodes = pd.concat([user_nodes, item_nodes, category_nodes], ignore_index=True)

    ui_edges = pd.DataFrame(
        {
            "source_node_id": user_item_pairs[:, 0],
            "target_node_id": user_count + user_item_pairs[:, 1],
            "edge_type": "user_item",
        }
    )
    if len(item_category_pairs):
        category_edges = pd.DataFrame(
            {
                "source_node_id": user_count + item_category_pairs[:, 0],
                "target_node_id": user_count + item_count + item_category_pairs[:, 1],
                "edge_type": "item_category",
            }
        )
    else:
        category_edges = pd.DataFrame(
            columns=["source_node_id", "target_node_id", "edge_type"]
        )
    edges = pd.concat([ui_edges, category_edges], ignore_index=True)
    coverage = float(len(item_category_pairs) / item_count) if item_count else 0.0
    node_counts = pd.DataFrame.from_records(
        [
            {
                "node_type": "user",
                "node_count": user_count,
                "edge_type": "user_item",
                "edge_count": len(user_item_pairs),
                "category_link_coverage": coverage,
            },
            {
                "node_type": "item",
                "node_count": item_count,
                "edge_type": "user_item",
                "edge_count": len(user_item_pairs),
                "category_link_coverage": coverage,
            },
            {
                "node_type": "category",
                "node_count": category_count,
                "edge_type": "item_category",
                "edge_count": len(item_category_pairs),
                "category_link_coverage": coverage,
            },
        ]
    )
    return TrainingGraph(
        user_ids=user_ids,
        item_ids=item_ids,
        category_ids=category_ids,
        user_item_pairs=user_item_pairs,
        item_category_pairs=item_category_pairs,
        event_users=event_pairs[:, 0],
        event_items=event_pairs[:, 1],
        event_weights=event_weights,
        nodes=nodes,
        edges=edges,
        node_counts=node_counts,
        train_cutoff=train_cutoff,
        category_link_coverage=coverage,
    )


def _normalized_adjacency(
    graph: TrainingGraph,
    training: bool,
    edge_dropout: float,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Build symmetric D^-0.5 A D^-0.5; dropout applies to UI edges only."""
    ui_pairs = graph.user_item_pairs
    if training and edge_dropout:
        keep = rng.random(len(ui_pairs)) >= edge_dropout
        ui_pairs = ui_pairs[keep]

    user_count = len(graph.user_ids)
    item_count = len(graph.item_ids)
    node_count = user_count + item_count + len(graph.category_ids)
    item_category_pairs = graph.item_category_pairs

    if len(ui_pairs):
        ui_sources = ui_pairs[:, 0]
        ui_targets = user_count + ui_pairs[:, 1]
    else:
        ui_sources = np.empty(0, dtype=np.int64)
        ui_targets = np.empty(0, dtype=np.int64)

    if len(item_category_pairs):
        cat_sources = user_count + item_category_pairs[:, 0]
        cat_targets = user_count + item_count + item_category_pairs[:, 1]
    else:
        cat_sources = np.empty(0, dtype=np.int64)
        cat_targets = np.empty(0, dtype=np.int64)

    source = np.concatenate((ui_sources, cat_sources))
    target = np.concatenate((ui_targets, cat_targets))
    row = np.concatenate((source, target))
    column = np.concatenate((target, source))
    degree = np.bincount(row, minlength=node_count)
    if len(row):
        inverse_sqrt_degree = np.zeros(node_count, dtype=np.float32)
        nonzero = degree > 0
        inverse_sqrt_degree[nonzero] = degree[nonzero] ** -0.5
        values = inverse_sqrt_degree[row] * inverse_sqrt_degree[column]
        indices = torch.as_tensor(
            np.vstack((row, column)), dtype=torch.long, device=device
        )
        weights = torch.as_tensor(values, dtype=torch.float32, device=device)
    else:
        indices = torch.empty((2, 0), dtype=torch.long, device=device)
        weights = torch.empty((0,), dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(
        indices,
        weights,
        (node_count, node_count),
        check_invariants=False,
        device=device,
    ).coalesce()


def _validation_truth(validation: pd.DataFrame) -> dict[int, set[int]]:
    positives = validation.loc[validation["event_type"].isin(POSITIVE_EVENTS)]
    return {
        int(user_id): set(group["item_id"].astype(int))
        for user_id, group in positives.groupby("user_id", sort=True)
    }


def _candidate_scores(
    candidates: pd.DataFrame,
    graph: TrainingGraph,
    embeddings: np.ndarray,
    *,
    ensemble_alpha: float = SCORE_FUSION_ALPHA,
) -> pd.DataFrame:
    missing = set(CANDIDATE_REQUIRED_COLUMNS).difference(candidates.columns)
    if missing:
        raise ValueError(f"candidates is missing required columns: {sorted(missing)}")

    base_cols = list(CANDIDATE_REQUIRED_COLUMNS)
    if "retrieval_score" in candidates.columns:
        base_cols.append("retrieval_score")
    result = candidates.loc[:, base_cols].copy()
    if "retrieval_score" not in result.columns or result["retrieval_score"].isna().any():
        result["retrieval_score"] = pool_retrieval_score(
            result, alpha=ensemble_alpha
        ).astype(np.float32)

    users = result["user_id"].to_numpy(dtype=np.int64)
    items = result["item_id"].to_numpy(dtype=np.int64)
    user_indices = np.searchsorted(graph.user_ids, users)
    item_indices = np.searchsorted(graph.item_ids, items)
    valid_users = user_indices < len(graph.user_ids)
    valid_items = item_indices < len(graph.item_ids)
    if len(graph.user_ids):
        valid_users &= graph.user_ids[np.minimum(user_indices, len(graph.user_ids) - 1)] == users
    if len(graph.item_ids):
        valid_items &= graph.item_ids[np.minimum(item_indices, len(graph.item_ids) - 1)] == items

    scores = np.zeros(len(result), dtype=np.float32)
    valid = valid_users & valid_items
    if valid.any():
        item_offset = len(graph.user_ids)
        scores[valid] = np.einsum(
            "ij,ij->i",
            embeddings[user_indices[valid]],
            embeddings[item_offset + item_indices[valid]],
        )
    result["gnn_score"] = scores

    # Fast vectorized per-user MinMax normalization over candidate pool
    for score_column, normalized_column in (
        ("als_score", "als_norm"),
        ("bpr_score", "bpr_norm"),
        ("retrieval_score", "ret_norm"),
        ("gnn_score", "gnn_norm"),
    ):
        grouped = result.groupby("user_id", sort=False)[score_column]
        minimum = grouped.transform("min").to_numpy(dtype=np.float64)
        maximum = grouped.transform("max").to_numpy(dtype=np.float64)
        values = result[score_column].to_numpy(dtype=np.float64)
        span = maximum - minimum
        normalized = np.zeros(len(result), dtype=np.float32)
        nonconstant = span > 0
        normalized[nonconstant] = (
            (values[nonconstant] - minimum[nonconstant]) / span[nonconstant]
        ).astype(np.float32)
        result[normalized_column] = normalized
    return result


def _rank_candidates(
    scores: pd.DataFrame,
    fusion_ret_weight: float = DEFAULT_FUSION_RET_WEIGHT,
) -> pd.DataFrame:
    if not (0.0 <= fusion_ret_weight <= 1.0):
        raise ValueError(f"fusion_ret_weight must be in [0, 1], got {fusion_ret_weight}")
    w_ret = float(fusion_ret_weight)
    w_gnn = 1.0 - w_ret
    ranked = scores.copy()
    ranked["final_score"] = (
        w_ret * ranked["ret_norm"].to_numpy(dtype=np.float64)
        + w_gnn * ranked["gnn_norm"].to_numpy(dtype=np.float64)
    )
    ranked = ranked.sort_values(
        ["user_id", "final_score", "item_id"],
        ascending=[True, False, True],
        kind="stable",
    ).reset_index(drop=True)
    ranked["rank"] = ranked.groupby("user_id", sort=False).cumcount() + 1
    return ranked.loc[:, list(RANKED_COLUMNS)]


def _ndcg_at_50(
    ranked: pd.DataFrame,
    truth: dict[int, set[int]],
    user_ids: np.ndarray | None = None,
) -> float:
    if user_ids is not None:
        warm_users = set(map(int, user_ids))
        truth = {
            user_id: relevant
            for user_id, relevant in truth.items()
            if user_id in warm_users
        }
    if not truth:
        raise ValueError("validation.csv contains no positive users in the selected scope")
    top = ranked.loc[ranked["rank"] <= 50]
    predictions = {
        int(user_id): group["item_id"].astype(int).tolist()
        for user_id, group in top.groupby("user_id", sort=False)
    }
    discounts = 1.0 / np.log2(np.arange(2, 52, dtype=np.float64))
    ndcgs: list[float] = []
    for user_id, relevant in truth.items():
        items = predictions.get(user_id, [])
        hits = np.fromiter((item_id in relevant for item_id in items), dtype=np.float64)
        dcg = float(np.sum(hits * discounts[: len(hits)]))
        ideal_length = min(len(relevant), 50)
        ideal_dcg = float(np.sum(discounts[:ideal_length]))
        ndcgs.append(dcg / ideal_dcg if ideal_dcg else 0.0)
    return float(np.mean(ndcgs))


def _infonce_loss_batch(
    embeddings: torch.Tensor,
    users: torch.Tensor,
    positive_items: torch.Tensor,
    negative_items: torch.Tensor,
    weights: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor | None, float]:
    user_vectors = embeddings[users]
    positive_vectors = embeddings[positive_items]
    negative_vectors = embeddings[negative_items.clamp_min(0)]
    valid_negatives = negative_items >= 0
    valid_rows = valid_negatives.any(dim=1)
    if not valid_rows.any():
        return None, 0.0

    user_vectors = user_vectors[valid_rows]
    positive_vectors = positive_vectors[valid_rows]
    negative_vectors = negative_vectors[valid_rows]
    valid_negatives = valid_negatives[valid_rows]
    pair_weights = weights[valid_rows]

    positive_scores = (user_vectors * positive_vectors).sum(dim=1, keepdim=True)
    negative_scores = torch.einsum("bd,bnd->bn", user_vectors, negative_vectors)
    masked_negative_scores = negative_scores.masked_fill(~valid_negatives, -torch.inf)
    logits = torch.cat((positive_scores, masked_negative_scores), dim=1) / temperature
    per_pair_loss = functional.cross_entropy(
        logits,
        torch.zeros(len(logits), dtype=torch.long, device=logits.device),
        reduction="none",
    )
    weighted_sum = (per_pair_loss * pair_weights).sum()
    return weighted_sum, float(pair_weights.detach().sum())


def _score_validation(
    model: LightGCN,
    adjacency: torch.Tensor,
    graph: TrainingGraph,
    candidates: pd.DataFrame,
    truth: dict[int, set[int]],
    fusion_ret_weight: float,
    ensemble_alpha: float = SCORE_FUSION_ALPHA,
) -> tuple[float, np.ndarray, pd.DataFrame]:
    model.eval()
    with torch.no_grad():
        embeddings = model.propagate(adjacency).detach().cpu().numpy()
    scores = _candidate_scores(
        candidates, graph, embeddings, ensemble_alpha=ensemble_alpha
    )
    ranked = _rank_candidates(scores, fusion_ret_weight=fusion_ret_weight)
    return _ndcg_at_50(ranked, truth, user_ids=graph.user_ids), embeddings, ranked


def _fit_ranker(
    graph: TrainingGraph,
    candidates: pd.DataFrame,
    truth: dict[int, set[int]],
    seed: int,
    embedding_dim: int,
    layers: int,
    edge_dropout: float,
    learning_rate: float,
    batch_size: int,
    max_epochs: int,
    min_epochs: int,
    patience: int,
    negative_count: int,
    temperature: float,
    fusion_ret_weight: float,
    ensemble_alpha: float,
    device: torch.device,
    progress: ProgressReporter,
) -> tuple[np.ndarray, list[dict[str, Any]], int, float]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    else:
        torch.set_num_threads(8)
    rng = np.random.default_rng(seed)
    unique_pairs = np.unique(
        np.column_stack((graph.event_users, graph.event_items)), axis=0
    )
    negative_sampler = UniformNegativeSampler(unique_pairs, len(graph.item_ids))
    model = LightGCN(
        len(graph.nodes), embedding_dim=embedding_dim, layers=layers
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    event_users = torch.as_tensor(graph.event_users, dtype=torch.long, device=device)
    event_items = torch.as_tensor(graph.event_items, dtype=torch.long, device=device)
    event_weights = torch.as_tensor(
        graph.event_weights, dtype=torch.float32, device=device
    )
    all_rows = np.arange(len(graph.event_users), dtype=np.int64)
    best_ndcg = -1.0
    best_epoch = 0
    best_embeddings: np.ndarray | None = None
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    validation_adjacency = _normalized_adjacency(graph, False, 0.0, rng, device)

    for epoch in range(1, max_epochs + 1):
        model.train()
        adjacency = _normalized_adjacency(graph, True, edge_dropout, rng, device)
        optimizer.zero_grad(set_to_none=True)
        propagated = model.propagate(adjacency)
        batch_embeddings = propagated.detach().requires_grad_(True)
        order = rng.permutation(all_rows)
        epoch_loss_sum = 0.0
        epoch_weight_sum = 0.0

        for batch_start in range(0, len(order), batch_size):
            batch_rows = order[batch_start : batch_start + batch_size]
            user_indices = graph.event_users[batch_rows]
            sampled = negative_sampler.sample(
                np.repeat(user_indices, negative_count), rng
            ).reshape(len(batch_rows), negative_count)
            users = event_users[batch_rows]
            positives = event_items[batch_rows] + len(graph.user_ids)
            negatives = torch.as_tensor(
                sampled + len(graph.user_ids),
                dtype=torch.long,
                device=device,
            )
            weighted_loss, weight_sum = _infonce_loss_batch(
                batch_embeddings,
                users,
                positives,
                negatives,
                event_weights[batch_rows],
                temperature,
            )
            if weighted_loss is None:
                continue
            weighted_loss.backward()
            epoch_loss_sum += float(weighted_loss.detach())
            epoch_weight_sum += weight_sum

        if epoch_weight_sum <= 0 or batch_embeddings.grad is None:
            raise ValueError("LightGCN negative sampler found no usable unobserved items")
        batch_embeddings.grad.div_(epoch_weight_sum)
        torch.autograd.backward(propagated, batch_embeddings.grad)
        optimizer.step()

        validation_ndcg, selected_embeddings, _ = _score_validation(
            model,
            validation_adjacency,
            graph,
            candidates,
            truth,
            fusion_ret_weight,
            ensemble_alpha=ensemble_alpha,
        )
        train_loss = epoch_loss_sum / epoch_weight_sum
        improved = validation_ndcg > best_ndcg
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_ndcg_at_50": validation_ndcg,
                "checkpoint_selected": False,
            }
        )
        if improved:
            best_ndcg = validation_ndcg
            best_epoch = epoch
            best_embeddings = selected_embeddings
            stale_epochs = 0
        else:
            stale_epochs += 1
        progress.update(
            epoch,
            max_epochs,
            f"{LOSS_NAME} epoch {epoch}/{max_epochs}; "
            f"validation NDCG@50={validation_ndcg:.6f}; best={best_ndcg:.6f}",
        )
        if epoch >= min_epochs and stale_epochs >= patience:
            progress.detail(
                f"Early stopping at epoch {epoch}; selected epoch={best_epoch}, "
                f"validation NDCG@50={best_ndcg:.6f}."
            )
            break

    if best_embeddings is None:
        raise RuntimeError("LightGCN did not produce a validation-selected checkpoint")
    for record in history:
        record["checkpoint_selected"] = record["epoch"] == best_epoch
    progress.detail(
        f"Selected {LOSS_NAME} epoch {best_epoch}; validation NDCG@50={best_ndcg:.6f}; "
        f"training time={time.perf_counter() - started:.1f}s."
    )
    return best_embeddings, history, best_epoch, best_ndcg


def _write_embeddings(
    path: Path,
    entity_column: str,
    entity_ids: np.ndarray,
    values: np.ndarray,
    offset: int,
) -> None:
    embedding_dim = values.shape[1]
    frame = pd.DataFrame(
        values[offset : offset + len(entity_ids)],
        columns=[f"embedding_{index:03d}" for index in range(embedding_dim)],
    )
    frame.insert(0, entity_column, entity_ids)
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.9g")


def _resolve_device(name: str) -> torch.device:
    if name not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this PyTorch installation has no available CUDA device"
        )
    return torch.device(
        "cuda"
        if name == "auto" and torch.cuda.is_available()
        else ("cpu" if name == "auto" else name)
    )


def _rank_environment(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device": device.type,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def _load_and_validate_inputs(
    run_dir: Path,
    split_dir: Path,
    retrieve_dir: Path,
    run_id: str,
    split_config: str,
    seed: int,
    graph_variant: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame, dict[str, Any]]:
    manifest_path = run_dir / "manifest.json"
    retrieve_config_path = retrieve_dir / "model_config.json"
    for required in (manifest_path, retrieve_config_path):
        if not required.is_file():
            raise FileNotFoundError(f"required upstream artifact not found: {required}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    retrieve_config = json.loads(retrieve_config_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != "retailrocket" or manifest.get("run_id") != run_id:
        raise ValueError("preprocessing manifest dataset/run_id does not match")
    if manifest.get("stage_version", 1) != PREPROCESS_STAGE_VERSION:
        raise ValueError("preprocessing artifact stage version is incompatible")
    if (
        retrieve_config.get("dataset") != "retailrocket"
        or retrieve_config.get("run_id") != run_id
        or retrieve_config.get("split_config") != split_config
        or retrieve_config.get("seed") != seed
    ):
        raise ValueError("Retrieve config dataset/run/split/seed does not match")
    if retrieve_config.get("stage_version", 1) != RETRIEVE_STAGE_VERSION:
        raise ValueError("Retrieve artifact stage version is incompatible")

    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    candidates_path = retrieve_dir / "active_candidates.csv"
    category_path = run_dir / "category_history.csv"
    for required in (train_path, validation_path, candidates_path):
        if not required.is_file():
            raise FileNotFoundError(f"required Rank input not found: {required}")
    if graph_variant == "graph_ui_item_category" and not category_path.is_file():
        raise FileNotFoundError(
            f"category_history.csv required for {graph_variant} not found: {category_path}"
        )

    expected_inputs = retrieve_config.get("training_inputs", {}).get("sha256", {})
    for name, path in (("train.csv", train_path), ("validation.csv", validation_path)):
        expected = expected_inputs.get(name)
        if expected and sha256_file(path) != expected:
            raise ValueError(f"{name} hash differs from Retrieve training input")
    expected_candidates = retrieve_config.get("artifacts", {}).get("active_candidates.csv")
    if expected_candidates and sha256_file(candidates_path) != expected_candidates:
        raise ValueError("active_candidates.csv hash does not match Retrieve model_config.json")
    expected_category = manifest.get("artifacts", {}).get("category_history.csv")
    if category_path.is_file() and expected_category:
        if sha256_file(category_path) != expected_category:
            raise ValueError("category_history.csv hash does not match manifest.json")

    train = pd.read_csv(train_path, usecols=list(TRAIN_COLUMNS))
    validation = pd.read_csv(validation_path, usecols=list(TRAIN_COLUMNS))
    category_history = (
        pd.read_csv(category_path)
        if graph_variant == "graph_ui_item_category"
        else None
    )
    candidates = pd.read_csv(candidates_path)
    missing_cand = set(CANDIDATE_REQUIRED_COLUMNS).difference(candidates.columns)
    if missing_cand:
        raise ValueError(
            f"active_candidates.csv is missing columns: {sorted(missing_cand)}"
        )
    if "retrieval_score" not in candidates.columns or candidates["retrieval_score"].isna().any():
        alpha = float(
            retrieve_config.get("model_parameters", {})
            .get("score_fusion_alpha", SCORE_FUSION_ALPHA)
        )
        candidates["retrieval_score"] = pool_retrieval_score(candidates, alpha=alpha)
    return train, validation, category_history, candidates, retrieve_config


def run_ranking(
    processed_root: Path | str,
    run_id: str,
    *,
    split_config: str = DEFAULT_SPLIT_CONFIG,
    seed: int = 42,
    graph_variant: str = DEFAULT_GRAPH_VARIANT,
    embedding_dim: int = 64,
    layers: int = 3,
    edge_dropout: float = 0.1,
    learning_rate: float = 0.001,
    batch_size: int = 8192,
    max_epochs: int = 128,
    min_epochs: int = 15,
    patience: int = 10,
    negative_count: int = 32,
    temperature: float = 0.2,
    fusion_ret_weight: float = DEFAULT_FUSION_RET_WEIGHT,
    device: str = "auto",
) -> Path:
    """Train InfoNCE LightGCN on active Retrieve candidates with 1:1 Stage 4a scoring."""
    if split_config not in SPLIT_CONFIGS:
        raise ValueError(f"unsupported split_config: {split_config}")
    if graph_variant not in GRAPH_VARIANTS:
        raise ValueError(f"unsupported graph_variant: {graph_variant}")
    if embedding_dim < 1 or layers < 1 or batch_size < 1:
        raise ValueError("embedding_dim, layers, and batch_size must be positive")
    if not (0.0 <= edge_dropout < 1.0):
        raise ValueError("edge_dropout must be in [0, 1)")
    if learning_rate <= 0 or negative_count < 1 or temperature <= 0:
        raise ValueError("learning_rate, negative_count, and temperature must be positive")
    if max_epochs < 1 or min_epochs < 1 or min_epochs > max_epochs or patience < 1:
        raise ValueError(
            "epoch settings must satisfy 1 <= min_epochs <= max_epochs and patience > 0"
        )
    if not (0.0 <= fusion_ret_weight <= 1.0):
        raise ValueError(f"fusion_ret_weight must be in [0, 1], got {fusion_ret_weight}")

    resolved_device = _resolve_device(device)
    run_dir = Path(processed_root) / run_id
    split_dir = run_dir / f"split_{split_config}"
    retrieve_dir = split_dir / "retrieve" / f"seed_{seed}"
    rank_root = split_dir / "rank"
    output_dir = rank_root / LOSS_NAME / graph_variant / f"seed_{seed}"

    train_path = split_dir / "train.csv"
    validation_path = split_dir / "validation.csv"
    candidate_path = retrieve_dir / "active_candidates.csv"
    category_path = run_dir / "category_history.csv"
    manifest_path = run_dir / "manifest.json"
    train, validation, category_history, candidates, retrieve_config = _load_and_validate_inputs(
        run_dir,
        split_dir,
        retrieve_dir,
        run_id,
        split_config,
        seed,
        graph_variant,
    )

    ensemble_alpha = float(
        retrieve_config.get("model_parameters", {}).get(
            "score_fusion_alpha", SCORE_FUSION_ALPHA
        )
    )
    input_hashes: dict[str, str] = {
        "train.csv": sha256_file(train_path),
        "validation.csv": sha256_file(validation_path),
        "preprocessing_manifest.json": sha256_file(manifest_path),
        "retrieve_model_config.json": sha256_file(retrieve_dir / "model_config.json"),
        "active_candidates.csv": sha256_file(candidate_path),
    }
    if graph_variant == "graph_ui_item_category":
        input_hashes["category_history.csv"] = sha256_file(category_path)

    expected_model_parameters = {
        "embedding_dim": embedding_dim,
        "layers": layers,
        "edge_dropout": edge_dropout,
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "min_epochs": min_epochs,
        "patience": patience,
        "negative_sampler": "uniform_excluding_train_history",
        "time_decay": {
            "half_life_days": HALF_LIFE_DAYS,
            "event_weights": dict(EVENT_WEIGHTS),
        },
        "loss": {"negative_count": int(negative_count), "temperature": float(temperature)},
        "fusion_weights": {
            "w_ret": float(fusion_ret_weight),
            "w_gnn": float(1.0 - fusion_ret_weight),
        },
        "active_retrieval": retrieve_config.get("model_parameters", {}).get("active_retrieval"),
    }
    if output_dir.exists():
        if not _verify_reusable_artifact_directory(
            output_dir,
            config_filename="model_config.json",
            stage=f"Rank {LOSS_NAME}/{graph_variant}",
            expected_fields={
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "phase": "rank",
                "stage_version": RANK_STAGE_VERSION,
                "loss": LOSS_NAME,
                "graph_variant": graph_variant,
                "training_inputs": {"sha256": input_hashes},
                "model_parameters": expected_model_parameters,
                "environment": _rank_environment(resolved_device),
            },
        ):
            raise RuntimeError(f"Rank output unexpectedly disappeared: {output_dir}")
        print(f"Reusing verified Rank artifacts: {output_dir}")
        return output_dir

    progress = ProgressReporter(total_steps=3)
    with progress.task(f"Build {graph_variant} interaction graph from train.csv"):
        graph = _build_training_graph(
            train, category_history=category_history, graph_variant=graph_variant
        )
        progress.detail(
            f"Graph={graph_variant}: users={len(graph.user_ids):,}, "
            f"items={len(graph.item_ids):,}, categories={len(graph.category_ids):,}, "
            f"ui_edges={len(graph.user_item_pairs):,}, "
            f"category_edges={len(graph.item_category_pairs):,} "
            f"(coverage={graph.category_link_coverage:.3f}), "
            f"active_candidate_rows={len(candidates):,}."
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    training_started = time.perf_counter()
    temp_path = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
    )
    code_dir = Path(__file__).resolve().parent
    try:
        with progress.task(f"Train {LOSS_NAME} LightGCN on {graph_variant}"):
            graph.nodes.to_csv(temp_path / "nodes.csv", index=False, lineterminator="\n")
            graph.edges.to_csv(temp_path / "edges.csv", index=False, lineterminator="\n")
            graph.node_counts.to_csv(
                temp_path / "node_counts.csv", index=False, lineterminator="\n"
            )
            truth = _validation_truth(validation)
            fit_started = time.perf_counter()
            embeddings, history, selected_epoch, selected_ndcg = _fit_ranker(
                graph=graph,
                candidates=candidates,
                truth=truth,
                seed=seed,
                embedding_dim=embedding_dim,
                layers=layers,
                edge_dropout=edge_dropout,
                learning_rate=learning_rate,
                batch_size=batch_size,
                max_epochs=max_epochs,
                min_epochs=min_epochs,
                patience=patience,
                negative_count=negative_count,
                temperature=temperature,
                fusion_ret_weight=fusion_ret_weight,
                ensemble_alpha=ensemble_alpha,
                device=resolved_device,
                progress=progress,
            )
            fit_seconds = time.perf_counter() - fit_started

        with progress.task("Write LightGCN embeddings, candidate scores, and manifest"):
            _write_embeddings(
                temp_path / "user_embeddings.csv",
                "user_id",
                graph.user_ids,
                embeddings,
                0,
            )
            _write_embeddings(
                temp_path / "item_embeddings.csv",
                "item_id",
                graph.item_ids,
                embeddings,
                len(graph.user_ids),
            )
            pd.DataFrame.from_records(history).to_csv(
                temp_path / "training_history.csv",
                index=False,
                lineterminator="\n",
                float_format="%.9g",
            )
            scores = _candidate_scores(
                candidates, graph, embeddings, ensemble_alpha=ensemble_alpha
            )
            ranked = _rank_candidates(scores, fusion_ret_weight=fusion_ret_weight)
            scores.to_csv(
                temp_path / "candidate_scores_base.csv",
                index=False,
                lineterminator="\n",
                float_format="%.9g",
            )
            ranked.to_csv(
                temp_path / "ranked_candidates_base.csv",
                index=False,
                lineterminator="\n",
                float_format="%.9g",
            )

            artifact_paths = sorted(
                path for path in temp_path.rglob("*") if path.is_file()
            )
            artifact_hashes: dict[str, str] = {}
            for index, path in enumerate(artifact_paths, start=1):
                progress.update(index, len(artifact_paths), f"Hashing {path.name}")
                artifact_hashes[path.name] = sha256_file(path)

            config = {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "phase": "rank",
                "stage_version": RANK_STAGE_VERSION,
                "loss": LOSS_NAME,
                "graph_variant": graph_variant,
                "training_inputs": {
                    "paths": {
                        "train": str(train_path),
                        "validation": str(validation_path),
                        "active_candidates": str(candidate_path),
                        **(
                            {"category_history": str(category_path)}
                            if graph_variant == "graph_ui_item_category"
                            else {}
                        ),
                    },
                    "sha256": input_hashes,
                },
                "model_parameters": expected_model_parameters,
                "graph_stats": {
                    "user_count": len(graph.user_ids),
                    "item_count": len(graph.item_ids),
                    "category_count": len(graph.category_ids),
                    "user_item_edges": len(graph.user_item_pairs),
                    "item_category_edges": len(graph.item_category_pairs),
                    "category_link_coverage": float(graph.category_link_coverage),
                    "train_cutoff": int(graph.train_cutoff),
                },
                "selection": {
                    "selection_split": "validation",
                    "selection_scope": "warm_users",
                    "selection_metric": "warm_users_ndcg_at_50",
                    "selection_score": selected_ndcg,
                    "selected_epoch": selected_epoch,
                    "epochs_run": len(history),
                    "early_stopped": len(history) < max_epochs,
                    "no_refit_on_validation": True,
                    "test_used_for_selection": False,
                },
                "timing": {
                    "fit_seconds": fit_seconds,
                    "total_seconds": time.perf_counter() - training_started,
                },
                "environment": _rank_environment(resolved_device),
                "code_sha256": sha256_code(code_dir),
                "artifacts": artifact_hashes,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
            (temp_path / "model_config.json").write_text(
                json.dumps(config, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            _publish_run_directory(temp_path, output_dir)
    finally:
        if temp_path.exists():
            shutil.rmtree(temp_path, ignore_errors=True)

    print(
        f"Rank {LOSS_NAME}/{graph_variant} seed={seed} finished in "
        f"{time.perf_counter() - training_started:.1f}s -> {output_dir}"
    )
    return output_dir
