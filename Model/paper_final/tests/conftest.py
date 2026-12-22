"""Shared synthetic Retailrocket fixtures for paper_final tests."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd
import pytest

MODEL_DIR = Path(__file__).resolve().parents[1]
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))


@pytest.fixture
def synthetic_retailrocket_raw_dir(tmp_path: Path) -> Path:
    """Create a deterministic synthetic Retailrocket raw dataset with category & availability history."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    base_ts = 1_440_000_000_000  # ~2015-08-19
    hour_ms = 3_600_000
    rows: list[dict[str, Any]] = []
    event_counter = 0

    users = list(range(1, 13))
    items = list(range(101, 121))

    # 160 chronologically ordered train/val/test interactions with guaranteed K-core >= 3
    for step in range(180):
        uid = users[step % len(users)]
        iid = items[(step + (step // len(users)) * 3) % len(items)]
        # Make every user interact with multiple items and include positives in val/test tails
        if step >= 120:
            etype = "transaction" if step % 3 == 0 else ("addtocart" if step % 2 == 0 else "view")
        else:
            etype = "view" if step % 5 else ("addtocart" if step % 10 == 0 else "transaction")
        rows.append(
            {
                "timestamp": base_ts + step * hour_ms,
                "visitorid": uid,
                "event": etype,
                "itemid": iid,
                "transactionid": 5000 + event_counter if etype == "transaction" else "",
            }
        )
        event_counter += 1

    # Add extra interactions per user-item so every user & item easily survives K-core=3
    for uid in users:
        for extra_offset in range(4):
            iid = items[(uid + extra_offset) % len(items)]
            rows.append(
                {
                    "timestamp": base_ts + extra_offset * 123_456,
                    "visitorid": uid,
                    "event": "view",
                    "itemid": iid,
                    "transactionid": "",
                }
            )

    pd.DataFrame(rows).to_csv(raw_dir / "events.csv", index=False)

    # Item properties: categoryid + available before train cutoff AND future sentinel timestamps
    prop_rows_1: list[dict[str, Any]] = []
    prop_rows_2: list[dict[str, Any]] = []
    train_early_ts = base_ts - 10 * hour_ms
    mid_val_ts = base_ts + 135 * hour_ms
    far_future_ts = base_ts + 500 * hour_ms

    for idx, iid in enumerate(items):
        cat_id = 10 + (idx % 4)
        prop_rows_1.append(
            {
                "timestamp": train_early_ts + idx * 1000,
                "itemid": iid,
                "property": "categoryid",
                "value": str(cat_id),
            }
        )
        # Future category update that MUST NOT leak into training graph
        prop_rows_2.append(
            {
                "timestamp": far_future_ts + idx * 1000,
                "itemid": iid,
                "property": "categoryid",
                "value": str(99900 + idx),
            }
        )
        # Train-time availability snapshot
        prop_rows_1.append(
            {
                "timestamp": train_early_ts + idx * 1000,
                "itemid": iid,
                "property": "available",
                "value": "1" if idx % 2 == 0 else "0",
            }
        )
        # Mid-validation availability flip (available to Test snapshot, NOT to Validation snapshot!)
        prop_rows_2.append(
            {
                "timestamp": mid_val_ts + idx * 1000,
                "itemid": iid,
                "property": "available",
                "value": "0" if idx % 2 == 0 else "1",
            }
        )
        # Far-future availability (MUST NOT leak into Validation or Test cutoff snapshot!)
        prop_rows_2.append(
            {
                "timestamp": far_future_ts + idx * 1000,
                "itemid": iid,
                "property": "available",
                "value": "1",
            }
        )

    pd.DataFrame(prop_rows_1).to_csv(raw_dir / "item_properties_part1.csv", index=False)
    pd.DataFrame(prop_rows_2).to_csv(raw_dir / "item_properties_part2.csv", index=False)
    pd.DataFrame(
        [{"categoryid": c, "parentid": 1} for c in (10, 11, 12, 13)]
    ).to_csv(raw_dir / "category_tree.csv", index=False)

    return raw_dir


@pytest.fixture
def fast_pipeline_config() -> dict[str, Any]:
    """Small fast configuration matching paper_final schema for quick pytest verification."""
    return {
        "dataset": "retailrocket",
        "experiment_phase": "paper_final",
        "k_core": 3,
        "split_configs": ["70-10-20"],
        "seeds": [42, 43],
        "retrieve": {
            "factors": 8,
            "als_iterations": 6,
            "als_alpha": 2.0,
            "als_regularization": 0.02,
            "bpr_epochs": 4,
            "bpr_min_epochs": 1,
            "bpr_patience": 2,
            "bpr_batch_size": 1024,
            "bpr_learning_rate": 0.001,
            "bpr_regularization": 0.03,
            "bpr_negative_sampler": "popularity",
            "source_candidate_k": 20,
            "budget_k_values": [250, 500, 1000, 2000],
            "score_fusion_alpha": 0.5,
            "active_retrieval": {
                "strategy": "score_fusion",
                "budget_k": 500,
                "ratio": "50:50",
            },
        },
        "rank": {
            "loss": "loss_infonce",
            "graph_variant": "graph_ui_item_category",
            "negative_count": 4,
            "temperature": 0.2,
            "embedding_dim": 8,
            "layers": 2,
            "edge_dropout": 0.1,
            "learning_rate": 0.001,
            "batch_size": 128,
            "max_epochs": 4,
            "min_epochs": 1,
            "patience": 2,
        },
        "fusion": {
            "fusion_ret_weight": 0.5,
            "als_bpr_weights": {"w_als": 0.5, "w_bpr": 0.5},
        },
        "inventory": {
            "mode": "cutoff_snapshot",
            "evaluation_unit": "user_level",
            "test_gamma": 1.5,
            "validation_gammas": [0.5, 1.0, 1.5, 2.0],
        },
        "sensitivity": {
            "seeds": [42],
            "weight_seeds": [42, 43],
            "als_factors": [4, 8],
            "als_alpha": [1.0, 2.0],
            "als_regularization": [0.01, 0.02],
            "gnn_embedding_dim": [4, 8],
            "gnn_layers": [1, 2],
            "gnn_learning_rate": [0.001, 0.005],
            "ensemble_alpha": [0.0, 0.5, 1.0],
            "fusion_ret_weight": [0.0, 0.5, 1.0],
        },
    }
