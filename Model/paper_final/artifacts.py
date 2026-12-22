"""Run-level verification, multi-seed report aggregation, and paired tests for paper_final."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import tempfile
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import torch

if __package__:
    from .evaluation import FINAL_TEST_STAGE_VERSION
    from .inventory import EVALUATION_UNIT, INVENTORY_MODE, INVENTORY_STAGE_VERSION
    from .model_comparison import (
        K_VALUES,
        MODEL_COMPARISON_STAGE_VERSION,
        MODEL_NAMES,
        PROTOCOLS,
        RANKING_METRICS,
        _read_json,
    )
    from .preprocessing import (
        DEFAULT_SPLIT_CONFIG,
        PREPROCESS_STAGE_VERSION,
        SPLIT_CONFIGS,
        _publish_run_directory,
        sha256_code,
        sha256_file,
    )
    from .progress import ProgressReporter
    from .rank import (
        DEFAULT_GRAPH_VARIANT,
        GRAPH_VARIANTS,
        LOSS_NAME,
        RANK_STAGE_VERSION,
    )
    from .retrieve import RETRIEVE_STAGE_VERSION
    from .sensitivity import SENSITIVITY_STAGE_VERSION
else:
    from evaluation import FINAL_TEST_STAGE_VERSION
    from inventory import EVALUATION_UNIT, INVENTORY_MODE, INVENTORY_STAGE_VERSION
    from model_comparison import (
        K_VALUES,
        MODEL_COMPARISON_STAGE_VERSION,
        MODEL_NAMES,
        PROTOCOLS,
        RANKING_METRICS,
        _read_json,
    )
    from preprocessing import (
        DEFAULT_SPLIT_CONFIG,
        PREPROCESS_STAGE_VERSION,
        SPLIT_CONFIGS,
        _publish_run_directory,
        sha256_code,
        sha256_file,
    )
    from progress import ProgressReporter
    from rank import (
        DEFAULT_GRAPH_VARIANT,
        GRAPH_VARIANTS,
        LOSS_NAME,
        RANK_STAGE_VERSION,
    )
    from retrieve import RETRIEVE_STAGE_VERSION
    from sensitivity import SENSITIVITY_STAGE_VERSION


REPORT_STAGE_VERSION = 2
DEFAULT_SEEDS = (42, 43, 44)
SUMMARY_METRICS = (*RANKING_METRICS, "coverage", "candidate_recall")
FORBIDDEN_IF_MARKERS = (
    "isolationforest",
    "isolation_forest",
    "use_if",
    "anomaly_score",
    "if_audit",
)


def _contains_if_marker(value: Any) -> str | None:
    if isinstance(value, dict):
        for key, item in value.items():
            key_lower = str(key).lower()
            for marker in FORBIDDEN_IF_MARKERS:
                if marker in key_lower:
                    return f"key:{key}"
            found = _contains_if_marker(item)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _contains_if_marker(item)
            if found is not None:
                return found
    elif isinstance(value, str):
        text_lower = value.lower()
        for marker in FORBIDDEN_IF_MARKERS:
            if marker in text_lower:
                return f"value:{value}"
    return None


def _paired_ttest(values_a: np.ndarray, values_b: np.ndarray) -> tuple[float, float]:
    """Safe paired t-test returning (0.0, 1.0) on identical or undersized pairs."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b) or len(a) < 2:
        return 0.0, 1.0
    diff = a - b
    if np.allclose(diff, 0.0) or float(np.std(diff, ddof=1)) == 0.0:
        return 0.0, 1.0
    t_stat, p_val = stats.ttest_rel(a, b)
    if not np.isfinite(t_stat) or not np.isfinite(p_val):
        return 0.0, 1.0
    return float(t_stat), float(p_val)


def _verify_stage_artifacts(
    stage_dir: Path,
    config_filename: str,
    stage_label: str,
    expected_version: int,
    expected_identity: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    config_path = stage_dir / config_filename
    if not config_path.is_file():
        raise FileNotFoundError(f"{stage_label} config not found: {config_path}")
    config = _read_json(config_path)
    config.setdefault("stage_version", 1)
    if config.get("stage_version") != expected_version:
        raise ValueError(
            f"{stage_label} stage_version mismatch in {config_path}: "
            f"{config.get('stage_version')} != {expected_version}"
        )
    for key, expected_val in expected_identity.items():
        if config.get(key) != expected_val:
            raise ValueError(
                f"{stage_label} {key} mismatch in {config_path}: "
                f"{config.get(key)!r} != {expected_val!r}"
            )
    artifacts = config.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError(f"{stage_label} missing artifact hashes: {config_path}")
    for relative_name, expected_hash in artifacts.items():
        rel_path = Path(relative_name)
        if (
            rel_path.is_absolute()
            or not rel_path.parts
            or any(part in {".", ".."} for part in rel_path.parts)
        ):
            raise ValueError(f"{stage_label} unsafe artifact path: {relative_name}")
        artifact_path = stage_dir / rel_path
        if not artifact_path.is_file():
            raise FileNotFoundError(f"{stage_label} artifact missing: {artifact_path}")
        if not isinstance(expected_hash, str) or sha256_file(artifact_path) != expected_hash:
            raise ValueError(f"{stage_label} artifact hash mismatch: {artifact_path}")
    marker = _contains_if_marker(config)
    if marker is not None:
        raise ValueError(f"{stage_label} contains forbidden Isolation Forest marker: {marker}")
    return config, sha256_file(config_path)


def verify_run_stages(
    processed_root: Path | str,
    run_id: str,
    *,
    split_config: str = DEFAULT_SPLIT_CONFIG,
    seeds: Sequence[int] | None = None,
    graph_variant: str = DEFAULT_GRAPH_VARIANT,
) -> dict[str, Any]:
    """Verify hashes, non-leakage rules, and Isolation Forest absence across all stages."""
    if Path(run_id).name != run_id or run_id in {"", ".", ".."}:
        raise ValueError("run_id must be a single safe directory name")
    if split_config not in SPLIT_CONFIGS:
        raise ValueError(f"Unsupported split_config: {split_config}")
    if graph_variant not in GRAPH_VARIANTS:
        raise ValueError(f"Unsupported graph_variant: {graph_variant}")

    run_dir = Path(processed_root) / run_id
    split_dir = run_dir / f"split_{split_config}"
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    manifest, manifest_hash = _verify_stage_artifacts(
        run_dir,
        "manifest.json",
        "Preprocess",
        PREPROCESS_STAGE_VERSION,
        {"dataset": "retailrocket", "run_id": run_id, "phase": "preprocess"},
    )
    if seeds is not None:
        target_seeds = tuple(sorted(dict.fromkeys(int(s) for s in seeds)))
    else:
        ft_root = split_dir / "final_test"
        discovered = (
            sorted(int(p.name.split("_", 1)[1]) for p in ft_root.glob("seed_*") if p.is_dir())
            if ft_root.is_dir()
            else []
        )
        target_seeds = tuple(discovered) if discovered else DEFAULT_SEEDS

    seed_details: dict[int, dict[str, Any]] = {}
    for seed in target_seeds:
        ret_cfg, ret_hash = _verify_stage_artifacts(
            split_dir / "retrieve" / f"seed_{seed}",
            "model_config.json",
            f"Retrieve seed={seed}",
            RETRIEVE_STAGE_VERSION,
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "phase": "retrieve",
            },
        )
        rank_cfg, rank_hash = _verify_stage_artifacts(
            split_dir / "rank" / LOSS_NAME / graph_variant / f"seed_{seed}",
            "model_config.json",
            f"Rank seed={seed}",
            RANK_STAGE_VERSION,
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "phase": "rank",
                "loss": LOSS_NAME,
                "graph_variant": graph_variant,
            },
        )
        rank_selection = rank_cfg.get("selection", {})
        if rank_selection.get("test_used_for_selection") is not False:
            raise ValueError(f"Rank seed={seed} used test data for selection")
        if (
            rank_selection.get("selection_split") != "validation"
            or rank_selection.get("selection_scope") != "warm_users"
            or rank_selection.get("selection_metric") != "warm_users_ndcg_at_50"
        ):
            raise ValueError(
                f"Rank seed={seed} does not follow the locked warm-user "
                "Validation checkpoint selection rule"
            )
        mc_cfg, mc_hash = _verify_stage_artifacts(
            split_dir / "model_comparison" / f"seed_{seed}",
            "model_config.json",
            f"Model comparison seed={seed}",
            MODEL_COMPARISON_STAGE_VERSION,
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "phase": "model_comparison",
            },
        )
        if mc_cfg.get("selection", {}).get("test_used_for_selection") is not False:
            raise ValueError(f"Model comparison seed={seed} used test data")
        inv_cfg, inv_hash = _verify_stage_artifacts(
            split_dir / "inventory" / f"seed_{seed}",
            "model_config.json",
            f"Inventory seed={seed}",
            INVENTORY_STAGE_VERSION,
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "phase": "inventory_eval",
                "inventory_mode": INVENTORY_MODE,
                "evaluation_unit": EVALUATION_UNIT,
            },
        )
        if inv_cfg.get("selection_rule", {}).get("test_used_for_selection") is not False:
            raise ValueError(f"Inventory seed={seed} used test data")
        ft_cfg, ft_hash = _verify_stage_artifacts(
            split_dir / "final_test" / f"seed_{seed}",
            "model_config.json",
            f"Final test seed={seed}",
            FINAL_TEST_STAGE_VERSION,
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "seed": seed,
                "phase": "final_test",
                "evaluation_split": "test",
            },
        )
        if ft_cfg.get("selection_rule", {}).get("test_used_for_selection") is not False:
            raise ValueError(f"Final test seed={seed} failed non-leakage check")

        seed_details[seed] = {
            "retrieve_hash": ret_hash,
            "rank_hash": rank_hash,
            "mc_hash": mc_hash,
            "inv_hash": inv_hash,
            "ft_hash": ft_hash,
            "dirs": {
                "retrieve": split_dir / "retrieve" / f"seed_{seed}",
                "rank": split_dir / "rank" / LOSS_NAME / graph_variant / f"seed_{seed}",
                "model_comparison": split_dir / "model_comparison" / f"seed_{seed}",
                "inventory": split_dir / "inventory" / f"seed_{seed}",
                "final_test": split_dir / "final_test" / f"seed_{seed}",
            },
        }

    optional_dirs: dict[str, Any] = {}
    sens_dir = split_dir / "sensitivity"
    if (sens_dir / "model_config.json").is_file():
        sens_cfg, _ = _verify_stage_artifacts(
            sens_dir,
            "model_config.json",
            "OFAT sensitivity",
            SENSITIVITY_STAGE_VERSION,
            {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "phase": "sensitivity",
            },
        )
        sensitivity_rule = sens_cfg.get("selection_rule", {})
        if sensitivity_rule.get("test_used_for_selection") is not False:
            raise ValueError("Sensitivity analysis used test data")
        if (
            sensitivity_rule.get("selection_split") != "validation"
            or sensitivity_rule.get("selection_metric") != "warm_users_ndcg_at_50"
        ):
            raise ValueError("Sensitivity analysis violates the locked Validation rule")
        optional_dirs["sensitivity"] = sens_dir

    return {
        "run_dir": run_dir,
        "split_dir": split_dir,
        "manifest": manifest,
        "manifest_hash": manifest_hash,
        "seeds": target_seeds,
        "seed_details": seed_details,
        "optional_dirs": optional_dirs,
    }


def _aggregate_seed_summary(df: pd.DataFrame, group_cols: list[str], metric_cols: Sequence[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    agg_spec: dict[str, Any] = {"seed_count": ("seed", "nunique")}
    for col in metric_cols:
        agg_spec[f"{col}_mean"] = (col, "mean")
        agg_spec[f"{col}_std"] = (col, "std")
    grouped = df.groupby(group_cols, sort=True).agg(**agg_spec).reset_index()
    for col in metric_cols:
        std_col = f"{col}_std"
        grouped[std_col] = grouped[std_col].fillna(0.0)
    return grouped


def verify_run_artifacts(
    processed_root: Path | str,
    run_id: str,
    *,
    split_config: str = DEFAULT_SPLIT_CONFIG,
    seeds: Sequence[int] | None = None,
    graph_variant: str = DEFAULT_GRAPH_VARIANT,
) -> Path:
    """Verify all stage hashes and generate cross-seed report CSVs under reports/."""
    verified = verify_run_stages(
        processed_root,
        run_id,
        split_config=split_config,
        seeds=seeds,
        graph_variant=graph_variant,
    )
    split_dir: Path = verified["split_dir"]
    target_seeds: tuple[int, ...] = verified["seeds"]
    seed_details: dict[int, dict[str, Any]] = verified["seed_details"]
    optional_dirs: dict[str, Path] = verified["optional_dirs"]

    progress = ProgressReporter(total_steps=4)
    with progress.task("Collect Final-Test, Inventory, and Timing CSVs across seeds"):
        ft_metrics_frames = []
        ret_metrics_frames = []
        ret_hybrid_frames = []
        fusion_frames = []
        timing_frames = []
        topk_frames = []
        inv_val_frames = []
        inv_test_user_frames = []
        inv_paired_frames = []

        for seed in target_seeds:
            ft_dir = seed_details[seed]["dirs"]["final_test"]
            inv_dir = seed_details[seed]["dirs"]["inventory"]
            ft_metrics_frames.append(pd.read_csv(ft_dir / "metrics.csv"))
            ret_metrics_frames.append(pd.read_csv(ft_dir / "retrieval_metrics.csv"))
            ret_hybrid_frames.append(pd.read_csv(ft_dir / "retrieval_hybrid_ablation.csv"))
            fusion_frames.append(pd.read_csv(ft_dir / "fusion_component_ablation.csv"))
            timing_frames.append(pd.read_csv(ft_dir / "timing_metrics.csv"))
            topk_frames.append(pd.read_csv(ft_dir / "topk_runtime.csv"))
            inv_val_frames.append(pd.read_csv(inv_dir / "inventory_validation_sensitivity_metrics.csv"))
            inv_test_user_frames.append(pd.read_csv(inv_dir / "inventory_user_metrics.csv"))
            inv_paired_frames.append(pd.read_csv(inv_dir / "paired_inventory_metrics.csv"))

        ft_df = pd.concat(ft_metrics_frames, ignore_index=True)
        ret_metrics_df = pd.concat(ret_metrics_frames, ignore_index=True)
        ret_hybrid_df = pd.concat(ret_hybrid_frames, ignore_index=True)
        fusion_df = pd.concat(fusion_frames, ignore_index=True)
        timing_df = pd.concat(timing_frames, ignore_index=True)
        topk_df = pd.concat(topk_frames, ignore_index=True)
        inv_val_df = pd.concat(inv_val_frames, ignore_index=True)
        inv_user_df = pd.concat(inv_test_user_frames, ignore_index=True)
        inv_paired_df = pd.concat(inv_paired_frames, ignore_index=True)

    with progress.task("Aggregate cross-seed summaries & paired Hybrid vs Baseline t-tests"):
        id_cols = [
            "dataset",
            "experiment_phase",
            "split_config",
            "evaluation_split",
            "comparison_protocol",
            "seed",
            "model",
            "loss",
            "graph_variant",
            "scope",
            "inventory_enabled",
            "gamma",
            "k",
        ]
        all_metrics_tidy_df = ft_df.melt(
            id_vars=id_cols,
            value_vars=list(SUMMARY_METRICS),
            var_name="metric",
            value_name="value",
        )
        summary_rows: list[dict[str, Any]] = []
        for (proto, model_name, scope, cutoff, metric_name), grp in all_metrics_tidy_df.groupby(
            ["comparison_protocol", "model", "scope", "k", "metric"], sort=True
        ):
            vals = grp["value"].to_numpy(dtype=np.float64)
            n = len(vals)
            mean_v = float(np.mean(vals)) if n else 0.0
            std_v = float(np.std(vals, ddof=1)) if n >= 2 else 0.0
            ci95 = (
                float(stats.t.ppf(0.975, df=n - 1) * std_v / np.sqrt(n))
                if n >= 2
                else 0.0
            )
            summary_rows.append(
                {
                    "split_config": split_config,
                    "comparison_protocol": proto,
                    "model": model_name,
                    "scope": scope,
                    "k": int(cutoff),
                    "metric": metric_name,
                    "mean": mean_v,
                    "std": std_v,
                    "ci_half_width_95": ci95,
                    "seed_count": n,
                }
            )
        final_summary_df = pd.DataFrame.from_records(summary_rows)

        # Paired seed delta: Hybrid minus each baseline
        paired_rows: list[dict[str, Any]] = []
        for (proto, scope, cutoff, metric_name), grp in all_metrics_tidy_df.groupby(
            ["comparison_protocol", "scope", "k", "metric"], sort=True
        ):
            hyb = (
                grp.loc[grp["model"] == "Hybrid", ["seed", "value"]]
                .set_index("seed")["value"]
            )
            for base_model in MODEL_NAMES:
                if base_model == "Hybrid":
                    continue
                base = (
                    grp.loc[grp["model"] == base_model, ["seed", "value"]]
                    .set_index("seed")["value"]
                )
                aligned = pd.concat(
                    [hyb.rename("hyb"), base.rename("base")], axis=1
                ).dropna()
                if aligned.empty:
                    continue
                h_vals = aligned["hyb"].to_numpy(dtype=np.float64)
                b_vals = aligned["base"].to_numpy(dtype=np.float64)
                deltas = h_vals - b_vals
                t_stat, p_val = _paired_ttest(h_vals, b_vals)
                b_mean = float(np.mean(b_vals))
                h_mean = float(np.mean(h_vals))
                rel_pct = ((h_mean - b_mean) / b_mean * 100.0) if b_mean else float("nan")
                paired_rows.append(
                    {
                        "split_config": split_config,
                        "comparison_protocol": proto,
                        "baseline_model": base_model,
                        "scope": scope,
                        "k": int(cutoff),
                        "metric": metric_name,
                        "hybrid_mean": h_mean,
                        "baseline_mean": b_mean,
                        "delta_mean": float(np.mean(deltas)),
                        "delta_std": (
                            float(np.std(deltas, ddof=1)) if len(deltas) >= 2 else 0.0
                        ),
                        "relative_pct": rel_pct,
                        "t_stat": t_stat,
                        "p_value": p_val,
                        "seed_count": int(len(deltas)),
                    }
                )
        paired_model_deltas_df = pd.DataFrame.from_records(paired_rows)

    with progress.task("Aggregate retrieval, fusion, inventory, timing & optional summaries"):
        ret_metric_cols = [
            c
            for c in ("candidate_recall", "jaccard", "duplicate_rate", "coverage")
            if c in ret_metrics_df.columns
        ]
        ret_group_cols = [
            c
            for c in ("strategy", "ratio_label", "budget_k", "is_active_retrieval", "scope", "k")
            if c in ret_metrics_df.columns
        ]
        retrieval_strategy_summary_df = (
            _aggregate_seed_summary(ret_metrics_df, ret_group_cols, ret_metric_cols)
            if ret_group_cols and ret_metric_cols
            else pd.DataFrame()
        )
        retrieval_hybrid_summary_df = _aggregate_seed_summary(
            ret_hybrid_df,
            ["strategy", "ratio_label", "budget_k", "is_active_retrieval", "scope", "k"],
            (*RANKING_METRICS, "coverage", "candidate_recall"),
        )
        fusion_component_summary_df = _aggregate_seed_summary(
            fusion_df,
            ["fusion_variant", "fusion_label", "w_ret", "w_gnn", "scope", "k"],
            (*RANKING_METRICS, "coverage", "candidate_recall"),
        )
        inv_val_summary_df = _aggregate_seed_summary(
            inv_val_df,
            ["inventory_enabled", "gamma", "setting_label", "scope", "k"],
            (*RANKING_METRICS, "coverage", "in_stock_rate"),
        )
        inv_test_summary_df = (
            inv_paired_df.groupby(["scope", "k", "metric", "gamma"], sort=True)
            .agg(
                seed_count=("seed", "nunique"),
                off_mean=("off_mean", "mean"),
                off_std=("off_mean", "std"),
                on_mean=("on_mean", "mean"),
                on_std=("on_mean", "std"),
                delta_mean=("delta_mean", "mean"),
                delta_std=("delta_mean", "std"),
            )
            .reset_index()
        )
        for c in ("off_std", "on_std", "delta_std"):
            inv_test_summary_df[c] = inv_test_summary_df[c].fillna(0.0)

        for col in ("stage", "model", "loss", "ablation"):
            if col in timing_df.columns:
                timing_df[col] = timing_df[col].fillna("").astype(str)
        timing_summary_df = (
            timing_df.groupby(["stage", "model", "loss", "ablation"], sort=True, dropna=False)
            .agg(
                seed_count=("seed", "nunique"),
                elapsed_seconds_mean=("elapsed_seconds", "mean"),
                elapsed_seconds_std=("elapsed_seconds", "std"),
            )
            .reset_index()
        )
        timing_summary_df["elapsed_seconds_std"] = timing_summary_df[
            "elapsed_seconds_std"
        ].fillna(0.0)

        topk_runtime_summary_df = (
            topk_df.groupby(["k"], sort=True)
            .agg(
                seed_count=("seed", "nunique"),
                runtime_seconds_mean=("runtime_seconds", "mean"),
                runtime_seconds_std=("runtime_seconds", "std"),
                ms_per_user_mean=("ms_per_user", "mean"),
            )
            .reset_index()
        )
        topk_runtime_summary_df["runtime_seconds_std"] = topk_runtime_summary_df[
            "runtime_seconds_std"
        ].fillna(0.0)

    reports_dir = split_dir / "reports"
    reports_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=".reports.", dir=str(reports_dir.parent)))
    try:
        with progress.task("Write verified report CSVs & report_config.json"):
            outputs: list[tuple[str, pd.DataFrame]] = [
                ("all_metrics_tidy.csv", all_metrics_tidy_df),
                ("final_test_model_summary.csv", final_summary_df),
                ("paired_model_deltas.csv", paired_model_deltas_df),
                ("retrieval_strategy_summary.csv", retrieval_strategy_summary_df),
                ("retrieval_hybrid_summary.csv", retrieval_hybrid_summary_df),
                ("fusion_component_summary.csv", fusion_component_summary_df),
                ("inventory_validation_sensitivity_summary.csv", inv_val_summary_df),
                ("inventory_test_paired_summary.csv", inv_test_summary_df),
                ("inventory_user_metrics_all_seeds.csv", inv_user_df),
                ("timing_summary.csv", timing_summary_df),
                ("topk_runtime_summary.csv", topk_runtime_summary_df),
            ]
            if "sensitivity" in optional_dirs:
                s_dir = optional_dirs["sensitivity"]
                outputs.append(
                    (
                        "ofat_sensitivity_summary.csv",
                        pd.read_csv(s_dir / "ofat_sensitivity_summary.csv"),
                    )
                )
                outputs.append(
                    (
                        "ofat_best_summary.csv",
                        pd.read_csv(s_dir / "ofat_best_summary.csv"),
                    )
                )
                shutil.copy2(
                    s_dir / "tuned_pipeline_config.json",
                    temp_dir / "tuned_pipeline_config.json",
                )

            for fn, frame in outputs:
                frame.to_csv(
                    temp_dir / fn,
                    index=False,
                    lineterminator="\n",
                    float_format="%.9g",
                )

            env_lock = {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
            }
            (temp_dir / "environment_lock.json").write_text(
                json.dumps(env_lock, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            artifact_hashes = {
                p.name: sha256_file(p)
                for p in sorted(temp_dir.iterdir())
                if p.is_file()
            }
            report_cfg = {
                "dataset": "retailrocket",
                "run_id": run_id,
                "split_config": split_config,
                "phase": "reports",
                "experiment_phase": "paper_final",
                "stage_version": REPORT_STAGE_VERSION,
                "graph_variant": graph_variant,
                "seeds": list(target_seeds),
                "has_sensitivity": "sensitivity" in optional_dirs,
                "code_sha256": sha256_code(Path(__file__).resolve().parent),
                "artifacts": artifact_hashes,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            (temp_dir / "report_config.json").write_text(
                json.dumps(report_cfg, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            _publish_run_directory(temp_dir, reports_dir)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"Verified artifacts and generated reports -> {reports_dir}")
    return reports_dir
