"""IEEE Access publication-grade DPI 600 plotting and LaTeX/CSV table generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd

if __package__:
    from .preprocessing import DEFAULT_SPLIT_CONFIG
else:
    from preprocessing import DEFAULT_SPLIT_CONFIG


DOUBLE_COL_WIDTH = 7.16
SINGLE_COL_WIDTH = 3.5

COLOR_NDCG = "#2ECC71"
COLOR_NDCG_EDGE = "#1E8449"
COLOR_RECALL = "#3498DB"
COLOR_RECALL_EDGE = "#2471A3"
COLOR_RUNTIME = "#9B59B6"
COLOR_RUNTIME_TEXT = "#5B2C6F"
COLOR_BAR_BG = "#D5D8DC"
COLOR_BAR_BG_EDGE = "#ABB2B9"
COLOR_COVERAGE = "#16A085"
COLOR_INSTOCK = "#E67E22"
COLOR_INSTOCK_TEXT = "#BA4A00"
COLOR_SELECTED_BG = "#FFF3CD"
COLOR_SELECTED_EDGE = "#D4AC0D"

INTEGER_OFAT_PARAMS = {"als_factors", "gnn_embedding_dim", "gnn_layers"}

OFAT_PANEL_TITLES = {
    "als_factors": "ALS Latent Factors",
    "als_alpha": "ALS Confidence (\u03b1)",
    "als_regularization": "ALS Regularization",
    "gnn_embedding_dim": "GNN Embedding Dim.",
    "gnn_layers": "GNN Layers",
    "gnn_learning_rate": "GNN Learning Rate",
    "ensemble_alpha": "Ensemble \u03b1 (ALS+BPR)",
    "fusion_ret_weight": "Fusion Weight (Retrieval vs. GNN)",
}

OFAT_GRID_TITLES = {
    "als_factors": "ALS Latent Factors",
    "als_alpha": "ALS Confidence (\u03b1)",
    "als_regularization": "ALS Regularization",
    "gnn_embedding_dim": "GNN Embedding Dim.",
    "gnn_layers": "GNN Layers",
    "gnn_learning_rate": "GNN Learning Rate",
    "ensemble_alpha": "Ensemble \u03b1 (ALS+BPR)",
    "fusion_ret_weight": "Fusion Weight\n(Retrieval vs. GNN)",
}

OFAT_X_LABELS = {
    "als_factors": "Latent Factors",
    "als_alpha": "Confidence (\u03b1)",
    "als_regularization": "Regularization (\u03bb)",
    "gnn_embedding_dim": "Embedding Dimension",
    "gnn_layers": "Number of Layers",
    "gnn_learning_rate": "Learning Rate",
    "ensemble_alpha": "Ensemble Weight (\u03b1)",
    "fusion_ret_weight": "Retrieval Weight",
}


def setup_ieee_style() -> None:
    """Configure global matplotlib rcParams for IEEE Access two-column readability."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.8,
            "lines.markersize": 4.8,
            "savefig.dpi": 600,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _clean_text(value: Any) -> str:
    """Sanitize display text so underscores never appear in plots or tables."""
    text = str(value).strip()
    replacements = {
        "all_users": "All Users",
        "warm_users": "Warm Users",
        "all_catalog": "All Catalog",
        "shared_candidate": "Shared Candidate",
        "graph_ui_item_category": "UI+Category",
        "lightgcn_only": "LightGCN Only",
        "hybrid_1to1": "Hybrid (1:1)",
        "als_bpr": "ALS+BPR Only",
        "ret_07_gnn_03": "Ret 0.7 + GNN 0.3",
        "hybrid_locked": "Hybrid (1:1)",
        "score_fusion": "ScoreFusion",
        "als_only": "ALS Only",
        "bpr_only": "BPR Only",
        "in_stock_rate": "In-Stock Rate",
        "coverage": "Coverage",
        "ndcg": "NDCG",
        "recall": "Recall",
        "mrr": "MRR",
        "candidate_recall": "Candidate Recall",
        "als_factors": "ALS Factors",
        "als_alpha": "ALS Alpha",
        "als_regularization": "ALS Regularization",
        "gnn_embedding_dim": "GNN Embedding Dim",
        "gnn_layers": "GNN Layers",
        "gnn_learning_rate": "GNN Learning Rate",
        "ensemble_alpha": "Ensemble Alpha (ALS+BPR)",
        "fusion_ret_weight": "Fusion Weight (Ret vs GNN)",
    }
    if text in replacements:
        return replacements[text]
    return text.replace("_", " ")


def _format_param_tick(val: Any, param_name: str) -> str:
    """Format OFAT tick labels cleanly (integers without '.0', floats concise)."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if param_name in INTEGER_OFAT_PARAMS:
        return str(int(round(num)))
    if param_name in {"ensemble_alpha", "fusion_ret_weight"}:
        return f"{num:.1f}"
    if num.is_integer():
        return str(int(round(num)))
    return f"{num:g}"


def _save_figure(fig: plt.Figure, out_stem: Path) -> list[Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor="white",
    )
    plt.close(fig)
    return [png_path, pdf_path]


def _style_spines_black(ax: plt.Axes, ax_right: plt.Axes | None = None) -> None:
    """Keep all 4 spines consistently black across single and dual-axis figures."""
    for target in (ax, ax_right):
        if target is None:
            continue
        for side in ("top", "bottom", "left", "right"):
            target.spines[side].set_color("black")
            target.spines[side].set_linewidth(0.9)


def _style_dual_axes(ax_left: plt.Axes, ax_right: plt.Axes) -> None:
    ax_left.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_right.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_left.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax_left.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.45, zorder=0)
    ax_left.set_axisbelow(True)
    _style_spines_black(ax_left, ax_right)


def _model_runtimes_from_timing(timing_df: pd.DataFrame) -> dict[str, float]:
    if timing_df.empty:
        return {m: 0.0 for m in ("ALS", "BPR", "ALS+BPR", "LightGCN", "Hybrid")}
    by_stage = {
        str(row["stage"]): float(row["elapsed_seconds_mean"])
        for _, row in timing_df.iterrows()
    }
    t_als = by_stage.get("train_als", 0.0)
    t_bpr = by_stage.get("train_bpr", 0.0)
    t_ret = by_stage.get("retrieve_score_fusion_build", 0.0)
    t_gnn = by_stage.get("train_gnn", 0.0)
    t_inv = by_stage.get("inventory_cutoff_on", 0.0)
    return {
        "ALS": t_als,
        "BPR": t_bpr,
        "ALS+BPR": t_als + t_bpr + t_ret,
        "LightGCN": t_gnn,
        "Hybrid": t_als + t_bpr + t_ret + t_gnn + t_inv,
    }


def plot_fig2_model_comparison(
    reports_dir: Path,
    figures_dir: Path,
    *,
    primary_k: int = 50,
    scope: str = "warm_users",
    protocol: str = "shared_candidate",
) -> list[Path]:
    """Fig. 2: 5-model Baseline & Hybrid (with Inventory gamma=1.5) Comparison."""
    summary_df = pd.read_csv(reports_dir / "final_test_model_summary.csv")
    timing_df = (
        pd.read_csv(reports_dir / "timing_summary.csv")
        if (reports_dir / "timing_summary.csv").is_file()
        else pd.DataFrame()
    )
    inv_test_path = reports_dir / "inventory_test_paired_summary.csv"
    inv_test_df = pd.read_csv(inv_test_path) if inv_test_path.is_file() else pd.DataFrame()
    sub = summary_df.loc[
        (summary_df["comparison_protocol"] == protocol)
        & (summary_df["scope"] == scope)
        & (summary_df["k"] == int(primary_k))
    ]
    model_order = ["ALS", "BPR", "ALS+BPR", "LightGCN", "Hybrid"]
    display_names = ["ALS", "BPR", "ALS+BPR", "LightGCN", "Hybrid (Ours)"]
    runtimes = _model_runtimes_from_timing(timing_df)

    ndcg_means, ndcg_stds = [], []
    rec_means, rec_stds = [], []
    time_vals = []
    for m in model_order:
        if m == "Hybrid" and not inv_test_df.empty:
            inv_sub = inv_test_df.loc[
                (inv_test_df["scope"] == scope) & (inv_test_df["k"] == int(primary_k))
            ]
            r_inv_n = inv_sub.loc[inv_sub["metric"] == "ndcg"]
            r_inv_r = inv_sub.loc[inv_sub["metric"] == "recall"]
            if not r_inv_n.empty and not r_inv_r.empty:
                ndcg_means.append(float(r_inv_n["on_mean"].iloc[0]))
                ndcg_stds.append(float(r_inv_n["on_std"].iloc[0]))
                rec_means.append(float(r_inv_r["on_mean"].iloc[0]))
                rec_stds.append(float(r_inv_r["on_std"].iloc[0]))
                time_vals.append(float(runtimes.get(m, 0.0)))
                continue
        r_ndcg = sub.loc[(sub["model"] == m) & (sub["metric"] == "ndcg")]
        r_rec = sub.loc[(sub["model"] == m) & (sub["metric"] == "recall")]
        ndcg_means.append(float(r_ndcg["mean"].iloc[0]) if not r_ndcg.empty else 0.0)
        ndcg_stds.append(float(r_ndcg["std"].iloc[0]) if not r_ndcg.empty else 0.0)
        rec_means.append(float(r_rec["mean"].iloc[0]) if not r_rec.empty else 0.0)
        rec_stds.append(float(r_rec["std"].iloc[0]) if not r_rec.empty else 0.0)
        time_vals.append(float(runtimes.get(m, 0.0)))

    fig, ax1 = plt.subplots(figsize=(DOUBLE_COL_WIDTH, 3.5))
    ax2 = ax1.twinx()
    _style_dual_axes(ax1, ax2)

    x = np.arange(len(model_order), dtype=np.float64) * 1.18
    width = 0.24
    offset = 0.285
    bars_n = ax1.bar(
        x - offset,
        ndcg_means,
        width,
        color=COLOR_NDCG,
        edgecolor="black",
        linewidth=0.8,
        label=f"NDCG@{primary_k}",
        zorder=3,
    )
    bars_r = ax1.bar(
        x,
        rec_means,
        width,
        color=COLOR_RECALL,
        edgecolor="black",
        linewidth=0.8,
        label=f"Recall@{primary_k}",
        zorder=3,
    )
    bars_t = ax2.bar(
        x + offset,
        time_vals,
        width,
        color=COLOR_RUNTIME,
        edgecolor="black",
        linewidth=0.8,
        label="Total Runtime (s)",
        zorder=3,
    )

    max_acc = max(ndcg_means + rec_means + [0.05])
    acc_ylim = max(max_acc * 1.42, 0.180)
    ax1.set_ylim(0.0, acc_ylim)
    max_time = max(time_vals + [1.0])
    time_ylim = max(max_time * 1.28, 1200.0) if max_time > 100.0 else max_time * 1.35
    ax2.set_ylim(0.0, time_ylim)
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))

    for bar in bars_n:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + acc_ylim * 0.018,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#111111",
        )
    for bar in bars_r:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + acc_ylim * 0.018,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#111111",
        )
    for bar in bars_t:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + time_ylim * 0.018,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=COLOR_RUNTIME_TEXT,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(display_names, fontsize=8.8)
    ax1.set_ylabel(f"NDCG@{primary_k} / Recall@{primary_k}")
    ax2.set_ylabel("Total Runtime (s)", color=COLOR_RUNTIME_TEXT)
    ax2.tick_params(axis="y", colors=COLOR_RUNTIME_TEXT)
    ax1.set_title(
        f"Model Comparison ({_clean_text(scope)}, K={primary_k})",
        pad=8,
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor="#CCCCCC",
        fontsize=8.0,
    )
    fig.tight_layout()
    return _save_figure(fig, figures_dir / "fig2_model_comparison")


def _draw_ofat_panel(
    ax1: plt.Axes,
    panel: pd.DataFrame,
    *,
    sensitivity_k: int,
    title: str,
    x_label: str = "",
    show_left_ylabel: bool = True,
    show_right_ylabel: bool = True,
    headroom_ratio: float = 0.34,
    title_fontsize: float = 10.0,
    tick_fontsize: float = 8.0,
    axis_label_fontsize: float = 9.0,
    inside_legend: bool = False,
    compact_lr_ticks: bool = False,
) -> tuple[Any, Any, mpatches.Patch]:
    ax2 = ax1.twinx()
    pname = str(panel["param_name"].iloc[0])
    raw_vals = list(panel["param_value"])
    if compact_lr_ticks and pname == "gnn_learning_rate":
        x_labels = [f"{float(v):.0e}".replace("e-0", "e-") for v in raw_vals]
    else:
        x_labels = [_format_param_tick(v, pname) for v in raw_vals]
    ndcg_vals = panel["ndcg_mean"].to_numpy(dtype=np.float64)
    rec_vals = panel["recall_mean"].to_numpy(dtype=np.float64)
    # Highlight the locked Base model configuration (consistent with pipeline_config.json & final Test results)
    highlight_col = "is_base_value" if "is_base_value" in panel.columns else "is_selected_best"
    is_best = panel[highlight_col].to_numpy(dtype=bool)

    x = np.arange(len(x_labels), dtype=np.float64)
    w = 0.36

    # Option A: Soft vertical band behind Selected pair (no star, no thick bar border)
    for idx_i, best_flag in enumerate(is_best):
        if best_flag:
            ax1.axvspan(
                x[idx_i] - w - 0.08,
                x[idx_i] + w + 0.08,
                facecolor=COLOR_SELECTED_BG,
                alpha=0.55,
                zorder=0,
            )

    b1 = ax1.bar(
        x - w / 2,
        ndcg_vals,
        w,
        color=COLOR_NDCG,
        edgecolor="black",
        linewidth=0.8,
        label=f"NDCG@{sensitivity_k}",
        zorder=3,
    )
    b2 = ax2.bar(
        x + w / 2,
        rec_vals,
        w,
        color=COLOR_RECALL,
        edgecolor="black",
        linewidth=0.8,
        label=f"Recall@{sensitivity_k}",
        zorder=3,
    )

    n_min, n_max = float(ndcg_vals.min()), float(ndcg_vals.max())
    r_min, r_max = float(rec_vals.min()), float(rec_vals.max())
    n_span = n_max - n_min
    r_span = r_max - r_min
    n_low = max(0.0, n_min - max(n_span * 0.25, n_max * 0.025, 0.002))
    r_low = max(0.0, r_min - max(r_span * 0.25, r_max * 0.025, 0.002))
    n_height = max(n_max - n_low, 1e-4)
    r_height = max(r_max - r_low, 1e-4)
    fill_frac = max(0.45, min(0.85, 1.0 - headroom_ratio))
    ax1.set_ylim(n_low, n_low + n_height / fill_frac)
    ax2.set_ylim(r_low, r_low + r_height / fill_frac)

    ax1.yaxis.set_major_locator(MaxNLocator(nbins=4 if compact_lr_ticks else 5))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=4 if compact_lr_ticks else 5))
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax1.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.45, zorder=0)
    ax1.set_axisbelow(True)
    _style_spines_black(ax1, ax2)

    tick_pad = 1.5 if compact_lr_ticks else 3.5
    ax1.tick_params(axis="y", colors=COLOR_NDCG_EDGE, labelsize=tick_fontsize, pad=tick_pad)
    ax2.tick_params(axis="y", colors=COLOR_RECALL_EDGE, labelsize=tick_fontsize, pad=tick_pad)
    if show_left_ylabel:
        ax1.set_ylabel(
            f"NDCG@{sensitivity_k}",
            color=COLOR_NDCG_EDGE,
            fontsize=axis_label_fontsize,
        )
    if show_right_ylabel:
        ax2.set_ylabel(
            f"Recall@{sensitivity_k}",
            color=COLOR_RECALL_EDGE,
            fontsize=axis_label_fontsize,
        )

    ax1.set_xticks(x)
    if compact_lr_ticks and pname == "gnn_learning_rate":
        ax1.set_xticklabels(x_labels, fontsize=tick_fontsize - 0.3, rotation=38, ha="right")
    elif compact_lr_ticks and len(x_labels) >= 7:
        ax1.set_xticklabels(x_labels, fontsize=tick_fontsize - 0.5)
    else:
        ax1.set_xticklabels(x_labels, fontsize=tick_fontsize)
    ax1.tick_params(axis="x", pad=2.0 if compact_lr_ticks else 3.5)
    for tick_lbl, best_flag in zip(ax1.get_xticklabels(), is_best):
        if best_flag:
            tick_lbl.set_fontweight("bold")
    if x_label:
        ax1.set_xlabel(x_label, fontsize=axis_label_fontsize)
    ax1.set_title(title, fontsize=title_fontsize, pad=6)

    selected_patch = mpatches.Patch(
        facecolor=COLOR_SELECTED_BG,
        edgecolor=COLOR_SELECTED_EDGE,
        alpha=0.8,
        linewidth=0.7,
        label="Selected",
    )
    if inside_legend:
        ax2.legend(
            [b1, b2, selected_patch],
            [f"NDCG@{sensitivity_k}", f"Recall@{sensitivity_k}", "Selected"],
            loc="upper left",
            ncol=3,
            frameon=True,
            facecolor="white",
            framealpha=0.9,
            edgecolor="#CCCCCC",
            fontsize=7.6,
            columnspacing=1.0,
            handletextpad=0.5,
        )

    return b1, b2, selected_patch


def plot_fig3_sensitivity_grid(
    reports_dir: Path,
    figures_dir: Path,
    *,
    sensitivity_k: int = 50,
    scope: str = "warm_users",
) -> list[Path]:
    """Fig. 3: Individual high-res plots (fig3a..fig3h) + 2x4 integrated grid (fig3_sensitivity_grid)."""
    summary_path = reports_dir / "ofat_sensitivity_summary.csv"
    if not summary_path.is_file():
        return []
    df = pd.read_csv(summary_path)
    sub = df.loc[(df["scope"] == scope) & (df["k"] == int(sensitivity_k))]
    if sub.empty:
        return []

    panel_orders = sorted(sub["panel_order"].unique())
    letters = "abcdefghijkl"
    saved: list[Path] = []

    # 1. Individual crisp figure for each hyperparameter (legend inside upper left)
    for idx, p_order in enumerate(panel_orders):
        panel = sub.loc[sub["panel_order"] == p_order].sort_values("value_order")
        pname = str(panel["param_name"].iloc[0])
        title = OFAT_PANEL_TITLES.get(pname, _clean_text(panel["param_label"].iloc[0]))
        x_lbl = OFAT_X_LABELS.get(pname, title)
        fig_i, ax_i = plt.subplots(figsize=(4.8, 3.25))
        _draw_ofat_panel(
            ax_i,
            panel,
            sensitivity_k=sensitivity_k,
            title=title,
            x_label=x_lbl,
            show_left_ylabel=True,
            show_right_ylabel=True,
            headroom_ratio=0.33,
            title_fontsize=10.0,
            tick_fontsize=8.0,
            axis_label_fontsize=9.0,
            inside_legend=True,
            compact_lr_ticks=False,
        )
        fig_i.tight_layout()
        saved.extend(
            _save_figure(fig_i, figures_dir / f"fig3{letters[idx]}_{pname}")
        )

    # 2. Integrated 2x4 grid (exact IEEE 7.16 inch double-column width, shared top legend)
    n_panels = len(panel_orders)
    ncols = 4
    nrows = (n_panels + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL_WIDTH, 4.7))
    axes_flat = np.asarray(axes).reshape(-1)
    legend_handles: list[Any] = []
    legend_labels: list[str] = []

    for idx, p_order in enumerate(panel_orders):
        panel = sub.loc[sub["panel_order"] == p_order].sort_values("value_order")
        pname = str(panel["param_name"].iloc[0])
        base_title = OFAT_GRID_TITLES.get(pname, _clean_text(panel["param_label"].iloc[0]))
        col_idx = idx % ncols
        b1, b2, sel_patch = _draw_ofat_panel(
            axes_flat[idx],
            panel,
            sensitivity_k=sensitivity_k,
            title=f"({letters[idx]}) {base_title}",
            x_label="",
            show_left_ylabel=(col_idx == 0),
            show_right_ylabel=(col_idx == ncols - 1),
            headroom_ratio=0.20,
            title_fontsize=7.0,
            tick_fontsize=5.4,
            axis_label_fontsize=7.5,
            inside_legend=False,
            compact_lr_ticks=True,
        )
        if not legend_handles:
            legend_handles = [b1, b2, sel_patch]
            legend_labels = [f"NDCG@{sensitivity_k}", f"Recall@{sensitivity_k}", "Selected"]

    for extra_idx in range(n_panels, len(axes_flat)):
        axes_flat[extra_idx].set_visible(False)

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=3,
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            edgecolor="#CCCCCC",
            fontsize=8.0,
        )
    fig.subplots_adjust(
        left=0.075,
        right=0.925,
        bottom=0.09,
        top=0.86,
        wspace=0.86,
        hspace=0.48,
    )
    saved.extend(_save_figure(fig, figures_dir / "fig3_sensitivity_grid"))
    return saved


def plot_fig4_topk_tradeoff(
    reports_dir: Path,
    figures_dir: Path,
    *,
    primary_k: int = 50,
    scope: str = "warm_users",
    protocol: str = "shared_candidate",
) -> list[Path]:
    """Fig. 4: Top-K Accuracy vs. Ranking Runtime Trade-off (K=10..200)."""
    summary_df = pd.read_csv(reports_dir / "final_test_model_summary.csv")
    runtime_df = pd.read_csv(reports_dir / "topk_runtime_summary.csv")
    hyb = summary_df.loc[
        (summary_df["model"] == "Hybrid")
        & (summary_df["comparison_protocol"] == protocol)
        & (summary_df["scope"] == scope)
        & (summary_df["k"] >= 10)
    ]
    ndcg_df = hyb.loc[hyb["metric"] == "ndcg"].sort_values("k")
    rec_df = hyb.loc[hyb["metric"] == "recall"].sort_values("k")
    rt_df = runtime_df.sort_values("k")

    fig, ax1 = plt.subplots(figsize=(7.5, 3.6))
    ax2 = ax1.twinx()
    _style_dual_axes(ax1, ax2)

    ks = rt_df["k"].to_numpy(dtype=np.int64)
    rt_vals = rt_df["runtime_seconds_mean"].to_numpy(dtype=np.float64)
    bars = ax2.bar(
        ks,
        rt_vals,
        width=5.2,
        color=COLOR_BAR_BG,
        edgecolor=COLOR_BAR_BG_EDGE,
        alpha=0.45,
        linewidth=0.7,
        label="Ranking Runtime (s)",
        zorder=1,
    )
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    # Color-unified with paper palette: NDCG=Green(o), Recall=Blue(s)
    l_ndcg = ax1.plot(
        ndcg_df["k"],
        ndcg_df["mean"],
        color=COLOR_NDCG_EDGE,
        marker="o",
        markersize=4.6,
        linewidth=1.9,
        label="NDCG@K",
        zorder=4,
    )
    l_rec = ax1.plot(
        rec_df["k"],
        rec_df["mean"],
        color=COLOR_RECALL_EDGE,
        marker="s",
        markersize=4.6,
        linewidth=1.9,
        label="Recall@K",
        zorder=4,
    )
    ax1.axvline(
        primary_k,
        color="#555555",
        linestyle="--",
        linewidth=1.1,
        zorder=3,
    )
    max_y1 = max(float(rec_df["mean"].max()), float(ndcg_df["mean"].max()), 0.05)
    y1_top = max_y1 * 1.38
    ax1.set_ylim(0.0, y1_top)
    max_rt = max(float(rt_vals.max()), 1e-4)
    y2_top = max(max_rt * 2.08, 0.035) if max_rt < 0.05 else max_rt * 1.75
    ax2.set_ylim(0.0, y2_top)
    ax2.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    # Representative runtime annotations at K=10, 50, 100, 200 (shift K=50 right of dashed line)
    rt_by_k = {int(k_val): float(r_val) for k_val, r_val in zip(ks, rt_vals)}
    for rep_k in (10, 50, 100, 200):
        if rep_k in rt_by_k:
            rv = rt_by_k[rep_k]
            is_primary = rep_k == int(primary_k)
            ax2.text(
                rep_k + 2.2 if is_primary else rep_k,
                rv + y2_top * 0.022,
                f"{rv:.3f}s",
                ha="left" if is_primary else "center",
                va="bottom",
                fontsize=7.1,
                color="#566573",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.7},
                zorder=5,
            )

    ax1.text(
        primary_k + 3.5,
        y1_top * 0.78,
        f"Operating Point (K={primary_k})",
        fontsize=8.2,
        fontweight="bold",
        color="#333333",
        ha="left",
        va="center",
    )

    ax1.set_xlabel("Recommendation Cutoff (K)")
    ax1.set_ylabel("NDCG@K / Recall@K")
    ax2.set_ylabel("Ranking Runtime (s)", color="#566573")
    ax2.tick_params(axis="y", colors="#566573")
    all_ks = list(range(10, 201, 10))
    ax1.set_xlim(2, 208)
    ax1.set_xticks(all_ks)
    ax1.set_xticklabels([str(k_val) for k_val in all_ks], fontsize=7.6)
    for k_val, tick_lbl in zip(all_ks, ax1.get_xticklabels()):
        if k_val == int(primary_k):
            tick_lbl.set_fontweight("bold")
    ax1.set_title("Top-K Accuracy vs. Ranking Runtime", pad=8)

    handles = l_ndcg + l_rec + [bars]
    labels = [h.get_label() for h in handles]
    ax1.legend(
        handles,
        labels,
        loc="upper left",
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor="#CCCCCC",
        fontsize=8.0,
    )
    fig.tight_layout()
    return _save_figure(fig, figures_dir / "fig4_topk_tradeoff")


def plot_fig5_ablation(
    reports_dir: Path,
    figures_dir: Path,
    *,
    primary_k: int = 50,
    scope: str = "warm_users",
    budget_k: int = 500,
) -> list[Path]:
    """Fig. 5: Retrieval and score-fusion component ablations."""
    ret_df = pd.read_csv(reports_dir / "retrieval_hybrid_summary.csv")
    fus_df = pd.read_csv(reports_dir / "fusion_component_summary.csv")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COL_WIDTH, 3.45),
    )

    # Panel (a): Retrieval strategy @ budget_k=500
    ax_a = axes[0]
    sub_a = ret_df.loc[
        (ret_df["scope"] == scope)
        & (ret_df["k"] == int(primary_k))
        & (ret_df["budget_k"] == int(budget_k))
    ]
    ret_specs = [
        ("als_only", "100:0", "ALS\nOnly"),
        ("bpr_only", "0:100", "BPR\nOnly"),
        ("score_fusion", "50:50", "Score\nFusion"),
    ]
    a_labels, a_ndcg, a_rec = [], [], []
    for strat, rat, lbl in ret_specs:
        r = sub_a.loc[(sub_a["strategy"] == strat) & (sub_a["ratio_label"] == rat)]
        if r.empty:
            r = sub_a.loc[sub_a["strategy"] == strat]
        if not r.empty:
            a_labels.append(lbl)
            a_ndcg.append(float(r["ndcg_mean"].iloc[0]))
            a_rec.append(float(r["recall_mean"].iloc[0]))

    x_a = np.arange(len(a_labels), dtype=np.float64)
    w = 0.36
    b1 = ax_a.bar(
        x_a - w / 2, a_ndcg, w, color=COLOR_NDCG, edgecolor="black", linewidth=0.8, label=f"NDCG@{primary_k}", zorder=3
    )
    b2 = ax_a.bar(
        x_a + w / 2, a_rec, w, color=COLOR_RECALL, edgecolor="black", linewidth=0.8, label=f"Recall@{primary_k}", zorder=3
    )
    max_a = max(a_ndcg + a_rec + [0.05])
    ax_a.set_ylim(0.0, max_a * 1.26)
    ax_a.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_a.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(a_labels, fontsize=7.5)
    ax_a.set_ylabel(f"Score @{primary_k}")
    ax_a.set_title(f"(a) Retrieval (@{budget_k})", fontsize=9.5, pad=6)
    ax_a.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.5, zorder=0)
    ax_a.set_axisbelow(True)

    # Panel (b): Stage 4a Fusion Component Ablation
    ax_b = axes[1]
    sub_b = fus_df.loc[(fus_df["scope"] == scope) & (fus_df["k"] == int(primary_k))]
    fus_specs = [
        ("lightgcn_only", "LightGCN\nOnly"),
        ("als_bpr", "ALS+BPR\nOnly"),
        ("ret_07_gnn_03", "Ret 0.7\nGNN 0.3"),
        ("hybrid_locked", "Hybrid\n(1:1)"),
    ]
    b_labels, b_ndcg, b_rec = [], [], []
    for fk, flbl in fus_specs:
        r = sub_b.loc[sub_b["fusion_variant"] == fk]
        if not r.empty:
            b_labels.append(flbl)
            b_ndcg.append(float(r["ndcg_mean"].iloc[0]))
            b_rec.append(float(r["recall_mean"].iloc[0]))

    x_b = np.arange(len(b_labels), dtype=np.float64)
    ax_b.bar(x_b - w / 2, b_ndcg, w, color=COLOR_NDCG, edgecolor="black", linewidth=0.8, zorder=3)
    ax_b.bar(x_b + w / 2, b_rec, w, color=COLOR_RECALL, edgecolor="black", linewidth=0.8, zorder=3)
    max_b = max(b_ndcg + b_rec + [0.05])
    ax_b.set_ylim(0.0, max_b * 1.26)
    ax_b.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax_b.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(b_labels, fontsize=7.5)
    ax_b.set_title("(b) Score Fusion", fontsize=9.5, pad=6)
    ax_b.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    fig.legend(
        [b1, b2],
        [f"NDCG@{primary_k}", f"Recall@{primary_k}"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=2,
        frameon=True,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89), w_pad=1.6)
    return _save_figure(fig, figures_dir / "fig5_component_ablation")


def plot_fig6_inventory(
    reports_dir: Path,
    figures_dir: Path,
    *,
    primary_k: int = 50,
    scope: str = "warm_users",
    plot_inventory_k_curve: bool = False,
) -> list[Path]:
    """Fig. 6: Standalone Test Inventory Post-processing OFF vs. ON (gamma=1.5) without Coverage."""
    test_df = pd.read_csv(reports_dir / "inventory_test_paired_summary.csv")

    fig, ax = plt.subplots(figsize=(4.9, 3.35))

    sub_b = test_df.loc[(test_df["scope"] == scope) & (test_df["k"] == int(primary_k))]
    metric_specs = [
        ("ndcg", f"NDCG@{primary_k}"),
        ("recall", f"Recall@{primary_k}"),
        ("in_stock_rate", f"In-Stock Rate@{primary_k}"),
    ]
    off_vals, on_vals, m_keys, b_labels = [], [], [], []
    for m_key, m_lbl in metric_specs:
        r = sub_b.loc[sub_b["metric"] == m_key]
        m_keys.append(m_key)
        b_labels.append(m_lbl)
        off_vals.append(float(r["off_mean"].iloc[0]) if not r.empty else 0.0)
        on_vals.append(float(r["on_mean"].iloc[0]) if not r.empty else 0.0)

    x_b = np.arange(len(b_labels), dtype=np.float64)
    w = 0.34
    boff = ax.bar(
        x_b - w / 2 - 0.02,
        off_vals,
        w,
        color=COLOR_BAR_BG,
        edgecolor="black",
        linewidth=0.8,
        label="Inventory OFF",
        zorder=3,
    )
    bon = ax.bar(
        x_b + w / 2 + 0.02,
        on_vals,
        w,
        color=COLOR_INSTOCK,
        edgecolor="black",
        linewidth=0.8,
        label="Inventory ON (\u03b3=1.5)",
        zorder=3,
    )
    max_b = max(off_vals + on_vals + [0.05])
    upper_y = max(max_b * 1.25, 1.15) if max_b <= 1.0 else max_b * 1.28
    ax.set_ylim(0.0, upper_y)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xticks(x_b)
    ax.set_xticklabels(b_labels, fontsize=8.6)
    ax.set_ylabel("Metric Value")
    ax.set_title(
        f"Inventory Post-processing ({_clean_text(scope)}, \u03b3=1.5)",
        fontsize=10.0,
        pad=8,
    )
    ax.grid(axis="y", linestyle="--", color="#CCCCCC", alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    _style_spines_black(ax)

    for m_key, bar_off, bar_on, v_off, v_on in zip(m_keys, boff, bon, off_vals, on_vals):
        h_off = bar_off.get_height()
        h_on = bar_on.get_height()
        ax.text(
            bar_off.get_x() + bar_off.get_width() / 2.0,
            h_off + upper_y * 0.016,
            f"{h_off:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#222222",
        )
        if m_key == "in_stock_rate":
            delta_str = f"({(v_on - v_off) * 100.0:+.1f}%p)"
        else:
            rel_pct = ((v_on - v_off) / v_off * 100.0) if v_off > 0.0 else 0.0
            delta_str = f"({rel_pct:+.1f}%)"
        ax.text(
            bar_on.get_x() + bar_on.get_width() / 2.0,
            h_on + upper_y * 0.016,
            f"{h_on:.4f}\n{delta_str}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=COLOR_INSTOCK_TEXT,
            linespacing=1.15,
        )

    ax.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor="#CCCCCC",
        fontsize=8.0,
        columnspacing=1.0,
    )
    fig.tight_layout()
    saved = _save_figure(fig, figures_dir / "fig6_inventory_analysis")

    if plot_inventory_k_curve:
        u_df = pd.read_csv(reports_dir / "inventory_user_metrics_all_seeds.csv")
        sub_k = (
            u_df.loc[u_df["scope"] == scope]
            .groupby(["inventory_enabled", "k"], sort=True)
            .agg(ndcg=("ndcg", "mean"), in_stock_rate=("in_stock_rate", "mean"))
            .reset_index()
        )
        fig_k, ax_k1 = plt.subplots(figsize=(SINGLE_COL_WIDTH * 1.3, 2.8))
        ax_k2 = ax_k1.twinx()
        for enabled, ls, lbl_suffix in ((False, "--", "OFF"), (True, "-", "ON (\u03b3=1.5)")):
            s = sub_k.loc[sub_k["inventory_enabled"] == enabled]
            ax_k1.plot(s["k"], s["ndcg"], linestyle=ls, color=COLOR_NDCG_EDGE, label=f"NDCG {lbl_suffix}")
            ax_k2.plot(s["k"], s["in_stock_rate"], linestyle=ls, color=COLOR_INSTOCK, label=f"In-Stock {lbl_suffix}")
        ax_k1.set_xlabel("K")
        ax_k1.set_ylabel("NDCG@K", color=COLOR_NDCG_EDGE)
        ax_k2.set_ylabel("In-Stock Rate@K", color=COLOR_INSTOCK)
        ax_k1.set_title("Inventory OFF vs. ON across K")
        hk1, lk1 = ax_k1.get_legend_handles_labels()
        hk2, lk2 = ax_k2.get_legend_handles_labels()
        ax_k1.legend(hk1 + hk2, lk1 + lk2, fontsize=7.0, loc="best")
        fig_k.tight_layout()
        saved.extend(_save_figure(fig_k, figures_dir / "fig6b_inventory_k_curve"))
    return saved


def _latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", " ")
    )


def _format_booktabs_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = [str(c) for c in df.columns]
    align = "l" + "r" * max(0, len(cols) - 1)
    header = " & ".join(_latex_escape(c) for c in cols) + r" \\"
    body_lines = [
        " & ".join(_latex_escape(str(val)) for val in row) + r" \\"
        for row in df.itertuples(index=False, name=None)
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        r"\toprule",
        header,
        r"\midrule",
        *body_lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def _write_csv_and_tex(df: pd.DataFrame, stem: Path, caption: str, label: str) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    clean_df = df.copy()
    clean_df.columns = [_clean_text(c) for c in clean_df.columns]
    csv_path = stem.with_suffix(".csv")
    tex_path = stem.with_suffix(".tex")
    clean_df.to_csv(csv_path, index=False, lineterminator="\n", float_format="%.6g")
    latex_str = _format_booktabs_latex(clean_df, caption=caption, label=label)
    tex_path.write_text(latex_str, encoding="utf-8")
    return [csv_path, tex_path]


def export_publication_tables(
    reports_dir: Path,
    tables_dir: Path,
    *,
    primary_k: int = 50,
    scope: str = "warm_users",
    protocol: str = "shared_candidate",
) -> list[Path]:
    """Export IEEE Access .csv + LaTeX booktabs .tex summary tables (Hit Ratio excluded)."""
    exported: list[Path] = []

    summary_df = pd.read_csv(reports_dir / "final_test_model_summary.csv")
    sub_main = summary_df.loc[
        (summary_df["comparison_protocol"] == protocol)
        & (summary_df["scope"] == scope)
        & (summary_df["k"] == int(primary_k))
        & (summary_df["metric"].isin(["ndcg", "recall", "mrr", "coverage"]))
    ]
    rows_main: list[dict[str, Any]] = []
    for model_name in ("ALS", "BPR", "ALS+BPR", "LightGCN", "Hybrid"):
        m_sub = sub_main.loc[sub_main["model"] == model_name]
        rec: dict[str, Any] = {"Model": "Hybrid (Ours)" if model_name == "Hybrid" else model_name}
        for m in ("ndcg", "recall", "mrr", "coverage"):
            r = m_sub.loc[m_sub["metric"] == m]
            rec[_clean_text(m)] = (
                f"{float(r['mean'].iloc[0]):.4f} ± {float(r['std'].iloc[0]):.4f}"
                if not r.empty
                else "-"
            )
        rows_main.append(rec)
    exported.extend(
        _write_csv_and_tex(
            pd.DataFrame(rows_main),
            tables_dir / "table_main_comparison",
            f"Model Comparison at K={primary_k} ({_clean_text(scope)}, {_clean_text(protocol)})",
            "tab:main_comparison",
        )
    )

    ret_df = pd.read_csv(reports_dir / "retrieval_hybrid_summary.csv")
    sub_ret = ret_df.loc[
        (ret_df["scope"] == scope)
        & (ret_df["k"] == int(primary_k))
        & (ret_df["budget_k"] == 500)
    ]
    rows_ret: list[dict[str, Any]] = []
    for _, r in sub_ret.iterrows():
        rows_ret.append(
            {
                "Strategy": _clean_text(r["strategy"]),
                "Ratio": str(r["ratio_label"]),
                f"Candidate Recall@{primary_k}": f"{float(r['candidate_recall_mean']):.4f}",
                f"NDCG@{primary_k}": f"{float(r['ndcg_mean']):.4f} ± {float(r['ndcg_std']):.4f}",
                f"Recall@{primary_k}": f"{float(r['recall_mean']):.4f} ± {float(r['recall_std']):.4f}",
            }
        )
    if rows_ret:
        exported.extend(
            _write_csv_and_tex(
                pd.DataFrame(rows_ret),
                tables_dir / "table_retrieval_ablation",
                f"Retrieval Strategy Comparison at Budget K=500 ({_clean_text(scope)})",
                "tab:retrieval_ablation",
            )
        )

    fus_df = pd.read_csv(reports_dir / "fusion_component_summary.csv")
    sub_fus = fus_df.loc[(fus_df["scope"] == scope) & (fus_df["k"] == int(primary_k))]
    rows_fus = [
        {
            "Variant": _clean_text(r["fusion_variant"]),
            "Ret Weight": f"{float(r['w_ret']):.2f}",
            "GNN Weight": f"{float(r['w_gnn']):.2f}",
            f"NDCG@{primary_k}": f"{float(r['ndcg_mean']):.4f}",
            f"Recall@{primary_k}": f"{float(r['recall_mean']):.4f}",
            f"Coverage@{primary_k}": f"{float(r['coverage_mean']):.4f}",
        }
        for _, r in sub_fus.iterrows()
    ]
    if rows_fus:
        exported.extend(
            _write_csv_and_tex(
                pd.DataFrame(rows_fus),
                tables_dir / "table_fusion_components",
                f"Score Fusion Component Ablation at K={primary_k}",
                "tab:fusion_components",
            )
        )

    inv_val_df = pd.read_csv(reports_dir / "inventory_validation_sensitivity_summary.csv")
    sub_iv = inv_val_df.loc[
        (inv_val_df["scope"] == scope)
        & (inv_val_df["k"] == int(primary_k))
        & (inv_val_df["inventory_enabled"].astype(str).str.lower() == "true")
    ].sort_values("gamma")
    rows_iv = [
        {
            "Gamma": f"{float(r['gamma']):.1f}",
            f"NDCG@{primary_k}": f"{float(r['ndcg_mean']):.4f} ± {float(r['ndcg_std']):.4f}",
            f"Recall@{primary_k}": f"{float(r['recall_mean']):.4f} ± {float(r['recall_std']):.4f}",
            f"In-Stock Rate@{primary_k}": f"{float(r['in_stock_rate_mean']):.4f} ± {float(r['in_stock_rate_std']):.4f}",
        }
        for _, r in sub_iv.iterrows()
    ]
    exported.extend(
        _write_csv_and_tex(
            pd.DataFrame(rows_iv),
            tables_dir / "table_inventory_gamma_sweep",
            f"Validation Inventory Gamma Sweep at K={primary_k}",
            "tab:inventory_gamma",
        )
    )

    inv_test_df = pd.read_csv(reports_dir / "inventory_test_paired_summary.csv")
    rows_it: list[dict[str, Any]] = []
    for scope_name in ("warm_users", "all_users"):
        for metric_name in ("ndcg", "recall", "in_stock_rate"):
            matched = inv_test_df.loc[
                (inv_test_df["scope"] == scope_name)
                & (inv_test_df["k"] == int(primary_k))
                & (inv_test_df["metric"] == metric_name)
            ]
            if matched.empty:
                continue
            r = matched.iloc[0]
            rows_it.append(
                {
                    "Scope": _clean_text(r["scope"]),
                    "Metric": _clean_text(r["metric"]),
                    "Inventory OFF": f"{float(r['off_mean']):.4f} ± {float(r['off_std']):.4f}",
                    "Cutoff ON (gamma=1.5)": f"{float(r['on_mean']):.4f} ± {float(r['on_std']):.4f}",
                    "Paired Delta": f"{float(r['delta_mean']):+.4f} ± {float(r['delta_std']):.4f}",
                }
            )
    exported.extend(
        _write_csv_and_tex(
            pd.DataFrame(rows_it),
            tables_dir / "table_inventory_test_paired",
            f"Test Cutoff Inventory OFF vs. ON (gamma=1.5) at K={primary_k}",
            "tab:inventory_paired",
        )
    )

    ofat_best_path = reports_dir / "ofat_best_summary.csv"
    if ofat_best_path.is_file():
        best_df = pd.read_csv(ofat_best_path)
        rows_best = [
            {
                "Parameter": _clean_text(r["param_label"]),
                "Base Value": _format_param_tick(r["base_value"], str(r["param_name"])),
                "Best Value": _format_param_tick(r["selected_best_value"], str(r["param_name"])),
                "Base Val NDCG@50": f"{float(r['base_val_ndcg_at_50']):.4f}",
                "Best Val NDCG@50": f"{float(r['best_val_ndcg_at_50']):.4f}",
            }
            for _, r in best_df.iterrows()
        ]
        if rows_best:
            exported.extend(
                _write_csv_and_tex(
                    pd.DataFrame(rows_best),
                    tables_dir / "table_ofat_best_summary",
                    "Validation OFAT Hyperparameter Selection Summary",
                    "tab:ofat_best",
                )
            )

    return exported


def generate_all_plots_and_tables(
    processed_root: Path | str,
    run_id: str,
    *,
    split_config: str = DEFAULT_SPLIT_CONFIG,
    primary_k: int = 50,
    sensitivity_k: int = 50,
    scope: str = "warm_users",
    protocol: str = "shared_candidate",
    plot_inventory_k_curve: bool = False,
) -> dict[str, list[Path]]:
    """Generate IEEE Access Figures 2-6 (plus 8 individual OFAT figures) and CSV/LaTeX tables."""
    setup_ieee_style()
    split_dir = Path(processed_root) / run_id / f"split_{split_config}"
    reports_dir = split_dir / "reports"
    if not reports_dir.is_dir():
        raise FileNotFoundError(f"reports directory not found: {reports_dir}")

    figures_dir = split_dir / "figures"
    tables_dir = split_dir / "tables"

    generated_figures: list[Path] = []
    generated_figures.extend(
        plot_fig2_model_comparison(
            reports_dir, figures_dir, primary_k=primary_k, scope=scope, protocol=protocol
        )
    )
    generated_figures.extend(
        plot_fig3_sensitivity_grid(
            reports_dir, figures_dir, sensitivity_k=sensitivity_k, scope=scope
        )
    )
    generated_figures.extend(
        plot_fig4_topk_tradeoff(
            reports_dir, figures_dir, primary_k=primary_k, scope=scope, protocol=protocol
        )
    )
    generated_figures.extend(
        plot_fig5_ablation(
            reports_dir, figures_dir, primary_k=primary_k, scope=scope
        )
    )
    generated_figures.extend(
        plot_fig6_inventory(
            reports_dir,
            figures_dir,
            primary_k=primary_k,
            scope=scope,
            plot_inventory_k_curve=plot_inventory_k_curve,
        )
    )
    generated_tables = export_publication_tables(
        reports_dir, tables_dir, primary_k=primary_k, scope=scope, protocol=protocol
    )
    print(
        f"Generated {len(generated_figures)} figure files -> {figures_dir}; "
        f"{len(generated_tables)} table files -> {tables_dir}"
    )
    return {"figures": generated_figures, "tables": generated_tables}
