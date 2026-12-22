# A Hybrid Retrieve-then-Rank Framework Integrating Matrix Factorization and Graph Neural Networks

Official code, exploratory data analysis (EDA), and reproducible publication artifacts for our Retailrocket e-commerce recommendation study (IEEE Access submission package).

> **Key Idea:** Combine complementary **matrix factorization retrievers** (ALS + BPR via `ScoreFusion@500`) with a **leakage-safe `UI + Category` LightGCN ranker** (Weighted InfoNCE), fuse their normalized scores **1:1**, and apply a **cutoff-snapshot inventory availability boost** (`γ = 1.5`) to drastically increase in-stock recommendations without sacrificing ranking accuracy.

---

## Highlights

- **Strict Temporal & No-Leakage Protocol:** Event deduplication → iterative event-row K-core (`k=3`) → chronological **`70 : 10 : 20`** split (Train / Validation / Test). Isolation Forest is **not** used. All checkpoints, graph edges, and hyperparameters are selected strictly on **Validation** (`test_used_for_selection == False`).
- **Complementary Two-Stage Hybrid Pipeline:**
  - *Stage 2 (Retrieve):* Implicit ALS (`factors=128`, `α=4.0`, `λ=0.02`, GPU float32 Cholesky) + popularity-sampled Weighted BPR (`factors=128`, `lr=0.001`, `λ=0.03`) combined via `ScoreFusion@500` (`0.5 : 0.5`).
  - *Stage 3 (Rank):* 3-layer **LightGCN** (`dim=64`, `L=3`, `lr=0.01`, `edge_dropout=0.1`) over a Train-cutoff-safe **`User–Item–Category`** graph (`194,010` nodes, `559,661` logical edges) trained with **Weighted InfoNCE** (`32` negatives, `τ=0.2`).
  - *Stage 4 (Fuse & Inventory Boost):* User-wise Min-Max **1:1** fusion (`0.5·ret_norm + 0.5·gnn_norm`) followed by a **cutoff-snapshot availability multiplier** (`γ = 1.5`).
- **Multi-Seed Reproducibility & Integrity:** Evaluated across 3 fixed seeds (`42, 43, 44`) with deterministic tie-breaking (`item_id` ascending), SHA-256 artifact manifests, and 11 automated unit/integration/leakage tests (`pytest`).
- **Publication-Ready Outputs Included:** All **600 DPI PNG + vector PDF** figures, **CSV + LaTeX (`booktabs`)** tables, and summary report CSVs are committed under [`results/final/split_70-10-20/`](results/final/split_70-10-20/) so readers can inspect or regenerate every plot in seconds **without downloading raw data**.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Retailrocket Raw Data<br/>(events, item_properties,<br/>category_tree)"] --> B["Stage 1: Preprocess<br/>Dedup + K-core (k=3)<br/>Chronological 70:10:20"]
    B --> C["Stage 2: Retrieve<br/>ALS + BPR (decay 7d)<br/>ScoreFusion @500 (0.5:0.5)"]
    C --> D["Stage 3: Rank<br/>UI+Category LightGCN<br/>Weighted InfoNCE (L=3)"]
    D --> E["Stage 4a: Fusion<br/>Min-Max 1:1<br/>(0.5 Ret + 0.5 GNN)"]
    E --> F["Stage 4b: Inventory<br/>Cutoff Snapshot Boost<br/>(available × γ=1.5)"]
    F --> G["Evaluation & Plots<br/>Seeds 42, 43, 44<br/>DPI 600 PNG + PDF"]
```

---

## Documentation Guide

| Document | Purpose |
| --- | --- |
| [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md) | Detailed stage-by-stage design, math formulations, dataset/graph statistics, locked hyperparameters, and code-to-paper module map. |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Step-by-step installation, Kaggle dataset placement, fast verification (no raw data needed), full pipeline commands, CLI reference, and troubleshooting. |
| [`EDA/README.md`](EDA/README.md) | Guide for the exploratory data analysis script and interactive HTML report (`EDA/retailrocket_recommendation_report.html`). |
| [`Model/paper_final/README.md`](Model/paper_final/README.md) | Concise developer quick reference for the `paper_final` module. |

---

## Repository Structure

```text
.
├── README.md                          # Project overview, headline results, and figure gallery
├── LICENSE                            # MIT License
├── .gitignore
├── docs/
│   ├── MODEL_ARCHITECTURE.md          # Detailed architecture, formulas, and hyperparameters
│   └── REPRODUCIBILITY.md             # Setup, execution, and reproduction guide
├── Model/
│   └── paper_final/                   # Final submission pipeline (self-contained)
│       ├── main.py                    # Unified CLI entry point
│       ├── runner.py                  # End-to-end orchestrator
│       ├── run_pipeline.ps1           # Windows PowerShell helper script
│       ├── pipeline_config.json       # Locked final Base hyperparameters & seeds
│       ├── data_adapter.py            # Raw Retailrocket schema loader
│       ├── preprocessing.py           # Dedup, K-core=3, 70:10:20 split, history extraction
│       ├── retrieve.py                # GPU Cholesky ALS & popularity-sampled Weighted BPR
│       ├── retrieval_strategies.py    # ScoreFusion & Min-Max helpers
│       ├── candidate_analysis.py      # Retrieval candidate pool diagnostics
│       ├── rank.py                    # UI+Category LightGCN (Weighted InfoNCE) & 1:1 fusion
│       ├── model_comparison.py        # 5-model evaluation (All-Catalog & Shared-Candidate)
│       ├── inventory.py               # Cutoff-snapshot availability post-processing
│       ├── evaluation.py              # Locked Final-Test evaluation & Top-K runtime benchmark
│       ├── sensitivity.py             # Validation-only 8-panel OFAT sensitivity sweep
│       ├── artifacts.py               # SHA-256 integrity checks & cross-seed aggregation
│       ├── plotting.py                # IEEE Access DPI 600 figure & LaTeX/CSV table generator
│       ├── progress.py                # Console progress reporting
│       ├── requirements.txt           # Model pipeline Python dependencies
│       ├── PREPROCESSING_DATA_STATISTICS.md
│       ├── GRAPH_STATISTICS.md
│       └── tests/                     # 11 pytest unit, integration, and leakage tests
├── EDA/
│   ├── EDA.py                         # Exploratory data analysis script
│   ├── README.md                      # EDA documentation
│   ├── requirements.txt               # EDA dependencies
│   └── retailrocket_recommendation_report.html  # Pre-generated interactive Plotly report
└── results/
    └── final/
        └── split_70-10-20/
            ├── figures/               # 26 files: Fig. 2–6 + individual Fig. 3a–h (PNG 600 DPI + PDF)
            ├── tables/                # 12 files: summary CSV + LaTeX booktabs .tex tables
            └── reports/               # 17 summary CSV/JSON files (used to regenerate figures)
```

---

## Headline Results (`K = 50`, Warm Users, Test Split, 3 Seeds)

### 1. Main Model Comparison (Shared-Candidate Protocol)

| Model | NDCG@50 | Recall@50 | MRR@50 | Coverage@50 |
| --- | ---: | ---: | ---: | ---: |
| ALS | 0.0504 ± 0.0002 | 0.0984 ± 0.0007 | 0.0445 ± 0.0010 | 0.0897 ± 0.0002 |
| BPR | 0.0677 ± 0.0005 | 0.0876 ± 0.0025 | 0.0681 ± 0.0004 | 0.1757 ± 0.0034 |
| ALS+BPR | 0.0738 ± 0.0010 | 0.1156 ± 0.0052 | 0.0686 ± 0.0006 | 0.1487 ± 0.0025 |
| LightGCN | 0.0753 ± 0.0039 | 0.1219 ± 0.0074 | 0.0703 ± 0.0022 | 0.1908 ± 0.0094 |
| **Hybrid (Ours)** | **0.0816 ± 0.0002** | **0.1268 ± 0.0044** | **0.0763 ± 0.0016** | **0.1646 ± 0.0050** |

### 2. Inventory Availability Post-processing (Cutoff Snapshot, `γ = 1.5`)

| Metric | Inventory OFF | Inventory ON (γ = 1.5) | Paired Delta | Relative / Abs. Gain |
| --- | ---: | ---: | ---: | ---: |
| NDCG@50 | 0.0816 ± 0.0002 | 0.0839 ± 0.0004 | +0.0023 ± 0.0003 | **+2.9%** |
| Recall@50 | 0.1268 ± 0.0044 | 0.1291 ± 0.0029 | +0.0023 ± 0.0021 | **+1.8%** |
| In-Stock Rate@50 | 0.6551 ± 0.0126 | 0.9157 ± 0.0113 | +0.2607 ± 0.0238 | **+26.1%p** |

*Source:* [`results/final/split_70-10-20/tables/table_main_comparison.csv`](results/final/split_70-10-20/tables/table_main_comparison.csv) and [`table_inventory_test_paired.csv`](results/final/split_70-10-20/tables/table_inventory_test_paired.csv).

---

## Publication Figures

| Fig. 2 — Model Comparison (`K = 50`) | Fig. 4 — Top-K Accuracy vs. Ranking Runtime |
| :---: | :---: |
| ![Fig. 2 Model Comparison](results/final/split_70-10-20/figures/fig2_model_comparison.png) | ![Fig. 4 Top-K Trade-off](results/final/split_70-10-20/figures/fig4_topk_tradeoff.png) |

| Fig. 3 — OFAT Hyperparameter Sensitivity (2×4 Grid, Validation) | Fig. 6 — Inventory Post-processing (`γ = 1.5`) |
| :---: | :---: |
| ![Fig. 3 Sensitivity Grid](results/final/split_70-10-20/figures/fig3_sensitivity_grid.png) | ![Fig. 6 Inventory Analysis](results/final/split_70-10-20/figures/fig6_inventory_analysis.png) |

Individual high-resolution sensitivity panels (`fig3a`–`fig3h`), component ablation (`fig5_component_ablation`), and vector `.pdf` originals are available in [`results/final/split_70-10-20/figures/`](results/final/split_70-10-20/figures/).

---

## Quick Start

### Option A — Instant Verification (No Raw Data Required, < 1 min)

```bash
pip install -r Model/paper_final/requirements.txt

# 1. Run all 11 unit, integration, and leakage-prevention tests
python -m pytest Model/paper_final/tests -q

# 2. Regenerate all 26 publication figures & 12 CSV/LaTeX tables from saved reports
python Model/paper_final/main.py plot --processed-root results --run-id final
```

### Option B — Full End-to-End Reproduction (Requires Kaggle Retailrocket Data)

Download the [Retailrocket E-commerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) into `data/retailrocket/raw/`, then run:

```bash
# Cross-platform (Python)
python Model/paper_final/main.py run-all --with-sensitivity --device auto

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File .\Model\paper_final\run_pipeline.ps1 -RunId final -WithSensitivity
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for detailed instructions, runtime notes, and CLI flags.

---

## Citation

If you find this repository useful in your research, please cite:

```bibtex
@article{paper_final_retailrocket_hybrid,
  title   = {A Hybrid Retrieve-then-Rank Framework Integrating Matrix Factorization and Graph Neural Networks},
  author  = {<Author Names>},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Code repository: https://github.com/Dibo-world/hybrid-retrieve-rank-recsys}
}
```

## License

This project is released under the [MIT License](LICENSE).
