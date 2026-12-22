# Reproducibility & Execution Guide

This guide covers environment setup, dataset placement, fast verification (no raw data required), full end-to-end reproduction, stage-by-stage CLI commands, and EDA execution.

---

## 1. Environment Setup

- **Python:** 3.10 or newer recommended (verified with Python 3.14 + PyTorch CUDA).
- **GPU:** Recommended for full training (~2.5–3 hours for 3 seeds + 8-panel OFAT sensitivity sweep on a single consumer CUDA GPU). CPU mode is supported for testing and small runs.

### Clone & Create Virtual Environment

```bash
git clone https://github.com/Dibo-world/hybrid-retrieve-rank-recsys.git
cd hybrid-retrieve-rank-recsys
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r Model\paper_final\requirements.txt
```

**Linux / macOS (bash):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r Model/paper_final/requirements.txt
```

> **CUDA Note:** If you want GPU acceleration for ALS/BPR/LightGCN, install the PyTorch wheel matching your local CUDA version from https://pytorch.org/get-started/locally/.

*(Optional)* To run the EDA script, install EDA packages as well:
```bash
pip install -r EDA/requirements.txt
```

---

## 2. Dataset Preparation (Only Needed for Full Re-Training)

Download the **Retailrocket E-commerce Dataset** from Kaggle:
- https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset

Place the four extracted CSV files at the exact path below (ignored by `.gitignore`):

```text
data/
└── retailrocket/
    └── raw/
        ├── events.csv
        ├── item_properties_part1.csv
        ├── item_properties_part2.csv
        └── category_tree.csv
```

---

## 3. Execution Tracks

### Track A — Fast Verification (No Kaggle Data Required, < 1 minute)

All summary CSV reports, figures, and LaTeX tables from the final locked run are already included in `results/final/split_70-10-20/`.

```bash
# 1. Run the 11 automated tests (preprocessing, GPU/CPU ALS, category graph, fusion, inventory cutoff, plotting)
python -m pytest Model/paper_final/tests -q

# 2. Regenerate all 26 publication figures (600 DPI PNG + PDF) and 12 tables (CSV + LaTeX)
python Model/paper_final/main.py plot --processed-root results --run-id final
```

You can slice different cutoffs, user scopes, or protocols **without retraining**:

```bash
python Model/paper_final/main.py plot \
  --processed-root results \
  --run-id final \
  --primary-k 50 \
  --sensitivity-k 50 \
  --scope warm_users \
  --protocol shared_candidate
```

*(Replace `--scope all_users` or `--protocol all_catalog` to export alternate views.)*

---

### Track B — Full End-to-End Pipeline Reproduction

Runs: `preprocess` → `retrieve` (3 seeds) → `rank` (3 seeds) → `model-comparison` → `inventory-eval` → `final-test` → `sensitivity` (8-panel OFAT) → `verify-artifacts` → `plot`.

**Windows PowerShell:**
```powershell
powershell -ExecutionPolicy Bypass -File .\Model\paper_final\run_pipeline.ps1 -RunId final -WithSensitivity
```

**Linux / macOS / Cross-platform:**
```bash
python Model/paper_final/main.py run-all \
  --run-id final \
  --with-sensitivity \
  --device auto
```

Outputs are written to `data/retailrocket/paper_final_submission/final/split_70-10-20/`:
- `reports/` — cross-seed summary CSVs, paired deltas, timing CSVs, SHA-256 manifest
- `figures/` — 600 DPI `.png` and vector `.pdf` figures
- `tables/` — `.csv` and LaTeX `booktabs` `.tex` tables

> **Tip:** To run without the OFAT sensitivity sweep (faster core reproduction), omit `--with-sensitivity` / `-WithSensitivity`.

---

### Track C — Stage-by-Stage CLI Reference

Every stage can be executed individually via `python Model/paper_final/main.py <command>`:

| Command | Description | Key Optional Flags |
| --- | --- | --- |
| `preprocess` | Dedup, K-core (`k=3`), `70:10:20` split, property histories | `--raw-dir`, `--processed-root`, `--run-id`, `--k-core 3` |
| `retrieve` | Train ALS + BPR and build `ScoreFusion@500` pool | `--seed 42`, `--device auto\|cpu\|cuda`, `--config` |
| `rank` | Train `UI+Category` LightGCN (Weighted InfoNCE) + 1:1 fusion | `--seed 42`, `--device auto\|cpu\|cuda`, `--config` |
| `model-comparison` | Validation 5-model & ablation checks | `--seed 42`, `--config` |
| `inventory-eval` | Cutoff-snapshot `γ` sweep (Val) & paired Test eval | `--seed 42`, `--config` |
| `final-test` | Locked Test eval (`K=5..200`) + Top-K sorting runtime | `--seed 42`, `--config` |
| `sensitivity` | Validation-only 8-panel OFAT hyperparameter sweep | `--device auto\|cpu\|cuda`, `--config` |
| `verify-artifacts` | Validate SHA-256 manifests & aggregate cross-seed CSVs | `--seeds 42 43 44` |
| `plot` | Generate Fig. 2–6 (`.png` + `.pdf`) and tables (`.csv` + `.tex`) | `--primary-k 50`, `--sensitivity-k 50`, `--scope`, `--protocol`, `--plot-inventory-k-curve` |

---

## 4. Running Exploratory Data Analysis (EDA)

A pre-generated interactive report is already available at [`EDA/retailrocket_recommendation_report.html`](../EDA/retailrocket_recommendation_report.html) (open it directly in any web browser).

To regenerate the report from raw Kaggle files:

```bash
cd EDA
pip install -r requirements.txt
python EDA.py
```

See [`EDA/README.md`](../EDA/README.md) for the full list of EDA analyses (event funnel, 30-min sessions, category tree, item long-tail, outlier analysis).

---

## 5. Troubleshooting

| Issue | Solution |
| --- | --- |
| **PowerShell blocks `.ps1` script** | Use `powershell -ExecutionPolicy Bypass -File .\Model\paper_final\run_pipeline.ps1 ...` or invoke `python Model/paper_final/main.py ...` directly. |
| **No CUDA GPU / OOM error** | Pass `--device cpu` (note: full training is substantially slower on CPU; `pytest` and `plot` run fast on CPU). |
| **Missing raw CSV error during `run-all`** | Confirm all 4 Kaggle CSVs exist directly inside `data/retailrocket/raw/`. |
| **Want to re-run with modified config** | Use a new `--run-id` (e.g., `--run-id exp_v2`) so SHA-256 artifact manifests do not mix incompatible runs. |
| **PyTorch `Sparse invariant checks` warning in pytest** | Harmless informational warning from `torch.sparse_coo_tensor`; all 11 tests pass. |
