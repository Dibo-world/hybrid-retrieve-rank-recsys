# Model Architecture & Technical Design (`Model/paper_final`)

This document explains the complete architecture, mathematical formulations, data/graph statistics, locked hyperparameters, and leakage-prevention rules of our two-stage hybrid recommendation pipeline.

---

## 1. Code-to-Paper Module Mapping

| Module | Pipeline Stage | Role in Paper |
| --- | --- | --- |
| `data_adapter.py` | Stage 1 (Data) | Maps raw Retailrocket CSV schemas (`events.csv`, `item_properties_part1/2.csv`, `category_tree.csv`) into canonical tables. |
| `preprocessing.py` | Stage 1 (Data) | Deduplicates events, runs iterative event-row K-core (`k=3`), splits chronologically (`70:10:20`), and extracts timestamped `category_history.csv` and `availability_history.csv`. |
| `retrieve.py` | Stage 2 (Retrieve) | Builds time-decayed behavior-weighted interaction matrices; trains **GPU float32 Cholesky ALS** and **popularity-sampled Weighted BPR**. |
| `retrieval_strategies.py` | Stage 2 / 4 | Implements user-wise Min-Max normalization and `ScoreFusion` candidate blending (`α_ens = 0.5`). |
| `candidate_analysis.py` | Stage 2 (Diagnostics) | Computes candidate pool Recall@K, overlap, and Jaccard statistics across budget sizes `{250, 500, 1000, 2000}`. |
| `rank.py` | Stage 3 & 4a (Rank + Fuse) | Builds the cutoff-safe **`UI + Category` graph**, trains **3-layer LightGCN (Weighted InfoNCE)**, selects checkpoints on Validation `NDCG@50`, and performs **1:1 Ret/GNN fusion**. |
| `model_comparison.py` | Evaluation | Evaluates all 5 models (`ALS`, `BPR`, `ALS+BPR`, `LightGCN`, `Hybrid`) under both `All-Catalog` and `Shared-Candidate` protocols. |
| `inventory.py` | Stage 4b (Inventory) | Builds a cutoff-time availability snapshot (`available` / `unavailable` / `unknown`), sweeps `γ ∈ {0.5, 1.0, 1.5, 2.0}` on Validation, and runs paired Test evaluation (`OFF` vs `ON γ=1.5`). |
| `evaluation.py` | Final Test & Exp 4 | Runs locked Test evaluation across all 21 cutoffs `K ∈ {5, 10, 20, 30, ..., 200}` using cumulative-sum vectorization and benchmarks pure Top-K sorting latency (`topk_runtime.csv`). |
| `sensitivity.py` | Exp 3 (OFAT) | Validation-only One-Factor-At-a-Time hyperparameter sensitivity analysis across 8 parameters (without touching Test). |
| `artifacts.py` | Integrity | Verifies SHA-256 hashes of inputs/configs/code/outputs and aggregates cross-seed summary CSVs. |
| `plotting.py` | Visualization | Reads only saved report CSVs (zero retraining) to generate IEEE Access DPI 600 PNG + PDF figures (Fig. 2–6, Fig. 3a–h) and CSV/LaTeX `booktabs` tables. |
| `main.py`, `runner.py` | CLI / Orchestration | Unified CLI entry point and sequential pipeline runner. |

---

## 2. Stage-by-Stage Architecture & Formulas

### Stage 1: Preprocessing & Chronological Split

- **Validation & Deduplication:** Removes exact duplicate rows (`460` duplicate rows dropped from `2,756,101` raw events). **Isolation Forest is intentionally disabled** to preserve rare transaction events.
- **Iterative K-core Filtering (`k = 3`):** Iteratively removes users and items with fewer than 3 event rows until convergence.
- **Global Chronological Split (`70 : 10 : 20`):** Splits preprocessed events strictly by timestamp into Train (`70%`), Validation (`10%`), and Test (`20%`).
- **History Extraction (No Future Leakage):** Extracts timestamped `category_history.csv` and `availability_history.csv` from `item_properties_part1.csv` and `item_properties_part2.csv`; downstream stages only consume records with `timestamp <= cutoff`.

#### Dataset Statistics (Before vs. After Preprocessing)

| Stage | Users | Items | Event Rows | Unique Pairs | Avg. Events/User | Density |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw events | 1,407,580 | 235,061 | 2,756,101 | 2,145,179 | 1.96 | 0.000648% |
| After dedup + K-core (`k=3`) | 179,833 (12.78%) | 68,052 (28.95%) | 1,224,928 (44.44%) | 713,319 (33.25%) | 6.81 | 0.005829% |

Event type composition shifted toward higher-intent signals after filtering:
- **Raw:** View `96.67%` / Add-to-cart `2.52%` / Transaction `0.81%`
- **Preprocessed:** View `93.45%` / Add-to-cart `4.77%` / Transaction `1.78%`

#### Chronological `70 : 10 : 20` Split Statistics

| Split | Event Rows | Users | Items | Unique Pairs | Density | Warm Users (in Train) | Warm Items (in Train) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train (70%) | 857,449 | 130,700 | 62,368 | 502,104 | 0.006160% | 130,700 (100.00%) | 62,368 (100.00%) |
| Validation (10%) | 122,493 | 25,279 | 28,650 | 74,519 | 0.010289% | 8,509 (33.66%) | 26,245 (91.61%) |
| Test (20%) | 244,986 | 45,678 | 39,232 | 145,637 | 0.008127% | 9,897 (21.67%) | 34,336 (87.52%) |

For full tables (including median events/user and split-level event breakdowns), see [`Model/paper_final/PREPROCESSING_DATA_STATISTICS.md`](../Model/paper_final/PREPROCESSING_DATA_STATISTICS.md).

---

### Stage 2: Complementary Candidate Retrieval (`ALS + BPR → ScoreFusion@500`)

#### Behavior Weighting & Time Decay
Each training interaction `(u, i)` receives a behavior weight multiplied by an exponential time decay anchored at the Train cutoff timestamp `t_cutoff` with a **7-day half-life**:

$$w(e, t) = b(e) \cdot 2^{-(t_{\text{cutoff}} - t) / (7 \text{ days})}, \quad b(\text{view})=1,\; b(\text{addtocart})=6,\; b(\text{transaction})=12$$

Repeated interactions between the same `(u, i)` pair are summed to produce the preference weight `r_ui`.

#### Two Complementary Retrievers
1. **Implicit ALS (`retrieve.py`):**
   - Confidence matrix: `c_ui = 1 + α · r_ui` (`α = 4.0`).
   - Normal equation solved in batched **float32 SPD Cholesky** on CUDA (or `numpy.linalg.solve` on CPU):
     $$\mathbf{x}_u = \left(\mathbf{Y}^\top \mathbf{Y} + \mathbf{Y}^\top (\mathbf{C}_u - \mathbf{I}) \mathbf{Y} + \lambda \mathbf{I}\right)^{-1} \mathbf{Y}^\top \mathbf{C}_u \mathbf{p}_u$$
   - Checkpoints evaluated at `{32, 64, 128, 256}` iterations; best selected by Validation `Candidate Recall@500`.
2. **Weighted BPR (`retrieve.py`):**
   - Pairwise ranking loss weighted by `r_ui` with **popularity-based negative sampling** (excluding each user's Train history).
   - Trained with Adam (`lr = 0.001`, `λ = 0.03`, `batch_size = 65,536`); early stopped on Validation `NDCG@50` (`min_epochs=20`, `patience=10`, `max_epochs=128`).

#### Candidate Generation (`ScoreFusion@500`)
Per user, raw ALS and BPR scores are normalized with **Min-Max scaling** over the candidate union, combined with equal weights (`α_ens = 0.5`), and truncated to the **Top-500** candidates:

$$s_{\text{ret}}(u, i) = \alpha_{\text{ens}} \cdot \hat{s}_{\text{ALS}}(u, i) + (1 - \alpha_{\text{ens}}) \cdot \hat{s}_{\text{BPR}}(u, i), \quad \alpha_{\text{ens}} = 0.5$$

---

### Stage 3: Cutoff-Safe `UI + Category` LightGCN Ranker

#### Training Graph Structure
Each Train item is linked to its latest `category_id` recorded at or before the Train cutoff (`timestamp <= t_cutoff`). Repeated `(u, i)` events are collapsed into unique unweighted edges; behavior weights are applied inside the training loss.

| Graph Statistic | Value |
| --- | ---: |
| User nodes | 130,700 |
| Item nodes | 62,368 |
| Category nodes (Train cutoff) | 942 *(out of 1,242 in full history)* |
| **Total nodes** | **194,010** |
| User–Item logical edges | 502,104 |
| Item–Category logical edges | 57,557 *(92.29% of Train items linked)* |
| **Total logical edges** | **559,661** |
| Symmetrized adjacency entries | 1,119,322 |

See [`Model/paper_final/GRAPH_STATISTICS.md`](../Model/paper_final/GRAPH_STATISTICS.md) for details.

#### LightGCN Propagation & Weighted InfoNCE Loss
- **3-layer LightGCN (`L = 3`):**
  $$\mathbf{e}^{(k+1)} = \tilde{\mathbf{A}} \mathbf{e}^{(k)}, \quad \mathbf{e}_{\text{final}} = \frac{1}{L+1} \sum_{k=0}^{L} \mathbf{e}^{(k)}$$
  On the `User–Item–Category` graph, **3 hops** is the minimum depth where a user receives signals from **other items sharing the same category** (`User – Item – Category – Item`) as well as collaborative neighbors (`User – Item – User – Item`).
- **Weighted InfoNCE Loss:**
  - `32` uniform negatives per positive (excluding Train history), temperature `τ = 0.2`, edge dropout `0.1`.
  - Checkpoint selected strictly on warm-user **Validation `NDCG@50`** (`min_epochs=20`, `patience=30`, `max_epochs=200`).

---

### Stage 4: Score Fusion & Inventory Availability Post-processing

#### Stage 4a — Ranking Score Fusion (`1 : 1`)
Within each user's Top-500 candidate pool, retrieval and LightGCN scores are independently Min-Max normalized and fused equally:

$$s_{\text{hybrid}}(u, i) = w_{\text{ret}} \cdot \hat{s}_{\text{ret}}(u, i) + (1 - w_{\text{ret}}) \cdot \hat{s}_{\text{GNN}}(u, i), \quad w_{\text{ret}} = 0.5$$

#### Stage 4b — Cutoff-Snapshot Inventory Boost
For each split cutoff, the latest `available` status (`timestamp <= cutoff`) is snapshotted per item. Only `available` items receive the multiplicative boost `γ`; `unavailable` and `unknown` items remain unchanged:

$$s_{\text{final}}(u, i) = \begin{cases} \gamma \cdot s_{\text{hybrid}}(u, i), & \text{if item } i \text{ is available at cutoff} \\ s_{\text{hybrid}}(u, i), & \text{otherwise} \end{cases}$$

`γ` is tuned solely on **Validation** (`γ ∈ {0.5, 1.0, 1.5, 2.0}`), where **`γ = 1.5`** preserves accuracy while boosting `In-Stock Rate@50` from `77.82%` to `95.51%`. Applying the locked `γ = 1.5` on **Test** increases `In-Stock Rate@50` from `65.51%` to `91.57%` (`+26.1%p`) while improving `NDCG@50` (`+2.9%`) and `Recall@50` (`+1.8%`).

---

## 3. Locked Base Hyperparameters (`pipeline_config.json`)

All reported Test evaluations (Fig. 2, Fig. 4, Fig. 5, Fig. 6, and summary tables) and the highlighted anchor points in Fig. 3 (OFAT sensitivity) share this single locked Base configuration:

| Component | Hyperparameter | Base Value | Notes |
| --- | --- | --- | --- |
| **ALS** | Latent Factors | `128` | Embedding size |
| | Confidence Scaling Factor (`α`) | `4.0` | `c_ui = 1 + α · r_ui` |
| | Regularization Coefficient (`λ`) | `0.02` | L2 penalty (stable across `0.01–0.3`) |
| | Max Iterations | `256` | Checkpoints: `{32, 64, 128, 256}` |
| **BPR** | Latent Factors | `128` | Matched to ALS |
| | Regularization Coefficient (`λ`) | `0.03` | L2 penalty |
| | Learning Rate | `1e-3` | Adam optimizer |
| | Negative Sampler | `popularity` | Excludes user Train history |
| | Batch Size / Epochs / Patience | `65,536 / 128 / 10` | `min_epochs = 20` |
| **LightGCN** | Graph Variant | `UI + Category` | Train-cutoff safe |
| | Loss Function | `Weighted InfoNCE` | `32` negatives, `τ = 0.2` |
| | Embedding Dimension | `64` | Node embedding size |
| | Graph Convolution Layers (`L`) | `3` | Multi-hop depth |
| | Learning Rate | `1e-2` | Adam optimizer |
| | Edge Dropout / Batch Size | `0.1 / 8,192` | `max=200, min=20, patience=30` |
| **Hybrid Fusion** | Retrieval Ensemble Weight (`α_ens`) | `0.5` | ALS : BPR = `0.5 : 0.5` (`@500`) |
| | Ranking Fusion Weight (`w_ret`) | `0.5` | Retrieval : GNN = `0.5 : 0.5` |
| **Inventory** | Mode | `cutoff_snapshot` | As-of split cutoff |
| | Availability Boost Factor (`γ`) | `1.5` | Locked from Validation sweep |
| **Evaluation** | Random Seeds | `42, 43, 44` | Reported as Mean ± Sample Std |
| | Primary Cutoff / Eval Grid | `K = 50` | 21 cutoffs: `5, 10, 20, 30, ..., 200` |

---

## 4. Experimental Integrity & Determinism

- **No Test-Set Leakage:** Every checkpoint, graph edge, category link, inventory snapshot, and hyperparameter decision uses **Train / Validation only**. Test (`test.csv`) is evaluated once in the locked `final-test` and `inventory-eval` stages.
- **Dual User Scopes:** Both `warm_users` (seen in Train) and `all_users` (cold-start users scored as 0) are computed and saved separately in report CSVs.
- **Deterministic Tie-Breaking:** Rankings break score ties by ascending `item_id` using `np.lexsort((item_ids, -scores))`.
- **Dual Evaluation Protocols:** `shared_candidate` (identical Top-500 candidate pool across all 5 models to measure pure ranking quality) and `all_catalog` (full-catalog scoring).
- **SHA-256 Provenance:** `artifacts.py` verifies source data, config, code, and output CSV hashes before aggregating reports or generating plots.
