# paper_final Dataset Statistics

**Run ID:** `paper_final_stats_20261218`  
**Dataset:** Retailrocket  
**Preprocessing:** event validation and deduplication, iterative event-row K-core (`k=3`), followed by chronological `70:10:20` splitting.

## Table 1. Dataset Statistics Before and After Preprocessing

| Dataset stage | Users | Items | Event rows | Unique user–item pairs | Average events per user | Median events per user | Density |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw events | 1,407,580 | 235,061 | 2,756,101 | 2,145,179 | 1.95804 | 1 | 0.0000064835053 (0.00064835%) |
| After deduplication and K-core (`k=3`) | 179,833 | 68,052 | 1,224,928 | 713,319 | 6.81148 | 4 | 0.0000582872424 (0.00582872%) |

Relative to the raw event data, the preprocessed data retains **12.78% of users**, **28.95% of items**, **44.44% of event rows**, and **33.25% of unique user–item pairs**.

## Table 2. Distribution of Interaction Event Types Before and After Preprocessing

| Event type | Raw count | Raw share | Preprocessed count | Preprocessed share |
|---|---:|---:|---:|---:|
| View | 2,664,312 | 96.67% | 1,144,734 | 93.45% |
| Add-to-cart | 69,332 | 2.52% | 58,437 | 4.77% |
| Transaction | 22,457 | 0.81% | 21,757 | 1.78% |
| **Total** | **2,756,101** | **100.00%** | **1,224,928** | **100.00%** |

## Table 3. Statistics of the Chronological Train, Validation, and Test Splits

| Split | Event rows | Users | Items | Unique user–item pairs | Average events per user | Median events per user | Density | Users observed in train | Items observed in train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 857,449 | 130,700 | 62,368 | 502,104 | 6.56044 | 4 | 0.0000615965341 (0.00615965%) | 130,700 (100.00%) | 62,368 (100.00%) |
| Validation | 122,493 | 25,279 | 28,650 | 74,519 | 4.84564 | 3 | 0.000102892212 (0.01028922%) | 8,509 (33.66%) | 26,245 (91.61%) |
| Test | 244,986 | 45,678 | 39,232 | 145,637 | 5.36333 | 3 | 0.0000812688652 (0.00812689%) | 9,897 (21.67%) | 34,336 (87.52%) |

## Table 4. Interaction Event Composition Across Chronological Data Splits

| Split | Views | Add-to-carts | Transactions |
|---|---:|---:|---:|
| Train | 803,315 (93.69%) | 39,356 (4.59%) | 14,778 (1.72%) |
| Validation | 113,782 (92.89%) | 6,476 (5.29%) | 2,235 (1.82%) |
| Test | 227,637 (92.92%) | 12,605 (5.15%) | 4,744 (1.94%) |

## Notes

- Density is computed as the number of unique user–item pairs divided by the product of the number of unique users and items. Percentages in parentheses express the same value as a percentage.
- Event rows include repeated interactions; average events per user is event rows divided by unique users. The median is calculated over per-user event-row counts.
- “Users/items observed in train” counts the split's unique IDs also present in the Train split. Validation and Test counts therefore show the warm-start coverage relative to Train.
- The raw event file contained 460 duplicate rows, which were removed. No invalid-field event rows were reported. Iterative K-core filtering then removed 1,530,713 event rows from the 2,755,641 valid, deduplicated events.
- The split-level unique-user and unique-item counts can overlap across splits and should not be summed to recover the full-dataset counts.
- Source statistics: `data/retailrocket/processed_paper_final/paper_final_stats_20261218/preprocessing_statistics.csv`.
