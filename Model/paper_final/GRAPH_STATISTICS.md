# paper_final Graph Statistics

**Run ID:** `paper_final_stats_20261218`  
**Dataset:** Retailrocket  
**Graph variant:** `graph_ui_item_category`  
**Data used:** Train split from the chronological `70:10:20` split after K-core (`k=3`).

## Table 1. Category Coverage in the Training Graph

| Category statistic | Count | Share |
|---|---:|---:|
| Distinct categories in full `category_history.csv` | 1,242 | — |
| Category nodes included in the training graph | 942 | — |
| Train items with a category link | 57,557 / 62,368 | 92.29% |
| Train items without a category link | 4,811 / 62,368 | 7.71% |

For each Train item, the graph uses its latest category record whose timestamp is at or before the Train cutoff. Thus, the 942 category nodes are the categories present in those selected item-category links; the 1,242 full-history categories are not all necessarily present in the training graph.

## Table 2. Training Graph Node Counts

| Node type | Node count |
|---|---:|
| User | 130,700 |
| Item | 62,368 |
| Category | 942 |
| **Total nodes** | **194,010** |

## Table 3. Training Graph Edge Counts

| Relation | Logical edge count |
|---|---:|
| User–Item | 502,104 |
| Item–Category | 57,557 |
| **Total logical edges** | **559,661** |
| Symmetrized message-passing adjacency entries | 1,119,322 |

The User–Item count is the number of unique pairs in `train.csv`, not the number of event rows; repeated events do not create duplicate graph edges. Each linked item has one selected category record. The exported logical relations use one orientation (`User -> Item` and `Item -> Category`); message passing adds the reverse direction, so the adjacency has two entries per logical edge.

## Notes

- The graph contains three node types and two relation types: User–Item and Item–Category.
- Category mappings are restricted to Train items and records available by the Train cutoff (`1438277606244`); Validation and Test interactions are not used to construct the graph.
- Counts were verified by calling the `paper_final` graph builder on the `paper_final_stats_20261218` Train split. The preprocessing run did not train the Rank model or publish Rank-stage `nodes.csv`/`edges.csv` artifacts.
- Source inputs: `data/retailrocket/processed_paper_final/paper_final_stats_20261218/split_70-10-20/train.csv` and `data/retailrocket/processed_paper_final/paper_final_stats_20261218/category_history.csv`.
