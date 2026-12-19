# Do markets know sectors? Unsupervised learning of S&P 500 stocks by risk behaviour

Do markets know sectors? Clustering 495 S&P 500 stocks by risk profile with unsupervised algorithms, using EDA and external validation against GICS.

The idea: describe every stock only by how it *behaves* (volatility, tail risk, relationship with the market, momentum, size and a few fundamentals), group the stocks with unsupervised algorithms without ever telling them the sector, and only at the very end check whether the groups they find look like the official GICS sectors.

## How the project is organised

The folders follow the order of the work. Each step reads the output of the previous one and never modifies it.

| Folder | What it does | Main output |
|---|---|---|
| `creation/` | Downloads the data and builds 22 risk features per stock | `creation/data/raw datasets/features.csv` |
| `preprocessing/` | Fixes wrong values, fills gaps, transforms, scales and selects 15 features | `preprocessing/output/features_selected.csv` |
| `eda/` | Two notebooks to understand the data before and after preprocessing, plus the outlier analysis | figures in `eda/figures/`, `preprocessing/output/outlier_flags.csv` |
| `clustering/` | Main notebook (`clustering.ipynb`): hierarchical (5 linkages), partitional (k-means Lloyd and MacQueen, variance criterion) and probabilistic (EM, compared with k-means and k-medoids), with the algorithms written by hand and checked against scikit-learn. Its figures show the stocks without the outliers; `clustering_with_outliers.ipynb` draws the same figures with all 495 | `clustering/output/cluster_labels.csv`, figures in `clustering/figures/` (and `figures/with_outliers/`) |
| `explainability/` | `cluster_explainability.ipynb`: decision trees that turn the chosen clusters into readable rules (one global tree per solution, one rule per cluster), with a logistic regression as reference, plus Chernoff faces of the Ward and EM clusters next to the EDA's blind sample | `explainability/output/cluster_rules.csv`, figures in `explainability/figures/` |
| `robustness/` | `robustness_2020_2022.ipynb`: the same preprocessing and clustering on the 2020–2022 window, compared with 2023–2026 | `robustness/output/window_agreement.csv`, figures in `robustness/figures/` |

## Running everything, in order

From this folder:

```bash
python creation/build_dataset.py          # only if you want to rebuild the dataset (needs internet)
python preprocessing/cleaning.py          # wrong values fixed, gaps filled  -> features_clean.csv
python preprocessing/transform.py         # logs, Yeo-Johnson, winsorizing, scaling -> features_scaled.csv
python preprocessing/select_features.py   # 22 -> 15 features, dropping the redundant ones -> features_selected.csv
```

Then open the notebooks in `eda/`: `eda_initial.ipynb` (the raw, cleaned data) and
`eda_transformed.ipynb` (PCA, cluster tendency, feature selection, glyphs and outliers). The second
one also writes `preprocessing/output/outlier_flags.csv`.

Then run `clustering/clustering.ipynb` (about 3–8 minutes). It fits every method (k = 2–10, and up
to 16 for the partitional methods), with and without the outliers, and saves every solution in
`clustering/output/`. `clustering/clustering_with_outliers.ipynb` runs the same code and only adds
the figures with all 495 stocks.

After the clustering, `explainability/cluster_explainability.ipynb` (seconds) and
`robustness/robustness_2020_2022.ipynb` (about a minute) read its results; they can run in any order.

Each script leaves a log next to its output explaining every decision: `cleaning_log.csv`,
`transform_log.csv` and `selection_log.csv`.

## Where things stand

- **Data**: 495 stocks, main window 2023-10-31 → 2026-10-30, plus a 2020–2022 window for
  robustness checks.
- **Preprocessing**: done. The clustering input is `preprocessing/output/features_selected.csv`:
  495 stocks × 15 features, standardized, no missing values.
- **EDA**: done. The key findings for the clustering:
  - 7 PCA components explain 80 % of the variance; the first one is basically volatility (36 %).
  - The Hopkins statistic is only slightly above a no-cluster reference: the stocks form one
    continuous cloud with denser regions, so expect overlapping clusters and justify the number
    of clusters with internal criteria (silhouette, BIC, stability).
  - 49 stocks (10 %) are multivariate outliers according to both robust Mahalanobis and Isolation
    Forest. They are flagged, not removed: run the clustering with and without them.

- **Clustering**: done (`clustering/clustering.ipynb`). Every method except the chaining linkages splits the
  stocks first by risk level (volatility, beta, drawdown); beyond that the structure is weak
  (no silhouette above 0.2). Ward cuts at k = 4 (defensive, aggressive, crash-prone, leveraged);
  the partitional methods are fixed at k = 13 for a fine-grained map of risk styles; EM's BIC picks
  a diagonal mixture (k = 6 without the outliers), drawn as 1-SD ellipses next to k-means and
  k-medoids at the same k. Every method runs with and without the 49 outliers and the tables report
  both, but the figures show only the version without them, which is easier to read; the figures
  with the outliers are in `clustering/clustering_with_outliers.ipynb`.
  Single, average and centroid linkage chain into one giant cluster. k-medoids is the method least
  affected by the outliers.
- **Explainability**: done. Short trees reproduce Ward k = 4 and EM k = 6 well (cross-validated
  balanced accuracy 0.69 and 0.77) but not the 13 partitional clusters (0.35); a logistic regression
  does much better (0.87–0.94), so the clusters have oblique borders that combine features. Every
  cluster gets a two-condition rule; the sharpest is leverage (the companies with negative book
  equity form a cluster of their own). Drawn as Chernoff faces with the EDA's recipe, the clusters confirm
  the EDA's blind guesses: its defensive stocks fall in Ward's defensive cluster, and its volatile
  family splits into the high-beta and the crash-prone clusters.
- **Robustness (2020–2022)**: done, on the 9 price features available in both windows. The risk
  axis is stable (beta and volatility keep their ranking, Spearman 0.69 and 0.57; same first
  principal component), but the clusters are not (ARI between windows 0.04–0.11 at the chosen k).
  The fundamentals could not be tested: the second window has no fundamentals.

## Ground rules

- **The sector is never used before the final validation**: not to clean, transform, select
  features, choose the number of clusters or colour any EDA plot. It lives only in
  `creation/data/raw/constituents.csv`, for the very end.
- The glyphs in the EDA were drawn on a blind random sample (`eda/glyph_sample.csv`, ids S01–S20),
  so they can be "unmasked" and compared with the clusters later.
- Random steps use the project seed, **23**, so every result can be reproduced.
