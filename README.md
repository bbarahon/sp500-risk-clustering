# sp500-risk-clustering

Do markets know sectors? Clustering 495 S&P 500 stocks by risk profile with 10+ unsupervised
algorithms, Mahalanobis-based EDA and external validation against GICS.

The idea: describe every stock only by how it *behaves* (volatility, tail risk, relationship with
the market, momentum, size and a few fundamentals), group the stocks with unsupervised algorithms
without ever telling them the sector, and only at the very end check whether the groups they find
look like the official GICS sectors.

## How the project is organised

The folders follow the order of the work. Each step reads the output of the previous one and
never modifies it.

| Folder | What it does | Main output |
|---|---|---|
| `creation/` | Downloads the data and builds 22 risk features per stock | `creation/data/raw datasets/features.csv` |
| `preprocessing/` | Fixes wrong values, fills gaps, transforms, scales and selects 15 features | `preprocessing/output/features_selected.csv` |
| `eda/` | Two notebooks to understand the data before and after preprocessing, plus the outlier analysis | figures in `eda/figures/`, `preprocessing/output/outlier_flags.csv` |
| *(next)* | Clustering and, at the end, validation against the sectors | — |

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

## Ground rules

- **The sector is never used before the final validation**: not to clean, transform, select
  features, choose the number of clusters or colour any EDA plot. It lives only in
  `creation/data/raw/constituents.csv`, for the very end.
- The glyphs in the EDA were drawn on a blind random sample (`eda/glyph_sample.csv`, ids S01–S20),
  so they can be "unmasked" and compared with the clusters later.
- Random steps use the project seed, **23**, so every result can be reproduced.
