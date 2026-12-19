"""Run from the root of sp500-risk-clustering or pass its path as the first argument.
Read-only check for the December 2026 study. Uses the repository's existing dependencies.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score
from sklearn.preprocessing import StandardScaler


def main(root):
    def read(path):
        return pd.read_csv(root / path, index_col="ticker", float_precision="round_trip")

    selected = read("preprocessing/output/features_selected.csv")
    cleaned = read("preprocessing/output/features_clean.csv").reindex(selected.index)
    raw = read("creation/data/raw datasets/features.csv").reindex(selected.index)
    labels = read("clustering/output/cluster_labels.csv")

    def get_labels(method, k, setting="no_outliers"):
        mask = (labels.method == method) & (labels.k == k) & (labels.setting == setting)
        result = labels.loc[mask, "cluster"]
        assert result.index.is_unique and result.nunique() == k
        return result

    ward = get_labels("ward", 4)
    negative = cleaned.book_to_market < 0
    debt = raw.debt_to_equity
    assert (len(selected), len(ward), negative.sum()) == (495, 446, 33)
    assert debt[negative].isna().all()
    print("Negative book equity by Ward cluster")
    print(pd.crosstab(ward, negative.loc[ward.index]))
    print("Cluster sizes for average linkage at k=2", get_labels("average", 2).value_counts().tolist())

    # Vary only the negative-equity imputation. Keep the 446-stock sample and k fixed.
    # Refit the transformation on all 495 observations, as in preprocessing/transform.py.
    fits = {}
    for q in (0.99, 0.95, 0.50, None):
        features = selected.copy()
        if q is None:
            name = "drop D/E"
            features = features.drop(columns="debt_to_equity")
        else:
            name = f"P{round(100*q)}"
            v = debt.mask(negative, debt.quantile(q)).fillna(debt.median())
            v = np.log1p(v)
            v = v.clip(v.quantile(0.01), v.quantile(0.99))
            scaled = StandardScaler().fit_transform(v.to_numpy()[:, None]).ravel()
            if q == 0.99:
                np.testing.assert_allclose(scaled, selected.debt_to_equity, atol=1e-10)
            features["debt_to_equity"] = scaled
        x = features.loc[ward.index]
        y = cut_tree(linkage(x.to_numpy(), method="ward"), n_clusters=4).ravel()
        if q == 0.99:
            assert ari(ward, y) == 1.0, "Original Ward partition was not reproduced"
        fits[name] = (y, silhouette_score(x, y))

    # Join sectors only after all partitions have been fitted.
    sector = read("creation/data/raw/constituents.csv").loc[ward.index, "gics_sector"]
    assert sector.notna().all()
    print("Scenario     ARI vs original    ARI vs GICS    Silhouette")
    for name, (y, s) in fits.items():
        print(f"{name:10s} {ari(ward, y):16.4f} {ari(sector, y):14.4f} {s:13.4f}")
    print("Ward counts by sector")
    print(pd.crosstab(sector, ward).to_string())
    print("ARI with vs without outliers on shared tickers")
    for method, k in [("ward", 4), ("pam", 3), ("pam", 4), ("pam", 6), ("transfer", 13)]:
        y = get_labels(method, k)
        full = get_labels(method, k, "all").loc[y.index]
        print(f"{method} k={k}  {ari(y, full):.4f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd())
