"""
outlier_groups.py — do the 49 multivariate outliers form a group of their own?

Four checks on the 15 selected features (no sector used):
    1. mean pairwise distance: outlier-outlier vs outlier-regular vs regular-regular;
    2. silhouette of the partition "outliers vs the rest";
    3. how the outliers spread over the chosen clusters fitted on all 495 stocks;
    4. nearest neighbours: how often an outlier's nearest neighbour is another outlier,
       and Ward clustering of the 49 outliers alone.

Output: validation/output/outlier_groups.csv (summary) and printed tables.
Run from the sp500-risk-clustering folder:  python validation/outlier_groups.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "validation" / "output"


def mean_pairwise(a: np.ndarray, b: np.ndarray | None = None) -> float:
    if b is None:
        d = cdist(a, a)
        return d[np.triu_indices(len(a), 1)].mean()
    return cdist(a, b).mean()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    X = pd.read_csv(ROOT / "preprocessing" / "output" / "features_selected.csv", index_col=0)
    flags = pd.read_csv(ROOT / "preprocessing" / "output" / "outlier_flags.csv", index_col=0)
    out = (flags["n_methods"] == 2).reindex(X.index).values
    Xo, Xr = X.values[out], X.values[~out]

    summary = {
        "n_outliers": int(out.sum()),
        "dist_outlier_outlier": mean_pairwise(Xo),
        "dist_outlier_regular": mean_pairwise(Xo, Xr),
        "dist_regular_regular": mean_pairwise(Xr),
    }
    s = silhouette_samples(X.values, out.astype(int))[out]
    summary["silhouette_as_one_group"] = s.mean()
    summary["share_negative_silhouette"] = (s < 0).mean()

    nn = NearestNeighbors(n_neighbors=2).fit(X.values)
    _, idx = nn.kneighbors(X.values)
    summary["nn_is_outlier"] = out[idx[out, 1]].mean()
    summary["nn_is_outlier_by_chance"] = (out.sum() - 1) / (len(out) - 1)

    labels = pd.read_csv(ROOT / "clustering" / "output" / "cluster_labels.csv")
    spread = []
    for method, k in [("ward", 4), ("transfer", 13), ("em_diag", 9), ("pam", 4)]:
        lab = labels.query("setting == 'all' and method == @method and k == @k").set_index("ticker")["cluster"]
        ct = pd.crosstab(lab.reindex(X.index), out)
        ct.columns = ["regular", "outlier"]
        spread.append({"method": method, "k": k,
                       "clusters_with_outliers": int((ct["outlier"] > 0).sum()),
                       "max_outliers_in_one_cluster": int(ct["outlier"].max()),
                       "max_share_in_one_cluster": (ct["outlier"] / ct.sum(axis=1)).max()})
    spread = pd.DataFrame(spread)

    alone = []
    for k in range(2, 7):
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xo)
        alone.append({"k": k, "silhouette": silhouette_score(Xo, lab),
                      "sizes": sorted(np.bincount(lab).tolist(), reverse=True)})
    alone = pd.DataFrame(alone)

    pd.Series(summary).to_csv(OUT / "outlier_groups.csv", header=["value"])
    print(pd.Series(summary).round(3).to_string())
    print("\nSpread over the clusters fitted on all 495 stocks:\n", spread.round(2).to_string(index=False))
    print("\nWard on the 49 outliers alone:\n", alone.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
