"""
gics_validation.py — the final step: compare the clusters with the GICS sectors.

This is the ONLY place in the project where the sector is used. It reads the chosen solutions
saved by clustering/clustering.ipynb and measures how much they agree with the 11 GICS sectors:

    * ARI and NMI between each chosen partition and the sectors,
    * a chance level for each one (99th percentile of the ARI over 1,000 random relabellings),
    * the sector composition of Ward's four clusters,
    * the 20 stocks of the blind EDA sample, unmasked: ticker, sector and cluster.

Outputs (validation/output/): gics_agreement.csv, ward_by_sector.csv, blind_sample_unmasked.csv

Run from the sp500-risk-clustering folder:  python validation/gics_validation.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "validation" / "output"
SEED = 23
N_PERM = 1000

CHOSEN = [  # (setting, method in cluster_labels.csv, k, display name)
    ("no_outliers", "ward", 4, "Ward"), ("no_outliers", "complete", 10, "Complete"),
    ("no_outliers", "transfer", 13, "Transfer"), ("no_outliers", "lloyd", 13, "k-means (Lloyd)"),
    ("no_outliers", "em_diag", 6, "EM (diagonal)"), ("no_outliers", "pam", 6, "k-medoids (PAM)"),
    ("all", "ward", 4, "Ward"), ("all", "transfer", 13, "Transfer"), ("all", "em_diag", 9, "EM (diagonal)"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    sectors = pd.read_csv(ROOT / "creation" / "data" / "raw" / "constituents.csv",
                          index_col="ticker")["gics_sector"]
    labels = pd.read_csv(ROOT / "clustering" / "output" / "cluster_labels.csv")

    rows = []
    for setting, method, k, name in CHOSEN:
        s = labels.query("setting == @setting and method == @method and k == @k").set_index("ticker")["cluster"]
        g = sectors.reindex(s.index)
        ari = adjusted_rand_score(g, s)
        nmi = normalized_mutual_info_score(g, s)
        null = [adjusted_rand_score(rng.permutation(g.values), s.values) for _ in range(N_PERM)]
        rows.append({"setting": setting, "method": name, "k": k, "n": len(s), "ARI": ari, "NMI": nmi,
                     "ARI chance (99th pct)": np.percentile(null, 99)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "gics_agreement.csv", index=False)
    print(res.round(3).to_string(index=False))

    w = labels.query("setting == 'no_outliers' and method == 'ward' and k == 4").set_index("ticker")["cluster"]
    ct = pd.crosstab(sectors.reindex(w.index), w)
    ct.to_csv(OUT / "ward_by_sector.csv")
    print("\nWard k=4 (no outliers), stocks per sector and cluster:\n", ct.to_string())
    print("\nShare of each sector in its most common Ward cluster:\n",
          (ct.max(axis=1) / ct.sum(axis=1)).sort_values(ascending=False).round(2).to_string())

    sample = pd.read_csv(ROOT / "eda" / "glyph_sample.csv", index_col="id")
    sc = pd.read_csv(ROOT / "explainability" / "output" / "sample_clusters.csv", index_col="id")
    unmasked = sample.join(sectors, on="ticker").join(sc)
    unmasked.to_csv(OUT / "blind_sample_unmasked.csv")
    print("\nBlind sample, unmasked:\n", unmasked.to_string())


if __name__ == "__main__":
    main()
