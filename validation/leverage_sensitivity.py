"""
leverage_sensitivity.py — how much do Ward's clusters depend on the leverage imputation?

cleaning.py gives the 33 negative-equity companies the 99th percentile of debt_to_equity.
Here the sample (446 stocks without outliers) and Ward k=4 are held fixed, and only that value
changes. The column is re-transformed as in transform.py (log1p, winsorizing at 1 % / 99 %,
standardizing on all 495 stocks). Three variants are compared with the original partition:

    * negative-equity value = 95th percentile of the observed ratios,
    * negative-equity value = median of the observed ratios,
    * debt_to_equity dropped for every stock.

For each one: ARI against the original Ward partition and ARI against the GICS sectors.
Output: validation/output/leverage_sensitivity.csv
Run from the sp500-risk-clustering folder:  python validation/leverage_sensitivity.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "validation" / "output"


def ward4(X: pd.DataFrame) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(X)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    Xs = pd.read_csv(ROOT / "preprocessing" / "output" / "features_selected.csv", index_col=0)
    clean = pd.read_csv(ROOT / "preprocessing" / "output" / "features_clean.csv", index_col=0)
    raw = pd.read_csv(ROOT / "creation" / "data" / "raw datasets" / "features.csv", index_col=0)
    fund = pd.read_csv(ROOT / "creation" / "data" / "raw datasets" / "fundamentals_raw.csv", index_col=0)
    flags = pd.read_csv(ROOT / "preprocessing" / "output" / "outlier_flags.csv", index_col=0)
    sectors = pd.read_csv(ROOT / "creation" / "data" / "raw" / "constituents.csv", index_col="ticker")["gics_sector"]

    keep = Xs.index[(flags["n_methods"] != 2).reindex(Xs.index).values]
    neg = (fund["bookValue"] <= 0).reindex(clean.index) & raw["debt_to_equity"].isna()
    observed = raw["debt_to_equity"].dropna()

    def scaled_de(value: float) -> pd.Series:
        d = clean["debt_to_equity"].copy()
        d[neg] = value
        x = np.log1p(d)
        x = x.clip(x.quantile(0.01), x.quantile(0.99))
        return (x - x.mean()) / x.std(ddof=0)

    base = ward4(Xs.loc[keep])
    g = sectors.reindex(keep)
    rows = [{"variant": "original (99th percentile)", "value": observed.quantile(0.99),
             "ARI_vs_original": 1.0, "ARI_vs_GICS": adjusted_rand_score(g, base)}]
    for name, v in [("95th percentile", observed.quantile(0.95)), ("median", observed.median())]:
        X = Xs.copy()
        X["debt_to_equity"] = scaled_de(v)
        lab = ward4(X.loc[keep])
        rows.append({"variant": name, "value": v, "ARI_vs_original": adjusted_rand_score(base, lab),
                     "ARI_vs_GICS": adjusted_rand_score(g, lab)})
    lab = ward4(Xs.drop(columns="debt_to_equity").loc[keep])
    rows.append({"variant": "debt_to_equity dropped", "value": np.nan,
                 "ARI_vs_original": adjusted_rand_score(base, lab), "ARI_vs_GICS": adjusted_rand_score(g, lab)})

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "leverage_sensitivity.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
