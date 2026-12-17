"""
select_features.py — going from 22 features down to 15 by dropping the redundant ones.

Why: clustering measures distances between stocks. When several features measure the same thing
(the EDA found five volatility measures correlated at 0.92-0.99), that one idea counts several
times in every distance and drowns out the rest. So we keep one feature per idea.

How: the choice is made by hand, group by group, using the Spearman correlations of the
transformed data (see section 5 of eda/eda_transformed.ipynb). Inside each redundant group we keep
the feature that is most standard and easiest to interpret, and drop the rest. That gives 7 drops:

    volatility group      keep vol_ann     drop downside_dev, var_95, es_95, idio_vol
    market group          keep beta        drop downside_beta, corr_mkt
    size / liquidity      keep log_mcap    drop amihud_illiq

The notebook also checks this choice against an exhaustive search over every possible set of
15 features: the mathematically "least correlated" set is only marginally better (max |rho| 0.78
vs 0.79) and it would throw away vol_ann and beta, the two most interpretable risk measures.

What you get:
    output/features_selected.csv  -> the 15 selected features, standardized (from features_scaled.csv)
    output/selection_log.csv      -> one row per original feature: kept or dropped, and why

How to run it (from the sp500-risk-clustering folder, after transform.py):
    python preprocessing/select_features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# WHERE THINGS ARE
# =============================================================================
HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
SCALED_CSV = OUT / "features_scaled.csv"            # input: standardized features (transform.py)
TRANSFORMED_CSV = OUT / "features_transformed.csv"  # used only to measure the correlations

# =============================================================================
# THE DECISION
# For every dropped feature: which kept feature already covers it, and the reason.
# =============================================================================
DROPPED = {
    "downside_dev": ("vol_ann",  "volatility of the bad days only; almost the same ranking as total volatility"),
    "var_95":       ("vol_ann",  "a typical bad day (5 % quantile); in practice a rescaled volatility"),
    "es_95":        ("vol_ann",  "average of the worst 5 % days; again driven by overall volatility"),
    "idio_vol":     ("vol_ann",  "volatility not explained by the market; for most stocks that is most of the volatility"),
    "downside_beta": ("beta",    "beta measured on falling days only; nearly identical to beta"),
    "corr_mkt":     ("beta",     "how tightly the stock follows the market; beta already captures it"),
    "amihud_illiq": ("log_mcap", "illiquidity; big companies are the liquid ones, so it mirrors size"),
}

# The 15 features we keep, grouped by what they describe
SELECTED = [
    # total risk: how much the price moves, and the worst fall it suffered
    "vol_ann", "max_drawdown",
    # shape of the returns: lopsided (skewness) and prone to extreme days (kurtosis)
    "skewness", "excess_kurtosis",
    # relationship with the market
    "beta",
    # recent dynamics: trends over 12, 6 and 1 months, and day-to-day memory
    "mom_12_1", "mom_6_1", "ret_1m", "autocorr_1",
    # size and fundamentals
    "log_mcap", "earnings_yield", "book_to_market", "debt_to_equity", "roe", "dividend_yield",
]


def main() -> None:
    scaled = pd.read_csv(SCALED_CSV, index_col="ticker")
    transformed = pd.read_csv(TRANSFORMED_CSV, index_col="ticker")

    # Make sure the lists are consistent: 15 kept + 7 dropped = the 22 original features
    assert len(SELECTED) == 15 and len(DROPPED) == 7
    assert set(SELECTED) | set(DROPPED) == set(scaled.columns)
    assert not set(SELECTED) & set(DROPPED)

    # Spearman correlation on the transformed data: it backs up every decision in the log
    rho = transformed.corr(method="spearman")

    rows = []
    for f in scaled.columns:
        if f in DROPPED:
            kept, why = DROPPED[f]
            rows.append({"feature": f, "decision": "drop", "covered_by": kept,
                         "spearman_with_it": rho.at[f, kept], "reason": why})
        else:
            # For kept features: their strongest correlation with any other kept feature
            others = rho.loc[f, [s for s in SELECTED if s != f]].abs()
            rows.append({"feature": f, "decision": "keep", "covered_by": "",
                         "spearman_with_it": np.nan,
                         "reason": f"highest |rho| with another kept feature: "
                                   f"{others.max():.2f} ({others.idxmax()})"})
    log = pd.DataFrame(rows).set_index("feature")

    # Summary of how redundant the final set still is
    sub = rho.loc[SELECTED, SELECTED].abs().values
    iu = np.triu_indices(len(SELECTED), k=1)
    print(f"15 selected features: max |rho| = {sub[iu].max():.3f}, mean |rho| = {sub[iu].mean():.3f}")

    scaled[SELECTED].to_csv(OUT / "features_selected.csv")
    log.to_csv(OUT / "selection_log.csv")
    print(f"Saved features_selected.csv ({scaled.shape[0]} rows x {len(SELECTED)} columns)")
    print("Saved selection_log.csv\n")
    with pd.option_context("display.width", 160, "display.max_colwidth", 70, "display.float_format", "{:.3f}".format):
        print(log[["decision", "covered_by", "spearman_with_it"]].sort_values("decision").to_string())


if __name__ == "__main__":
    main()
