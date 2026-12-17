"""
transform.py — reshaping the features so distances between stocks make sense.

Takes the cleaned dataset (output/features_clean.csv, made by cleaning.py) and applies the
transformations that came out of the initial EDA (eda/eda_initial.ipynb):

    1. log for positive, right-skewed features (and log1p for debt_to_equity)
    2. Yeo-Johnson for skewed features that also take zero or negative values
    3. winsorizing every feature at the 1st / 99th percentile
    4. standardizing (mean 0, standard deviation 1)

What you get:
    output/features_transformed.csv  -> after steps 1-3: same 22 columns, still in readable units
    output/features_scaled.csv       -> after step 4: ready for PCA, outlier detection and clustering
    output/transform_log.csv         -> one row per feature: what was done, the Yeo-Johnson lambda,
                                        the winsorizing limits, how many values were clipped,
                                        and the skewness before and after

How to run it (from the sp500-risk-clustering folder, after cleaning.py):
    python preprocessing/transform.py

Nothing is removed here: no stocks and no features. Deciding what to do with the redundant
features (dropping some, or PCA) is the next step.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer, StandardScaler

# =============================================================================
# WHERE THINGS ARE
# =============================================================================
HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
CLEAN_CSV = OUT / "features_clean.csv"        # input: produced by cleaning.py

# =============================================================================
# WHICH TRANSFORMATION GOES WITH WHICH FEATURE
# These groups come straight from the "shape" table in the initial EDA.
# =============================================================================
# Strictly positive and with a long right tail -> a plain log pulls the tail in
LOG_FEATURES = ["vol_ann", "downside_dev", "var_95", "es_95", "idio_vol", "excess_kurtosis"]

# Positive but with many values close to 0 -> log1p = log(1 + x), which behaves well near 0
LOG1P_FEATURES = ["debt_to_equity"]

# Skewed but with zeros or negatives, so a log isn't possible -> Yeo-Johnson, a "log-like"
# transformation that accepts any sign and learns how strongly to bend each feature (lambda)
YEO_JOHNSON_FEATURES = ["roe", "mom_12_1", "mom_6_1", "skewness", "book_to_market"]

# Everything else is left as it is: earnings_yield only needs its tails clipped (step 3),
# log_mcap and amihud_illiq are logs already, and the rest are reasonably shaped.

WINSOR_LOW, WINSOR_HIGH = 0.01, 0.99   # percentiles used to clip the tails


def main() -> None:
    # round_trip keeps the decimals exactly as written in the CSV
    df = pd.read_csv(CLEAN_CSV, index_col="ticker", float_precision="round_trip")
    assert df.isna().sum().sum() == 0, "features_clean.csv should have no NaNs; run cleaning.py first"

    skew_before = df.skew()                       # kept for the log, to show the effect
    out = df.copy()
    how = {f: "none" for f in df.columns}         # which transformation each feature got
    lambdas = {}                                  # Yeo-Johnson lambdas, for the log

    # -------------------------------------------------------------------------
    # Step 1 — logs
    # -------------------------------------------------------------------------
    for f in LOG_FEATURES:
        assert (out[f] > 0).all(), f"{f} has values <= 0, a log won't work"
        out[f] = np.log(out[f])
        how[f] = "log"
    for f in LOG1P_FEATURES:
        assert (out[f] > -1).all(), f"{f} has values <= -1, log1p won't work"
        out[f] = np.log1p(out[f])
        how[f] = "log1p"

    # -------------------------------------------------------------------------
    # Step 2 — Yeo-Johnson
    # One transformer per feature, so each one gets its own lambda. lambda = 1 means
    # "leave it as it is"; the further from 1, the harder the tail is pulled in.
    # standardize=False because we scale everything together at the end (step 4).
    # -------------------------------------------------------------------------
    for f in YEO_JOHNSON_FEATURES:
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        out[f] = pt.fit_transform(out[[f]]).ravel()
        lambdas[f] = float(pt.lambdas_[0])
        how[f] = "Yeo-Johnson"

    # -------------------------------------------------------------------------
    # Step 3 — winsorize every feature at the 1st / 99th percentile
    # Anything below the 1st percentile is raised to it, anything above the 99th is lowered
    # to it. The stock stays in the dataset; only how far it sticks out is limited.
    # We do it AFTER transforming, so the limits are computed on the reshaped data.
    # -------------------------------------------------------------------------
    low, high = out.quantile(WINSOR_LOW), out.quantile(WINSOR_HIGH)
    n_clipped = ((out < low) | (out > high)).sum()
    out = out.clip(lower=low, upper=high, axis=1)

    # -------------------------------------------------------------------------
    # Step 4 — standardize: every feature gets mean 0 and standard deviation 1.
    # Without this, features with bigger numbers (log_mcap ~ 25) would dominate the distances.
    # -------------------------------------------------------------------------
    scaled = pd.DataFrame(StandardScaler().fit_transform(out), index=out.index, columns=out.columns)

    # -------------------------------------------------------------------------
    # Checks and saving
    # -------------------------------------------------------------------------
    assert out.isna().sum().sum() == 0 and np.isfinite(out.values).all(), "transformation produced NaN/inf"
    assert out.shape == df.shape

    out.to_csv(OUT / "features_transformed.csv")
    scaled.to_csv(OUT / "features_scaled.csv")

    log = pd.DataFrame({
        "transformation": pd.Series(how),
        "yeo_johnson_lambda": pd.Series(lambdas),
        "winsor_low": low,
        "winsor_high": high,
        "n_clipped": n_clipped,
        "skew_before": skew_before,
        "skew_after": out.skew(),
    }).loc[df.columns]
    log.index.name = "feature"
    log.to_csv(OUT / "transform_log.csv")

    print(f"Saved features_transformed.csv and features_scaled.csv ({out.shape[0]} rows x {out.shape[1]} columns)")
    print("Saved transform_log.csv\n")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
        print(log[["transformation", "yeo_johnson_lambda", "n_clipped", "skew_before", "skew_after"]].to_string())


if __name__ == "__main__":
    main()
