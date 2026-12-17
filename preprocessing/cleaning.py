"""
cleaning.py — fixing the wrong values and filling the gaps in the PA3 dataset.

The idea is simple: we take the features that creation/ built, we fix the handful of values
that are clearly wrong, and we fill every empty cell with something that makes sense.
The original files are never modified; everything new goes into preprocessing/output/.

What you get after running it:
    output/features_clean.csv   -> the same 22 columns as features.csv, but with no NaNs
    output/cleaning_log.csv     -> one line for every cell we touched: what it was,
                                   what it is now, and why we changed it

How to run it (from the sp500-risk-clustering folder):
    python preprocessing/cleaning.py

The steps, in the order they happen:
    1. BRK-B: its book_to_market was ~930 because Yahoo mixes Class A and Class B shares.
    2. Companies with negative equity get their real (negative) book_to_market.
    3. CLX, DVA, IT and LVS had a ROE even though their equity is negative, which makes no
       sense, so we treat them like the rest of the negative-equity companies.
    4. Missing roe and earnings_yield are filled with the median.
    5. Missing debt_to_equity: very high value for negative equity, median for everyone else.

What this script does NOT do: transform, winsorize or scale. That's the next step.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# WHERE THINGS ARE
# Paths are built from this file's location, so the script works no matter
# which folder you launch it from.
# =============================================================================
HERE = Path(__file__).resolve().parent                     # .../preprocessing
CREATION_DATA = HERE.parent / "creation" / "data"          # where the original dataset lives
FEATURES_CSV = CREATION_DATA / "raw datasets" / "features.csv"            # the 22 features
FUNDAMENTALS_CSV = CREATION_DATA / "raw datasets" / "fundamentals_raw.csv"  # raw Yahoo fields
CONSTITUENTS_CSV = CREATION_DATA / "raw" / "constituents.csv"             # name + sector of each ticker
OUT = HERE / "output"                                      # our results go here

# =============================================================================
# SETTINGS
# =============================================================================
BRK_A_TO_B = 1500          # one Berkshire Class A share is worth 1,500 Class B shares
DE_NEG_EQUITY_PCT = 0.99   # which percentile counts as "very high leverage" (1.0 = the raw max)

# Every change we make is written down here. At the end it becomes cleaning_log.csv,
# so later we can explain (and defend) each decision in the report.
changes: list[dict] = []


def set_value(df: pd.DataFrame, ticker: str, col: str, new: float, reason: str) -> None:
    """Change one cell of the table, but first write down what it was and why we're changing it."""
    changes.append({
        "ticker": ticker,
        "variable": col,
        "before": df.at[ticker, col],   # the old value (may be NaN)
        "after": new,                   # the value we're putting in
        "reason": reason,               # a short human explanation
    })
    df.at[ticker, col] = new


def main() -> None:
    # -------------------------------------------------------------------------
    # Load the data
    # -------------------------------------------------------------------------
    # float_precision="round_trip" reads every decimal exactly as it was written.
    # Without it, pandas introduces tiny 1e-16 differences, and the columns we don't
    # touch would no longer be identical to the original.
    feats = pd.read_csv(FEATURES_CSV, index_col="ticker", float_precision="round_trip")
    fund = pd.read_csv(FUNDAMENTALS_CSV, index_col="ticker")     # bookValue, price, etc.
    sector = pd.read_csv(CONSTITUENTS_CSV, index_col="ticker")["gics_sector"]  # only used to label banks in the log
    df = feats.copy()  # we work on a copy so the original table stays untouched

    # Which companies have negative (or zero) equity? That happens when a company has more
    # debt than assets, usually after years of buying back its own shares (MCD, SBUX, ABBV…).
    # For these companies several ratios simply stop making sense, so we flag them once here.
    neg_equity = fund["bookValue"].reindex(df.index) <= 0
    print(f"Negative-equity companies: {neg_equity.sum()}")

    # -------------------------------------------------------------------------
    # Step 1 — BRK-B's book_to_market
    # Yahoo gives the book value per Class A share (~536,000 $) but the price of a
    # Class B share (~576 $). Dividing one by the other gives ~930, which is nonsense.
    # Fix: turn the book value into "per Class B share" first, then divide by the B price.
    # -------------------------------------------------------------------------
    book_value_b = fund.at["BRK-B", "bookValue"] / BRK_A_TO_B
    bm_brk = book_value_b / fund.at["BRK-B", "currentPrice"]   # ends up around 0.62
    set_value(df, "BRK-B", "book_to_market", bm_brk,
              f"bookValue was per Class A share; divided by {BRK_A_TO_B} and by the Class B price")

    # -------------------------------------------------------------------------
    # Step 2 — book_to_market for negative-equity companies
    # Yahoo leaves it empty for them (priceToBook isn't defined), but we can still
    # compute book value / price, which simply comes out negative. That negative
    # number is real and useful: it tells the clustering "this company's equity is
    # below zero", so we keep it instead of making up a value.
    # -------------------------------------------------------------------------
    for t in df.index[neg_equity & df["book_to_market"].isna()]:
        bm = fund.at[t, "bookValue"] / fund.at[t, "currentPrice"]
        set_value(df, t, "book_to_market", bm, "negative equity: real value bookValue / currentPrice")

    # -------------------------------------------------------------------------
    # Step 3 — ROE for negative-equity companies
    # ROE = profit / equity. If equity is negative, the result means nothing
    # (CLX came out at +534 %). 29 of these companies already had it empty; these 4
    # didn't. We empty them too, so in step 4 they get the same treatment as the rest.
    # -------------------------------------------------------------------------
    for t in df.index[neg_equity & df["roe"].notna()]:
        set_value(df, t, "roe", np.nan, "negative equity: ROE not meaningful (filled with median below)")

    # -------------------------------------------------------------------------
    # Step 4 — fill roe and earnings_yield with the median
    # Why the median and not the mean? Both variables have very long tails
    # (HPQ has a ROE of 2,680 %), and a few extreme companies would drag the mean.
    # The median is calculated only from real values, never from filled ones.
    # -------------------------------------------------------------------------
    for col in ["roe", "earnings_yield"]:
        med = df[col].median()   # pandas skips NaNs here, so it's the median of real values only
        for t in df.index[df[col].isna()]:
            why = "negative equity" if neg_equity[t] else "missing in Yahoo"
            set_value(df, t, col, med, f"{why}: filled with median ({med:.4f})")

    # -------------------------------------------------------------------------
    # Step 5 — debt_to_equity
    # Here the empty cells mean very different things, so they get different values:
    #   * Negative equity: these are the MOST indebted companies of all, so they go to
    #     the top of the distribution. We use the 99th percentile instead of the raw max
    #     (26, which is a single company, MTD), because putting 33 companies at that
    #     extreme would make them dominate every distance in the clustering.
    #   * Banks: for them this ratio isn't comparable with other sectors (borrowing is
    #     their business), so we give them a neutral value: the median.
    #   * Everyone else: Yahoo just didn't have the number -> median as well.
    # Both reference values are calculated BEFORE filling anything, from real data only.
    # -------------------------------------------------------------------------
    de_obs = df["debt_to_equity"].dropna()           # only the values Yahoo actually gave us
    de_high = de_obs.quantile(DE_NEG_EQUITY_PCT)     # "very high leverage"
    de_med = de_obs.median()                         # "typical leverage"
    print(f"debt_to_equity: p{DE_NEG_EQUITY_PCT * 100:.0f} = {de_high:.3f}, max = {de_obs.max():.3f}, "
          f"median = {de_med:.3f}")

    for t in df.index[df["debt_to_equity"].isna()]:
        if neg_equity[t]:
            set_value(df, t, "debt_to_equity", de_high,
                      f"negative equity: very high leverage, set to p{DE_NEG_EQUITY_PCT * 100:.0f} ({de_high:.3f})")
        elif sector.get(t) == "Financials":
            set_value(df, t, "debt_to_equity", de_med, f"bank / financial: filled with median ({de_med:.3f})")
        else:
            set_value(df, t, "debt_to_equity", de_med, f"missing in Yahoo: filled with median ({de_med:.3f})")

    # -------------------------------------------------------------------------
    # Sanity checks before saving
    # If any of these fail, the script stops instead of saving a broken file.
    # -------------------------------------------------------------------------
    left = df.isna().sum()
    assert left.sum() == 0, f"There are still NaNs:\n{left[left > 0]}"            # no gaps left
    assert df.shape == feats.shape and list(df.columns) == list(feats.columns)  # same shape and columns

    # -------------------------------------------------------------------------
    # Save the results
    # -------------------------------------------------------------------------
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "features_clean.csv")
    log = pd.DataFrame(changes)
    log.to_csv(OUT / "cleaning_log.csv", index=False)

    print(f"\nSaved {OUT / 'features_clean.csv'} ({df.shape[0]} rows x {df.shape[1]} columns, 0 NaNs)")
    print(f"Saved {OUT / 'cleaning_log.csv'} ({len(log)} changes)\n")

    # Quick summary: how many cells ended up changed in each variable.
    # We skip the 4 intermediate "ROE -> NaN" lines from step 3, because those cells
    # were filled again in step 4 and are already counted there.
    final = log[log["after"].notna()]
    print(final.groupby("variable").size().rename("cells changed").to_string())


if __name__ == "__main__":
    main()
