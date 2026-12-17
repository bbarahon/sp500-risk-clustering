"""
Builds the PA3 dataset — "Do markets know sectors? Unsupervised clustering
of S&P 500 stocks by risk behaviour".

How to run it:
    pip install -r requirements.txt
    python build_dataset.py   # careful with the Python version: check requirements.txt and make
                              # sure your editor/terminal is pointing at the right interpreter

This script only builds the dataset. It does NOT scale, remove outliers or cluster anything;
that comes later, in the analysis. See the README for the list of output files.
"""
# --- Imports -----------------------------------------------------------------
# Standard library first, then the data stack, then our own features.py
# (that's where each individual feature is calculated).
from __future__ import annotations
import hashlib
import json
import logging
import platform
import sys
import time
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from tqdm import tqdm
import features as F

# =============================================================================
# GLOBAL PARAMETERS
# Everything you might want to tweak lives here, so you don't have to dig
# through the code to change a date or a threshold.
# =============================================================================
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"  # where we get the list of companies
BENCHMARK = "SPY"                       # the ETF we use as "the market"
END_DATE = "2026-10-30"                 # last trading day of October 2026
WINDOW_START = "2023-10-31"             # main window: the last 3 years
WINDOW_END = END_DATE
HISTORY_START = "2023-09-01"            # we download a bit earlier so momentum and the first return can be computed
COMPUTE_SECONDARY = True                # also compute the 2020–2022 window? (optional, useful for comparisons)
SECONDARY_START = "2020-01-01"
SECONDARY_END = "2022-12-31"
SECONDARY_HISTORY_START = "2019-11-01"  # same idea: a bit of margin before the secondary window
DAYS_PER_YEAR = 252                     # trading days in a year, used to annualise
MIN_COVERAGE = 0.90                     # a stock needs a valid price on at least 90 % of the sessions
FFILL_LIMIT = 2                         # we fill at most 2 consecutive missing days with the previous price
BATCH_SIZE = 100                        # how many tickers we ask Yahoo for at once
MAX_RETRIES = 3                         # attempts before giving up on a download
BACKOFF_BASE = 2.0                      # wait 2, 4, 8 s between attempts (exponential backoff)
INFO_SLEEP = 0.4                        # short pause between .info calls so Yahoo doesn't block us

# Fundamental fields we read from yfinance's .info
INFO_FIELDS = [
    "marketCap", "trailingPE", "trailingEps", "priceToBook", "debtToEquity",
    "returnOnEquity", "dividendYield", "trailingAnnualDividendYield",
    "netIncomeToCommon", "bookValue", "currentPrice",
]
# A few well-known companies we use to double-check the units Yahoo returns
UNIT_CHECK_TICKERS = ["KO", "AAPL", "JPM"]
SEED = 23  # fixed seed so the results are reproducible
np.random.seed(SEED)

# =============================================================================
# PATHS
# Everything is relative to the folder this script lives in.
# data/raw/ holds the downloads (our cache) plus constituents, returns and metadata;
# data/raw datasets/ holds the feature tables; data/ itself only keeps the quality report.
# =============================================================================
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"                     # downloads cache + constituents, returns and metadata
DATASETS = DATA / "raw datasets"       # the feature tables (features.csv and friends)
PRICES_PQ = RAW / "prices.parquet"
VOLUME_PQ = RAW / "volume.parquet"
INFO_JSON = RAW / "info.json"
WIKI_CSV = RAW / "constituents_wikipedia.csv"
UNITS_JSON = RAW / "units_check.json"

# Logging setup: time | level | message. We silence yfinance because it's very noisy.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("build_dataset")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# Wikipedia sometimes rejects requests that don't look like they come from a browser,
# so we keep a regular browser User-Agent at hand just in case.
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
)


# =============================================================================
# 1. CONSTITUENTS
# Who is in the S&P 500 today, and which GICS sector each company belongs to.
# =============================================================================
def get_constituents() -> pd.DataFrame:
    # If we already downloaded the table before, just reuse it (keeps runs reproducible)
    if WIKI_CSV.exists():
        log.info("Constituents: using cache %s", WIKI_CSV.relative_to(ROOT))
        return pd.read_csv(WIKI_CSV)

    log.info("Constituents: downloading table from Wikipedia")
    try:
        table = pd.read_html(WIKI_URL)[0]
    except Exception as e:  # usually an HTTP 403 (Wikipedia blocking us)
        # Plan B: download the page ourselves pretending to be a browser, then parse it
        log.warning("direct read_html failed (%s); retrying with a User-Agent", e)
        resp = requests.get(WIKI_URL, headers={"User-Agent": BROWSER_UA}, timeout=30)
        resp.raise_for_status()
        table = pd.read_html(StringIO(resp.text))[0]

    # Keep only the columns we care about and give them friendlier names
    df = table[["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]].copy()
    df.columns = ["wiki_symbol", "name", "gics_sector", "gics_sub_industry"]
    # Yahoo writes "BRK-B" where Wikipedia writes "BRK.B", so we swap dots for dashes
    df["ticker"] = df["wiki_symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    df = df[["ticker", "wiki_symbol", "name", "gics_sector", "gics_sub_industry"]]
    df = df.drop_duplicates("ticker").reset_index(drop=True)
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(WIKI_CSV, index=False)  # save it so the next run doesn't need the internet
    return df


# =============================================================================
# 2. PRICES AND VOLUMES
# Daily adjusted closing prices and traded volume from Yahoo Finance.
# =============================================================================
def _download_batch(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Downloads one batch of tickers, retrying a few times if Yahoo fails."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # auto_adjust=True -> prices already adjusted for splits and dividends
            df = yf.download(
                tickers, start=start, end=end, auto_adjust=True,
                group_by="column", threads=True, progress=False,
            )
            if df is None or df.empty:
                raise RuntimeError("empty download")
            if isinstance(df.columns, pd.MultiIndex):
                # Several tickers: the columns come as (field, ticker)
                close, vol = df["Close"], df["Volume"]
            else:  # just one ticker: yfinance returns flat columns, so we rename them
                close = df[["Close"]].rename(columns={"Close": tickers[0]})
                vol = df[["Volume"]].rename(columns={"Volume": tickers[0]})
            return close, vol
        except Exception as e:
            # Wait a bit longer on every failed attempt before trying again
            wait = BACKOFF_BASE ** attempt
            log.warning("  batch failed (attempt %d/%d): %s — waiting %.0fs", attempt, MAX_RETRIES, e, wait)
            time.sleep(wait)
    # If every attempt failed we return empty tables; the caller retries ticker by ticker
    return pd.DataFrame(), pd.DataFrame()


def get_prices(tickers: list[str], start: str, end_inclusive: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns two tables (dates × tickers): prices and volume. Uses the cache if it's good enough."""
    all_t = list(dict.fromkeys(tickers + [BENCHMARK]))  # add SPY without duplicating anything

    # Is the cache usable? It has to start early enough and contain every ticker we need
    if PRICES_PQ.exists() and VOLUME_PQ.exists():
        prices = pd.read_parquet(PRICES_PQ)
        volume = pd.read_parquet(VOLUME_PQ)
        covers_start = prices.index.min() <= pd.Timestamp(start) + pd.Timedelta(days=7)
        covers_tickers = set(all_t).issubset(prices.columns)
        if covers_start and covers_tickers:
            log.info("Prices: using cache %s (%d dates × %d tickers)",
                     PRICES_PQ.relative_to(ROOT), *prices.shape)
            return prices, volume
        log.info("Prices: the cache doesn't cover the requested range/tickers; downloading again")

    # yfinance's "end" date is exclusive, so we add one day to include the last one
    end_excl = (pd.Timestamp(end_inclusive) + timedelta(days=1)).strftime("%Y-%m-%d")
    closes, vols = [], []
    # Split the list into batches so we don't ask Yahoo for 500 tickers in one go
    batches = [all_t[i:i + BATCH_SIZE] for i in range(0, len(all_t), BATCH_SIZE)]
    for i, b in enumerate(batches, 1):
        log.info("Prices: batch %d/%d (%d tickers)", i, len(batches), len(b))
        c, v = _download_batch(b, start, end_excl)
        closes.append(c)
        vols.append(v)

    # Stitch all the batches together side by side
    prices = pd.concat(closes, axis=1)
    volume = pd.concat(vols, axis=1)

    # Some tickers come back empty inside a batch; we give them a second chance one by one
    missing = [t for t in all_t if t not in prices.columns or prices[t].notna().sum() == 0]
    if missing:
        log.info("Prices: retrying %d tickers with no data, one at a time", len(missing))
        for t in missing:
            c, v = _download_batch([t], start, end_excl)
            if not c.empty and t in c.columns and c[t].notna().any():
                prices = prices.drop(columns=t, errors="ignore").join(c[[t]], how="outer")
                volume = volume.drop(columns=t, errors="ignore").join(v[[t]], how="outer")

    # Tidy up: no duplicated columns, dates in order, no time zones, everything as float
    prices = prices.loc[:, ~prices.columns.duplicated()].sort_index()
    volume = volume.loc[:, ~volume.columns.duplicated()].sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    volume.index = pd.to_datetime(volume.index).tz_localize(None)
    prices.columns.name = volume.columns.name = None
    prices = prices.astype("float64")
    volume = volume.astype("float64")

    # Save to the cache for future runs
    RAW.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(PRICES_PQ)
    volume.to_parquet(VOLUME_PQ)
    log.info("Prices: saved %d dates × %d tickers", *prices.shape)
    return prices, volume


# =============================================================================
# 3. FUNDAMENTALS
# Balance-sheet style data (market cap, P/E, debt, ROE, dividends…) from .info.
# Note: this is a snapshot of TODAY, not historical data.
# =============================================================================
def _json_safe(d: dict) -> dict:
    """Cleans up the .info dictionary so it can be saved as JSON without errors."""
    out = {}
    for k, v in d.items():
        if isinstance(v, float) and not np.isfinite(v):
            out[k] = None                     # NaN / inf aren't valid JSON -> None
        elif isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v                        # simple types are fine as they are
        elif isinstance(v, (list, dict)):
            out[k] = json.loads(json.dumps(v, default=str))  # nested structures: force everything to text
        else:
            out[k] = str(v)                   # anything else, as text
    return out


def get_info(tickers: list[str]) -> dict[str, dict]:
    """Downloads .info for every ticker, reusing (and growing) the JSON cache."""
    cache: dict[str, dict] = {}
    if INFO_JSON.exists():
        cache = json.loads(INFO_JSON.read_text(encoding="utf-8"))
    # Only download what's missing or what failed last time
    todo = [t for t in tickers if t not in cache or cache[t].get("_error")]
    if not todo:
        log.info("Fundamentals: using cache %s (%d tickers)", INFO_JSON.relative_to(ROOT), len(cache))
        return cache

    log.info("Fundamentals: downloading .info for %d tickers", len(todo))
    for n, t in enumerate(tqdm(todo, desc=".info", unit="tk"), 1):
        info, err = None, None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                info = yf.Ticker(t).info
                if not info or len(info) < 5:  # a nearly empty answer is as good as a failure
                    raise RuntimeError("empty response")
                break
            except Exception as e:
                err = str(e)
                info = None
                time.sleep(BACKOFF_BASE ** attempt)
        # Store either the data or the error, plus when we fetched it
        cache[t] = _json_safe(info) if info else {"_error": err or "unknown"}
        cache[t]["_fetched_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        # Save progress every 25 tickers, so a crash halfway through doesn't lose everything
        if n % 25 == 0:
            INFO_JSON.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        time.sleep(INFO_SLEEP)
    INFO_JSON.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    n_err = sum(1 for t in tickers if cache.get(t, {}).get("_error"))
    log.info("Fundamentals: %d OK, %d with errors", len(tickers) - n_err, n_err)
    return cache


def check_units(info: dict[str, dict]) -> dict:
    """Works out the scale of dividendYield and debtToEquity and keeps the evidence.

    Yahoo sometimes returns these as percentages (2.18) and sometimes as fractions (0.0218).
    Instead of assuming, we compare them against a reference we trust and decide from the data.
    """
    if UNITS_JSON.exists():
        log.info("Units: using cache %s", UNITS_JSON.relative_to(ROOT))
        return json.loads(UNITS_JSON.read_text(encoding="utf-8"))

    res: dict = {"examples": {}}

    # --- dividendYield: compare it with trailingAnnualDividendYield (always a fraction).
    # If the typical ratio between the two is ~100, dividendYield is coming in percent.
    ratios = []
    for t, d in info.items():
        dy, tdy = F._num(d, "dividendYield"), F._num(d, "trailingAnnualDividendYield")
        if dy > 0 and tdy > 0:
            ratios.append(dy / tdy)
    med = float(np.median(ratios)) if ratios else float("nan")
    dy_scale = 100.0 if (np.isnan(med) or med > 10) else 1.0
    res["dividendYield_vs_trailing_median_ratio"] = med
    res["dividendYield_n_compared"] = len(ratios)
    res["dy_scale"] = dy_scale

    # --- debtToEquity: compare it with the balance sheet (Total Debt / Stockholders Equity).
    # We only do this for a few known tickers, because each one needs an extra request.
    de_ratios = []
    for t in UNIT_CHECK_TICKERS:
        d = info.get(t, {})
        ex = {f: d.get(f) for f in ["dividendYield", "trailingAnnualDividendYield", "debtToEquity", "bookValue"]}
        try:
            bs = yf.Ticker(t).balance_sheet
            col = bs.columns[0]  # the most recent balance sheet
            debt = bs.loc["Total Debt", col] if "Total Debt" in bs.index else np.nan
            # Equity can appear under different names depending on the company; take the first one found
            eq_row = next((r for r in ["Stockholders Equity", "Common Stock Equity",
                                       "Total Equity Gross Minority Interest"] if r in bs.index), None)
            eq = bs.loc[eq_row, col] if eq_row else np.nan
            bs_de = float(debt / eq) if eq and np.isfinite(debt) and np.isfinite(eq) else np.nan
            ex["balance_sheet_date"] = str(pd.Timestamp(col).date())
            ex["balance_sheet_total_debt"] = float(debt) if np.isfinite(debt) else None
            ex["balance_sheet_equity"] = float(eq) if np.isfinite(eq) else None
            ex["balance_sheet_debt_to_equity"] = bs_de
            info_de = F._num(d, "debtToEquity")
            if np.isfinite(bs_de) and bs_de > 0 and info_de > 0:
                ex["ratio_info_vs_balance"] = info_de / bs_de
                de_ratios.append(info_de / bs_de)
        except Exception as e:
            ex["balance_sheet_error"] = str(e)  # if it fails we note it down, but keep going
        res["examples"][t] = ex
        time.sleep(INFO_SLEEP)

    # Same rule as before: a ratio around 100 means "percent", so we'll divide by 100
    de_med = float(np.median(de_ratios)) if de_ratios else float("nan")
    de_scale = 100.0 if (np.isnan(de_med) or de_med > 10) else 1.0
    res["debtToEquity_vs_balance_median_ratio"] = de_med
    res["de_scale"] = de_scale
    res["yfinance_version"] = yf.__version__
    UNITS_JSON.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    log.info("Units: dividendYield /%g, debtToEquity /%g", dy_scale, de_scale)
    return res


# =============================================================================
# 4. PREPROCESSING AND FILTERS
# =============================================================================
def prepare(prices: pd.DataFrame, volume: pd.DataFrame):
    """Aligns everything to SPY's trading days, forward-fills small gaps (<= 2 days) and computes returns."""
    cal = prices[BENCHMARK].dropna().index   # SPY's trading days are our calendar
    raw = prices.reindex(cal)
    vol = volume.reindex(cal)
    filled = raw.ffill(limit=FFILL_LIMIT)    # fill short gaps with the last known price
    rets = filled.pct_change(fill_method=None)  # simple daily returns: P_t / P_{t-1} - 1
    rets = rets.mask(raw.isna())  # if there was no real price that day, the return is NaN (we don't make it up)
    return raw, filled, vol, rets


def coverage_filter(raw: pd.DataFrame, tickers: list[str], start: str, end: str):
    """Keeps only the stocks with enough price history inside the window."""
    win = raw.loc[start:end]
    n = len(win)  # number of sessions in the window
    kept, excluded = [], {}
    for t in tickers:
        if t not in win.columns or win[t].notna().sum() == 0:
            excluded[t] = "no price data on Yahoo Finance"
            continue
        cov = win[t].notna().sum() / n  # share of sessions with a valid price
        if cov < MIN_COVERAGE:
            # Usually a company that went public (or joined) recently; we note its first valid price
            first = win[t].first_valid_index()
            excluded[t] = (f"coverage {cov:.1%} < {MIN_COVERAGE:.0%} "
                           f"(first valid price {first.date() if first is not None else 'n/a'})")
        else:
            kept.append(t)
    return kept, excluded, n


def compute_price_block(tickers, filled, vol, rets, start, end) -> pd.DataFrame:
    """Computes the price/volume features (one row per ticker) for a given window."""
    P_w, V_w, R_w = filled.loc[start:end], vol.loc[start:end], rets.loc[start:end]
    m = R_w[BENCHMARK]  # market returns, needed for beta, correlation, etc.
    rows = {}
    for t in tqdm(tickers, desc=f"price {start[:4]}-{end[:4]}", unit="tk"):
        rows[t] = F.price_features(R_w[t], m, P_w[t], V_w[t])
    return pd.DataFrame.from_dict(rows, orient="index")


# =============================================================================
# 5. REPORT
# Writes data_quality_report.md so we can review the dataset at a glance.
# =============================================================================
def md_table(df: pd.DataFrame, floatfmt: str = "{:.4g}", index: bool = True) -> str:
    """Turns a DataFrame into a Markdown table (without needing the 'tabulate' package)."""
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)] if index else []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("NaN" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path, *, n_initial, excluded, feats, spy, units, constituents,
                 n_sessions, sec_info, info_errors, features_sha) -> None:
    L = []  # we collect the report line by line and write it at the end
    L.append("# Dataset quality report — PA3\n")
    L.append(f"_Automatically generated by `build_dataset.py` on "
             f"{datetime.now().strftime('%Y-%m-%d %H:%M')} — yfinance {yf.__version__}._\n")
    L.append(f"Main window: **{WINDOW_START} → {WINDOW_END}** ({n_sessions} {BENCHMARK} sessions).\n")

    # 1. How many stocks we started with, how many we dropped and why
    L.append("## 1. Universe and filters\n")
    L.append(f"- Initial tickers (Wikipedia): **{n_initial}**")
    L.append(f"- Excluded tickers: **{len(excluded)}**")
    L.append(f"- Final tickers in `features.csv`: **{len(feats)}**")
    L.append(f"- Tickers with errors when downloading `.info`: {len(info_errors)}"
             + (f" ({', '.join(info_errors)})" if info_errors else "") + "\n")
    if excluded:
        L.append(md_table(pd.DataFrame({"reason": excluded}).rename_axis("ticker")))
    L.append("")

    # 2. Basic statistics for each feature (mean, std, quartiles…)
    L.append("## 2. Descriptive statistics\n")
    desc = feats.describe().T
    L.append(md_table(desc.rename_axis("variable")))
    L.append("")

    # 3. How much data is missing, per feature and per ticker
    L.append("## 3. Missing values\n")
    miss = (feats.isna().mean() * 100).to_frame("% missing")
    miss["n missing"] = feats.isna().sum()
    miss["> 15 %"] = np.where(miss["% missing"] > 15, "⚠️ YES", "no")  # 15 % is our red line
    L.append(md_table(miss.rename_axis("variable"), floatfmt="{:.2f}"))
    L.append("")
    nmiss = feats.isna().sum(axis=1)
    many = nmiss[nmiss > 2].sort_values(ascending=False)
    L.append(f"Tickers with more than 2 missing values: **{len(many)}**\n")
    if len(many):
        tab = pd.DataFrame({
            "n missing": many,
            "variables": [", ".join(feats.columns[feats.loc[t].isna()]) for t in many.index],
        }).rename_axis("ticker")
        L.append(md_table(tab))
    L.append("")

    # 4. Which features are almost duplicates of each other (highly correlated)
    L.append("## 4. Top 10 pairs by |correlation| (Pearson)\n")
    c = feats.corr()
    iu = np.triu_indices_from(c, k=1)  # upper triangle only, so each pair appears once
    pairs = pd.DataFrame({
        "var_1": c.index[iu[0]], "var_2": c.columns[iu[1]], "corr": c.values[iu],
    })
    pairs["abs"] = pairs["corr"].abs()
    top = pairs.sort_values("abs", ascending=False).head(10).drop(columns="abs").reset_index(drop=True)
    top.index = top.index + 1
    L.append(md_table(top.rename_axis("#"), floatfmt="{:.4f}"))
    L.append("")

    # 5. Sanity check: SPY against itself must give beta = 1, corr = 1 and zero idiosyncratic risk.
    #    If it doesn't, something is wrong in the formulas.
    L.append("## 5. Sanity check with SPY\n")
    L.append(md_table(spy.to_frame("SPY").rename_axis("variable"), floatfmt="{:.6g}"))
    ok_b = abs(spy["beta"] - 1) < 1e-6
    ok_c = abs(spy["corr_mkt"] - 1) < 1e-6
    ok_i = abs(spy["idio_vol"]) < 1e-6
    L.append("")
    L.append(f"- beta ≈ 1: **{'OK' if ok_b else 'FAIL'}** ({spy['beta']:.10f})")
    L.append(f"- corr_mkt ≈ 1: **{'OK' if ok_c else 'FAIL'}** ({spy['corr_mkt']:.10f})")
    L.append(f"- idio_vol ≈ 0: **{'OK' if ok_i else 'FAIL'}** ({spy['idio_vol']:.3e})")
    L.append(f"- SPY absent from `features.csv`: **{'OK' if BENCHMARK not in feats.index else 'FAIL'}**\n")

    # 6. Evidence for the percent-vs-fraction decision made in check_units()
    L.append("## 6. Units check (`dividendYield`, `debtToEquity`)\n")
    L.append(f"- `dividendYield` vs `trailingAnnualDividendYield` (fraction): median ratio = "
             f"**{units['dividendYield_vs_trailing_median_ratio']:.3f}** over "
             f"{units['dividendYield_n_compared']} companies → `dividendYield` comes as a "
             f"{'**percentage**' if units['dy_scale'] == 100 else '**fraction**'}; divided by "
             f"{units['dy_scale']:g}.")
    L.append(f"- `debtToEquity` vs balance sheet (`Total Debt / Stockholders Equity`): median ratio = "
             f"**{units['debtToEquity_vs_balance_median_ratio']:.3f}** → comes as a "
             f"{'**percentage**' if units['de_scale'] == 100 else '**fraction**'}; divided by "
             f"{units['de_scale']:g}.\n")
    # Small table with the raw vs final values for the check tickers (KO, AAPL, JPM)
    ex_rows = {}
    for t, ex in units["examples"].items():
        ex_rows[t] = {
            "dividendYield (raw)": ex.get("dividendYield"),
            "trailingAnnualDivYield (raw)": ex.get("trailingAnnualDividendYield"),
            "dividend_yield (final)": feats.loc[t, "dividend_yield"] if t in feats.index else np.nan,
            "debtToEquity (raw)": ex.get("debtToEquity"),
            "D/E balance": ex.get("balance_sheet_debt_to_equity"),
            "debt_to_equity (final)": feats.loc[t, "debt_to_equity"] if t in feats.index else np.nan,
        }
    exdf = pd.DataFrame.from_dict(ex_rows, orient="index").astype("float64")
    L.append(md_table(exdf.rename_axis("ticker"), floatfmt="{:.4g}"))
    L.append("\nNote: for banks (e.g. JPM) debt includes the funding of their banking activity, so "
             "the ratio is not comparable with other sectors.\n")

    # 7. How many stocks per sector. Just for context: sectors are NOT used as features.
    L.append("## 7. Stocks per GICS sector (for information only)\n")
    sec = constituents.set_index("ticker").loc[feats.index, "gics_sector"].value_counts().to_frame("n")
    L.append(md_table(sec.rename_axis("gics_sector"), floatfmt="{:.0f}"))
    L.append("")

    # 8. Checklist of the acceptance criteria from the spec: ticked = passed
    L.append("## 8. Acceptance criteria\n")
    vol_in = feats["vol_ann"].between(0.12, 0.80).mean()
    beta_in = feats["beta"].between(-0.5, 3).mean()
    mdd_in = feats["max_drawdown"].between(0, 1).mean()
    max_miss = feats.isna().mean().max()
    num_cols = feats.select_dtypes("number").shape[1]
    checks = [
        (f"≥ 450 rows ({len(feats)})", len(feats) >= 450),
        (f"22 numeric columns ({num_cols})", num_cols == 22 and feats.shape[1] == 22),
        (f"No variable with > 15 % missing (max {max_miss:.1%})", max_miss <= 0.15),
        (f"vol_ann in [0.12, 0.80]: {vol_in:.1%} of stocks", vol_in >= 0.9),
        (f"beta in [−0.5, 3]: {beta_in:.1%}", beta_in >= 0.99),
        (f"max_drawdown in [0, 1]: {mdd_in:.1%}", mdd_in == 1.0),
        ("SPY check passed", ok_b and ok_c and ok_i),
        ("No sector / class variables in features.csv", True),
    ]
    for txt, ok in checks:
        L.append(f"- [{'x' if ok else ' '}] {txt}")
    L.append(f"\nSHA-256 of `features.csv`: `{features_sha}` (must match across runs that use the cache).\n")

    # 9. Short summary of the optional 2020–2022 window
    if sec_info:
        L.append("## 9. Secondary window (optional)\n")
        L.append(f"- Window: {SECONDARY_START} → {SECONDARY_END} ({sec_info['n_sessions']} sessions)")
        L.append(f"- Tickers with enough coverage: {sec_info['n_kept']} of {len(feats)}")
        L.append(f"- Excluded in the secondary window: {len(sec_info['excluded'])} "
                 "(see `metadata.json`)")
        L.append("- Variables: price/volume only (16); fundamentals are not historical.\n")

    Path(path).write_text("\n".join(L), encoding="utf-8")


# =============================================================================
# MAIN
# The whole pipeline, step by step: universe -> prices -> filters ->
# fundamentals -> features -> output files -> report.
# =============================================================================
def main() -> None:
    t0 = time.time()
    DATA.mkdir(exist_ok=True)
    DATASETS.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)

    # 1. Universe: today's S&P 500 list
    cons = get_constituents()
    tickers = cons["ticker"].tolist()
    log.info("Universe: %d tickers", len(tickers))

    # 2. Prices: if we want the secondary window too, start the download early enough for both
    dl_start = min(HISTORY_START, SECONDARY_HISTORY_START) if COMPUTE_SECONDARY else HISTORY_START
    prices, volume = get_prices(tickers, dl_start, END_DATE)
    if BENCHMARK not in prices.columns:
        # Without SPY we can't compute beta or anything market-related, so there's no point going on
        sys.exit(f"ERROR: could not download the benchmark {BENCHMARK}")
    prices = prices.loc[:END_DATE]   # cut off anything after the end date
    volume = volume.loc[:END_DATE]

    raw, filled, vol, rets = prepare(prices, volume)

    # 3. Coverage filter (main window): drop stocks without enough history
    kept, excluded, n_sessions = coverage_filter(raw, tickers, WINDOW_START, WINDOW_END)
    log.info("Coverage: %d sessions in window; %d tickers OK, %d excluded",
             n_sessions, len(kept), len(excluded))

    # 4. Fundamentals, only for the stocks that survived the filter
    info = get_info(kept)
    units = check_units({t: info.get(t, {}) for t in kept})
    info_errors = [t for t in kept if info.get(t, {}).get("_error")]

    # 5. Features: the price block + the fundamentals block, joined into one table
    pf = compute_price_block(kept, filled, vol, rets, WINDOW_START, WINDOW_END)
    ff = pd.DataFrame.from_dict(
        {t: F.fundamental_features(info.get(t, {}), units["dy_scale"], units["de_scale"]) for t in kept},
        orient="index",
    )
    feats = pf.join(ff)[F.ALL_FEATURES].astype("float64")  # fixed column order, all float
    feats.index.name = "ticker"

    # SPY: sanity check (computed on its own; it does NOT go into features.csv)
    spy_row = compute_price_block([BENCHMARK], filled, vol, rets, WINDOW_START, WINDOW_END).iloc[0]

    # 6. Outputs
    # features.csv is the main deliverable; its hash lets us check that reruns give the same file
    feats.to_csv(DATASETS / "features.csv", float_format=None)
    features_sha = hashlib.sha256((DATASETS / "features.csv").read_bytes()).hexdigest()

    # Daily returns of the main window (handy later for correlation-based distances)
    R_main = rets.loc[WINDOW_START:WINDOW_END, kept].astype("float64")
    R_main.index.name = "date"
    R_main.to_parquet(RAW / "returns.parquet")

    # Name and sector of each ticker, kept apart so they don't sneak into the clustering
    cons_out = (cons.set_index("ticker").loc[kept, ["name", "gics_sector", "gics_sub_industry"]]
                .reset_index())
    cons_out.to_csv(RAW / "constituents.csv", index=False)

    # Raw fundamentals (the 11 fields we read), so how to clean them is left up to the user
    fund_raw = pd.DataFrame.from_dict(
        {t: {f: F._num(info.get(t, {}), f) for f in INFO_FIELDS} for t in kept}, orient="index"
    ).astype("float64")
    fund_raw.index.name = "ticker"
    fund_raw.to_csv(DATASETS / "fundamentals_raw.csv")

    # Secondary window (2020–2022): price/volume features only, since fundamentals aren't historical
    sec_info = None
    if COMPUTE_SECONDARY:
        sec_kept, sec_excl, sec_n = coverage_filter(raw, kept, SECONDARY_START, SECONDARY_END)
        sf = compute_price_block(sec_kept, filled, vol, rets, SECONDARY_START, SECONDARY_END)
        sf = sf[[c for c in F.ALL_FEATURES if c in F.PRICE_FEATURES]].astype("float64")
        sf.index.name = "ticker"
        sf.to_csv(DATASETS / "features_2020_2022.csv")
        sec_info = {"n_sessions": sec_n, "n_kept": len(sec_kept), "excluded": sec_excl}
        log.info("Secondary window: %d tickers, %d excluded", len(sec_kept), len(sec_excl))

    # Metadata: everything needed to know how (and with what) this dataset was built
    meta = {
        "title": "Do Markets Know Sectors? Unsupervised Clustering of S&P 500 Stocks by Risk Behaviour",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parameters": {
            "universe_source": WIKI_URL, "benchmark": BENCHMARK, "end_date": END_DATE,
            "window_start": WINDOW_START, "window_end": WINDOW_END,
            "history_start": HISTORY_START, "download_start": dl_start,
            "secondary_window": [SECONDARY_START, SECONDARY_END] if COMPUTE_SECONDARY else None,
            "days_per_year": DAYS_PER_YEAR, "min_coverage": MIN_COVERAGE, "ffill_limit": FFILL_LIMIT,
            "prices": "adjusted close (auto_adjust=True)", "returns": "simple, P_t/P_{t-1}-1",
            "batch_size": BATCH_SIZE, "max_retries": MAX_RETRIES, "seed": SEED,
        },
        "window_first_session": str(R_main.index.min().date()),
        "window_last_session": str(R_main.index.max().date()),
        "n_sessions_main_window": int(n_sessions),
        "n_tickers_initial": len(tickers),
        "n_tickers_final": len(kept),
        "excluded": excluded,
        "info_errors": info_errors,
        "units": {"dividendYield_divisor": units["dy_scale"], "debtToEquity_divisor": units["de_scale"]},
        "features": F.ALL_FEATURES,
        "secondary_window": (
            {"n_sessions": sec_info["n_sessions"], "n_tickers": sec_info["n_kept"],
             "excluded": sec_info["excluded"],
             "features": [c for c in F.ALL_FEATURES if c in F.PRICE_FEATURES]} if sec_info else None),
        "features_csv_sha256": features_sha,
        # Library versions: if the numbers change someday, this is the first place to look
        "versions": {
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "scipy": __import__("scipy").__version__, "yfinance": yf.__version__,
        },
        # Known weaknesses of the dataset, written down honestly
        "limitations": [
            "Survivorship bias: only companies that are in the index today are included.",
            "Time mismatch: fundamentals (.info) are a snapshot taken on the download date, "
            "not historical, while prices cover a 3-year window.",
            "Banks and insurers: debt_to_equity is not comparable with other sectors and may be missing.",
            "yfinance data quality: fundamentals may have missing or inconsistent values; "
            "they are left as NaN and reported.",
            "ffill(limit=2): in gaps longer than 2 days the first 2 are filled and the rest stay NaN; "
            "returns on days without a real price are NaN.",
            "No outliers have been removed and no winsorizing has been applied.",
        ],
        # When the fundamentals were downloaded (earliest and latest)
        "info_fetched_utc_range": [
            min((info[t].get("_fetched_utc", "") for t in kept), default=None),
            max((info[t].get("_fetched_utc", "") for t in kept), default=None),
        ],
    }
    (RAW / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                                        encoding="utf-8")

    # And finally, the quality report
    write_report(DATA / "data_quality_report.md", n_initial=len(tickers), excluded=excluded,
                 feats=feats, spy=spy_row, units=units, constituents=cons,
                 n_sessions=n_sessions, sec_info=sec_info, info_errors=info_errors,
                 features_sha=features_sha)

    log.info("Done in %.0fs — features.csv: %d rows × %d variables (sha256 %s…)",
             time.time() - t0, *feats.shape, features_sha[:12])


if __name__ == "__main__":
    main()
