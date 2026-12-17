"""
features.py — how each of the 22 features is calculated (one function per feature).
Part of the Practical Application 3 dataset, by Borja Barahona Gómez.

What the functions receive:
    r: pd.Series of simple daily returns of one stock (may contain NaN)
    m: pd.Series of simple daily returns of SPY, the market (same dates as r)
    P: pd.Series of adjusted prices (small gaps of up to 2 days already forward-filled)
    V: pd.Series of traded volume, in number of shares
    info: dict with the raw yfinance .info response for the company

Every function is "NaN-aware": days without data are simply ignored.
The features are grouped in five blocks, A to E, and that's also the order of the final columns.
"""
# Imports
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy import stats
DAYS_PER_YEAR = 252  # trading days in a year (52 weeks x 5 days, minus ~8 holidays)


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def _clean(r: pd.Series) -> np.ndarray:  # small helper: a return series -> plain array
    return r.dropna().to_numpy(dtype="float64")  # drops the NaN days and converts to a float array


def _paired(r: pd.Series, m: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    df = pd.concat([r, m], axis=1).dropna()  # put stock and market side by side, keep only days where both exist
    return df.iloc[:, 0].to_numpy(dtype="float64"), df.iloc[:, 1].to_numpy(dtype="float64")  # two aligned arrays


def _num(info: dict, key: str) -> float:
    """Returns info[key] as a float, or NaN if it's missing, not numeric or not finite."""
    v = info.get(key) if info else None
    if v is None or isinstance(v, bool):
        return np.nan
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if math.isfinite(v) else np.nan


# ----------------------------------------------------------------------------
# Block A — Total risk: how much the price moves, and how badly it can fall
# ----------------------------------------------------------------------------
def vol_ann(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) < 2:
        return np.nan
    return float(np.std(x, ddof=1) * np.sqrt(DAYS_PER_YEAR))  # annualised volatility: daily std x sqrt(252)


def downside_dev(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) == 0:
        return np.nan
    return float(np.sqrt(np.mean(np.minimum(x, 0.0) ** 2)) * np.sqrt(DAYS_PER_YEAR))  # like volatility, but only counting the down days


def max_drawdown(P: pd.Series) -> float:
    p = P.dropna()
    if len(p) == 0:
        return np.nan
    dd = p / p.cummax() - 1.0  # cummax = highest price reached so far, so dd is the fall from that peak on every day
    return float(abs(dd.min()))  # the worst of those falls, as a positive number


def var_95(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) == 0:
        return np.nan
    return float(-np.quantile(x, 0.05))  # 95 % Value at Risk: the loss on a "bad day" (5 % quantile)


def es_95(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) == 0:
        return np.nan
    q = np.quantile(x, 0.05)
    return float(-np.mean(x[x <= q]))  # 95 % Expected Shortfall: the average loss on the worst 5 % of days


# ----------------------------------------------------------------------------
# Block B — Shape of the return distribution
# ----------------------------------------------------------------------------
def skewness(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) < 3:
        return np.nan
    return float(stats.skew(x, bias=False))  # > 0: more big up-days than big down-days


def excess_kurtosis(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) < 4:
        return np.nan
    return float(stats.kurtosis(x, fisher=True, bias=False))  # > 0: more extreme days than a normal distribution


# ----------------------------------------------------------------------------
# Block C — Relationship with the market (SPY)
# ----------------------------------------------------------------------------
def beta(r: pd.Series, m: pd.Series) -> float:
    x, y = _paired(r, m)
    if len(x) < 3:
        return np.nan
    return float(np.cov(x, y, ddof=1)[0, 1] / np.var(y, ddof=1))  # how much the stock moves per 1 % move of the market


def downside_beta(r: pd.Series, m: pd.Series) -> float:
    x, y = _paired(r, m)
    mask = y < 0  # same as beta, but only on the days the market fell
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return np.nan
    return float(np.cov(x, y, ddof=1)[0, 1] / np.var(y, ddof=1))


def corr_mkt(r: pd.Series, m: pd.Series) -> float:
    x, y = _paired(r, m)
    if len(x) < 3:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])  # how tightly the stock follows the market


def idio_vol(r: pd.Series, m: pd.Series) -> float:
    x, y = _paired(r, m)
    if len(x) < 4:
        return np.nan
    X = np.column_stack([np.ones_like(y), y])  # regression of the stock on the market: r = alpha + beta * m + residual
    coef, *_ = np.linalg.lstsq(X, x, rcond=None)
    resid = x - X @ coef  # matrix product: what the market does NOT explain
    return float(np.std(resid, ddof=2) * np.sqrt(DAYS_PER_YEAR))  # annualised volatility of that leftover part


# ----------------------------------------------------------------------------
# Block D — Recent dynamics and returns
# ----------------------------------------------------------------------------
def _ratio_lag(P: pd.Series, lag_recent: int, lag_old: int) -> float:
    """P[T - lag_recent] / P[T - lag_old] - 1, where T is the last day of the window."""
    n = len(P)
    if n < lag_old + 1:
        return np.nan
    p_recent = P.iloc[n - 1 - lag_recent]
    p_old = P.iloc[n - 1 - lag_old]
    if pd.isna(p_recent) or pd.isna(p_old) or p_old <= 0:
        return np.nan
    return float(p_recent / p_old - 1.0)


def mom_12_1(P: pd.Series) -> float:
    return _ratio_lag(P, 21, 252)  # 12-month momentum, skipping the last month (the usual "12-1" definition)


def mom_6_1(P: pd.Series) -> float:
    return _ratio_lag(P, 21, 126)  # 6-month momentum, skipping the last month


def ret_1m(P: pd.Series) -> float:
    return _ratio_lag(P, 0, 21)  # return over the last month (~21 trading days)


def autocorr_1(r: pd.Series) -> float:
    if r.dropna().shape[0] < 3:
        return np.nan
    return float(r.autocorr(lag=1))  # does today's return tend to follow (> 0) or reverse (< 0) yesterday's?


# ----------------------------------------------------------------------------
# Block E — Size, liquidity and fundamentals
# ----------------------------------------------------------------------------
def log_mcap(info: dict) -> float:
    mc = _num(info, "marketCap")
    return float(np.log(mc)) if mc > 0 else np.nan  # company size, in logs because market caps span several orders of magnitude


def amihud_illiq(r: pd.Series, P: pd.Series, V: pd.Series, window: int = DAYS_PER_YEAR) -> float:
    """Amihud illiquidity: ln( mean over the last `window` days of |r_t| / (P_t * V_t), times 1e9 ).

    In words: how much the price moves per dollar traded. High = illiquid.
    Days without a return, a price or a positive volume are ignored.
    """
    df = pd.concat([r.rename("r"), P.rename("P"), V.rename("V")], axis=1).iloc[-window:]
    dv = df["P"] * df["V"]  # dollar volume traded each day
    ok = df["r"].notna() & dv.notna() & (dv > 0)
    if ok.sum() == 0:
        return np.nan
    val = (df.loc[ok, "r"].abs() / dv[ok]).mean() * 1e9
    return float(np.log(val)) if val > 0 else np.nan


def earnings_yield(info: dict) -> float:
    # Profit relative to price (the inverse of the P/E). First choice: net income / market cap;
    # if that's missing, fall back to EPS / price, which is the same idea per share.
    ni, mc = _num(info, "netIncomeToCommon"), _num(info, "marketCap")
    if not np.isnan(ni) and mc > 0:
        return float(ni / mc)
    eps, px = _num(info, "trailingEps"), _num(info, "currentPrice")
    if not np.isnan(eps) and px > 0:
        return float(eps / px)
    return np.nan


def book_to_market(info: dict) -> float:
    pb = _num(info, "priceToBook")
    return float(1.0 / pb) if pb > 0 else np.nan  # book value relative to market value (the inverse of price-to-book)


def debt_to_equity(info: dict, de_scale: float = 100.0) -> float:
    """yfinance's debtToEquity (which comes in %) turned into a plain ratio.

    NaN if it's missing or negative, or if the company's book value is <= 0
    (with negative equity the ratio stops making sense).
    """
    de = _num(info, "debtToEquity")
    bv = _num(info, "bookValue")
    if np.isnan(de) or de < 0:
        return np.nan
    if not np.isnan(bv) and bv <= 0:
        return np.nan
    return float(de / de_scale)


def roe(info: dict) -> float:
    return _num(info, "returnOnEquity")  # return on equity, as yfinance gives it (already a fraction)


def dividend_yield(info: dict, dy_scale: float = 100.0) -> float:
    """Dividend yield, as a fraction.

    First choice: dividendYield (rescaled with dy_scale); if missing, trailingAnnualDividendYield.
    0 if the company doesn't pay dividends; NaN only if .info gave no valid answer at all.
    """
    if not info or info.get("_error"):
        return np.nan
    dy = _num(info, "dividendYield")
    if not np.isnan(dy):
        return float(dy / dy_scale)
    tdy = _num(info, "trailingAnnualDividendYield")
    if not np.isnan(tdy):
        return float(tdy)
    return 0.0


# ----------------------------------------------------------------------------
# Putting it all together
# ----------------------------------------------------------------------------
PRICE_FEATURES = [
    "vol_ann", "downside_dev", "max_drawdown", "var_95", "es_95",
    "skewness", "excess_kurtosis",
    "beta", "downside_beta", "corr_mkt", "idio_vol",
    "mom_12_1", "mom_6_1", "ret_1m", "autocorr_1",
    "amihud_illiq",
]
FUNDAMENTAL_FEATURES = [
    "log_mcap", "earnings_yield", "book_to_market", "debt_to_equity", "roe", "dividend_yield",
]
# Final order of the columns in features.csv (blocks A–E)
ALL_FEATURES = [
    "vol_ann", "downside_dev", "max_drawdown", "var_95", "es_95",
    "skewness", "excess_kurtosis",
    "beta", "downside_beta", "corr_mkt", "idio_vol",
    "mom_12_1", "mom_6_1", "ret_1m", "autocorr_1",
    "log_mcap", "amihud_illiq", "earnings_yield", "book_to_market",
    "debt_to_equity", "roe", "dividend_yield",
]


def price_features(r: pd.Series, m: pd.Series, P: pd.Series, V: pd.Series) -> dict[str, float]:
    """All 16 features that come from prices and volume, for one stock."""
    return {
        "vol_ann": vol_ann(r),
        "downside_dev": downside_dev(r),
        "max_drawdown": max_drawdown(P),
        "var_95": var_95(r),
        "es_95": es_95(r),
        "skewness": skewness(r),
        "excess_kurtosis": excess_kurtosis(r),
        "beta": beta(r, m),
        "downside_beta": downside_beta(r, m),
        "corr_mkt": corr_mkt(r, m),
        "idio_vol": idio_vol(r, m),
        "mom_12_1": mom_12_1(P),
        "mom_6_1": mom_6_1(P),
        "ret_1m": ret_1m(P),
        "autocorr_1": autocorr_1(r),
        "amihud_illiq": amihud_illiq(r, P, V),
    }


def fundamental_features(info: dict, dy_scale: float, de_scale: float) -> dict[str, float]:
    """All 6 features that come from the company's fundamentals (.info), for one stock."""
    return {
        "log_mcap": log_mcap(info),
        "earnings_yield": earnings_yield(info),
        "book_to_market": book_to_market(info),
        "debt_to_equity": debt_to_equity(info, de_scale),
        "roe": roe(info),
        "dividend_yield": dividend_yield(info, dy_scale),
    }
