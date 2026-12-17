"""
Variable calculation (one function per each variable) for the dataset of the Practical Application 3 of Borja Barahona Gómez.

Assumptions:
    r: pd. simple daily rentability series per action (could contain NaN)
    m: pd. simple daily rentability series of SPY (same index as r)
    p: pdf. adjusted prices series (ffill<=2 days now applied)
    V: pdf. volume in actions series
    info: dictionary with the raw response of yfinance.info

All functions are "NaN-aware": they ignore the days without data.
"""
#We import here all the functions needed
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy import stats
DAYS_PER_YEAR = 252 #52*5-6, as an estimation


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def _clean(r: pd.Series) -> np.ndarray: #auxiliary function. Expects an r variable which is stated above, and goes to an array
    return r.dropna().to_numpy(dtype="float64") #copies r and deletes NaN and missing values. Converted into array.


def _paired(r: pd.Series, m: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    df = pd.concat([r, m], axis=1).dropna() #i join them and quit missing/NaN values, and if there's a row without any data, quitted too.
    return df.iloc[:, 0].to_numpy(dtype="float64"), df.iloc[:, 1].to_numpy(dtype="float64") #i obtain two arrays of the arrays treated correctly


def _num(info: dict, key: str) -> float:
    """Gives info[key] as float or Nan if needed, is not numeric or not finite."""
    v = info.get(key) if info else None
    if v is None or isinstance(v, bool):
        return np.nan
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v if math.isfinite(v) else np.nan


# ----------------------------------------------------------------------------
# Block A — Total risk
# ----------------------------------------------------------------------------
def vol_ann(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) < 2:
        return np.nan
    return float(np.std(x, ddof=1) * np.sqrt(DAYS_PER_YEAR)) #definition of annual volatility


def downside_dev(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) == 0:
        return np.nan
    return float(np.sqrt(np.mean(np.minimum(x, 0.0) ** 2)) * np.sqrt(DAYS_PER_YEAR)) #downside deviation definition


def max_drawdown(P: pd.Series) -> float:
    p = P.dropna()
    if len(p) == 0:
        return np.nan
    dd = p / p.cummax() - 1.0  #cummax hace un array donde a partir del máx del array es siempre ese número
    return float(abs(dd.min())) #max drawdown definition


def var_95(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) == 0:
        return np.nan
    return float(-np.quantile(x, 0.05)) #VaR at 95% CI definition


def es_95(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) == 0:
        return np.nan
    q = np.quantile(x, 0.05)
    return float(-np.mean(x[x <= q])) #ES at 95% CI definition


# ----------------------------------------------------------------------------
# Block B — Distribution form
# ----------------------------------------------------------------------------
def skewness(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) < 3:
        return np.nan
    return float(stats.skew(x, bias=False)) #it is just definition


def excess_kurtosis(r: pd.Series) -> float:
    x = _clean(r)
    if len(x) < 4:
        return np.nan
    return float(stats.kurtosis(x, fisher=True, bias=False))  #it is just definition


# ----------------------------------------------------------------------------
# Block C — Market relationship
# ----------------------------------------------------------------------------
def beta(r: pd.Series, m: pd.Series) -> float:
    x, y = _paired(r, m)
    if len(x) < 3:
        return np.nan
    return float(np.cov(x, y, ddof=1)[0, 1] / np.var(y, ddof=1))


def downside_beta(r: pd.Series, m: pd.Series) -> float:
    x, y = _paired(r, m)
    mask = y < 0
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return np.nan
    return float(np.cov(x, y, ddof=1)[0, 1] / np.var(y, ddof=1))


def corr_mkt(r: pd.Series, m: pd.Series) -> float:
    x, y = _paired(r, m)
    if len(x) < 3:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def idio_vol(r: pd.Series, m: pd.Series) -> float:
    x, y = _paired(r, m)
    if len(x) < 4:
        return np.nan
    X = np.column_stack([np.ones_like(y), y])
    coef, *_ = np.linalg.lstsq(X, x, rcond=None)
    resid = x - X @ coef #matrix multiplication in here
    return float(np.std(resid, ddof=2) * np.sqrt(DAYS_PER_YEAR))


# ----------------------------------------------------------------------------
# Block D — Dynamics and rentability
# ----------------------------------------------------------------------------
def _ratio_lag(P: pd.Series, lag_recent: int, lag_old: int) -> float:
    """P[T-lag_recent] / P[T-lag_old] - 1, with T = latest version of the window."""
    n = len(P)
    if n < lag_old + 1:
        return np.nan
    p_recent = P.iloc[n - 1 - lag_recent]
    p_old = P.iloc[n - 1 - lag_old]
    if pd.isna(p_recent) or pd.isna(p_old) or p_old <= 0:
        return np.nan
    return float(p_recent / p_old - 1.0)


def mom_12_1(P: pd.Series) -> float:
    return _ratio_lag(P, 21, 252)


def mom_6_1(P: pd.Series) -> float:
    return _ratio_lag(P, 21, 126)


def ret_1m(P: pd.Series) -> float:
    return _ratio_lag(P, 0, 21)


def autocorr_1(r: pd.Series) -> float:
    if r.dropna().shape[0] < 3:
        return np.nan
    return float(r.autocorr(lag=1))


# ----------------------------------------------------------------------------
# Block E — Size, liquidity and fundamentals
# ----------------------------------------------------------------------------
def log_mcap(info: dict) -> float:
    mc = _num(info, "marketCap")
    return float(np.log(mc)) if mc > 0 else np.nan


def amihud_illiq(r: pd.Series, P: pd.Series, V: pd.Series, window: int = DAYS_PER_YEAR) -> float:
    """ln( mean_{latest `window` days}( |r_t| / (P_t * V_t) ) * 1e9 ).
    We ignore days withour rentability, price or null/NaN volume.
    """
    df = pd.concat([r.rename("r"), P.rename("P"), V.rename("V")], axis=1).iloc[-window:]
    dv = df["P"] * df["V"]
    ok = df["r"].notna() & dv.notna() & (dv > 0)
    if ok.sum() == 0:
        return np.nan
    val = (df.loc[ok, "r"].abs() / dv[ok]).mean() * 1e9
    return float(np.log(val)) if val > 0 else np.nan


def earnings_yield(info: dict) -> float:
    ni, mc = _num(info, "netIncomeToCommon"), _num(info, "marketCap")
    if not np.isnan(ni) and mc > 0:
        return float(ni / mc)
    eps, px = _num(info, "trailingEps"), _num(info, "currentPrice")
    if not np.isnan(eps) and px > 0:
        return float(eps / px)
    return np.nan


def book_to_market(info: dict) -> float:
    pb = _num(info, "priceToBook")
    return float(1.0 / pb) if pb > 0 else np.nan


def debt_to_equity(info: dict, de_scale: float = 100.0) -> float:
    """debtToEquity of yfinance (en %) normalised to a fraction.

    NaN if remaining, if negative or the bookValue is <= 0.
    """
    de = _num(info, "debtToEquity")
    bv = _num(info, "bookValue")
    if np.isnan(de) or de < 0:
        return np.nan
    if not np.isnan(bv) and bv <= 0:
        return np.nan
    return float(de / de_scale)


def roe(info: dict) -> float:
    return _num(info, "returnOnEquity")


def dividend_yield(info: dict, dy_scale: float = 100.0) -> float:
    """Rentability per dividend in fraction.

    Priority: dividendYield (normalised with dy_scale) -> trailingAnnualDividendYield.
    0 if company does not pay dividend; NaN only if there is not a valid response of .info.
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
# Aggregators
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
# Final order of columns (blocks A–E)
ALL_FEATURES = [
    "vol_ann", "downside_dev", "max_drawdown", "var_95", "es_95",
    "skewness", "excess_kurtosis",
    "beta", "downside_beta", "corr_mkt", "idio_vol",
    "mom_12_1", "mom_6_1", "ret_1m", "autocorr_1",
    "log_mcap", "amihud_illiq", "earnings_yield", "book_to_market",
    "debt_to_equity", "roe", "dividend_yield",
]


def price_features(r: pd.Series, m: pd.Series, P: pd.Series, V: pd.Series) -> dict[str, float]:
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
    return {
        "log_mcap": log_mcap(info),
        "earnings_yield": earnings_yield(info),
        "book_to_market": book_to_market(info),
        "debt_to_equity": debt_to_equity(info, de_scale),
        "roe": roe(info),
        "dividend_yield": dividend_yield(info, dy_scale),
    }
