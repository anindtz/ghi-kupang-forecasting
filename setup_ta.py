import glob

import numpy as np
import pandas as pd
from scipy.stats import norm

SERIES = ["GHI_kupang", "T2M_kupang", "RH2M_kupang"]
TARGET = "GHI_kupang"
EXOG = ["T2M_kupang", "RH2M_kupang"]

SENTINEL = -999.0

QUANTILES_MODEL = [0.025, 0.25, 0.5, 0.75, 0.975]
HORIZONS = [1, 2, 3, 4, 5, 6, 7]

MUSIM = {1: "hujan", 2: "hujan", 3: "hujan", 4: "transisi", 5: "kemarau", 6: "kemarau",
         7: "kemarau", 8: "kemarau", 9: "kemarau", 10: "kemarau", 11: "transisi", 12: "hujan"}

TRAIN_END = "2018-12-31"
VAL_END = "2020-12-31"

DATA_FILE = "ghi_kupang.csv"


def resolve_data(filename=DATA_FILE):
    return sorted(glob.glob(f"/kaggle/input/**/{filename}", recursive=True))[0]


def load(path=None):
    path = path or resolve_data()
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["doy"] = df["date"].dt.dayofyear
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    return df


def split_blocks(df, train_end=TRAIN_END, val_end=VAL_END):
    train_end, val_end = pd.Timestamp(train_end), pd.Timestamp(val_end)
    conditions = [df["date"] <= train_end, df["date"] <= val_end]
    df = df.copy()
    df["split"] = np.select(conditions, ["train", "val"], default="test")
    return df


def load_and_split(path=None, train_end=TRAIN_END, val_end=VAL_END):
    return split_blocks(load(path), train_end, val_end)


def deseasonalize(df, col, train_mask=None):
    month_day = df["date"].dt.strftime("%m-%d")
    reference = df if train_mask is None else df[train_mask]
    climatology = reference.groupby(month_day[reference.index])[col].mean()
    return df[col] - month_day.map(climatology)


def cyclical_doy(dates):
    dates = pd.to_datetime(dates)
    doy = dates.dt.dayofyear
    denom = np.where(dates.dt.is_leap_year, 366, 365)
    frac = doy / denom
    return np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac)


def build_features(df, window, horizon=1, target=TARGET, exog=EXOG):
    # lag 0 suhu dan kelembapan tidak dipakai karena belum diketahui saat peramalan;
    # kalender dan tanggal yang dikembalikan memakai tanggal target
    target_dates = df["date"] + pd.to_timedelta(horizon - 1, unit="D")
    out = pd.DataFrame({f"{col}_lag{k}": df[col].shift(k)
                        for col in [target] + list(exog) for k in range(1, window + 1)})
    out["sin_doy"], out["cos_doy"] = cyclical_doy(target_dates)

    y = df[target].shift(-(horizon - 1)) if horizon > 1 else df[target]
    keep = out.notna().all(axis=1) & y.notna()
    return out[keep], y[keep], target_dates[keep]


def lag_columns(ghi_lags, R, target=TARGET, exog=EXOG):
    orde = [R] * len(exog) if np.ndim(R) == 0 else list(R)
    if len(orde) != len(exog):
        raise ValueError(f"R berisi {len(orde)} orde untuk {len(exog)} deret eksogen.")
    cols = [f"{target}_lag{k}" for k in ghi_lags]
    for col, r in zip(exog, orde):
        cols += [f"{col}_lag{k}" for k in range(1, r + 1)]
    return cols


def pinball_loss(y_true, q_pred, taus):
    y_true = np.asarray(y_true).reshape(-1, 1)
    q_pred = np.asarray(q_pred)
    taus = np.asarray(taus).reshape(1, -1)
    err = y_true - q_pred
    return float(np.maximum(taus * err, (taus - 1) * err).mean())


def picp(y_true, lower, upper):
    y_true, lower, upper = map(np.asarray, (y_true, lower, upper))
    return float(((y_true >= lower) & (y_true <= upper)).mean())


def pinaw(y_true, lower, upper):
    y_true, lower, upper = map(np.asarray, (y_true, lower, upper))
    span = y_true.max() - y_true.min()
    return float((upper - lower).mean() / span)


def interval_score(y_true, lower, upper, alpha):
    y_true, lower, upper = map(np.asarray, (y_true, lower, upper))
    width = upper - lower
    below = (2.0 / alpha) * (lower - y_true) * (y_true < lower)
    above = (2.0 / alpha) * (y_true - upper) * (y_true > upper)
    return width + below + above


def wis(y_true, q_pred, taus=QUANTILES_MODEL, reduce="mean"):
    y_true = np.asarray(y_true)
    q_pred = np.asarray(q_pred)
    taus = list(taus)
    if 0.5 not in taus:
        raise ValueError("WIS butuh tingkat kuantil 0.5 sebagai ramalan titik m.")
    if q_pred.shape[1] != len(taus):
        raise ValueError(f"q_pred punya {q_pred.shape[1]} kolom, taus {len(taus)}.")

    median = q_pred[:, taus.index(0.5)]
    total = 0.5 * np.abs(y_true - median)

    lowers = [t for t in taus if t < 0.5]
    n_intervals = 0
    for t_low in lowers:
        t_up = round(1 - t_low, 10)
        if t_up not in taus:
            raise ValueError(f"tau {t_low} tidak punya pasangan {t_up}; WIS butuh taus simetris.")
        alpha = 2 * t_low
        total = total + (alpha / 2) * interval_score(
            y_true, q_pred[:, taus.index(t_low)], q_pred[:, taus.index(t_up)], alpha
        )
        n_intervals += 1

    per_obs = total / (n_intervals + 0.5)
    return per_obs if reduce == "per_obs" else float(per_obs.mean())


def quantile_crossing_rate(q_pred):
    q_pred = np.asarray(q_pred)
    return float((np.diff(q_pred, axis=1) < 0).any(axis=1).mean())


def coverage_table(y_true, q_pred, taus):
    y_true = np.asarray(y_true).reshape(-1, 1)
    q_pred = np.asarray(q_pred)
    empirical = (y_true <= q_pred).mean(axis=0)
    return pd.DataFrame(
        {"tau": taus, "nominal": taus, "empirical": empirical,
         "selisih": empirical - np.asarray(taus)}
    )


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted, running = np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def diebold_mariano(d, h):
    n = len(d)
    c = d - d.mean()
    gamma = [np.sum(c[j:] * c[:n - j]) / n for j in range(h)]
    stat = d.mean() / np.sqrt((gamma[0] + 2 * sum(gamma[1:])) / n)
    return stat, 2 * norm.sf(abs(stat))
