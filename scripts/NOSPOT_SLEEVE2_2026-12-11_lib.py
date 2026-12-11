"""NOSPOT_SLEEVE2 (2026-12-11, research only) — shared helpers: BTC daily state (EMA50/EMA200, 30-day drawdown, bear-crash flag with
episodes), cohort statistics (N · WR · breakeven WR · avg · window-clustered 95 % CI · windows / days · top-pair share · Kelly at the
one-sided 95 % Wilson WR floor · half-year signs)."""
import json
import os

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11_data")
DAY, WIN = 86_400_000, 900_000


def btc_daily():
    """fapi BTCUSDT 1d → DataFrame day (UTC day number of the bar) · c · h, all days."""
    rows = []
    for k in ("btc1d_a", "btc1d_b"):
        with open(os.path.join(D, "raw", k + ".json")) as f:
            rows += json.load(f) or []
    b = pd.DataFrame([(int(r[0]), float(r[2]), float(r[4])) for r in rows], columns=["open_ms", "h", "c"])
    b = b.drop_duplicates("open_ms").sort_values("open_ms").reset_index(drop=True)
    b["day"] = b.open_ms // DAY
    return b


def btc_state_by_day(now_ms=None):
    """{UTC day d: (ema_gap %, dd30 %, crash bool, episode id)} — the state on day d reads the CLOSED days < d only."""
    b = btc_daily()
    now_ms = now_ms or int(pd.Timestamp.utcnow().value // 10**6)
    b = b[b.open_ms + DAY <= now_ms].reset_index(drop=True)          # closed days only
    e50 = b.c.ewm(span=50, adjust=False).mean().values
    e200 = b.c.ewm(span=200, adjust=False).mean().values
    hmax30 = b.h.rolling(30, min_periods=30).max().values
    out = {}
    for i in range(220, len(b)):
        d = int(b.day[i]) + 1                                           # the state used during the NEXT day
        gap = (e50[i] / e200[i] - 1) * 100
        dd = (b.c[i] / hmax30[i] - 1) * 100
        out[d] = [gap, dd, bool(e50[i] < e200[i] and dd <= -20.0)]
    days = sorted(d for d, v in out.items() if v[2])                   # episodes: crash-day runs merged over gaps ≤ 3 days
    ep, last, eid = {}, None, -1
    for d in days:
        if last is None or d - last > 4:
            eid += 1
        ep[d] = eid
        last = d
    for d in out:
        out[d].append(ep.get(d, -1))
    return out


def add_btc(df, ms_col="entry_ms"):
    st = btc_state_by_day()
    d = (df[ms_col].values.astype("int64") // DAY)
    v = np.array([st.get(int(x), [np.nan, np.nan, False, -1]) for x in d], dtype=object)
    df = df.copy()
    df["btc_ema_gap"] = v[:, 0].astype(float)
    df["btc_dd30"] = v[:, 1].astype(float)
    df["crash"] = v[:, 2].astype(bool)
    df["crash_ep"] = v[:, 3].astype(int)
    return df


def wilson_lo(k, n, z=1.645):
    if n == 0:
        return np.nan
    p = k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def win_ci(v, win, nb=2000, seed=7):
    """window-clustered bootstrap 95 % CI of the mean (resample 15-min windows with replacement)."""
    v = np.asarray(v, float)
    if len(v) < 3:
        return np.nan, np.nan
    g = pd.DataFrame(dict(v=v, w=win)).groupby("w").v.agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(s), (nb, len(s)))
    m = s[ix].sum(1) / c[ix].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def stats(v, pair, ms, half=None):
    v = np.asarray(v, float)
    n = len(v)
    if n == 0:
        return dict(N=0)
    w, lo_ = v[v > 0], v[v <= 0]
    wr = len(w) / n
    be = (-lo_.mean() / (w.mean() - lo_.mean())) if len(w) and len(lo_) else np.nan
    pf = wilson_lo(len(w), n)
    b = (w.mean() / -lo_.mean()) if len(w) and len(lo_) else np.nan
    kel = pf - (1 - pf) / b if np.isfinite(b) else np.nan
    win = np.asarray(ms, "int64") // WIN
    lo, hi = win_ci(v, win)
    ps = pd.Series(v).groupby(np.asarray(pair)).sum()
    tot_pos = v.sum()
    top = ps.max() / tot_pos * 100 if tot_pos > 0 else np.nan
    out = dict(N=n, WR=wr * 100, BE=be * 100 if np.isfinite(be) else np.nan, avg=v.mean(), ci_lo=lo, ci_hi=hi,
               windows=len(np.unique(win)), days=len(np.unique(np.asarray(ms, "int64") // DAY)),
               top_pair=ps.idxmax() if len(ps) else None, top_pair_share=top, kelly_floor=kel,
               loo_top=(v.sum() - ps.max()) / (n - 1) if n > 1 else np.nan)
    if half is not None:
        h = pd.Series(v).groupby(np.asarray(half)).mean()
        out["halves_pos"] = int((h > 0).sum())
        out["halves_n"] = int(len(h))
        out["halves"] = " ".join(f"{k}:{x:+.2f}" for k, x in h.items())
    return out
