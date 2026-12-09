#!/usr/bin/env python3
"""Shorts in a market REBOUND — EXH + DIST (frozen in reports/BATCH28_REBOUND_PREREG_2026-12-09.md). Research only."""
import json, os, time, urllib.request
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
def fetch(sym, start, path):
    if os.path.exists(path): return pd.read_pickle(path)
    rows, s, end = [], int(pd.Timestamp(start).value // 10**6), int(time.time() * 1000)
    while s < end:
        for k in range(3):
            try:
                with urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval=1h&startTime={s}&limit=1500", timeout=90) as r:
                    d = json.loads(r.read()); break
            except Exception:
                time.sleep(5)
        if not d: break
        rows += d; s = d[-1][0] + 3_600_000
        if len(d) < 1500: break
    x = pd.DataFrame([[r_[0], float(r_[2]), float(r_[3]), float(r_[4])] for r_ in rows], columns=["t", "h", "l", "c"]); x.to_pickle(path); return x
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
b = fetch("BTCUSDT", "2024-01-01", os.path.join(OUT, "btc_1h_2024hl.pkl")).drop_duplicates("t").set_index("t").sort_index()
e = fetch("ETHUSDT", "2024-01-01", os.path.join(OUT, "eth_1h_2024hl.pkl")).drop_duplicates("t").set_index("t").sort_index().reindex(b.index).ffill()
d = pd.read_pickle(os.path.join(OUT, "btc_1d_2023.pkl")).drop_duplicates("t").set_index("t").sort_index(); d["bear"] = ema(d.c, 50) < ema(d.c, 200)
b["r1"] = (b.c / b.l.rolling(24).min() - 1) * 100 >= 5
b["r2"] = b.c > ema(b.c, 50)
j = np.clip(np.searchsorted(d.index.values, (b.index.values // 86_400_000) * 86_400_000 - 86_400_000, side="right") - 1, 0, len(d) - 1)
b["r3"] = d.bear.values[j]
rv = np.log(b.c).diff().rolling(24).std() * np.sqrt(24); b["r4"] = rv >= 2 * rv.rolling(720).median()
b["r5"] = (e.c / e.l.rolling(24).min() - 1) * 100 >= 5
def state(drop=None):
    k = {c: (b[c].values if c != drop else np.ones(len(b), bool)) for c in ("r1", "r2", "r3", "r4", "r5")}
    conf = (k["r5"] if drop == "r4" else k["r4"] if drop == "r5" else (k["r4"] | k["r5"]))
    return k["r1"] & k["r2"] & k["r3"] & conf
t = b.index.values; ON = state()
print(f"REBOUND ON {ON.mean():.1%} of hours since {pd.to_datetime(t[0], unit='ms'):%Y-%m-%d}")
at = lambda te: np.clip(np.searchsorted(t, (np.asarray(te, dtype='int64') // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(t) - 1)
# cohorts
E = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_bt_exh_1129.pkl"))
E = E[~((pd.to_numeric(E.bear, errors="coerce") > 80) | (pd.to_numeric(E.hrs, errors="coerce") < 0.5))]
k = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False)
k = k[k.net_LIVE.notna()].copy()   # (`block` is the DESIGN / H-OLD / H-NEW period label, not a filter flag)
dd = (d.c / d.h.rolling(30).max() - 1) * 100
jk = np.clip(np.searchsorted(d.index.values, (k.entry_ms.values // 86_400_000) * 86_400_000 - 86_400_000, side="right") - 1, 0, len(d) - 1)
k = k[~((dd.values[jk] <= -20) & (pd.to_numeric(k.fund_last, errors="coerce").fillna(-1).values >= 0.00005 - 1e-12))]
T = pd.read_csv(os.path.join(OUT, "today_stack.csv")); T = T[T.blk.isna()]
ms = lambda v: np.array([pd.Timestamp(x).value // 10**6 for x in v])
CO = [("EXH backtest", E.entry_ms.values, E.net.values), ("DIST backtest", k.entry_ms.values, k.net_LIVE.values),
      ("EXH real B28", ms(T[T.s == "EXHAUSTION_SHORT"].op), T[T.s == "EXHAUSTION_SHORT"].net.values),
      ("DIST real B28", ms(T[T.s == "DISTRIBUTION_SHORT"].op), T[T.s == "DISTRIBUTION_SHORT"].net.values)]
rng = np.random.default_rng(1209)
def win(te):
    te = np.sort(te); w = np.r_[0, np.cumsum(np.diff(te) > 6 * 3_600_000)]; return w
def ci(te, net, z, n=2000):
    day = te // 86_400_000; days = np.unique(day); ix = {x: np.where(day == x)[0] for x in days}; out = []
    if not len(days) or not z.any(): return (np.nan, np.nan)
    for _ in range(n):
        s = np.concatenate([ix[x] for x in rng.choice(days, len(days))])
        if z[s].any() and (~z[s]).any(): out.append(net[s][z[s]].mean() - net[s][~z[s]].mean())
    return np.percentile(out, [5, 95]) if out else (np.nan, np.nan)
st = lambda x: f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}" if len(x) else "0"
for name, te, net in CO:
    te = np.asarray(te, dtype="int64"); net = np.asarray(net, float); z = ON[at(te)]
    o = np.argsort(te); te, net, z = te[o], net[o], z[o]
    zw = pd.Series(net[z]).groupby(win(te[z])).sum() if z.any() else pd.Series(dtype=float)
    lo, hi = ci(te, net, z) if "backtest" in name else (np.nan, np.nan)
    half = pd.to_datetime(te, unit="ms"); hl = half.year.astype(str) + "-H" + ((half.month > 6) + 1).astype(str)
    hs = " · ".join(f"{h}: {st(net[z & (hl == h)])} vs {net[~z & (hl == h)].mean():+.2f}" for h in sorted(set(hl)) if (z & (hl == h)).sum())
    print(f"\n{name}: all {st(net)} → REBOUND {st(net[z])} in {len(zw)} windows ({int((zw > 0).sum())} +) vs rest {st(net[~z])}" + (f" · Δ CI {lo:+.2f}…{hi:+.2f}" if lo == lo else ""))
    if hs: print("   " + hs)
    if "backtest" in name:
        ab = []
        for c in ("r1", "r2", "r3", "r4", "r5"):
            zz = state(c)[at(te)]; ab.append(f"w/o {c}: {st(net[zz])}")
        print("   ablation: " + " | ".join(ab))
