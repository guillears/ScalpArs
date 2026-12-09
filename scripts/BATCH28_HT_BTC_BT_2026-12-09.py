#!/usr/bin/env python3
"""B28 review — HT × BTC drop (item 12): the 2025–26 HT backtest (reports/HT_FILTER_THEORY_AUDIT_2026-11-28.csv, BACKTEST rows, today's filters:
FAILED_SPIKE off · dip ≥ 0.7 · BURST out; net = its +6 / −4 / 24 h column) split by BTC's state at the setup (closed 1h bars before te, Binance BTCUSDT
perp 1h): % under the 24 h high (cuts 2 / 3 / 5 %), 4h return, 1h EMA13 > EMA50, 1h RSI, % under the 30-day high. Per half-year, and a
day-clustered bootstrap of zone − rest. Research only."""
import json, os, time, urllib.request
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
c = os.path.join(OUT, "btc_1h_2025.pkl")
if not os.path.exists(c):
    rows, s, end = [], int(pd.Timestamp("2024-11-01").value // 10**6), int(time.time() * 1000)
    while s < end:
        with urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1h&startTime={s}&limit=1500", timeout=30) as r:
            d = json.loads(r.read())
        if not d: break
        rows += d; s = d[-1][0] + 3_600_000
        if len(d) < 1500: break
    pd.DataFrame([[x[0], float(x[2]), float(x[4])] for x in rows], columns=["t", "h", "c"]).to_pickle(c)
b = pd.read_pickle(c).drop_duplicates("t").set_index("t").sort_index()
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
b["hi24"] = b.h.rolling(24).max(); b["off24"] = (b.c / b.hi24 - 1) * 100; b["r4"] = b.c.pct_change(4) * 100
b["e13"], b["e50"] = ema(b.c, 13), ema(b.c, 50)
dl = b.c.diff(); up = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean(); b["rsi"] = 100 - 100 / (1 + up / dn)
b["hi30d"] = b.h.rolling(720).max(); b["off30"] = (b.c / b.hi30d - 1) * 100
A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
A = A[(A.cohort == "BACKTEST") & ~A.FS.astype(bool) & ~A.BU.astype(bool) & (pd.to_numeric(A.dip, errors="coerce").fillna(99) >= 0.7) & A.net.notna()].copy()
idx = np.searchsorted(b.index.values, ((A.te.values // 3_600_000) * 3_600_000) - 3_600_000, side="right") - 1   # last 1h bar CLOSED before te
x = b.iloc[np.clip(idx, 0, len(b) - 1)].reset_index(drop=True)
A = pd.concat([A.reset_index(drop=True), x[["off24", "r4", "e13", "e50", "rsi", "off30"]]], axis=1)
A["day"] = pd.to_datetime(A.te, unit="ms").dt.normalize(); A["half"] = pd.to_datetime(A.te, unit="ms").dt.year.astype(str) + "-H" + ((pd.to_datetime(A.te, unit="ms").dt.month > 6) + 1).astype(str)
rng = np.random.default_rng(1209)
def boot(z, n=2000):
    days = A.day.unique(); g = {d: (A.net[(A.day == d) & z].values, A.net[(A.day == d) & ~z].values) for d in days}; out = []
    for _ in range(n):
        s = rng.choice(days, len(days)); a = np.concatenate([g[d][0] for d in s]); r = np.concatenate([g[d][1] for d in s])
        if len(a) and len(r): out.append(a.mean() - r.mean())
    return np.percentile(out, [5, 95])
st = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}"
print("backtest kept on today's filters:", st(A), "· days", A.day.nunique())
T = [("BTC ≥ 2 % under its 24 h high", A.off24 <= -2), ("BTC ≥ 3 % under its 24 h high", A.off24 <= -3), ("BTC ≥ 5 % under its 24 h high", A.off24 <= -5),
     ("BTC 4h return < −2 %", A.r4 < -2), ("BTC 1h EMA13 < EMA50", A.e13 < A.e50), ("BTC 1h RSI < 35", A.rsi < 35), ("BTC ≤ −20 % under 30-day high", A.off30 <= -20)]
for n, z in T:
    z = z.fillna(False); lo, hi = boot(z)
    halves = " · ".join(f"{h}: {st(A[z & (A.half == h)])} vs {A.net[~z & (A.half == h)].mean():+.2f}" for h in sorted(A.half.unique()))
    print(f"\n{n}: zone {st(A[z])} ({A.day[z].nunique()} days) vs rest {st(A[~z])} · Δ 90 % CI {lo:+.2f} … {hi:+.2f}\n   {halves}")
A.to_csv(os.path.join(OUT, "ht_bt_btc.csv"), index=False)
