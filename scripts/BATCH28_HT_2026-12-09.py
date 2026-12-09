#!/usr/bin/env python3
"""B28 review — WILLY_HT on TODAY's stack, master + B28, with BTC's state at every entry (plan item 12) — research only.
Cohort: every FRENZY_WILLY_HT fill in exports_archive (CLOSED, dedup opened_at + pair, MANUAL / operator-closed out) mapped to its master era
(MASTER_POOL_stacked) or B28; today's filters FAILED_SPIKE (vs-VWAP ≤ 0) · NEAR_HIGH (decision dip < 0.7) · BURST (rebuilt, HT_BLOCKERS_AUDIT) ·
price cap (drift > 0.95); today's exit +6 net / −4 / 24 h re-walked on 1m from the booked entry for every fill before the DL 608 deploy
(11-21 21:09), later fills keep their booked %. + the B28 sole-NEAR_HIGH refusals the 0.7 cut admits (from today_stack.csv).
BTC at entry (closed bars before the fill, local 5m cache): 1d EMA50 vs EMA200 · 1h close vs 1h EMA200 · 1h EMA13 vs EMA50 · 1h EMA13 slope (3 bars)
· 1h RSI14 · % under the 24 h high · % under the 30-day high · 4h return. Output reports/BATCH28_REVIEW_2026-12-09_data/ht_cohort.csv."""
import glob
import importlib
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
C = importlib.import_module("STATE_EXIT_2026-11-21_common"); AU = importlib.import_module("HT_BLOCKERS_AUDIT_2026-11-27")
MIN, HR, DAY = 60_000, 3_600_000, 86_400_000
TP6 = pd.Timestamp("2026-11-21 21:09")
OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")

o = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv")))], ignore_index=True)
o = o[(o.entry_strategy == "FRENZY_WILLY_HT") & (o.status == "CLOSED")].copy()
o["k"] = o.opened_at.astype(str).str[:19]
o = o.sort_values("k").groupby(["k", "pair"], as_index=False).last()
if "close_reason" in o:
    o = o[~o.close_reason.astype(str).str.contains("MANUAL|OPERATOR", case=False)]
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
m = m[m.entry_strategy == "FRENZY_WILLY_HT"]; m["k"] = m.opened_at.astype(str).str[:19]
era = {(k, p): e for k, p, e in zip(m.k, m.pair, m.era)}
o["era"] = [era.get((k, p), "B28" if k >= "2026-11-17T12:48" else "?") for k, p in zip(o.k, o.pair)]
num = lambda r, c: pd.to_numeric(r.get(c), errors="coerce")


def row(r):
    te = int(pd.Timestamp(r["k"]).value // 10**6) // MIN * MIN; p = r["pair"]; E = float(r["entry_price"])
    H = num(r, "entry_frenzy_willy_spike_high"); b = AU.one(dict(pair=p, te=te, H=H)) or {}
    sp = num(r, "entry_slippage_pct"); DP = E / (1 + sp / 100) if sp == sp else E
    v = num(r, "entry_frenzy_vwap"); vs = num(r, "entry_frenzy_vs_vwap_pct")
    scan = (DP / (v * (1 + vs / 100)) - 1) * 100 if (v == v and vs == vs) else np.nan
    dr = np.nanmax([num(r, "entry_book_drift_pct"), scan])
    d = num(r, "entry_frenzy_willy_dip_pct"); d = d if d == d else ((H - DP) / H * 100 if H == H else b.get("dip"))
    net, xt = float(r["pnl_percentage"]), pd.Timestamp(str(r["closed_at"])[:19])
    if pd.Timestamp(r["k"]) < TP6:
        a = C.k1m(p, te - 6 * HR, te + DAY + MIN); g = C.grid(a, te - 6 * HR, te + DAY + MIN); i0 = int(np.searchsorted(g["t"], te)); end = min(i0 + 1440, len(g["t"]))
        ft, fr = C.funding(p); F = C.fund_cum(g["t"], g["o"], E, 1, ft, fr, te); tp, sl = AU.ht_px(E, 6.0, 4.0)
        w = C.walk(g, i0, end, E, 1, tp, sl, F, 0.10, C.TAKER, "price", 4.0); net = float(w["net"]); xt = pd.to_datetime(int(g["t"][w["j"]]), unit="ms")
    blk = ("FAILED_SPIKE" if (vs == vs and vs <= 0) else "NEAR_HIGH" if (d == d and d < 0.7) else "BURST" if b.get("burst") == "zone" else
           "PRICE_CAP" if (dr == dr and dr > 0.95 + 1e-9) else "")
    return dict(era=r["era"], pair=p, op=pd.Timestamp(r["k"]), cl=xt, booked=float(r["pnl_percentage"]), net=net, blk=blk, dip=d, drift=dr,
                peak=num(r, "peak_pnl"), src="fill", **{c: r.get(c) for c in r if str(c).startswith("entry_")})


rows = [row(r) for r in o.to_dict("records")]
T = pd.read_csv(os.path.join(OUT, "today_stack.csv")); T = T[(T.s == "FRENZY_WILLY_HT") & (T.src == "admitted")]
for q in T.itertuples():
    rows.append(dict(era="B28", pair=q.pair, op=pd.Timestamp(q.op), cl=pd.Timestamp(q.cl), booked=np.nan, net=q.net, blk="", src="admitted"))
H = pd.DataFrame(rows)

# ---- BTC state at entry from the local 5m cache (closed bars strictly before the entry minute)
k = pd.read_csv(os.path.join(R, "reports", "backtest_cache", "k5m_full", "BTCUSDT.csv")); k["t"] = pd.to_datetime(k.open_time, unit="ms"); k = k.set_index("t")
h1 = k.resample("1h").agg(dict(o="first", h="max", l="min", c="last")).dropna(); d1 = k.resample("1D").agg(dict(h="max", c="last")).dropna()
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
h1["e13"], h1["e50"], h1["e200"] = ema(h1.c, 13), ema(h1.c, 50), ema(h1.c, 200)
dl = h1.c.diff(); up = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean(); h1["rsi"] = 100 - 100 / (1 + up / dn)
h1["slope"] = h1.e13.pct_change(3) * 100; h1["hi24"] = h1.h.rolling(24).max(); h1["r4"] = h1.c.pct_change(4) * 100
d1["e50"], d1["e200"] = ema(d1.c, 50), ema(d1.c, 200); d1["hi30"] = d1.h.rolling(30).max()


def btc(t):
    a = h1[h1.index + pd.Timedelta(hours=1) <= t]
    if not len(a):
        return {}
    x = a.iloc[-1]; y = d1[d1.index + pd.Timedelta(days=1) <= t].iloc[-1]
    return dict(b_1d_bull=bool(y.e50 > y.e200), b_1h_above200=bool(x.c > x.e200), b_1h_13over50=bool(x.e13 > x.e50), b_1h_slope=x.slope, b_1h_rsi=x.rsi,
                b_off24h=(x.c / x.hi24 - 1) * 100, b_off30d=(x.c / y.hi30 - 1) * 100, b_ret4h=x.r4)


B = pd.DataFrame([btc(t) for t in H.op]); H = pd.concat([H.reset_index(drop=True), B], axis=1)
PH = [("P1 slide", "2026-11-17", "2026-11-22"), ("P2 range", "2026-11-22", "2026-12-03 04:00"), ("P3 crash", "2026-12-03 04:00", "2026-12-05 13:00"),
      ("P4 rebound", "2026-12-05 13:00", "2027-01-01")]
H["ph"] = "pre-B28"
for n, a, b in PH:
    H.loc[(H.era == "B28") & (H.op >= a) & (H.op < b), "ph"] = n
H.to_csv(os.path.join(OUT, "ht_cohort.csv"), index=False)
K = H[H.blk == ""]
print(K.groupby("era").agg(N=("net", "size"), W=("net", lambda x: (x > 0).sum()), avg=("net", "mean")).round(2).to_string())
print(H[H.blk != ""].groupby(["era", "blk"]).net.agg(["size", "mean"]).round(2).to_string())
