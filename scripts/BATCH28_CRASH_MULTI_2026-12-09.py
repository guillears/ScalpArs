#!/usr/bin/env python3
"""MULTI-VARIABLE market crash definition (B28 review, operator "how you define crash! not only with one variable") — fixed before reading:
① SPEED BTC ≥ 5 % under its 24 h high · ② PRESSURE BTC 1h close < 1h EMA50 · ③ BEAR BTC daily EMA50 < EMA200 · ④ PANIC BTC 24 h realised vol
(std of 1h log returns × √24) ≥ 2 × its 30-day median · ⑤ BROAD ETH also ≥ 5 % under its 24 h high. CRASH = ① ∧ ② ∧ ③ ∧ (④ ∨ ⑤).
All read on 1h bars CLOSED before the entry. Live-only dimensions (breadth %, liquidations, OI) are blind spots here. Ablation: each dimension
removed in turn. Cohorts as BATCH28_CRASH_2D. Research only."""
import json, os, time, urllib.request
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
ce = os.path.join(OUT, "eth_1h_2025.pkl")
if not os.path.exists(ce):
    rows, s, end = [], int(pd.Timestamp("2024-11-01").value // 10**6), int(time.time() * 1000)
    while s < end:
        with urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol=ETHUSDT&interval=1h&startTime={s}&limit=1500", timeout=90) as r:
            d_ = json.loads(r.read())
        if not d_: break
        rows += d_; s = d_[-1][0] + 3_600_000
        if len(d_) < 1500: break
    pd.DataFrame([[x[0], float(x[2]), float(x[4])] for x in rows], columns=["t", "h", "c"]).to_pickle(ce)
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
b = pd.read_pickle(os.path.join(OUT, "btc_1h_2025.pkl")).drop_duplicates("t").set_index("t").sort_index()
e = pd.read_pickle(ce).drop_duplicates("t").set_index("t").sort_index().reindex(b.index).ffill()
d = pd.read_pickle(os.path.join(OUT, "btc_1d_2023.pkl")).drop_duplicates("t").set_index("t").sort_index(); d["bear"] = ema(d.c, 50) < ema(d.c, 200)
b["c1"] = (b.c / b.h.rolling(24).max() - 1) * 100 <= -5
b["c2"] = b.c < ema(b.c, 50)
j = np.clip(np.searchsorted(d.index.values, (b.index.values // 86_400_000) * 86_400_000 - 86_400_000, side="right") - 1, 0, len(d) - 1)
b["c3"] = d.bear.values[j]
rv = np.log(b.c).diff().rolling(24).std() * np.sqrt(24); b["c4"] = rv >= 2 * rv.rolling(720).median()
b["c5"] = (e.c / e.h.rolling(24).max() - 1) * 100 <= -5
C = ["c1", "c2", "c3", "c4", "c5"]; NAME = dict(c1="① speed", c2="② pressure", c3="③ bear", c4="④ panic", c5="⑤ broad (ETH)")
def crash(df, drop=None):
    k = {c: df[c].values if c != drop else np.ones(len(df), bool) for c in C}
    if drop in ("c4", "c5"):
        conf = k["c5"] if drop == "c4" else k["c4"]
    else:
        conf = k["c4"] | k["c5"]
    return k["c1"] & k["c2"] & k["c3"] & conf
t = b.index.values
def at(te):
    te = np.asarray(te, dtype="int64"); return np.clip(np.searchsorted(t, (te // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(t) - 1)
def windows(mask):
    wid = np.full(len(mask), -1); cur = -1; prev = -10**18; n = -1
    for i, (ti, o) in enumerate(zip(t, mask)):
        if o:
            if cur < 0 or ti - prev > 6 * 3_600_000: n += 1; cur = ti
            wid[i] = n; prev = ti
    return wid
full = crash(b); wid = windows(full)
W = pd.DataFrame(dict(t=t, w=wid))[wid >= 0].groupby("w").t.agg(["min", "max"])
print(f"CRASH = ①∧②∧③∧(④∨⑤): ON {full.mean():.1%} of hours · {len(W)} windows")
for w, r in W.iterrows():
    print(f"   w{w}: {pd.to_datetime(r['min'], unit='ms'):%Y-%m-%d %H:%M} → {pd.to_datetime(r['max'], unit='ms'):%m-%d %H:%M} ({(r['max'] - r['min']) / 3.6e6 + 1:.0f} h)")
A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
A = A[(A.cohort == "BACKTEST") & ~A.FS.astype(bool) & ~A.BU.astype(bool) & (pd.to_numeric(A.dip, errors="coerce").fillna(99) >= 0.7) & A.net.notna()]
Y = pd.read_csv(os.path.join(R, "reports", "B19_WILLY_YR5_FULLA.csv"), low_memory=False); Y = Y[Y.pct.notna()]
H = pd.read_csv(os.path.join(OUT, "ht_cohort.csv"), low_memory=False); H = H[H.blk.isna()]
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
wm = m[(m.entry_strategy == "FRENZY_WILLY") & m.stack_keep.astype(bool) & (m.era != "B28")]
T = pd.read_csv(os.path.join(OUT, "today_stack.csv")); T = T[T.blk.isna()]; wb = T[T.s == "FRENZY_WILLY"]; eb = T[T.s == "ENCORE_LONG"]
ms = lambda v: [pd.Timestamp(str(x)[:19]).value // 10**6 for x in v]
CO = [("HT backtest 2025-26", A.te.values, A.net.values), ("WILLY backtest 2026 (old exit)", Y.te.values, Y.pct.values),
      ("HT real (master + B28)", ms(H.op), H.net.values),
      ("WILLY real (master + B28)", ms(wm.opened_at) + ms(wb.op), np.r_[pd.to_numeric(wm.stack_pct, errors="coerce").values, wb.net.values]),
      ("ENCORE real (B28)", ms(eb.op), eb.net.values)]
def cell(net, w):
    if not len(net): return "0"
    s = pd.Series(net).groupby(w).sum(); return f"{len(net)} · {(net > 0).mean():.0%} · {net.mean():+.2f} · {len(s)} win ({int((s > 0).sum())} +)"
for name, te, net in CO:
    i = at(te); net = np.asarray(net, float); z = full[i]
    print(f"\n{name}: all {len(net)} · {net.mean():+.2f} → CRASH blocked {cell(net[z], wid[i][z])} → kept {len(net) - z.sum()} · {net[~z].mean():+.2f}")
    abl = []
    for c in C:
        zz = crash(b, c)[i]; abl.append(f"without {NAME[c]}: {cell(net[zz], np.zeros(zz.sum()))[:22]}")
    print("   ablation: " + " | ".join(abl))
b.assign(crash=full).to_pickle(os.path.join(OUT, "crash_multi_state.pkl"))
