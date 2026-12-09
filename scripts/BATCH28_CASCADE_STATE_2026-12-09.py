#!/usr/bin/env python3
"""MARKET CASCADE STATE (deep, multi-day variant: BTC ≥ 10 % under its 72 h high ∧ 1h close < EMA50) for long sleeves — designed from theory before any result (B28 review, operator 2026-12-09: "entering LONG during a crash
makes no sense at all"). CRASH ON at time t (last BTCUSDT-perp 1h bar CLOSED before t) when BTC is ≥ 5 % under its rolling 24 h high (1h highs)
AND the 1h close is below the 1h EMA50 (still under selling pressure); OFF when either fails (a 1h close back above the EMA50 ends it).
Cuts are round numbers fixed before reading: 5 % · EMA50. Applied to: WILLY_HT backtest 2025–26 (today's filters + exit) and real (master + B28),
WILLY 2026 backtest (yr5 full A, OLD exit +1.25 era — entry-side read only) and real WILLY (master kept + B28), ENCORE real. Evidence in CRASH
WINDOWS (contiguous ON hours, gaps ≤ 6 h merged) — the window-units rule. Research only."""
import os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
b = pd.read_pickle(os.path.join(OUT, "btc_1h_2025.pkl")).drop_duplicates("t").set_index("t").sort_index()
b["off24"] = (b.c / b.h.rolling(24).max() - 1) * 100; b["e50"] = ema(b.c, 50); b["off72"] = (b.c / b.h.rolling(72).max() - 1) * 100; b["crash"] = (b.off72 <= -10) & (b.c < b.e50)
# crash windows
on = b.crash.values; t = b.index.values; wins = []; s = None; last = None
for ti, o in zip(t, on):
    if o:
        if s is None or ti - last > 6 * 3_600_000: (wins.append((s, last)) if s is not None else None); s = ti
        last = ti
if s is not None: wins.append((s, last))
W = pd.DataFrame(wins, columns=["a", "z"]); W["id"] = range(len(W))
def state(te):
    te = np.asarray(te, dtype="int64"); i = np.clip(np.searchsorted(t, (te // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(t) - 1)
    c = on[i]; tt = t[i]; w = np.full(len(te), -1)
    for r in W.itertuples(): w[c & (tt >= r.a) & (tt <= r.z)] = r.id
    return c, w
span = lambda a, z: W[(W.a >= a) & (W.a <= z)]
st = lambda x: f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f} · Σ {x.sum():+.1f}" if len(x) else "0"
print(f"BTC 1h {pd.to_datetime(t[0], unit='ms'):%Y-%m-%d} → {pd.to_datetime(t[-1], unit='ms'):%Y-%m-%d}: crash ON {on.mean():.1%} of hours · {len(W)} crash windows")
for r in W.itertuples():
    print(f"   window {r.id}: {pd.to_datetime(r.a, unit='ms'):%Y-%m-%d %H:%M} → {pd.to_datetime(r.z, unit='ms'):%m-%d %H:%M} ({(r.z - r.a) / 3.6e6 + 1:.0f} h)")
def report(name, te, net, extra=""):
    c, w = state(te); net = np.asarray(net, float)
    k = net[~c]; z = net[c]
    print(f"\n{name}{extra}\n   all {st(net)} → crash guard ON (blocked) {st(z)} in {len(set(w[c]))} windows → kept {st(k)}")
    if c.any():
        g = pd.DataFrame(dict(w=w[c], n=z)).groupby("w").n.agg(["size", "mean", "sum"]).round(2)
        print("   blocked per window: " + " · ".join(f"w{i}: {int(r['size'])} · {r['mean']:+.2f}" for i, r in g.iterrows()))
    return c
# HT backtest
A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
A = A[(A.cohort == "BACKTEST") & ~A.FS.astype(bool) & ~A.BU.astype(bool) & (pd.to_numeric(A.dip, errors="coerce").fillna(99) >= 0.7) & A.net.notna()]
report("WILLY_HT backtest 2025-26 (today's filters + exit)", A.te.values, A.net.values)
H = pd.read_csv(os.path.join(OUT, "ht_cohort.csv"), low_memory=False); H = H[H.blk.isna()]
hte = np.array([pd.Timestamp(x).value // 10**6 for x in H.op])
for g, m in (("master", (H.era != "B28").values), ("B28", (H.era == "B28").values)):
    report(f"WILLY_HT real — {g} (today's stack)", hte[m], H.net.values[m])
# WILLY backtest (old exit) + real
Y = pd.read_csv(os.path.join(R, "reports", "B19_WILLY_YR5_FULLA.csv"), low_memory=False); Y = Y[Y.pct.notna()]
report("WILLY backtest 2026 (yr5 full A, OLD +1.25 exit — entry-side read)", Y.te.values, Y.pct.values)
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
wm = m[(m.entry_strategy == "FRENZY_WILLY") & m.stack_keep.astype(bool) & (m.era != "B28")]
report("WILLY real — master kept (today's stack %)", [pd.Timestamp(str(x)[:19]).value // 10**6 for x in wm.opened_at], pd.to_numeric(wm.stack_pct, errors="coerce").values)
T = pd.read_csv(os.path.join(OUT, "today_stack.csv")); T = T[T.blk.isna()]
for s in ("FRENZY_WILLY", "ENCORE_LONG"):
    g = T[T.s == s]; report(f"{s} real — B28 (today's stack)", [pd.Timestamp(x).value // 10**6 for x in g.op], g.net.values)
W.to_csv(os.path.join(OUT, "cascade_windows.csv"), index=False)
