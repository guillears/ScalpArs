#!/usr/bin/env python3
"""B28 portfolio + sizing on today's rules + the three new ones (DL 692 HH off · 693 MARKET_CRASH · 694 EXH_CROWDED_SHORTS). Kelly per sleeve at the
one-sided 95 % Wilson floor (real kept fills: master + B28 where a master exists; the backtest as a cross-check), per-stop cost at today's size,
clustering (stops per day, concurrent positions), book DCR / max DD / worst day. Research only."""
import os
from math import sqrt
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
T = pd.read_csv(os.path.join(OUT, "today_stack.csv")); T = T[T.blk.isna()].copy()
for c in ("op", "cl"): T[c] = pd.to_datetime(T[c], format="mixed")
te = np.array([x.value // 10**6 for x in T.op])
b = pd.read_pickle(os.path.join(OUT, "crash_multi_state.pkl")); bt = b.index.values
T["crash"] = b.crash.values[np.clip(np.searchsorted(bt, (te // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(bt) - 1)]
F = pd.read_pickle(os.path.join(OUT, "btc_funding_2024.pkl")).sort_values("t")
T["crowd"] = F.r.values[np.clip(np.searchsorted(F.t.values, te, side="right") - 1, 0, len(F) - 1)] < 0
LONGS = ["FRENZY_WILLY_HT", "FRENZY_WILLY", "ENCORE_LONG"]
BEFORE = T.copy()
T = T[~(T.crash & T.s.isin(LONGS)) & ~(T.crowd & (T.s == "EXHAUSTION_SHORT"))]
X = dict(EXHAUSTION_SHORT=.5, DISTRIBUTION_SHORT=.5, FRENZY_WILLY_HT=.75, FRENZY_WILLY=.75, FLATBASE_SHORT=.2, ENCORE_LONG=.3)
# the 3 setups FLATBASE_HIGHER_HIGH refused (DL 692): only their Σ +14.8 % is known → an equal +4.93 each and an ASSUMED 12 h close (DCR timing approximate)
add = pd.DataFrame([dict(s="FLATBASE_SHORT", pair=p, op=pd.Timestamp(o), cl=pd.Timestamp(o) + pd.Timedelta(hours=12), net=4.93, src="HH_off")
                    for p, o in (("ZKCUSDT", "2026-11-19 03:55"), ("FLOCKUSDT", "2026-11-24 03:55"), ("STABLEUSDT", "2026-12-04 15:55"))])
T = pd.concat([T, add], ignore_index=True); T["X"] = T.s.map(X) * 0.24375 * 5; BEFORE["X"] = BEFORE.s.map(X) * 0.24375 * 5
D = pd.date_range("2026-11-18", "2026-12-09")
def path(g):
    r = (g.net * g.X / 100).groupby(g.cl.dt.normalize()).sum().reindex(D).fillna(0); e = np.r_[1, (1 + r).cumprod()]
    return (e[-1] ** (1 / len(D)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100, r
def wil(k, n, z=1.645):
    if n == 0: return np.nan
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - r) / d
# real kept evidence: master (today's stack) + B28
H = pd.read_csv(os.path.join(OUT, "ht_cohort.csv"), low_memory=False); H = H[H.blk.isna() & (H.era != "B28")]
FB = pd.read_csv(os.path.join(OUT, "fb_cohort.csv"), low_memory=False); FB = FB[FB.src == "master"]
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
WM = m[(m.entry_strategy == "FRENZY_WILLY") & m.stack_keep.astype(bool)]
master = {"FRENZY_WILLY_HT": H.net.values, "FLATBASE_SHORT": FB.net.values, "FRENZY_WILLY": pd.to_numeric(WM.stack_pct, errors="coerce").dropna().values}
rows = []
for s in ["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT", "FRENZY_WILLY_HT", "FRENZY_WILLY", "FLATBASE_SHORT", "ENCORE_LONG"]:
    g = T[T.s == s]; a, dd, w, _ = path(g)
    ev = np.r_[master.get(s, np.array([])), g.net.values]; n = len(ev); k = int((ev > 0).sum())
    aw = ev[ev > 0].mean() if k else np.nan; al = -ev[ev <= 0].mean() if n - k else np.nan; bb = aw / al if al else np.nan
    p = k / n if n else np.nan; fl = wil(k, n); kel = lambda q: (q * bb - (1 - q)) / bb
    x = X[s] * 0.24375 * 5
    rows.append(dict(sleeve=s, size=X[s], b28=f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}", DCR=round(a, 2), DD=round(dd, 1),
                     evidence=f"{n} (master {len(master.get(s, []))})", WR=f"{p:.0%}", floor95=f"{fl:.0%}", BE=f"{al / (aw + al):.0%}" if al == al else "–",
                     avgW=round(aw, 2), avgL=round(-al, 2) if al == al else np.nan,
                     stop_cost_acct=f"{al * x:.1f} %" if al == al else "–", kelly_obs=round(kel(p), 2) if al == al else np.nan, kelly_floor=round(kel(fl), 2) if al == al else np.nan))
pd.set_option("display.width", 260); print(pd.DataFrame(rows).to_string(index=False))
a, dd, w, r = path(T)
print(f"\nBOOK (all sleeves, new rules): {len(T)} · {(T.net > 0).mean():.0%} · {T.net.mean():+.2f} · acct {(T.net * T.X).sum():+.1f} % · DCR {a:+.2f} %/day · max DD {dd:.1f} % · worst day {w:.1f} %")
print("worst 5 days:", (r * 100).nsmallest(5).round(1).to_dict())
L = T[T.net <= 0]; sd = L.groupby(L.cl.dt.normalize()).size()
print("stops per day: max", int(sd.max()), "on", sd.idxmax().date(), "· days with ≥ 3 stops:", int((sd >= 3).sum()), "· account lost on the worst stop day", round(float((L[L.cl.dt.normalize() == sd.idxmax()].net * L[L.cl.dt.normalize() == sd.idxmax()].X).sum()), 1), "%")
ev = sorted([(t, 1) for t in T.op] + [(t, -1) for t in T.cl]); c = mx = 0
for _, d_ in ev: c += d_; mx = max(mx, c)
print("max positions open at once:", mx)

# before (today's rules as at the batch start) -> after (+ DL 692 / 693 / 694), per sleeve and per BTC phase (BTC_MACRO_2026-12-09)
def st(g):
    if not len(g): return "0"
    a, dd, _, _ = path(g)
    return f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f} · acct {(g.net * g.X).sum():+.1f} % · {a:+.2f} %/day · DD {dd:.1f} %"
print("\nBEFORE → AFTER (per sleeve)"); print(f"  BOOK  {st(BEFORE)}  →  {st(T)}")
for s in X: print(f"  {s:20s} {st(BEFORE[BEFORE.s == s]):60s} → {st(T[T.s == s])}")
PH = [("Slide", "2026-11-17", "2026-11-22"), ("Range", "2026-11-22", "2026-12-03 04:00"), ("Crash", "2026-12-03 04:00", "2026-12-05 13:00"), ("Rebound", "2026-12-05 13:00", "2027-01-01")]
f = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f} · acct {(g.net * g.X).sum():+.1f} %" if len(g) else "0"
print("BY BTC PHASE")
for n, a, z in PH: print(f"  {n:8s} {f(BEFORE[(BEFORE.op >= a) & (BEFORE.op < z)]):36s} → {f(T[(T.op >= a) & (T.op < z)])}")
