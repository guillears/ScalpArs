#!/usr/bin/env python3
"""EXH before → after: ① EXH_CROWDED_SHORTS armed (no EXH entry while BTC's last funding settlement < 0) · ② + EXH_BEAR80 OFF — backtest 2024–26
(today's exit) and B28 (today's stack + the live BEAR80 refusals since DL 650, priced by the gate's own pricer). Research only."""
import os, sys, time
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
sys.path[:0] = [os.path.join(R, "scripts"), R]
F = pd.read_pickle(os.path.join(OUT, "btc_funding_2024.pkl")).sort_values("t"); ft, fr = F.t.values, F.r.values
crowd = lambda te: fr[np.clip(np.searchsorted(ft, np.asarray(te, dtype="int64"), side="right") - 1, 0, len(ft) - 1)] < 0
X = 0.5 * 0.24375 * 5
# ---------- backtest
E = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_bt_exh_1129.pkl"))[["pair", "entry_ms", "xm", "net"]]
B = pd.read_csv(os.path.join(R, "reports", "EXH_BREADTH_2026-11-25_trades.csv"))
H = pd.read_csv(os.path.join(R, "reports", "BASELINE_TRADES_EXHAUSTION_2026-11-18.csv"), low_memory=False)[["pair", "entry_ms", "h_since", "exit_ms"]]
Z = B[B.bear > 80].merge(H, on=["pair", "entry_ms"], how="left")
Z = Z[pd.to_numeric(Z.h_since, errors="coerce") >= 0.5]            # EARLY_SPIKE stays ON
Z = Z.rename(columns={"exit_ms": "xm"})[["pair", "entry_ms", "xm", "net"]]
print(f"backtest: today's filters {len(E)} · BEAR80-blocked trades that pass EARLY_SPIKE {len(Z)} (unpriced exit time {Z.xm.isna().sum()})")
Z["xm"] = Z.xm.fillna(Z.entry_ms + 6 * 3_600_000)
def path(g, days, xcol="xm"):
    d = (g[xcol] // 86_400_000).astype("int64"); r = (g.net * X / 100).groupby(d).sum().reindex(days).fillna(0); e = np.r_[1, (1 + r).cumprod()]
    return dict(N=len(g), WR=f"{(g.net > 0).mean():.0%}", avg=round(g.net.mean(), 2), DCR=round((e[-1] ** (1 / len(days)) - 1) * 100, 3),
                maxDD=round((e / np.maximum.accumulate(e) - 1).min() * 100, 1), worst_day=round(r.min() * 100, 1))
A = pd.concat([E.assign(src="kept"), Z.assign(src="bear80")], ignore_index=True); A["crowd"] = crowd(A.entry_ms)
days = np.arange(A.entry_ms.min() // 86_400_000, A.xm.max() // 86_400_000 + 1)
cfg = [("① today (BEAR80 on)", A[A.src == "kept"]), ("② + CROWDED_SHORTS", A[(A.src == "kept") & ~A.crowd]),
       ("③ BEAR80 off only", A), ("④ BEAR80 off + CROWDED_SHORTS", A[~A.crowd])]
rows = [dict(config=n, **path(g, days)) for n, g in cfg]
pd.set_option("display.width", 250); print(pd.DataFrame(rows).to_string(index=False))
A["hl"] = pd.to_datetime(A.entry_ms, unit="ms").dt.year.astype(str) + "-H" + ((pd.to_datetime(A.entry_ms, unit="ms").dt.month > 6) + 1).astype(str)
print("\nper half-year, DCR %/day (① → ② → ③ → ④) · max DD:")
for h, g in A.groupby("hl"):
    dd = np.arange(g.entry_ms.min() // 86_400_000, g.xm.max() // 86_400_000 + 1)
    r = [path(x, dd) for x in (g[g.src == "kept"], g[(g.src == "kept") & ~g.crowd], g, g[~g.crowd])]
    print(f"   {h}: " + " → ".join(f"{q['DCR']:+.3f} ({q['maxDD']:.0f} %)" for q in r) + f" · BEAR80 trades {int((g.src == 'bear80').sum())} avg {g.net[g.src == 'bear80'].mean():+.2f}")
z = A[A.src == "bear80"]; print(f"\nBEAR80-blocked trades: {len(z)} · {(z.net > 0).mean():.0%} · {z.net.mean():+.2f} · of them crowded {int(z.crowd.sum())} ({z.net[z.crowd].mean():+.2f}) / not {int((~z.crowd).sum())} ({z.net[~z.crowd].mean():+.2f})")
# ---------- B28
T = pd.read_csv(os.path.join(OUT, "today_stack.csv")); T = T[T.s == "EXHAUSTION_SHORT"].copy()
for c in ("op", "cl"): T[c] = pd.to_datetime(T[c], format="mixed")
T["te"] = [x.value // 10**6 for x in T.op]; T["xm"] = [x.value // 10**6 for x in T.cl]
kept = T[T.blk.isna()]; b80 = T[T.blk == "BEAR80"]
import scout_exh_regime_650 as RG, scout_exh_ssc_oivol as SO, scout_gatekit as GK
j, _f = SO.load(); floor = GK.dl_deploy_ms(650, label="DL 650"); cache = SO._load(SO.CACHE) or {}; live = []
for r in RG.cohort(j, floor, "EXH_BEAR80"):
    lv = SO.row_levels(r.get("exh_tp_pct"), r.get("exh_sl_pct"), r.get("exh_atr_pct"))
    if lv is None: continue
    try:
        p = SO.price_signal(str(r.get("pair")), r["_t"], SO._f(r.get("exh_decision_price")), lv[0], lv[1], SO._f(r.get("exh_model_slip_pct")), cache, int(time.time() * 1000))
    except Exception as e:
        print("pricing stopped:", type(e).__name__); break
    if p is None or p == "NO_DATA": continue
    live.append(dict(pair=r.get("pair"), te=int(r["_t"]), xm=int(r["_t"]) + 6 * 3_600_000, net=float(p[0])))
L = pd.DataFrame(live)
# one live refusal per (pair, hour) — the journal repeats a signal while it stays blocked
if len(L): L = L.assign(h=L.te // 3_600_000).drop_duplicates(["pair", "h"])
print(f"\nB28: kept {len(kept)} · earlier fills BEAR80 blocks {len(b80)} ({b80.net.mean():+.2f}) · live BEAR80 refusals priced {len(L)} ({L.net.mean() if len(L) else float('nan'):+.2f}, {(L.net > 0).mean() if len(L) else float('nan'):.0%} WR; no funding, modelled slip)")
BB = pd.concat([kept[["te", "xm", "net"]].assign(src="kept"), b80[["te", "xm", "net"]].assign(src="bear80"), L[["te", "xm", "net"]].assign(src="bear80_live") if len(L) else None], ignore_index=True)
BB["crowd"] = crowd(BB.te); BB = BB.rename(columns={"te": "entry_ms"})
d28 = np.arange(pd.Timestamp("2026-11-18").value // 86_400_000_000_000, pd.Timestamp("2026-12-09").value // 86_400_000_000_000 + 1)
cfg = [("① today (BEAR80 on)", BB[BB.src == "kept"]), ("② + CROWDED_SHORTS", BB[(BB.src == "kept") & ~BB.crowd]),
       ("③ BEAR80 off only", BB), ("④ BEAR80 off + CROWDED_SHORTS", BB[~BB.crowd])]
print(pd.DataFrame([dict(config=n, **path(g, d28)) for n, g in cfg]).to_string(index=False))
BB.to_csv(os.path.join(OUT, "exh_combo_b28.csv"), index=False); A.to_csv(os.path.join(OUT, "exh_combo_bt.csv"), index=False)
