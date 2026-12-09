#!/usr/bin/env python3
"""HT backtest audit (operator 12-09: "audit the backtest of HT, make sure all current filters are really applied"). Research only.
Source = reports/HT_FILTER_THEORY_AUDIT_2026-11-28.csv BACKTEST rows (the DL 655 set: 1,142 unfiltered WILLY rebuild HT signals 2025-01 → 2026-11-17,
priced at today's exit +6 maker / −4 / 24 h, 1m, 0.10 stop slip, fees, real funding). Steps: ① the gates as B28 read them (FS off · dip ≥ 0.7 ·
BU off) ② + one position per coin (a kept entry while the coin's previous kept trade is still open is skipped — the engine's pair-held rule)
③ + MARKET_CRASH (DL 693; state from services.market_crash.state, reports/ENCORE_CRASH_2026-12-09_data/crash_hours.pkl) ④ parity: backtest rows
vs REAL HT fills (MASTER_POOL_stacked + B28 today_stack) matched on pair ± 15 min — recall and P&L gap. DCR at one size 0.75 × 0.24375 × 5."""
import os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
A = A[A.cohort == "BACKTEST"].sort_values("te").reset_index(drop=True)
A["FS"], A["BU"] = A.FS.astype(bool), A.BU.astype(bool); A["dipn"] = pd.to_numeric(A.dip, errors="coerce")
H = pd.read_pickle(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data", "crash_hours.pkl")).sort_values("t")
i = np.searchsorted(H.t.values, A.te.values, side="right") - 1
A["crash"] = H.on.values[np.clip(i, 0, len(H) - 1)] == 1
X = 0.75 * 0.24375 * 5
def one_per_coin(g):
    keep, busy = [], {}
    for r in g.itertuples():
        if r.te < busy.get(r.pair, -1): keep.append(False); continue
        keep.append(True); busy[r.pair] = r.xt
    return np.array(keep, bool)
def stat(g, lab):
    if not len(g): print(f"{lab:58s} 0"); return
    d = pd.to_datetime(g.xt, unit="ms").dt.normalize(); D = pd.date_range(pd.to_datetime(A.te.min(), unit="ms").normalize(), pd.Timestamp("2026-11-17"))
    r = (g.net * X / 100).groupby(d.values).sum().reindex(D).fillna(0); e = np.r_[1, (1 + r).cumprod()]
    hs = " · ".join(f"{h} {len(x)}·{x.net.mean():+.2f}" for h, x in g.groupby("half"))
    print(f"{lab:58s} {len(g):4d} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f} · w/o best 3 {g.net.sort_values().iloc[:-3].mean():+.2f} · "
          f"DCR {(e[-1] ** (1 / len(D)) - 1) * 100:+.3f} %/d · DD {(e / np.maximum.accumulate(e) - 1).min() * 100:.0f} %  [{hs}]")
print(f"signals {len(A)} · dip from the true spike high on {A.dip_known.notna().mean():.0%} (FS-kept rows {A[~A.FS].dip_known.notna().mean():.0%})")
k1 = A[~A.FS & (A.dipn >= 0.7) & ~A.BU]; stat(k1, "① FS · dip ≥ 0.7 · BURST (as B28 read it)")
k2 = k1[one_per_coin(k1)]; stat(k2, "② + one position per coin")
k3 = k2[~k2.crash.values]; stat(k3, "③ + MARKET_CRASH  (= today's stack, the modelled part)")
stat(k2[k2.crash.values], "   blocked by MARKET_CRASH")
k4 = k1[~k1.crash.values]; k4 = k4[one_per_coin(k4)]; stat(k4, "③' MARKET_CRASH first, then one per coin")
# ④ real fills vs backtest — CONTEXT ONLY: MASTER_POOL's stack_pct prices HT on WILLY's OLD +1.25 exit (stack 11-17a), so its gap to the
#   backtest's +6 exit is an exit-era mismatch, not a parity failure. The valid parity read is ④b (real fills re-priced at TODAY's exit).
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
m = m[m.entry_strategy == "FRENZY_WILLY_HT"].copy()
m["te"] = [pd.Timestamp(str(x)[:19]).value // 10**6 for x in m.opened_at]; m["real"] = pd.to_numeric(m.stack_pct, errors="coerce"); m["kept_real"] = m.stack_keep.astype(bool)
lo, hi = A.te.min(), A.te.max(); m = m[(m.te >= lo) & (m.te <= hi)]
rows = []
for r in m.itertuples():
    c = A[(A.pair == r.pair) & ((A.te - r.te).abs() <= 15 * 60_000)]
    rows.append(dict(pair=r.pair, te=r.te, kept_real=r.kept_real, real=r.real, found=len(c) > 0,
                     bt=(c.iloc[(c.te - r.te).abs().argmin()].net if len(c) else np.nan),
                     bt_kept=(bool((~c.FS & (c.dipn >= 0.7) & ~c.BU).iloc[(c.te - r.te).abs().argmin()]) if len(c) else None)))
P = pd.DataFrame(rows)
print(f"\n④ real HT fills inside the backtest window: {len(P)} (kept on today's stack {int(P.kept_real.sum())}) · found in the backtest ± 15 min: {int(P.found.sum())}")
f = P[P.found & P.real.notna()]
print(f"   matched {len(f)}: real {f.real.mean():+.2f} vs backtest {f.bt.mean():+.2f} · same sign {(np.sign(f.real) == np.sign(f.bt)).mean():.0%} · "
      f"|gap| ≤ 0.5 pt {((f.real - f.bt).abs() <= 0.5).mean():.0%}")
fk = f[f.kept_real]
print(f"   real-kept matched {len(fk)}: real {fk.real.mean():+.2f} vs backtest {fk.bt.mean():+.2f} · backtest's own gates keep {int(fk.bt_kept.sum())} of them")
nf = P[~P.found]; print(f"   NOT in the backtest: {len(nf)} · real avg {nf.real.mean():+.2f} (kept {int(nf.kept_real.sum())})")
w = A[(A.te >= m.te.min())]; wk = w[~w.FS & (w.dipn >= 0.7) & ~w.BU]
print(f"   backtest kept signals over the same weeks: {len(wk)} · avg {wk.net.mean():+.2f}  vs real kept fills {int(P.kept_real.sum())} · {P[P.kept_real].real.mean():+.2f}")
P.to_csv(os.path.join(R, "reports", "HT_BACKTEST_AUDIT_2026-12-09_parity.csv"), index=False)

# ④b the right comparison: real HT fills RE-PRICED at today's exit (+6 / −4 / 24 h — the B28 HT step's ht_cohort.csv, net), not MASTER_POOL's
# stack_pct (stack 11-17a priced HT on WILLY's old exit — "HT runs WILLY's exit")
Hc = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "ht_cohort.csv"), low_memory=False)
Hc["te"] = [pd.Timestamp(str(x)[:19]).value // 10**6 for x in Hc.op]; Hc = Hc[(Hc.te >= lo) & (Hc.te <= hi) & Hc.net.notna()]
q = []
for r in Hc.itertuples():
    c = A[(A.pair == r.pair) & ((A.te - r.te).abs() <= 15 * 60_000)]
    if len(c):
        j = (c.te - r.te).abs().argmin(); q.append(dict(real=r.net, bt=c.net.iloc[j], kept=pd.isna(r.blk), bt_kept=bool((~c.FS & (c.dipn >= 0.7) & ~c.BU).iloc[j])))
    else:
        q.append(dict(real=r.net, bt=np.nan, kept=pd.isna(r.blk), bt_kept=None))
Q = pd.DataFrame(q); f = Q[Q.bt.notna()]
print(f"\n④b real HT fills in the window, re-priced at TODAY's exit: {len(Q)} · found in the backtest {len(f)} · real {f.real.mean():+.2f} vs backtest "
      f"{f.bt.mean():+.2f} · same sign {(np.sign(f.real) == np.sign(f.bt)).mean():.0%} · |gap| ≤ 0.5 pt {((f.real - f.bt).abs() <= 0.5).mean():.0%}")
fk = f[f.kept]; print(f"    kept by today's filters on the real stamps: {len(fk)} · real {fk.real.mean():+.2f} vs backtest {fk.bt.mean():+.2f} · the backtest's gates keep "
      f"{int(fk.bt_kept.sum())} · and keep {int((f.bt_kept & ~f.kept).sum())} the real stamps block")
print(f"    not in the backtest: {int(Q.bt.isna().sum())} · real {Q[Q.bt.isna()].real.mean():+.2f}")

# ④c the backtest's KEPT signals over the live weeks: taken live (a real HT fill ± 15 min) vs never taken
real_t = pd.concat([m[["pair", "te"]], Hc[["pair", "te"]]]).drop_duplicates()
t0 = min(m.te.min(), Hc.te.min()); W = k3[k3.te >= t0].copy()
W["taken"] = [bool(((real_t.pair == r.pair) & ((real_t.te - r.te).abs() <= 15 * 60_000)).any()) for r in W.itertuples()]
for lab, g in (("taken live", W[W.taken]), ("never taken live", W[~W.taken])):
    print(f"④c backtest kept since the first live HT fill ({pd.to_datetime(t0, unit='ms'):%Y-%m-%d}) — {lab}: {len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}")
W.to_csv(os.path.join(R, "reports", "HT_BACKTEST_AUDIT_2026-12-09_livewindow.csv"), index=False)
