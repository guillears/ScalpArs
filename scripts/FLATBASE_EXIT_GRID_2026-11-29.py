#!/usr/bin/env python3
"""FLATBASE: smaller TP / tighter stop / trailing, re-read with the fills closed since 11-27 (research only). Prior: FB_TP_GRID 11-21 (TP 3–10), DL 390 shadows
(TP 1–3 x SL 2–10), DL 603, FB_THEORY_EXIT (trails, locks), no-progress stops. New = the batch fills. Grid frozen here: TP {1,2,3,4,5,6} x SL {3,4,5,6,8,10};
trail arm {1,2,3} x give-back {0.5,1,2} (pp from best, TP 5 kept, stop 10); breakeven after +{2,3}. 5m, stop first, taker 0.05 / maker 0.02, slip max(row, 0.10), real funding
to the exit; the price stop (funding-stop and net TP not modelled — same for every cell). Null: day-block bootstrap of the best cell's Δ re-centred, pick-the-best."""
import os, pickle, sys, importlib.util, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.environ["FS_SCRATCH"]; HR = 3_600_000; BAR = 300_000
sp = importlib.util.spec_from_file_location("np27", os.path.join(HERE, "FLATBASE_NOPROGRESS_STOP_2026-11-27.py")); NP = importlib.util.module_from_spec(sp); sp.loader.exec_module(NP); ET, C0, HOL = NP.ET, NP.C, NP.HOL
eps, Fu = pickle.load(open(os.path.join(SC, "fb_eps.pkl"), "rb")); rng = np.random.default_rng(1129)
def walk(e, tp=5., sl=10., arm=None, gb=None, be=None):
    t, o, h, l, c = e["arrs"]; j0, E = e["j0"], e["E"]; sx = max(e["sx"], ET.STOP_SLIP_MIN); last = min(len(t) - 1, j0 + ET.HOLD_B - 1); best = 0.; stop = E * (1 + sl / 100); P = E * (1 - tp / 100)
    for j in range(j0, last + 1):
        st = stop
        if arm is not None and best >= arm: st = min(st, E * (1 - (best - gb) / 100))          # best of PRIOR bars only
        if be is not None and best >= be: st = min(st, E)
        if h[j] >= st: X = max(st, o[j]) * (1 + sx / 100); fx = ET.TAKER; break
        if l[j] <= P: X = min(P, o[j]); fx = ET.MAKER; break
        best = max(best, (1 - l[j] / E) * 100)
    else: X = c[last] * (1 + sx / 100); fx = ET.TAKER; j = last
    tx = int(t[j]) + BAR; fu, _ = C0.fund(Fu, e["pair"], e["te"] + 10_000, tx); return (1 - X / E) * 100 - ET.TAKER - fx + fu, tx
src = np.array([e["src"] for e in eps]); te = np.array([e["te"] for e in eps]); day = te // 86_400_000
CE = {f"TP {tp} / SL {sl}": dict(tp=tp, sl=sl) for tp in (1., 2., 3., 4., 5., 6.) for sl in (3., 4., 5., 6., 8., 10.)}
CE.update({f"trail arm {a} gb {g}": dict(arm=a, gb=g) for a in (1., 2., 3.) for g in (.5, 1., 2.)}); CE.update({f"BE after +{b}": dict(be=b) for b in (2., 3.)})
N, TX = {}, {}
for k, kw in CE.items(): w = [walk(e, **kw) for e in eps]; N[k], TX[k] = np.array([x[0] for x in w]), np.array([x[1] for x in w])
B = "TP 5.0 / SL 10.0"; bt = src == "BT"
def dc(k, m):
    d = pd.to_datetime(TX[k][m], unit="ms").normalize(); r = (pd.Series(N[k][m]) * .61 / 100).groupby(d).sum(); r = r.reindex(pd.date_range(pd.to_datetime(te[m].min(), unit="ms").normalize(), d.max()), fill_value=0.); e = (1 + r).cumprod(); return f"DCR {(e.iloc[-1] ** (1 / len(r)) - 1) * 100:+.2f} DD {(e / e.cummax().clip(lower=1) - 1).min() * 100:.0f}"
s = lambda v: f"{(v > 0).mean():.0%} {v.mean():+.2f}"
def boot(d): g = pd.Series(d).groupby(day[bt]).sum().values; n = pd.Series(d).groupby(day[bt]).size().values; ix = rng.integers(0, len(g), (2000, len(g))); return (g[ix].sum(1) / n[ix].sum(1) > 0).mean()
print("N", {k: int((src == k).sum()) for k in ("MASTER", "BATCH", "BT")})
for k in CE:
    v = N[k]; print(f"{k:18} | master {s(v[src == 'MASTER'])} {dc(k, src == 'MASTER')} | batch {s(v[src == 'BATCH'])} {dc(k, src == 'BATCH')} | real {s(v[~bt])} | BT {s(v[bt])} {dc(k, bt)} Δ {(v - N[B])[bt].mean():+.2f} HOLDOUT Δ {(v - N[B])[bt & (te >= HOL)].mean():+.2f} P {boot((v - N[B])[bt]):.2f}")
