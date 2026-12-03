#!/usr/bin/env python3
"""ENCORE_TRAIL 2026-12-03 — reports/ENCORE_TRAIL_2026-12-03_PREREG.md. Re-walks the DL 677 ≥ $130M re-buys on the same 1m paths / booking as ENCORE_EXIT_2026-12-01 and adds
FROZEN (5 × ATR measured at entry). A5 (today) is recomputed for parity; RATCHET re-walked too (parity with the stored ratchet0@0). argv: scratch folder. Research only."""
import importlib, os, sys
import numpy as np, pandas as pd
W = sys.argv[1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]
sys.argv = [sys.argv[0], W, "none"]; EX = importlib.import_module("ENCORE_EXIT_2026-12-01"); MIN, DAY, FEE, CUT = EX.MIN, EX.DAY, EX.FEE, EX.CUT
sys.argv = [sys.argv[0], W]; GC = importlib.import_module("HT_GOOD_COIN_2026-12-01"); C = GC.C; S130 = importlib.import_module("scout_ht_encore130_677")


def run(G, q, ft, fr):
    t, o, h, l, c = (G[k] for k in ("t", "o", "h", "l", "c")); n = min(len(t), q + 7200); E = o[q] * 1.001; hs = E * (100 - 10 + FEE) / (100 - FEE); atr = S130.atr1h(dict(t=t, h=h, l=l, c=c))
    pk = np.maximum.accumulate(np.r_[E, h[q:n]])[:-1]; A = pk - 5 * atr[q:n]; lo, op = l[q:n], o[q:n]; N = n - q
    def book(i, px): px *= .999; m = (ft > t[q]) & (ft <= t[q + i] + MIN - 1); f = -sum(r * o[min(np.searchsorted(t, x), n - 1)] / E * 100 for x, r in zip(ft[m], fr[m])); return ((px / E - 1) * 100 - FEE - FEE * px / E + f, i / 60)
    def ex(line):
        z = np.nonzero(lo <= line)[0]
        return book(z[0], min(line[z[0]], op[z[0]])) if len(z) else book(N - 1, c[n - 1])
    a0 = atr[q]
    out = dict(A5=ex(np.fmax(A, hs)), RATCHET=ex(np.fmax(np.fmax(A, hs), np.maximum.accumulate(np.where(np.isfinite(A), A, -np.inf)))),
               FROZEN=ex(np.fmax(pk - 5 * a0, hs)) if np.isfinite(a0) else (np.nan, np.nan))
    return out, (pk[-1] / E - 1) * 100 if N else np.nan


rows = []
for nm in ("DEV", "DEVW", "OOS"):
    U = pd.read_pickle(os.path.join(W, f"enc_{nm}_B.pkl")); U = U[(U.trg == "UP10") & (U.usd24 >= CUT)]
    for r in U.to_dict("records"):
        p, te = r["pair"], int(r["te"]); a = C.k1m(p, te - 2 * DAY, te + 10 * DAY); a = C.grid(a, max(te - 2 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN))
        G = dict(t=a["t"], o=a["o"], h=a["h"], l=a["l"], c=a["c"]); q = int(np.searchsorted(G["t"], r["ent_t"])); ft, fr = C.funding(p)
        if q < 1500: continue
        z, pkg = run(G, q, ft, fr); rows.append(dict(nm=nm, pair=p, te=te, ent_t=r["ent_t"], R=r["R"], a5_study=r["5xATR1h"][0], peak=pkg, **{k: v[0] for k, v in z.items()}, **{k + "_h": v[1] for k, v in z.items()}))
    print(nm, "done", len(rows), flush=True)
F = pd.DataFrame(rows); F.to_pickle(os.path.join(W, "enc_trail.pkl")); print("parity A5 vs study max |Δ|", (F.A5 - F.a5_study).abs().max().round(3))
