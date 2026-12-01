#!/usr/bin/env python3
"""ENCORE_BELOCK 2026-12-01 — breakeven / low locks on top of 5 × ATR(1h) (reports/ENCORE_OOS_2026-12-01_PREREG.md Addendum 5). argv: scratch folder (enc_wl2.pkl)"""
import importlib, os, sys
import numpy as np, pandas as pd
W = sys.argv[1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; MIN, HR, DAY = 60_000, 3_600_000, 86_400_000; FEE = .05; rng = np.random.default_rng(6)
F = pd.read_pickle(f"{W}/enc_wl2.pkl"); F = F[~((F.taker24h <= .503) & (F.vol24_7d > 1.613))]; F = F[(F.nm == "OOS") | ~(F.R < 1)].sort_values("ent_t").reset_index(drop=True)
sys.argv = [sys.argv[0], W]; C = importlib.import_module("HT_GOOD_COIN_2026-12-01").C; S = importlib.import_module("scout_ht_encore130_677")
CELLS = [(x, f) for x in (10, 15, 20, 30) for f in (-5, 0, 5) if not (x == 10 and f == 5)]
def one(r):
    a = C.k1m(r["pair"], int(r["te"]) - 9 * DAY, int(r["te"]) + 8 * DAY); a = C.grid(a, int(a["t"][0]), int(a["t"][-1]) + MIN); t, o, h, l, c = (a[k] for k in ("t", "o", "h", "l", "c")); q = int(np.searchsorted(t, r["ent_t"])); n = min(len(t), q + 7200); E = o[q] * 1.001; hs = E * (100 - 10 + FEE) / (100 - FEE); atr = S.atr1h(dict(t=t, h=h, l=l, c=c)); pk = np.maximum.accumulate(np.r_[E, h[q:n]])[:-1]; base = np.fmax(pk - 5 * atr[q:n], hs); lo, op = l[q:n], o[q:n]; ft, fr = C.funding(r["pair"])
    def net(ln):
        z = np.nonzero(lo <= ln)[0]; i = int(z[0]) if len(z) else n - q - 1; px = min(ln[i], op[i]) if len(z) else c[n - 1]; px *= .999; m = (ft > t[q]) & (ft <= t[q + i] + MIN - 1); f = -sum(x * o[min(np.searchsorted(t, s), n - 1)] / E * 100 for s, x in zip(ft[m], fr[m])); return (px / E - 1) * 100 - FEE - FEE * px / E + f
    d = dict(b=net(base))
    for x, f in CELLS: fl = E * (100 + f + FEE) / (100 - FEE) / .999; d[f"{x}/{f}"] = net(np.where(pk >= E * (1 + x / 100), np.fmax(base, fl), base))
    return d
D = pd.DataFrame([one(r) for r in F.to_dict("records")]); print("parity 5xATR", np.abs(D.b - F.A5).median().round(3), (np.abs(D.b - F.A5) > .2).sum(), "rows > 0.2 of", len(D)); V = D.clip(-100, 100).sub(D.b.clip(-100, 100), axis=0); yy = pd.to_datetime(F.te, unit="ms").dt.year.values
o = F.nm.eq("OOS").values; days = (F.te // DAY).values; X = V[[f"{x}/{f}" for x, f in CELLS]].values
def bmax(x, dd, n=2000):
    g = pd.DataFrame(x - x.mean(0)).groupby(dd).sum().values; k = pd.Series(1, index=dd).groupby(level=0).sum().values; i = rng.integers(0, len(g), (n, len(g))); return np.array([(g[j].sum(0) / k[j].sum()).max() for j in i])
nu = bmax(X[o], days[o])
for z, (x, f) in enumerate(CELLS):
    v = X[:, z]; wo = lambda a: np.sort(a)[:-3].mean(); d = v[~o]; e = v[o]; print(f"+{x} → floor {f:+d}: DEV N {len(d)} Δ {d.mean():+.2f} (2025 {v[~o & (yy == 2025)].mean():+.2f}, 2026 {v[~o & (yy == 2026)].mean():+.2f}, w/o3 {wo(d):+.2f}) avg {D.b[~o].mean():+.2f} → {D[f'{x}/{f}'][~o].mean():+.2f} WR {(D.b[~o] > 0).mean():.0%} → {(D[f'{x}/{f}'][~o] > 0).mean():.0%} | OOS Δ {e.mean():+.2f} (w/o3 {wo(e):+.2f}) p {np.mean(nu >= e.mean()):.2f} avg {D.b[o].mean():+.2f} → {D[f'{x}/{f}'][o].mean():+.2f} WR {(D.b[o] > 0).mean():.0%} → {(D[f'{x}/{f}'][o] > 0).mean():.0%}")
