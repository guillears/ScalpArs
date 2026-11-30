#!/usr/bin/env python3
"""H4 ask vacuum — 2D around N2 (PREREG Addendum 15, research only, already-seen rows only). Run: venv/bin/python -I <this file>"""
import contextlib, importlib.util, io, os
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(ROOT, "scripts", f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
T2 = mod("t2", "H4_ASK_VACUUM_THEORY2_2026-11-30.py"); Q = mod("q", "H4_ASK_VACUUM_2D_2026-11-24.py")
MINC, NP = 20, 1000
with contextlib.redirect_stdout(io.StringIO()): z = T2.main(write=False)
z = z.sort_values("minute").reset_index(drop=True); z["ask_bid_ratio_05"] = z.rb_ask_usd_05 / z.rb_bid_usd_05
A = ["eaten", "sold", "netbuy", "buyshare", "buy5"]
B = [c for c in z.columns if c.startswith(("rb_", "mk_", "oi_", "top_", "global_", "taker_", "fb_")) and pd.api.types.is_numeric_dtype(z[c]) and z[c].notna().mean() >= .3 and z[c].nunique() > 3 and c not in ("rb_mid", "rb_mark")]
B += ["ask_bid_ratio_05"] + [c for _, c, _, _ in T2.LINES if c not in A]
num = A + [b for b in B if b not in A]; X = z[num].to_numpy(float); Cv = (~np.isnan(X)).astype(float); med = np.nanmedian(X, 0)
H = np.where(np.isnan(X), 0., (X > med).astype(float)); H[:, num.index("persist")] = np.where(np.isnan(X[:, num.index("persist")]), 0., (X[:, num.index("persist")] > .5).astype(float))
pairs = [(i, j) for i in range(len(A)) for j in range(len(num)) if j > i]
pi, pj = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]); rng = np.random.default_rng(15); w = z.h4.to_numpy(); day = z.day.to_numpy()
def best(y):
    r = Q.quad_t(H, Cv, y); o = []
    for nm, (tt, n, rn, m1, m2) in r.items():
        ok = (n[pi, pj] >= MINC) & (rn[pi, pj] >= MINC) & np.isfinite(tt[pi, pj]); o.append(np.where(ok, np.abs(tt[pi, pj]), 0.))
    return np.array(o), r
def perm(y, mode):
    v = y.copy(); ix = np.where(~np.isnan(y))[0]
    if mode == "rot": v[ix] = np.roll(y[ix], rng.integers(40, len(ix) - 40)); return v
    for k in np.unique(w[ix]): q = ix[w[ix] == k]; v[q] = y[q][rng.permutation(len(q))]
    return v
rows = []
for o, mode in (("net24", "rot"), ("dnet24", "win"), ("net4", "rot"), ("dnet4", "win"), ("net24", "win"), ("net4", "win")):
    y = z[o].to_numpy(float); b, r = best(y); nl = np.array([best(perm(y, mode))[0].max() for _ in range(NP)]); bar = np.percentile(nl, 95)
    one = np.nanmax([abs(T2.tst(y[(z[c] > z[c].median()) & ~np.isnan(y)], y[~(z[c] > z[c].median()) & z[c].notna() & ~np.isnan(y)])) for c in A])
    print(f"\n== {o} (null {mode}): {len(pairs)} pairs x 4 quadrants · best |t| {b.max():.2f} · 95 % luck bar {bar:.2f} · family p {(nl >= b.max()).mean():.3f} · best single |t| {one:.2f}")
    for q, k in zip(*np.unravel_index(np.argsort(-b, axis=None)[:8], b.shape)):
        nm = list(r)[q]; i, j = pi[k], pj[k]; tt, n, rn, m1, m2 = (u[i, j] for u in r[nm]); ha = H[:, i] if nm[0] == "h" else (1 - H[:, i]) * Cv[:, i]; hb = H[:, j] if nm[1] == "h" else (1 - H[:, j]) * Cv[:, j]; m = (ha * hb) > 0; m &= ~np.isnan(y)
        wr = (z.net24 if "24" in o else z.net4)[m]; g = z[m]; dd = g.groupby("day")[o].mean().round(2).to_dict(); c1 = g.groupby("pair")[o].sum().sort_values(ascending=False); rest = [n_ for n_ in [tt]]
        rows.append(dict(o=o, mode=mode, a=num[i], b=num[j], q=nm, n=int(n), cell=m1, rest=m2, t=tt, p=(nl >= abs(tt)).mean()))
        print(f"  {num[i]}×{num[j]} {nm}: {int(n)} · WR {(wr > 0).mean():.0%} · {m1:+.2f} vs rest {m2:+.2f} (t {tt:+.2f}, luck p {(nl >= abs(tt)).mean():.2f}) · days {dd} · coins {g.pair.nunique()} · top 3 coins {c1.head(3).sum() / max(c1.sum(), 1e-9):.0%} of Σ")
pd.DataFrame(rows).to_csv(os.path.join(ROOT, "reports/H4_ASK_VACUUM_2D_N2_2026-11-30.csv"), index=False)
