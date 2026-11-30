#!/usr/bin/env python3
"""Confirmation on untouched BTC-fall days (PREREG Addendum 3). Research only. argv: rows | report"""
import importlib.util, os, sys, zlib, datetime as dt, numpy as np, pandas as pd, warnings
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore"); R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
def imp(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(R, "scripts", f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
DP = imp("DP", "ASK_VACUUM_DEEP_2026-11-30.py"); B = DP.B; FF = imp("FF", "ASK_VACUUM_FALL_FETCH_2026-11-30.py"); D = B.D; MIN = 60_000; F = DP.F
def sym(a):
    s, days = a; rows = []; rng = np.random.default_rng(zlib.crc32(s.encode()) + 11); ft = None
    for d in days:
        bd = [(d + dt.timedelta(days=j)).isoformat() for j in (-1, 0)]; kd = [(d + dt.timedelta(days=j)).isoformat() for j in (-1, 0, 1, 2)]; bk = B.cat("book", s, bd, ("a02", "a1")); kl = B.cat("k1m", s, kd, ("o", "h", "l", "c", "qv", "tb"))
        if bk is None or kl is None: continue
        t0 = B.ms(bd[0]); md = {k: pd.Series(bk[k]).rolling(1440, min_periods=60).median().shift(1).to_numpy() for k in ("a02", "a1")}; hit = (bk["a02"] < .35 * md["a02"]) & (bk["a1"] < .5 * md["a1"]); op, last = [], -10**9
        for i in np.nonzero(hit)[0]:
            if i - last >= 60:
                last = i
                if i >= 1440: op.append(i)
        if not op: continue
        if ft is None: ft, fr = B.funding(s)
        ct = np.nancumsum(np.where(np.isnan(kl["tb"]), 0, kl["tb"])); cq = np.nancumsum(np.where(np.isnan(kl["qv"]), 0, kl["qv"])); cs = lambda i: ct[i] - ct[i - 5]; ask = bk["a02"] + F * (bk["a1"] - bk["a02"]); nm = md["a02"] + F * (md["a1"] - md["a02"]); ok = np.isfinite(ask) & np.isfinite(nm); oa = np.array(op); c = np.arange(1440, 2880); c = c[ok[c] & (np.abs(c[:, None] - oa[None, :]).min(1) > 60)]; rec = [(m, "S") for m in op]
        for m in op:
            for mm in rng.choice(c, 4, replace=False) if len(c) >= 4 else []: rec.append((int(mm), f"C{m}"))
        for m, tag in rec:
            w = B.walk(kl["o"], kl["h"], kl["l"], kl["c"], m + 2, t0, ft, fr)
            if w is None: continue
            w20 = B.walk(kl["o"], kl["h"], kl["l"], kl["c"], m + 2, t0, ft, fr, slip=.20); rows.append(dict(pair=s, tag=tag, m=t0 + m * MIN, ask=ask[m], eat=cs(m) / max(nm[m] - ask[m], 1.), net=w[0], dur=w[1], why=w[2], net20=w20[0], v24=cq[m] - cq[m - 1440], r24=(kl["c"][m] / kl["c"][m - 1440] - 1) * 100))
    return rows


def rows():
    us = sorted(os.listdir(os.path.join(D, "book"))); out = []
    with ProcessPoolExecutor(9) as ex:
        for r in ex.map(sym, [(s, FF.fall_days()) for s in us], chunksize=4): out += r
    pd.DataFrame(out).to_pickle(os.path.join(D, "fall_rows.pkl")); print(len(out))


def report():
    Q = imp("Q", "ASK_VACUUM_BT_2026-11-30_report.py"); X = pd.read_pickle(os.path.join(D, "fall_rows.pkl")).drop_duplicates(["pair", "tag", "m"]); b5 = pd.read_pickle(os.path.join(D, "btc5m.pkl")); bt = b5.t.values + 300_000; at = lambda t: b5.c.values[np.clip(np.searchsorted(bt, t, "right") - 1, 0, None)]; X["b4"] = (at(X.m.values + MIN) / at(X.m.values + MIN - 4 * 3600_000) - 1) * 100; X["day"] = X.m // Q.DAY; X["S"] = X.tag == "S"
    P = X[X.S & (X.eat >= 3.64) & (X.ask >= 6000)]; K = Q.one(P)   # same order as the discovery: one per coin, then the BTC slice
    C = X[~X.S].drop_duplicates(["pair", "m"]); print("days loaded", X.day.nunique())
    def cap(g, n=5):
        op, k = [], []
        for m, d in zip(g.m.values, g.dur.values):
            op = [o for o in op if o > m]; k.append(len(op) < n)
            if k[-1]: op.append(m + (d + 3) * MIN)
        return g[np.array(k, bool)]
    for lab, q, cq in (("PRIMARY D · ALL · b4 ≤ −2", K.b4 <= -2, C.b4 <= -2), ("neighbour b4 ≤ −1.5", K.b4 <= -1.5, C.b4 <= -1.5), ("neighbour b4 ≤ −3", K.b4 <= -3, C.b4 <= -3), ("rest of the same days (b4 > −2)", K.b4 > -2, C.b4 > -2)):
        g, c = K[q].sort_values("m"), C[cq]; a = Q.ci(g.net.values, g.day); dm = g.groupby("day").net.mean(); cm = c.groupby("day").net.mean(); j = (dm - cm).dropna(); e = Q.ci(j.values, j.index); ds = g.groupby("day").net.sum(); k = cap(g); kc = Q.ci(k.net.values, k.day); W, L = g.net[g.net > 0].mean(), -g.net[g.net <= 0].mean(); n = len(g); fl = Q.wil((g.net > 0).sum(), n)
        print(f"\n{lab}: {n} · {g.day.nunique()} d · {(g.net > 0).mean():.0%} (BE {L / (W + L):.0%}) · {g.net.mean():+.2f} CI {a[0]:+.2f} … {a[1]:+.2f} · Kelly floor {fl - (1 - fl) / (W / L):+.2f} · coins {g.pair.nunique()}\n  day + {(dm > 0).sum()}/{len(dm)} = {(dm > 0).mean():.0%} · day-mean {dm.mean():+.2f} · random bucket {c.net.mean():+.2f} (n {len(c)}; day-mean {cm.mean():+.2f}) · paired Δ {j.mean():+.2f} ({e[0]:+.2f} … {e[1]:+.2f})\n  slip .20 {g.net20.mean():+.2f} · without best day {g[g.day != ds.idxmax()].net.mean():+.2f} · best day {ds.max():+.0f} of {ds.sum():+.0f} · first 5 slots {len(k)} · {(k.net > 0).mean():.0%} · {k.net.mean():+.2f} (CI {kc[0]:+.2f} … {kc[1]:+.2f})")
        if lab.startswith("PRIM"): print(g.groupby(pd.to_datetime(g.m, unit="ms").dt.strftime("%m")).net.agg(["size", "mean"]).round(2).T.to_string()); print(ds.describe().round(1).to_dict())
        g50 = g[g.groupby("day").v24.transform("size") >= 0]
    # RECORDER-LIKE / TOP 50 need the cross-section: ranks from this file's own klines at the entry hour
    us = sorted(os.listdir(os.path.join(D, "k1m"))); st = [d for d in FF.fall_days()]; rk = []
    for d in st:
        v = {}
        for s in us:
            x = [np.load(os.path.join(D, "k1m", s, f"{q}.npz")) for q in (d - dt.timedelta(days=1),) if os.path.exists(os.path.join(D, "k1m", s, f"{q}.npz"))]
            if x and int(x[0]["n"]) == 1: v[s] = np.nansum(x[0]["qv"])
        rk.append(pd.Series(v).rank(ascending=False).rename(B.ms(d.isoformat()) // Q.DAY))
    rk = pd.concat(rk, axis=1); K["vr"] = [rk.at[p, d] if p in rk.index else np.nan for p, d in zip(K.pair, K.day)]
    for lab, q in (("TOP 50 (prior-day volume)", (K.b4 <= -2) & (K.vr <= 50)), ("rest", (K.b4 <= -2) & ~(K.vr <= 50)), ("hot-like (24 h volume ≥ $5M and up ≥ 10 % in 24 h, or top 15 volume)", (K.b4 <= -2) & (((K.v24 >= 5e6) & (K.r24 >= 10)) | (K.vr <= 15)))):
        g = K[q]; print(f"{lab}: {len(g)} · {g.day.nunique()} d · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f}" if len(g) else lab)


if __name__ == "__main__": rows() if sys.argv[1] == "rows" else report()
