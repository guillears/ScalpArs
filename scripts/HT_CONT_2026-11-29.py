#!/usr/bin/env python3
"""HT_CONT_2026-11-29 — see reports/HT_CONT_2026-11-29_PREREG.md (research only). argv: htmoon.pkl (scratch; its folder holds htmoon_oos.pkl, htmoon_paths.pkl, ht65.pkl)"""
import importlib, itertools, os, pickle, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; PK = sys.argv[1]; W = os.path.dirname(PK); sys.argv = [sys.argv[0], os.path.join(W, "ht65.pkl")]
HM = importlib.import_module("HT_MOONSHOT_2026-11-29"); C, MIN, HR, DAY = HM.C, HM.MIN, HM.HR, HM.DAY; TK, MK = HM.TK, HM.MK; rng = np.random.default_rng(11)
EX = {}
for t, s in itertools.product((6, 10, 20, 30), (4, 6, 8, 10)): EX[f"TP{t}/SL{s}"] = ("tp", t, s)
for g, a, s in itertools.product((.3, .5), (10, 20), (6, 10)): EX[f"gb{int(g*100)}@{a}/SL{s}"] = ("gb", g, a, s)
for s in (6, 10): EX[f"4atr/SL{s}"] = ("atr", 4, s)
TRG = ["AT_TP", "NEWHIGH", "NEWHIGH_VOL", "UP10", "UP15", "UP20", "UP30", "PB10", "PB15", "PB20", "RECLAIM"]


def bars5(g):
    b = g["t"] // (5 * MIN); e = np.nonzero(np.diff(b))[0]                   # index of the last 1m bar of each finished 5m bar
    st = np.r_[0, e[:-1] + 1]; return e, st


def triggers(g, E, j):
    """→ {name: 1m index of the ENTRY bar (next open)}"""
    out = {"AT_TP": j + 1}; e, st = bars5(g); lim = j + 1440; pk = np.maximum.accumulate(g["h"]); c, h = g["c"], g["h"]; lo = g["l"]; e5 = [(a, b) for a, b in zip(st, e) if b > j + 4 and b < min(lim, len(g["t"]) - 2)]; qv5 = {b: g["qv"][a:b + 1].sum() for a, b in zip(st, e)}; pr = {b: None for _, b in e5}
    keys = list(e); pos = {b: i for i, b in enumerate(keys)}
    for a, b in e5:
        i = pos[b]
        if "NEWHIGH" not in out and c[b] > pk[a - 1]: out["NEWHIGH"] = b + 1
        if "NEWHIGH_VOL" not in out and c[b] > pk[a - 1] and i >= 12:
            m = np.mean([qv5[k] for k in keys[i - 12:i]])
            if m > 0 and qv5[b] >= 2 * m: out["NEWHIGH_VOL"] = b + 1
        for x in (10, 15, 20, 30):
            if f"UP{x}" not in out and c[b] >= E * (1 + x / 100): out[f"UP{x}"] = b + 1
        for x in (10, 15, 20):
            if f"PB{x}" not in out and pk[b] >= E * (1 + x / 100):
                k = int(np.argmax(h[:a])); pb = lo[k:a].min() if a > k else np.inf
                if pb <= h[k] * .95 and i >= 1 and c[b] > h[st[i - 1] if i else a:a].max(): out[f"PB{x}"] = b + 1
        if "RECLAIM" not in out and lo[j + 1:a].min(initial=np.inf) < E * 1.02 and c[b] > E * 1.0607: out["RECLAIM"] = b + 1
    return out


def exits(g, q, atr):
    n = min(len(g["t"]), q + 1440); o = {}
    if n - q < 3: return None
    E = g["o"][q] * 1.001; F = g["fund"] - g["fund"][q]; h, l, op, c = g["h"][q:n], g["l"][q:n], g["o"][q:n], g["c"][q:n]; full = n - q >= 1438
    pk = np.maximum.accumulate(np.r_[E, h])[:-1]
    for nm, s in EX.items():
        sl = s[-1]; st = np.full(len(h), E * (100 - sl + TK) / (100 - TK)); tp = None
        if s[0] == "tp": tp = E * (100 + s[1] + TK) / (100 - MK)
        elif s[0] == "gb": gain = pk / E - 1; st = np.where(gain * 100 >= s[2], np.maximum(st, E * (1 + gain * (1 - s[1]))), st)
        else:
            if not np.isfinite(atr): return None
            st = np.maximum(st, pk * (1 - s[1] * atr / 100))
        hs = np.nonzero(l <= st)[0]; ht = np.nonzero(h >= tp * 1.0005)[0] if tp else []; a = hs[0] if len(hs) else 10 ** 9; b = ht[0] if len(ht) else 10 ** 9
        if a == b == 10 ** 9: k = len(h) - 1; v = (c[k] * .999 / E - 1) * 100 - TK * 2; w = "time" if full else "OPEN"
        elif a <= b: k = a; v = (min(st[a], op[a]) * .999 / E - 1) * 100 - TK * 2; w = "stop"
        else: k = b; v = s[1]; w = "TP"
        o[nm] = (v + F[q + k], int(g["t"][q + k] // DAY), w)
    return o


def one(rec, g, E):
    w, j, n0 = HM.base(g, E, 24, 6.0)
    if w != "TP" or j + 3 >= len(g["t"]): return []
    tr = triggers(g, E, j); rows = []
    for nm, q in tr.items():
        if q >= len(g["t"]) - 3: continue
        a = HM.atr15(g, q); x = exits(g, q, a)
        if x: rows.append({**rec, "trg": nm, "qi": int(q), "ent_t": int(g["t"][q]), "up": (g["o"][q] / E - 1) * 100, **{k: v for k, v in x.items()}})
    hi = min(len(g["t"]) - 5, j + 1440)
    for q in rng.integers(j + 5, max(hi, j + 6), 10):
        a = HM.atr15(g, int(q)); x = exits(g, int(q), a)
        if x: rows.append({**rec, "trg": "RANDOM", "qi": int(q), "ent_t": int(g["t"][q]), "up": (g["o"][q] / E - 1) * 100, **{k: v for k, v in x.items()}})
    return rows


def main():
    Z = pd.read_pickle(PK); Z = Z[Z.src == "BT"]; O = pd.read_pickle(os.path.join(W, "htmoon_oos.pkl")); D = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_bt_ht_1129.pkl")); em = {(p, t): e for p, t, e in zip(D.pair, D.te, D.E)}
    jobs = [("PASS", p, int(t), float(em[(p, t)])) for p, t, w in zip(Z.pair, Z.te, Z.TODAY.str[2]) if w == "TP"] + [("REFUSED", p, int(t), float(e)) for p, t, e, w in zip(O.pair, O.te, O.E, O.TODAY.str[2]) if w == "TP"]
    need = {(p, ds) for _, p, t, _ in jobs for ds in C.days_of(t - 6 * HR, t + 3 * DAY)}; miss = [q for q in need if not os.path.exists(os.path.join(C.K1, q[0], q[1] + ".npz"))]; print("jobs", len(jobs), "fetch", len(miss), flush=True)
    with ThreadPoolExecutor(12) as ex: list(ex.map(lambda q: C.fetch_kday(*q), miss))
    C._KC.clear(); rows = []
    for src, p, t, E in jobs:
        a = C.k1m(p, t - 6 * HR, t + 3 * DAY)
        if a is None: continue
        gg = C.grid(a, t - 6 * HR, min(t + 3 * DAY, int(a["t"][-1]) + MIN)); ft, fr = C.funding(p); g = HM.arr({k: gg[k] for k in "tohlc"}, t, ft, fr, E); g["qv"] = gg["qv"][gg["t"] >= t]; rows += one(dict(src=src, pair=p, te=t), g, E)
    PATH = pickle.load(open(os.path.join(W, "htmoon_paths.pkl"), "rb")); t65 = pd.read_pickle(os.path.join(W, "ht65.pkl")); oo = pd.concat([pd.read_csv(os.path.join(R, "exports_archive", f), low_memory=False, usecols=lambda c: c in ("opened_at", "pair", "entry_strategy", "entry_price", "status")) for f in sorted(os.listdir(os.path.join(R, "exports_archive"))) if f.startswith("scalpars_orders_")]); oo = oo[(oo.entry_strategy == "FRENZY_WILLY_HT") & (oo.status == "CLOSED")]; px = {(a, b): c for a, b, c in zip(oo.opened_at.astype(str).str[:16], oo.pair, oo.entry_price)}
    for r in t65.to_dict("records"):
        a, ft, fr = PATH[(r["pair"], r["te"])]; E = float(px[(r["opened"], r["pair"])]); te = int(r["te"])
        if r["pair"] == "EVAAUSDT" and r["opened"] >= "2026-11-29": a, ft, fr = HM.live_path("EVAAUSDT", te)
        g = HM.arr(a, te, ft, fr, E); g["qv"] = a["qv"][a["t"] >= te]; rows += one(dict(src="REAL", pair=r["pair"], te=te, era=r["era"], kept=not (r["FS"] or r["NH"] or r["BU"])), g, E)
    X = pd.DataFrame(rows); X.to_pickle(os.path.join(W, "htcont.pkl")); print("rows", len(X))


def report():
    X = pd.read_pickle(os.path.join(W, "htcont.pkl")); cut = pd.Timestamp("2026-01-01").value // 10**6; X["y26"] = X.te >= cut; X["half"] = [f"{q.year}-H{1 if q.month <= 6 else 2}" for q in pd.to_datetime(X.te, unit="ms")]; X["day"] = X.te // DAY; B = X[X.src != "REAL"]; RR = X[X.src == "REAL"]; ex11 = ~((RR.pair == "EVAAUSDT") & (pd.to_datetime(RR.te, unit="ms") >= "2026-11-29"))
    print("trigger counts", B.groupby("trg").size().to_dict(), "REAL", RR.groupby("trg").size().to_dict()); rows = []; mats = {}
    for tr in TRG:
        b = B[B.trg == tr]; r = RR[RR.trg == tr]; rnd = B[B.trg == "RANDOM"]
        for e in EX:
            v = b[e].str[0].astype(float); s = np.sort(v)[::-1]; rv = r[e].str[0].astype(float); k = rv[ex11.loc[r.index]]; mk = r.kept.astype(bool) if len(r) else []
            rows.append(dict(trg=tr, exit=e, N=len(v), WR=(v > 0).mean(), avg=v.mean(), med=v.median(), wo3=s[3:].sum() / len(s), y25=v[~b.y26].mean(), y26=v[b.y26].mean(), hp=int((v.groupby(b.half).mean() > 0).sum()), ps=v[b.src == "PASS"].mean(), rf=v[b.src == "REFUSED"].mean(), rand=rnd[e].str[0].astype(float).mean(), rN=len(rv), real=rv.mean(), realx=k.mean(), realWR=(rv > 0).mean(), realkept=rv[mk].mean() if len(rv) else np.nan, evaa=rv[~ex11.loc[r.index]].mean())); mats[(tr, e)] = v.groupby(b.day).sum(), len(v)
    T = pd.DataFrame(rows); days = np.unique(B.day); A = np.stack([mats[(a, e)][0].reindex(days, fill_value=0).values for a, e in zip(T.trg, T.exit)], 1); NN = np.array([mats[(a, e)][1] for a, e in zip(T.trg, T.exit)]); obs = A.sum(0) / NN; BN = 2000; bs = np.empty((BN, len(T)))
    for i in range(BN): k = rng.integers(0, len(A), len(A)); bs[i] = A[k].sum(0) / NN
    sd = bs.std(0) + 1e-9; nl = ((bs - obs) / sd).max(1); T["t"] = obs / sd; T["fw"] = [(nl >= q).mean() for q in T.t]
    T["pass"] = (T.y25 > 0) & (T.y26 > 0) & (T.hp >= 3) & (T.wo3 > 0) & (T.fw <= .10) & (T.avg > T["rand"]) & (T.ps > 0) & (T.rf > 0) & (T.realx > 0); pd.set_option("display.width", 300, "display.max_columns", 40, "display.max_rows", 200)
    print("cells", len(T), "pass", int(T["pass"].sum()), "cells with avg>0:", int((T.avg > 0).sum()), "positive both years:", int(((T.y25 > 0) & (T.y26 > 0)).sum()))
    for nm, o in (("best avg", T.sort_values("avg", ascending=False).head(20)), ("best t", T.sort_values("t", ascending=False).head(14)), ("best realx (N ≥ 8)", T[T.rN >= 8].sort_values("realx", ascending=False).head(14)), ("random baseline", T[T.trg == "AT_TP"].sort_values("rand", ascending=False).head(6))): print("---", nm); print(o.round(2).to_string(index=False))
    print("best of 2025:"); print(T.sort_values("y25", ascending=False).head(8)[["trg", "exit", "N", "y25", "y26", "wo3", "ps", "rf", "realx"]].round(2).to_string(index=False)); print("--- per trigger best avg & mean over exits"); print(T.groupby("trg").agg(avg=("avg", "mean"), best=("avg", "max"), N=("N", "first"), real=("real", "mean"), rx=("realx", "mean")).round(2).to_string()); T.to_csv(os.path.join(R, "reports", "HT_CONT_2026-11-29_cells.csv"), index=False)


main(); report()
