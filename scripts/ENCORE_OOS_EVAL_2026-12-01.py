#!/usr/bin/env python3
"""ENCORE_OOS_EVAL 2026-12-01 — the frozen read of reports/ENCORE_OOS_2026-12-01_PREREG.md. argv: scratch folder (enc_DEV_B.pkl / enc_OOS_B.pkl); writes reports/ENCORE_OOS_2026-12-01.csv"""
import os, sys, numpy as np, pandas as pd
W = sys.argv[1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); EX = ["trail20%", "5xATR1h", "3xATR1h", "trail30%"]; CUT, DAY = 130e6, 86_400_000; rng = np.random.default_rng(12); out = []
v = lambda d, c: d[c].str[0].astype(float)


def one(d, c):
    """one ENCORE position per coin, in re-buy order"""
    end, k = {}, []
    for i, r in d.sort_values("ent_t").iterrows():
        if r.ent_t >= end.get(r.pair, 0): k.append(i); end[r.pair] = r.ent_t + r[c][3] * 3.6e6
    return d.loc[k]


def boot(d, c):
    g = v(d, c).groupby(d.te // DAY).agg(["sum", "count"]).values; i = rng.integers(0, len(g), (4000, len(g))); return float((g[i, 0].sum(1) > 0).mean())


def line(d, c, tag=""):
    if not len(d): return dict(tag=tag, exit=c, n=0)
    x = np.sort(v(d, c))[::-1]; return dict(tag=tag, exit=c, n=len(x), days=d.te.floordiv(DAY).nunique(), wr=(x > 0).mean(), avg=x.mean(), wo1=x[1:].mean() if len(x) > 1 else np.nan, wo3=x[3:].mean() if len(x) > 3 else np.nan, med=np.median(x), P=boot(d, c), hold_h=d[c].str[3].astype(float).median())


def show(q): print("  %-34s %-9s N %3d" % (q["tag"], q["exit"], q["n"]) + (" · days %d · WR %.0f%% · avg %+.2f · w/o1 %+.2f · w/o3 %+.2f · med %+.2f · P(>0) %.2f · hold %.0fh" % (q["days"], q["wr"] * 100, q["avg"], q["wo1"], q["wo3"], q["med"], q["P"], q["hold_h"]) if q["n"] else "")); out.append(q)


for nm in ("DEV", "OOS"):
    B = pd.read_pickle(os.path.join(W, f"enc_{nm}_B.pkl")); B["y"] = pd.to_datetime(B.te, unit="ms").dt.year; B["cls"] = np.where(B.R.isna(), "unknown", np.where(B.R >= 1, "R>=1", "R<1")); U = B[B.trg == "UP10"]; RN = B[B.trg == "RANDOM"]
    key = lambda d: list(zip(d.pair, d.te)); print(f"\n######## {nm} · re-buys {len(U)} · funding present {U.fund_ok.mean():.0%} · ≥ $130M {(U.usd24 >= CUT).sum()} · by class {U.groupby('cls').size().to_dict()}")
    for cn, m in (("P1 R>=1", U.cls == "R>=1"), ("P2 R>=1 or unknown", U.cls != "R<1"), ("R<1 (shown)", U.cls == "R<1")):
        C = U[m]
        if not len(C): continue
        hi, lo = C[C.usd24 >= CUT], C[C.usd24 < CUT]; s = set(key(hi)); rn = RN[[k in s for k in key(RN)]]
        for c in EX:
            h = one(hi, c); print(f"\n{nm} {cn} {c}"); a = line(h, c, f"{nm} {cn} >=130M"); show(a); l = line(one(lo, c), c, f"{nm} {cn} <130M"); show(l); r = line(rn, c, f"{nm} {cn} random minute"); show(r)
            if c not in EX[:2]: continue
            ys = {}
            for y, g in h.groupby("y"): q = line(g, c, f"{nm} {cn} >=130M {y}"); show(q); ys[y] = q
            for k in (True, False): show(line(h[h.kept == k], c, f"{nm} {cn} >=130M HT filters {'kept' if k else 'refused'}"))
            show(line(h[~h.kept.isna()].drop_duplicates(), c, f"{nm} {cn} no-overlap dup check")) if h.duplicated(["pair", "te"]).any() else None
            g = v(h, c).groupby(h.pair).sum().sort_values(ascending=False); print("   top coin share of Σ", f"{g.iloc[0] / g.sum():.0%}" if len(g) and g.sum() > 0 else "Σ ≤ 0", "| without top 3 coins avg", round(v(h[~h.pair.isin(g.index[:3])], c).mean(), 2) if len(g) > 3 else None)
            for x in (50, 100, 200, 300): show(line(one(C[C.usd24 >= x * 1e6], c), c, f"{nm} {cn} cut ${x}M"))
            ym = C.groupby("y").usd24.transform("median"); show(line(one(C[C.usd24 >= ym], c), c, f"{nm} {cn} cut = year median")); show(line(one(C[C.usd24 < ym], c), c, f"{nm} {cn} below year median"))
            if nm == "OOS" and cn[:2] in ("P1", "P2"):
                yy = [q["avg"] > 0 for y, q in ys.items() if y in (2022, 2023, 2024) and q["n"] >= 5]; t = dict(N=a["n"] >= 20, avg=a["avg"] > 0, wo3=a["wo3"] > 0, control=a["avg"] > r["avg"], above_lo=a["avg"] > l["avg"], years=(sum(yy) >= 2 if len(yy) >= 2 else a["avg"] > 0), boot=a["P"] >= .95)
                print("   GATES", {k: bool(z) for k, z in t.items()}, "→", "PASS" if all(t.values()) else ("FAIL" if a["avg"] <= 0 else "MIXED"))
pd.DataFrame(out).to_csv(os.path.join(R, "reports", "ENCORE_OOS_2026-12-01.csv"), index=False)
