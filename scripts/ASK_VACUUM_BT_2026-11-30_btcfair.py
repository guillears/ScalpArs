#!/usr/bin/env python3
"""ASK_VACUUM_BT: the sleeve against random minutes in the SAME BTC bucket (the same-day control mixes before / after the fall). Post-hoc addition, declared. Research only."""
import importlib.util, os, numpy as np, pandas as pd
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sp = importlib.util.spec_from_file_location("Q", os.path.join(R, "scripts", "ASK_VACUUM_BT_2026-11-30_report.py")); Q = importlib.util.module_from_spec(sp); sp.loader.exec_module(Q)
X = Q.load()
for nm in ("02", "1"):
    K = Q.one(X[(X.band == nm) & X.S & (X.eat >= Q.EAT[nm]) & (X.ask >= Q.ASK[nm])]); C = X[~X.S & (X.band == nm)]; mid = np.sort(X.bl.unique())[len(X.bl.unique()) // 2]
    C2 = X[~X.S & (X.band == nm)].drop_duplicates(["pair", "m"])
    for col, bins in (("btc1h", [-99, -.5, 0, 99]), ("btc4h", [-99, -2, -1, 0, 99]), ("btc12h", [-99, -2, 0, 99]), ("btc24h", [-99, -4, -2, 0, 99]), ("breadth", [-1, 25, 40, 101])):
        for b, g in K.groupby(pd.cut(K[col], bins)):
            if len(g) < 10: continue
            c = C2[(C2[col] > b.left) & (C2[col] <= b.right)]; a = Q.ci(g.net.values, g.day); dm = g.groupby("day").net.mean(); cm = c.groupby("day").net.mean(); dd = g.groupby("day").net.sum(); h = [f"{g[x].net.mean():+.2f} (n {x.sum()})" for x in (g.bl < mid, g.bl >= mid)]
            j = (dm - cm).dropna(); e = Q.ci(j.values, j.index); print(nm, col, b, f"n {len(g)} / {g.day.nunique()} d avg {g.net.mean():+.2f} day-CI ({a[0]:+.2f} … {a[1]:+.2f}) | random minutes in the bucket {c.net.mean():+.2f} (n {len(c)}, day-mean {cm.mean():+.2f}) | day-paired Δ {j.mean():+.2f} ({e[0]:+.2f} … {e[1]:+.2f}) | halves {h} | top day {dd.max():+.0f} of {dd.sum():+.0f} | without top day {g[g.day != dd.idxmax()].net.mean():+.2f} | months+ {(g.net.groupby(pd.to_datetime(g.m, unit='ms').dt.month).mean() > 0).sum()}/{pd.to_datetime(g.m, unit='ms').dt.month.nunique()} | slip.20 {g.net20.mean():+.2f}")
