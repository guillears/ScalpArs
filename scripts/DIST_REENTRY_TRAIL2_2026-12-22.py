#!/usr/bin/env python3
"""TRAIL2 = the DIST trail with same-minute arm + sell and the live slip (reports/DIST_REENTRY_2026-12-22_PREREG.md Addendum 1; research only).
Usage: venv/bin/python -I scripts/DIST_REENTRY_TRAIL2_2026-12-22.py <orders export>"""
import glob
import importlib
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("RE", os.path.join(R, "scripts", "DIST_REENTRY_2026-12-22.py"))
RE = importlib.util.module_from_spec(sp)
sp.loader.exec_module(RE)
H1, DAY, SLIP = 3_600_000, 86_400_000, .08


def trail2(t, o, h, l, c, E, T, sl, atr, tk=.30, same=True, slip=SLIP):
    net = lambda p: -(p / E - 1) * 100 - tk
    px = lambda n: E * (1 - (n + tk) / 100)
    stop, best, last = E * (1 + sl / 100), E, None
    for i in range(len(t)):
        if t[i] >= T + 24 * H1:
            return net(o[i]), "TIME", int(t[i])
        pk = net(best)
        line = min(stop, px(max(pk - atr, .10))) if pk >= .40 else stop
        if h[i] >= line:
            return (net(max(o[i], stop)), "STOP", int(t[i])) if line >= stop else (net(line) - slip, "TRAIL", int(t[i]))
        if l[i] < best:
            best = l[i]
            pk = net(best)
            if same and pk >= .40:
                line = px(max(pk - atr, .10))
                if c[i] >= line:
                    return net(line) - slip, "TRAIL", int(t[i])
    return np.nan, "PENDING", None


def main(exp):
    # real ticks vs the two 1m models
    d = pd.read_csv(exp, low_memory=False)
    d = d[d.entry_strategy == "DISTRIBUTION_SHORT"].copy()
    d["te"] = pd.to_datetime(d.opened_at, format="ISO8601").values.astype("datetime64[ms]").astype("int64")
    rows = []
    for r in d.itertuples():
        for f in glob.glob(os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14_data", "ticks", f"{r.pair}_*.npz")):
            if abs(int(f.split("_")[-1][:-4]) - r.te) > 2000:
                continue
            z = np.load(f)
            m = (z["T"] >= r.te) & (z["T"] < r.te + 24 * H1)
            T, p = z["T"][m], z["p"][m]
            if not len(T) or not r.entry_atr_pct > 0:
                continue
            E, sl = r.entry_price, r.entry_dist_sl_pct
            b = pd.DataFrame(dict(m=T // 60000 * 60000, p=p)).groupby("m").p.agg(["first", "max", "min", "last"])
            q = [b.index.values] + [b[k].values for k in ("first", "max", "min", "last")]
            a = trail2(T, p, p, p, p, E, r.te, sl, r.entry_atr_pct, tk=.10, same=False)
            old = trail2(*q, E, r.te, sl, r.entry_atr_pct, tk=.10, same=False)
            new = trail2(*q, E, r.te, sl, r.entry_atr_pct, tk=.10)
            rows.append([r.pair, a[0], a[1], old[0], old[1], new[0], new[1]])
    P = pd.DataFrame(rows, columns=["pair", "tick", "tk", "old", "ok", "new", "nk"])
    print(f"tick check {len(P)} fills (fees only, same slip): real ticks {P.tick.mean():+.2f} · 1m old {P.old.mean():+.2f} · 1m TRAIL2 {P.new.mean():+.2f} "
          f"· same exit kind old {(P.tk == P.ok).mean():.0%} / TRAIL2 {(P.tk == P.nk).mean():.0%} · ticks WR {(P.tick > 0).mean():.0%}")
    # backtest
    G = pd.read_pickle(os.path.join(RE.DATA, "bt.pkl"))
    C = RE.signals().rename(columns={"entry_ms": "te"})[["pair", "te", "atr15_pct"]]
    G = G.merge(C, on=["pair", "te"])
    DS = importlib.import_module("dist_exit_sim")
    out = []
    for pair, sub in G.groupby("pair"):
        one, _ = DS.load1m(pair, sorted({int(T) // DAY + k for T in sub.te for k in range(0, 3)}))
        t, o, h, l, c = one
        for r in sub.itertuples():
            a, b = np.searchsorted(t, [r.te, r.te + 25 * H1])
            q = (t[a:b], o[a:b], h[a:b], l[a:b], c[a:b], float(o[a]), r.te, min(1.5 * r.atr15_pct, 6.0), r.atr)
            out.append((r.pair, r.te, *(trail2(*q) if r.atr == r.atr else (np.nan, "NOATR", None))))
    N = pd.DataFrame(out, columns=["pair", "te", "TRAIL", "TRAIL|k", "TRAIL|x"])
    G2 = G.drop(columns=["TRAIL", "TRAIL|k", "TRAIL|x"]).merge(N, on=["pair", "te"])
    print("\n## Backtest, TRAIL = TRAIL2\n")
    RE.report(G2.dropna(subset=RE.EX + [e + "|x" for e in RE.EX]))


if __name__ == "__main__":
    main(sys.argv[1])
