#!/usr/bin/env python3
"""DIST exits WITH re-entries (pre-registered: reports/DIST_REENTRY_2026-12-22_PREREG.md; research only). Every exit runs on the full DIST
signal list and frees the coin at its OWN exit time. Usage: venv/bin/python -I scripts/DIST_REENTRY_2026-12-22.py → stdout + _data/bt.pkl"""
import importlib
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
DATA = os.path.join(R, "reports", "DIST_REENTRY_2026-12-22_data")
os.makedirs(DATA, exist_ok=True)
H1, DAY = 3_600_000, 86_400_000
EX = ["B10", "E7", "E6", "TRAIL"]
CAP = {"B10": 10.0, "E7": 7.0, "E6": 6.0}


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


V, W = _mod("V", "DIST_VSW45_2026-12-15.py"), _mod("W", "SHORT_WILLY_EXIT_2026-12-19.py")
TD = _mod("TD", "SHORT_TP_DECAY_2026-12-19.py")


def signals():
    TH = V.TH
    X = pd.read_pickle(os.path.join(R, "reports", "UNIFIED_SHORT_data", "pool.pkl"))
    C = X[(X.is15.astype(bool)) & (X.bar_ret_pct < 0) & (X.top_pos_chg4h <= TH["distribution_pos_chg_4h_max"]) & (X.vol24 >= TH["distribution_min_vol_usd"])
          & (X.rsi1h >= TH["distribution_rsi1h_min"]) & (X.vmult15 >= 5) & (X.LIVE_k != 3)].copy()
    dd = pd.to_datetime(C.entry_ms, unit="ms").dt.normalize().map(V.Z.btc_prev_dd30())
    crash = (dd <= TH["distribution_crash_btc_dd_pct"]) & (C.fund_last >= TH["distribution_crash_funding_min"] * 100 - 1e-9)
    return C[~crash.fillna(False)].drop_duplicates(["pair", "entry_ms"]).sort_values(["pair", "entry_ms"])


def walks(C):
    DS, NS = importlib.import_module("dist_exit_sim"), importlib.import_module("nospot_exit_sim")
    rows, miss = [], 0
    for pair, sub in C.groupby("pair"):
        one, _ = DS.load1m(pair, sorted({int(T) // DAY + k for T in sub.entry_ms for k in range(-1, 3)}))
        if one is None:
            miss += len(sub)
            continue
        t, o, h, l, c = one
        tick = NS.tick_of(o, h, l, c)
        cst = W.Cost(.17, .30, lambda lo, px: False)
        for r in sub.itertuples():
            T = int(r.entry_ms)
            a = int(np.searchsorted(t, T))
            if a >= len(t) or t[a] != T:
                miss += 1
                continue
            b = int(np.searchsorted(t, T + 25 * H1))
            E, q, sl = float(o[a]), (t[a:b], o[a:b], h[a:b], l[a:b]), min(1.5 * r.atr15_pct, 6.0)
            atr = W.atr5m(t, h, l, c, T)
            if atr != atr:
                atr = W.atr_fapi(pair, T)
            rec = dict(pair=pair, te=T, atr=atr)
            for e, cap in CAP.items():
                k, g, x = TD.walk_dist(*q, c[a:b], E, T, min(20 * r.atr15_pct, cap), sl, tick)
                rec[e], rec[e + "|k"], rec[e + "|x"] = TD.cost_dist(k, g), k, x
            n, k, x = W.walk_v(*q, E, T, cst, "M_TRAIL", None, sl, atr) if atr == atr else (np.nan, "NOATR", None)
            rec["TRAIL"], rec["TRAIL|k"], rec["TRAIL|x"] = n, k, x
            rows.append(rec)
    print("signals without a 1m path:", miss)
    return pd.DataFrame(rows)


def chain(G, e):
    """one position per coin, freed at THIS exit's time (exit ms = the 1m bar's open → free from the next 15m close)."""
    keep, lp, busy = [], None, -1
    for i, p, t, x in zip(G.index, G.pair.values, G.te.values, G[e + "|x"].values):
        if p != lp:
            lp, busy = p, -1
        if t > busy:
            keep.append(i)
            busy = x
    return G.loc[keep]


def risk(net, xms, X, d0, d1):
    r = pd.Series(np.asarray(net, float) * X / 100).groupby(np.asarray(xms, "int64") // DAY).sum().reindex(range(d0, d1 + 1), fill_value=0.0).values
    q = np.r_[1.0, np.cumprod(1 + np.clip(r, -.99, None))]
    return (q[-1] ** (1 / len(r)) - 1) * 100, (q / np.maximum.accumulate(q) - 1).min() * 100, r.min() * 100


def eqrisk(net, xms, d0, d1):
    X = min(20 / -risk(net, xms, 1.0, d0, d1)[2], 3.0)
    return X, risk(net, xms, X, d0, d1)[0]


def report(G, half=True):
    G = G.sort_values(["pair", "te"]).reset_index(drop=True)
    d0, d1 = int(G.te.min() // DAY), int(max(G[e + "|x"].max() for e in EX) // DAY)
    base = set(chain(G, "B10").index)
    hy = pd.to_datetime(G.te, unit="ms")
    G["hy"] = hy.dt.year.astype(str) + "-H" + np.where(hy.dt.month <= 6, "1", "2")
    print("| exit | fills | re-entries | WR | avg % | Σ % | 0.5×5×: %/day · DD · worst | 0.75×8×: %/day · DD · worst | equal worst day −20 %: size · %/day |\n" + "|---" * 9 + "|")
    out = {}
    for e in EX + ["TRAIL no re-entry"]:
        c = e.split()[0]
        g = G.loc[sorted(base)] if " " in e else chain(G, c)
        a, b = risk(g[c], g[c + "|x"], .609375, d0, d1), risk(g[c], g[c + "|x"], 1.4625, d0, d1)
        z = eqrisk(g[c], g[c + "|x"], d0, d1)
        print(f"| {e} | {len(g)} | {len(set(g.index) - base)} | {(g[c] > 0).mean():.0%} | {g[c].mean():+.2f} | {g[c].sum():+.0f} | {a[0]:+.3f} · {a[1]:.0f} · {a[2]:.0f} "
              f"| {b[0]:+.3f} · {b[1]:.0f} · {b[2]:.0f} | {z[0]:.2f} · {z[1]:+.3f} |")
        out[e] = g
    tr = out["TRAIL"]
    re_ = ~tr.index.isin(base)
    print(f"\ntrail: first entries {(~re_).sum()} · {tr.TRAIL[~re_].mean():+.2f} | re-entries {re_.sum()} · WR {(tr.TRAIL[re_] > 0).mean():.0%} · {tr.TRAIL[re_].mean():+.2f}")
    if half:
        print("\n| half-year | " + " | ".join(f"{e}: avg · %/day at equal worst day" for e in EX) + " |\n" + "|---" * 5 + "|")
        for k in sorted(G.hy.unique()):
            s = []
            for e in EX:
                g = out[e][out[e].hy == k]
                s.append(f"{g[e].mean():+.2f} · {eqrisk(g[e], g[e + '|x'], int(g.te.min() // DAY), int(g[e + '|x'].max() // DAY))[1]:+.3f}")
            print(f"| {k} | " + " | ".join(s) + " |")
    return out


if __name__ == "__main__":
    C = signals()
    print("signals", len(C))
    G = walks(C)
    G.to_pickle(os.path.join(DATA, "bt.pkl"))
    print("walked", len(G), "· no ATR", int(G.atr.isna().sum()))
    report(G.dropna(subset=EX + [e + "|x" for e in EX]))
