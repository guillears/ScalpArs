#!/usr/bin/env python3
"""EXH / NOSPOT 2D — BTC 24 h drop (≤ −5 · −5…−2 · > −2 %) × every coin variable in terciles (research only).
Pre-registered: reports/SHORT_BTCDROP_X_PAIR_2D_2026-12-17_PREREG.md (frozen before this run).
Usage: venv/bin/python -I scripts/SHORT_BTCDROP_X_PAIR_2D_2026-12-17.py"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
DAY = 86_400_000
OUT = os.path.join(R, "reports", "SHORT_BTCDROP_X_PAIR_2D_2026-12-17.md")
NPERM = 300
rng = np.random.default_rng(1217)
L = []


def p(x=""):
    print(x)
    L.append(x)


sp = importlib.util.spec_from_file_location("SA", os.path.join(R, "scripts", "SHORT_AFTER_BTC_DROP_2026-12-17.py"))
SA = importlib.util.module_from_spec(sp)
sp.loader.exec_module(SA)

EXH_V = ["q5", "vd", "rsi15", "atrp", "h_since", "vol24", "vs_vwap", "run_pct", "off_peak", "ssc", "f_last", "oi_usd", "oi_vol",
         "ls_top_acc", "ls_top_pos", "ls_glob", "taker_1h"]
NS_V = ["atrp", "vol24", "q5", "vd", "dd_hi", "peak_age_h", "vwap_gap", "ret15m", "ret1h", "ret4h", "ret24h", "rsi15", "hrs_since_spike", "volmult",
        "rise_on_to_hi", "rsi1h", "oi_chg15m", "oi_chg1h", "oi_chg4h", "oi_vs_max", "oi_vol", "topP", "topP_chg1h", "topP_chg4h", "topA",
        "topA_chg4h", "glA", "glA_chg1h", "glA_chg4h", "taker1h", "prem1h", "f_last"]
# NOSPOT `turnover` = vol24 ÷ mcap from today's supply — look-ahead, removed (PREREG Addendum 2)
# `fund` (exh_crowded_2d) is funding PAID AFTER entry — look-ahead (DL 694); removed, PREREG Addendum 1
BLAB = ["BTC ≤ −5", "BTC −5…−2", "BTC > −2"]
THEORY = {"EXH": [("f_last", 0), ("ls_glob", 0), ("ls_top_pos", 0), ("oi_vol", 2), ("q5", 0), ("off_peak", 0), ("run_pct", 2), ("f_last", 2)],
          "NOSPOT": [("f_last", 0), ("glA", 0), ("topP", 0), ("oi_vol", 2), ("q5", 0), ("dd_hi", 0), ("rise_on_to_hi", 2), ("f_last", 2)]}


def load():
    E = SA.exh_bt()
    F = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl"))
    F = F[["pair", "entry_ms"] + EXH_V].drop_duplicates(["pair", "entry_ms"])
    E = E.merge(F, on=["pair", "entry_ms"], how="left")
    N = SA.nospot_bt()
    Y = pd.read_pickle(os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11_data", "bt_trades.pkl"))[["pair", "entry_ms"] + NS_V]
    Y = Y.drop_duplicates(["pair", "entry_ms"])
    N = N.merge(Y, on=["pair", "entry_ms"], how="left")
    for K in (E, N):
        K["off"] = SA.off24(K.entry_ms.values)
        K["b"] = np.select([K.off <= -5, K.off <= -2], [0, 1], 2)
        K["day"] = K.entry_ms // DAY
        K["hold"] = pd.to_datetime(K.entry_ms, unit="ms") >= "2026-01-01"
    return {"EXH": (E, EXH_V), "NOSPOT": (N, NS_V)}


def terc(x):
    q = np.nanquantile(x, [1 / 3, 2 / 3])
    return np.where(np.isnan(x), -1, np.where(x <= q[0], 0, np.where(x <= q[1], 1, 2))), q


def tstat(y, day, m):
    """t of mean(y[m]) − mean(y[~m]) with day-clustered SE (difference of two clustered means)."""
    def cm(v, d):
        n = np.bincount(d)
        sm = np.bincount(d, weights=v)
        keep = n > 0
        n, sm = n[keep], sm[keep]
        mu = sm.sum() / n.sum()
        k = len(n)
        if k < 2:
            return mu, np.nan
        var = (k / (k - 1)) * (((sm - mu * n) ** 2).sum()) / n.sum() ** 2
        return mu, var
    a, va = cm(y[m], day[m])
    b, vb = cm(y[~m], day[~m])
    return (a - b) / np.sqrt(va + vb) if va + vb > 0 else np.nan, a, b


def cells(K, V, y):
    out = []
    day = np.unique(K.day.values, return_inverse=True)[1]
    for v in V:
        x = pd.to_numeric(K[v], errors="coerce").values.astype(float)
        sc = ~np.isnan(x)
        if sc.mean() < 0.5:
            continue
        tq, q = terc(x)
        ys, ds, bs, ts = y[sc], day[sc], K.b.values[sc], tq[sc]
        for bi in range(3):
            for ti in range(3):
                m = (bs == bi) & (ts == ti)
                if m.sum() < 15:
                    out.append((v, bi, ti, int(m.sum()), np.nan, np.nan, np.nan, q, sc))
                    continue
                t, a, b = tstat(ys, ds, m)
                out.append((v, bi, ti, int(m.sum()), t, a, b, q, sc))
    return out


def main():
    S = load()
    vs = {}
    for name, (K, V) in S.items():
        y = K.net.values.astype(float)
        cov = {v: pd.to_numeric(K[v], errors="coerce").notna().mean() for v in V}
        p(f"\n## {name} — {len(K)} fills · BTC buckets " + " · ".join(f"{BLAB[i]} {int((K.b == i).sum())}" for i in range(3)))
        p("coverage: " + " · ".join(f"{v} {c:.0%}" for v, c in cov.items()))
        low = [v for v, c in cov.items() if c < 0.5]
        if low:
            p(f"⚠ not tested (< 50 % scored): {', '.join(low)}")
        C = cells(K, V, y)
        T = [c for c in C if not np.isnan(c[4])]
        obs_max = max(abs(c[4]) for c in T)
        # family null: shuffle whole days of outcomes
        days = K.day.values
        ud, inv = np.unique(days, return_inverse=True)
        idx = [np.where(inv == i)[0] for i in range(len(ud))]
        mx = []
        for _ in range(NPERM):
            perm = rng.permutation(len(ud))
            # map each day's outcomes onto another day of equal-or-cycled size: resample outcomes of the permuted day with replacement to fit size
            ys = np.empty_like(y)
            for i, j in enumerate(perm):
                src = y[idx[j]]
                ys[idx[i]] = src[rng.integers(0, len(src), len(idx[i]))] if len(src) != len(idx[i]) else src
            Cn = cells(K, V, ys)
            mx.append(np.nanmax([abs(c[4]) for c in Cn if not np.isnan(c[4])]))
        thr = float(np.quantile(mx, 0.95))
        p(f"\ntested cells {len(T)} (N ≥ 15) of {len(C)} · max |t| {obs_max:.2f} · family 95 % threshold {thr:.2f} (day-shuffle, {NPERM}×)")
        top = sorted(T, key=lambda c: -abs(c[4]))[:12]
        p("\n| coin variable | tercile (cut values) | BTC bucket | N | cell avg % | rest avg % | t |\n|---|---|---|---|---|---|---|")
        tn = ["low", "mid", "high"]
        for v, bi, ti, n, t, a, b, q, _ in top:
            p(f"| {v} | {tn[ti]} ({q[0]:.4g} / {q[1]:.4g}) | {BLAB[bi]} | {n} | {a:+.2f} | {b:+.2f} | {t:+.2f} |")
        # the ≤ −5 row for every variable (the operator's question)
        p(f"\n### {name}: inside BTC ≤ −5 % — every coin variable (low / mid / high tercile: N · avg %)\n")
        p("| coin variable | low | mid | high |\n|---|---|---|---|")
        byv = {}
        for c in C:
            byv.setdefault(c[0], {})[(c[1], c[2])] = c
        for v in byv:
            cells_ = []
            for ti in range(3):
                c = byv[v][(0, ti)]
                sc = c[8]
                m = (K.b.values[sc] == 0) & (terc(pd.to_numeric(K[v], errors="coerce").values.astype(float))[0][sc] == ti)
                cells_.append(f"{int(m.sum())} · {y[sc][m].mean():+.2f}" if m.sum() else "0")
            p(f"| {v} | " + " | ".join(cells_) + " |")
        p(f"\ntheory cells ({name}, BTC ≤ −5 %): " + " · ".join(
            f"{v} {tn[ti]} " + (f"{byv[v][(0, ti)][3]} · t {byv[v][(0, ti)][4]:+.2f}" if v in byv and not np.isnan(byv[v][(0, ti)][4]) else
                                f"{byv[v][(0, ti)][3] if v in byv else 0} (untested)") for v, ti in THEORY[name]))
        # pass legs on the cells beating the threshold
        passers = []
        w, l_ = y[y > 0].mean(), -y[y <= 0].mean()
        be = l_ / (w + l_)
        d0 = pd.to_datetime(K.entry_ms.min(), unit="ms").normalize()
        d1 = pd.to_datetime(K.book_ms.max(), unit="ms").normalize()
        base = SA.path(K.net, K.book_ms, SA.XS[name], d0, d1)
        for v, bi, ti, n, t, a, b, q, sc in T:
            if abs(t) <= thr:
                continue
            x = pd.to_numeric(K[v], errors="coerce").values.astype(float)
            m = sc & (K.b.values == bi) & (terc(x)[0] == ti)
            g = K[m]
            if a > 0:
                passers.append(f"{v} {tn[ti]} × {BLAB[bi]}: size-up side (+{a:.2f}), information only")
                continue
            loss = -g.net.clip(upper=0)
            l2 = g.day.nunique() >= 8 and loss.groupby(g.day).sum().max() < 0.5 * loss.sum() and loss.groupby(g.pair).sum().max() < 0.5 * loss.sum()
            dz, hz = g[~g.hold], g[g.hold]
            l3 = len(dz) and len(hz) and dz.net.mean() < 0 and hz.net.mean() < 0 and dz.net.mean() < K.net[~K.hold & ~m].mean() and hz.net.mean() < K.net[K.hold & ~m].mean()
            l4 = (g.net > 0).mean() < be
            aft = SA.path(K.net[~m], K.book_ms[~m], SA.XS[name], d0, d1)
            l5 = aft[0] >= base[0] and aft[1] >= base[1]
            passers.append(f"{v} {tn[ti]} × {BLAB[bi]}: N {n} · {a:+.2f} · t {t:+.2f} · legs 2 {'✅' if l2 else '❌'} · 3 {'✅' if l3 else '❌'} "
                           f"(DESIGN {s_(dz.net)} · HOLDOUT {s_(hz.net)}) · 4 {'✅' if l4 else '❌'} · 5 {'✅' if l5 else '❌'} (%/day {base[0]:+.3f} → {aft[0]:+.3f})"
                           + (" → leg 6 (real fills) to read" if (l2 and l3 and l4 and l5) else " → FAIL"))
        p(f"\n### {name} — cells beating the family threshold\n")
        p("\n".join(f"- {x}" for x in passers) if passers else "- none")
        ok = [x for x in passers if "leg 6" in x]
        vs[name] = "candidate cells → leg 6" if ok else "NO CHANGE"
    p("\n## Verdict\n\n" + " · ".join(f"**{k}: {v}**" for k, v in vs.items()))
    open(OUT, "w").write("\n".join(L) + "\n")


def s_(y):
    y = np.asarray(y, float)
    return f"{len(y)} · {y.mean():+.2f}" if len(y) else "0"


if __name__ == "__main__":
    main()
