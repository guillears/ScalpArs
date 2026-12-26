#!/usr/bin/env python3
"""DIST_ENTRY_LIMIT (reports/DIST_ENTRY_LIMIT_2026-12-26_PREREG.md; research only): a sell limit at / just under the signal price, and a skip when the
price already ran, against the real entry (real fills) and the entry at the close / one minute later (backtest). 1m bars, Exit B, no funding.
Usage: venv/bin/python -I scripts/DIST_ENTRY_LIMIT_2026-12-26.py <live orders csv> <today-filter backtest pickle: pair, te>"""
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
import dist_entry_timing_eval as DE      # noqa: E402  load1m
import scout_dist_tp_shadow as DT        # noqa: E402  fetch_bars
M1, H24 = 60_000, 86_400_000
CELLS = [(x, w, m) for x in (0.0, 0.3) for w in (5, 15, 60) for m in ("none", "market")]
FEE_T, FEE_M, SLIP = .05, .02, .10


def walk(B, i, E, tp, sl, t_in, fee_in, same_bar):
    """short from E; bars i.. (i = the fill bar when same_bar, its stop is checked, its target not). → net % or nan."""
    t, o, h, l, _ = B
    n = min(len(t), int(np.searchsorted(t, t_in + H24)) + 1)
    if same_bar and h[i] >= E * (1 + sl / 100):
        return -sl - fee_in - FEE_T - SLIP
    j = i + 1 if same_bar else i
    s, g = np.flatnonzero(h[j:n] >= E * (1 + sl / 100)), np.flatnonzero(l[j:n] <= E * (1 - (tp + .05) / 100))
    a, b = (s[0] if len(s) else 1 << 40), (g[0] if len(g) else 1 << 40)
    if a <= b and a < 1 << 40:
        return -(max(o[j + a], E * (1 + sl / 100)) / E - 1) * 100 - fee_in - FEE_T - SLIP
    if b < 1 << 40:
        return tp - fee_in - FEE_M
    if t[n - 1] < t_in + H24 - 5 * M1:
        return np.nan
    return -(o[n - 1] / E - 1) * 100 - fee_in - FEE_T - SLIP


def row(B, T, P0, atr, fill=None):
    """fill = (price, ms) of the real entry, else the backtest's. → dict of nets; a cell that never filled = None."""
    t, o, h, l, c = B
    i = int(np.searchsorted(t, T))
    if i + 2 >= len(t) or t[i] != T or not np.isfinite(atr):
        return None
    tp, sl = min(20 * atr, 10.0), min(1.5 * atr, 6.0)
    out = dict(T0=walk(B, i, o[i], tp, sl, T, FEE_T + SLIP, False), T1=walk(B, i + 1, o[i + 1], tp, sl, T + M1, FEE_T + SLIP, False),
               d1=(1 - o[i + 1] / P0) * 100)
    if fill:
        out["REAL"], out["drift"] = walk(B, i, fill[0], tp, sl, fill[1], FEE_T, True), (1 - fill[0] / P0) * 100
    for x, w, m in CELLS:
        L, k, px = P0 * (1 - x / 100), None, None
        if c[i] >= L:
            k = i + 1                                   # back at the limit by the end of the first minute
        else:
            q = np.flatnonzero(h[i + 1:i + w] >= L * 1.0002)
            k = i + 1 + q[0] if len(q) else None
        if k is not None:
            out[(x, w, m)] = walk(B, k, L, tp, sl, int(t[k]), FEE_M, True)
        elif m == "none" or i + w >= len(t):
            out[(x, w, m)] = None
        else:
            out[(x, w, m)] = walk(B, i + w, o[i + w], tp, sl, int(t[i + w]), FEE_T + SLIP, False)
    return out


def bt_job(a):
    p, rows = a
    days = sorted({d for T in rows["T"] for d in (T // H24, T // H24 + 1)})
    B, _ = DE.load1m(p, days)
    if B is None:
        return []
    out = []
    for T, atr in zip(rows["T"], rows.atrp):
        i = int(np.searchsorted(B[0], T))
        if i < len(B[0]) and B[0][i] == T:
            z = row(B, int(T), B[1][i], atr)
            if z:
                out.append(dict(z, pair=p, T=int(T)))
    return out


def table(D, base, title):
    print(f"\n## {title} — {len(D)} signals")
    for k in base + CELLS:
        v = D[k].map(lambda z: np.nan if z is None else z).astype(float)
        f = v.dropna()
        nm = k if isinstance(k, str) else f"limit −{k[0]:g} % · {k[1]} min · {k[2]}"
        print(f"{nm:32} filled {len(f):5} ({100 * len(f) / len(D):3.0f} %) · WR {100 * (f > 0).mean():3.0f} % · per fill {f.mean():+.2f} · per signal {f.sum() / len(D):+.3f}"
              f" · Σ {f.sum():+.1f} · w/o best {f.sum() - f.max():+.1f}")


def main(live, bt):
    now = int(time.time() * 1000)
    L = []
    for b, f in (("B28", os.path.join(R, "reports", "BASELINE28_batch1118-1222_orders.csv")), ("LIVE", live)):
        d = pd.read_csv(f, low_memory=False)
        d = d[d.entry_strategy == "DISTRIBUTION_SHORT"]
        for r in d.itertuples():
            te = pd.Timestamp(r.opened_at).value // 10**6
            T = te // (15 * M1) * 15 * M1
            q = DT.fetch_bars(r.pair, T, now, DT.LS.Budget())
            if not q:
                print("no bars", r.pair, r.opened_at)
                continue
            B = tuple(np.array(x, float) for x in zip(*q))
            z = row((B[0].astype("int64"),) + B[1:], T, r.entry_dist_decision_price, r.entry_dist_atr_pct, (r.entry_price, te))
            if z is None:
                print("unscored", r.pair, r.opened_at)
                continue
            hot = r.entry_dist_rsi1h >= 95 and r.entry_dist_bar_ret_pct > -3
            crash = r.entry_btc_off30d_high_pct <= -20 and r.entry_funding_rate >= 5e-5
            L.append(dict(z, b=b, pair=r.pair, keep=not (hot or crash), booked=r.pnl_percentage))
    D = pd.DataFrame(L)
    D = D[D.keep & D.REAL.notna()]
    print("parity: walk", round(D.REAL.mean(), 3), "booked", round(D.booked.mean(), 3))
    for b in ("B28", "LIVE", None):
        x = D if b is None else D[D.b == b]
        table(x, ["REAL", "T0", "T1"], b or "ALL REAL")
        for c in (.5, 1.0):
            k = x[x.drift <= c]
            print(f"skip when > {c} % under the signal: {len(x)} → {len(k)} · per fill {k.REAL.mean():+.2f} · per signal {k.REAL.sum() / len(x):+.3f} · skipped avg {x[x.drift > c].REAL.mean():+.2f}")
        print("mean drift", round(x.drift.mean(), 3))
    E = pd.read_csv(os.path.join(DE.OUT, "trades.csv.gz"))
    E = E[E["var"] == "V0"].merge(pd.read_pickle(bt)[["pair", "te"]].rename(columns={"te": "T"}), on=["pair", "T"])
    print("\nbacktest cohort", len(E))
    with mp.get_context("fork").Pool(6) as pool:
        Z = pd.DataFrame([z for o in pool.imap_unordered(bt_job, [(p, g) for p, g in E.groupby("pair")], chunksize=4) for z in o])
    Z = Z[Z.T0.notna()]
    cut = pd.Timestamp("2025-07-01").value // 10**6
    for nm, x in (("BACKTEST before 2025-07", Z[Z["T"] < cut]), ("BACKTEST from 2025-07", Z[Z["T"] >= cut]), ("BACKTEST all", Z)):
        table(x, ["T0", "T1"], nm)
        for c in (.5, 1.0):
            k = x[x.d1 <= c]
            print(f"1 min later, skip when > {c} % under: {len(k)}/{len(x)} · per fill {k.T1.mean():+.2f} · skipped avg {x[x.d1 > c].T1.mean():+.2f}")
    h = pd.to_datetime(Z["T"], unit="ms")
    h = h.dt.year.astype(str) + np.where(h.dt.month <= 6, "H1", "H2")
    ok = {k: int(((Z[k].map(lambda v: 0.0 if v is None or v != v else v).groupby(h).mean() - Z.T0.groupby(h).mean()) > -0.3).sum()) for k in CELLS}
    print("\nhalf-years better than T0 − 0.3:", ok, "of", h.nunique())
    Z.to_pickle(os.path.join("/tmp" if len(sys.argv) < 4 else sys.argv[3], "dist_limit_bt.pkl"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
