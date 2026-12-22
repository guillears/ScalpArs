#!/usr/bin/env python3
"""HT_WILLY_EXIT (2026-12-21, research only) — WILLY's complete exit (V2b target + late TP + 90-min cap + runner) on today's WILLY_HT fills.
Pre-registration: reports/HT_WILLY_EXIT_2026-12-21_PREREG.md. Cohort = HT_LOSERS_CROWD2D cohort() (master 13 + batch 32 on the newest export);
1m cache + fetch = HT_DELAY_2026-12-21 (re-used).
Run: venv/bin/python -I scripts/HT_WILLY_EXIT_2026-12-21.py → reports/HT_WILLY_EXIT_2026-12-21_raw.md"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
D = importlib.import_module("HT_DELAY_2026-12-21")
MIN = D.MIN
F_IN, F_MK, F_TK, SLIP = 0.05, 0.02, 0.05, 0.10
HT_TP, STOP, HT_HOLD = 6.0, 4.0, 1440
W_BASE, W_CAP, W_K, LATE_MIN, LATE_TP, W_HOLD = 1.25, 8.0, 1.0, 30, 0.25, 90
RUN_K, RUN_FLOOR, ARM_GAP = 2.0, 0.10, 0.03
X = 0.75 * 0.24375 * 8


def mv(px, e):
    return (px / e - 1) * 100


def walk(k, e, tp, hold, late=False, runner=None):
    """k = 1m bars from the entry minute; tp net %; runner = ATR % (None = no runner) → (net %, kind)."""
    stop_mv = -STOP + F_IN + F_TK                      # price move where taker-net = −4
    tp_mv = tp + F_IN + F_MK                           # price move where the maker limit books tp
    late_mv = LATE_TP + F_IN + F_MK
    armed, peak = False, None
    n = min(len(k), hold)
    for j in range(n):
        hi, lo, op = mv(k[j, 2], e), mv(k[j, 3], e), mv(k[j, 1], e)
        if armed:                                       # trail: low first vs the line from the peak so far
            line = max(peak - RUN_K * runner, RUN_FLOOR, -STOP)
            if lo - F_IN - F_TK <= line:
                return line - SLIP, "TRAIL"
            peak = max(peak, hi - F_IN - F_TK)
            continue
        if lo <= stop_mv:
            return -STOP - SLIP, "STOP"
        if runner is not None:
            if hi - F_IN - F_TK >= tp - ARM_GAP:
                armed, peak = True, hi - F_IN - F_TK
                continue
        else:
            if hi >= tp_mv:
                return tp, "TP"
        if late and j >= LATE_MIN:
            if j == LATE_MIN and op - F_IN - F_TK >= LATE_TP:
                return op - F_IN - F_TK - SLIP, "LATE"
            if hi >= late_mv:
                return LATE_TP, "LATE"
    if n < hold:
        return np.nan, "SHORT"
    return mv(k[n - 1, 4], e) - F_IN - F_TK - SLIP, ("CAP" if hold < HT_HOLD else "TIME")


def v2b(e, h):
    if not (h and h > 0):
        return W_BASE
    t = mv(h * (1 - W_K / 100), e) - F_IN - F_MK
    return max(W_BASE, min(W_CAP, t))


def build():
    M = importlib.import_module("HT_LOSERS_CROWD2D_2026-12-20")
    c = M.cohort()
    rows = []
    for r in c.rename(columns={"_src": "srcset"}).itertuples():
        t = int(pd.Timestamp(r.opened_at[:19], tz="UTC").value // 10**6)
        m0 = (t // MIN) * MIN
        k = D.fetch(r.pair, m0)
        if k is None or len(k) < 100 or int(k[0, 0]) != m0:
            continue
        e = float(r.entry_price)
        h = pd.to_numeric(r.entry_frenzy_willy_spike_high, errors="coerce")
        gap = pd.to_numeric(r.entry_pair_1h_ema20_200_gap_pct, errors="coerce")
        atr = pd.to_numeric(r.entry_atr_pct, errors="coerce")
        T = v2b(e, h)
        run = float(atr) if (np.isfinite(gap) and gap < 0 and np.isfinite(atr) and atr > 0) else None
        res = dict(TODAY=walk(k, e, HT_TP, HT_HOLD),
                   W_FULL=walk(k, e, T, W_HOLD, late=True, runner=run),
                   W_NORUN=walk(k, e, T, W_HOLD, late=True),
                   W_TARGET=walk(k, e, T, HT_HOLD))
        rows.append(dict(block=r.srcset, pair=r.pair, t=t, day=r.opened_at[:10], booked=r.net, T=T, runner=run is not None,
                         **{v: x[0] for v, x in res.items()}, **{f"{v}_k": x[1] for v, x in res.items()}))
    d = pd.DataFrame(rows)
    d.attrs["n_in"] = len(c)
    return d


def stats(g, v):
    x = g[v].values
    z = D.dcr(g.t, x)
    dl = x - g.TODAY.values
    loo = [np.delete(dl, i).mean() for i in range(len(dl))] if len(dl) > 1 else [np.nan]
    sv = int(((g.TODAY_k == "STOP") & (dl > 0)).sum())
    ct = int(((g.TODAY_k == "TP") & (dl < 0)).sum())
    return (f"{len(x)} · {np.mean(x > 0):.0%} · {x.mean():+.2f} · Σ {x.sum():+.1f}", f"{dl.mean():+.2f}", f"{min(loo):+.2f} … {max(loo):+.2f}",
            f"{np.sort(dl)[:-1].mean():+.2f}" if len(dl) > 1 else "–", f"{sv} / {ct}", f"{z[0]:+.2f}", f"{z[1]:.1f}", f"{z[2]:.1f}")


def main():
    d = build()
    L = ["# HT_WILLY_EXIT 2026-12-21 — raw (pre-registration: reports/HT_WILLY_EXIT_2026-12-21_PREREG.md)", "",
         f"**N reconcile:** cohort {d.attrs['n_in']} → priced {len(d)} (master {int((d.block == 'master').sum())} · batch {int((d.block == 'batch').sum())}) · "
         f"runner-eligible (1h EMA20 < EMA200) {int(d.runner.sum())} · WILLY target T median {d['T'].median():+.2f} (T = +1.25 floor on {int((d['T'] <= W_BASE + 1e-9).sum())})", "",
         f"**Parity (TODAY walk vs booked):** same sign {(np.sign(d.TODAY) == np.sign(d.booked)).mean():.0%} · mean gap {np.mean(d.TODAY - d.booked):+.2f} · "
         f"kinds {d.TODAY_k.value_counts().to_dict()}", ""]
    L += ["| block | exit | N · WR · %/fill · Σ | Δ vs today | LOO Δ range | Δ w/o best 1 | stops saved / TPs cut | DCR %/day | max DD | worst day |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for b, g in [("master", d[d.block == "master"]), ("batch", d[d.block == "batch"]), ("batch w/o EDEN", d[(d.block == "batch") & (d.pair != "EDENUSDT")]),
                 ("both", d)]:
        for v in ["TODAY", "W_FULL", "W_NORUN", "W_TARGET"]:
            s = stats(g, v)
            L.append(f"| {b} | {v} | " + " | ".join(s) + " |")
            if v == "W_FULL" and b in ("master", "batch"):
                dl = (g.W_FULL - g.TODAY).values
                verdict[b] = (dl.mean() > 0) and (np.sort(dl)[:-1].mean() > 0)
    L += ["", f"**Bar (W_FULL Δ > 0 and w/o best 1 > 0, master AND batch):** master {'pass' if verdict['master'] else 'FAIL'} · batch "
          f"{'pass' if verdict['batch'] else 'FAIL'} → **{'CANDIDATE for the backtest step' if all(verdict.values()) else 'NO CHANGE'}**", ""]
    L += ["Exit kinds W_FULL: " + str(d.W_FULL_k.value_counts().to_dict()) + " · W_NORUN: " + str(d.W_NORUN_k.value_counts().to_dict())
          + " · W_TARGET: " + str(d.W_TARGET_k.value_counts().to_dict()), ""]
    x = pd.crosstab(d.TODAY_k, d.W_FULL_k)
    L += ["Today's outcome × W_FULL outcome (counts):", "", x.to_string(), ""]
    L += ["Mean %/fill by today's outcome: " + " · ".join(f"today {k} ({len(g)}): today {g.TODAY.mean():+.2f} → W_FULL {g.W_FULL.mean():+.2f}"
                                                         for k, g in d.groupby("TODAY_k")), ""]
    e = d[d.pair == "EDENUSDT"]
    if len(e):
        r = e.iloc[0]
        L += [f"EDEN 12-21: T {r['T']:+.2f} · today {r.TODAY:+.2f} ({r.TODAY_k}) → W_FULL {r.W_FULL:+.2f} ({r.W_FULL_k})", ""]
    out = os.path.join(R, "reports", "HT_WILLY_EXIT_2026-12-21_data")
    os.makedirs(out, exist_ok=True)
    d.to_csv(os.path.join(out, "fills.csv"), index=False)
    open(os.path.join(R, "reports", "HT_WILLY_EXIT_2026-12-21_raw.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
