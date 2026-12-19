#!/usr/bin/env python3
"""DIST TOPPOS30 backtest (pre-registered: reports/DIST_TOPPOS30_2026-12-19_PREREG.md). Research only.
F30 = top-trader position L/S ratio change over the last 30 min usable at entry (Route B lag rule, scout_exh_toppos_771.toppos_chg),
backtest from the cached data-archive metrics (ta_wl_features.metrics_frame, sum_toptrader_long_short_ratio, create_time = ratio_ts).
Usage: venv/bin/python -I scripts/DIST_TOPPOS30_2026-12-19.py"""
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
import ta_wl_features as TW          # noqa: E402
import scout_exh_toppos_771 as TP    # noqa: E402

OUT = os.path.join(R, "reports", "DIST_TOPPOS30_2026-12-19.md")
CUT = -0.0818
DAY, H1 = 86_400_000, 3_600_000
HOL = int(pd.Timestamp("2025-07-01").value // 10**6)
X = 0.609375
rng = np.random.default_rng(30)
L = []
say = lambda s="": (print(s), L.append(s))


def f30(mf, t):
    if mf is None:
        return np.nan
    w = mf[(mf.ct >= t - 3 * H1) & (mf.ct <= t)]
    if not len(w):
        return np.nan
    rows = pd.DataFrame(dict(minute=w.ct.values + 10 * 60_000, ratio_ts=w.ct.values, top_ls_pos=w.sum_toptrader_long_short_ratio.astype(float).values))
    v = TP.toppos_chg(rows, t)
    return np.nan if v is None else v


def ub95(y, day):
    g = pd.Series(np.asarray(y, float)).groupby(np.asarray(day)).apply(list).tolist()
    m = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() for _ in range(4000)]
    return float(np.quantile(m, 0.95))


def risk(net, day, d0, d1):
    days = np.arange(d0, d1 + 1)
    r = pd.Series(np.asarray(net, float)).groupby(np.asarray(day)).sum().reindex(days, fill_value=0.0).values * X / 100
    eq = np.cumprod(1 + r)
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, r.min() * 100


def line(d):
    return f"{len(d)} · {(d.net > 0).mean() * 100:.0f} % · {d.net.mean():+.2f} · Σ {d.net.sum():+.1f}" if len(d) else "0"


def main():
    say("# DIST TOPPOS30 — top traders cutting longs hard in the last 30 min (2026-12-19)\n")
    say("Pre-registration: `reports/DIST_TOPPOS30_2026-12-19_PREREG.md` (unchanged). Code: `scripts/DIST_TOPPOS30_2026-12-19.py`.\n")
    # ── parity: archive F30 vs Route B F30 on the real fills
    F = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-12-19_data", "routeb_features.csv"))
    F["t"] = [int(x.value // 10**6) for x in pd.to_datetime(F["T"])]   # (run 1) datetime64[us] cast gave the wrong unit
    cache = {}
    def mf_of(p):
        if p not in cache:
            cache[p] = TW.metrics_frame(p)
        return cache[p]
    F["a30"] = [f30(mf_of(p), t) for p, t in zip(F.pair, F.t)]
    both = F[F.F4b_top_pos_chg_30.notna() & F.a30.notna()]
    agree = ((both.F4b_top_pos_chg_30 <= CUT) == (both.a30 <= CUT)).mean() if len(both) else np.nan
    gap = (both.F4b_top_pos_chg_30 - both.a30).abs().median() if len(both) else np.nan
    say(f"## Parity — archive F30 vs Route B F30 on real fills: both readable {len(both)} of {len(F)} · median |diff| {gap:.4f} · "
        f"zone agreement {agree * 100:.0f} % (gates ≤ 0.02 and ≥ 80 %)\n")
    valid = len(both) >= 8 and gap <= 0.02 and agree >= 0.8
    if not valid:
        say("**INVALID — the archive does not reproduce the live feature; nothing is read (pre-registered).**")
        open(OUT, "w").write("\n".join(L) + "\n")
        return
    # ── backtest
    B = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", "bt_dist.csv.gz"), usecols=["pair", "te", "net0", "x0"])
    p4 = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), usecols=["pair", "entry_ms", "top_pos_chg4h"]).drop_duplicates(["pair", "entry_ms"])
    B = B.merge(p4.rename(columns={"entry_ms": "te"}), on=["pair", "te"], how="left").rename(columns={"net0": "net"})
    B["f30"] = [f30(mf_of(p), int(t)) for p, t in zip(B.pair, B.te)]
    B["day"] = B.te // DAY
    B["era"] = np.where(B.te < HOL, "DESIGN", "HOLDOUT")
    n0 = len(B)
    K = B[B.f30.notna()].reset_index(drop=True)
    w, l_ = K.net[K.net > 0].mean(), -K.net[K.net <= 0].mean()
    be = l_ / (w + l_)
    say(f"## Backtest — {n0} fills · F30 readable {len(K)} (unreadable {n0 - len(K)}, never counted as rest) · all {line(K)} · breakeven WR {be * 100:.0f} %\n")
    q = K.f30.quantile([1 / 3, 0.2, 0.4, 0.6, 0.8]).values
    say(f"F30 distribution: median {K.f30.median():+.4f} · backtest lower tercile cut {q[0]:+.4f} · share ≤ {CUT} = {(K.f30 <= CUT).mean() * 100:.0f} %\n")
    say("| cell | zone | rest | DESIGN zone vs rest | HOLDOUT zone vs rest |\n|---|---|---|---|---|")
    for name, z in (("Z1 F30 ≤ −0.0818", K.f30 <= CUT), ("Z2 backtest lower tercile", K.f30 <= q[0])):
        a, b = K[z], K[~z]
        ers = " | ".join(f"{a.net[a.era == e].mean():+.2f} ({int((a.era == e).sum())}) vs {b.net[b.era == e].mean():+.2f}" for e in ("DESIGN", "HOLDOUT"))
        say(f"| {name} | {line(a)} | {line(b)} | {ers} |")
    say("")
    K["qq"] = pd.qcut(K.f30, 5, labels=["Q1 (most cut)", "Q2", "Q3", "Q4", "Q5 (most added)"])
    say("Dose response (quintiles of F30): " + " · ".join(f"{k} {line(g)}" for k, g in K.groupby("qq", observed=True)) + "\n")
    t4 = K.dropna(subset=["top_pos_chg4h"]).copy()
    t4["t4"] = pd.qcut(t4.top_pos_chg4h, 3, labels=["4h most cut", "4h mid", "4h least cut"])
    c4 = []
    for k, g in t4.groupby("t4", observed=True):
        z = g.f30 <= CUT
        c4.append(g.net[z].mean() < g.net[~z].mean() if z.sum() >= 5 else False)
        say(f"C4h {k}: Z1 {line(g[z])} vs rest {line(g[~z])}")
    say("")
    # ── legs on Z1
    z = (K.f30 <= CUT).values
    zn = K[z]
    loss = -zn.net.clip(upper=0)
    ub = ub95(zn.net.values, zn.day.values) if len(zn) > 2 else np.nan
    obs = zn.net.mean()
    sims = []
    days_idx = [np.where(K.day.values == d)[0] for d in np.unique(K.day.values)]
    for _ in range(2000):
        zz = np.zeros(len(K), bool)
        for ix in days_idx:
            k = int(z[ix].sum())
            if k:
                zz[rng.choice(ix, k, replace=False)] = True
        sims.append(K.net.values[zz].mean())
    # within-day shuffle keeps the day mix; a zone that is just "bad days" survives it — so also a global shuffle
    simg = [K.net.values[rng.choice(len(K), int(z.sum()), replace=False)].mean() for _ in range(4000)]
    p_day, p_glob = float((np.array(sims) <= obs).mean()), float((np.array(simg) <= obs).mean())
    eras = [zn.net[zn.era == e].mean() < K.net[~z][K.era[~z] == e].mean() for e in ("DESIGN", "HOLDOUT") if (zn.era == e).sum() >= 3]
    legs = dict(wr_below_be=(zn.net > 0).mean() < be, ub95_below0=ub < 0,
                days8_conc=zn.day.nunique() >= 8 and loss.groupby(zn.day).sum().max() / max(loss.sum(), 1e-9) < 0.5
                and loss.groupby(zn.pair).sum().max() / max(loss.sum(), 1e-9) < 0.5,
                n15=len(zn) >= 15, both_eras=len(eras) == 2 and all(eras), luck=min(p_day, p_glob) <= 0.05 and max(p_day, p_glob) <= 0.10,
                c4h=sum(c4) >= 2)
    say(f"## Z1 verdict legs\nN {len(zn)} on {zn.day.nunique()} days · WR {(zn.net > 0).mean() * 100:.0f} % vs breakeven {be * 100:.0f} % · "
        f"day-clustered 95 % upper bound {ub:+.2f} · luck p (within-day shuffle) {p_day:.3f} · (global) {p_glob:.3f}")
    say(" · ".join(f"{k} {'✓' if v else '✗'}" for k, v in legs.items()))
    d0, d1 = int(K.day.min()), int((K.x0.max()) // DAY)
    b, a = risk(K.net, K.x0 // DAY, d0, d1), risk(K.net[~z], (K.x0 // DAY)[~z], d0, d1)
    say(f"block Z1 (one size 0.61): %/day {b[0]:+.3f} → {a[0]:+.3f} · max DD {b[1]:.1f} → {a[1]:.1f} % · worst day {b[2]:.1f} → {a[2]:.1f} %")
    say(f"\n**Z1: {'FILTER CANDIDATE' if all(legs.values()) else 'FAIL'}**")
    K.to_csv(os.path.join(R, "reports", "DIST_WL_2026-12-19_data", "toppos30_bt.csv"), index=False)
    open(OUT, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
