#!/usr/bin/env python3
"""DIST — the red candle measured in the coin's own 15m ATR (pre-registered: reports/DIST_CANDLE_ATR_2026-12-16_PREREG.md). Research only.
z = −bar_ret_pct ÷ atr15_pct. Frozen buckets LOW < 1 · MID 1–2 · HIGH ≥ 2; N2 splits each DL 639 % bucket at z 1.5.
Usage: venv/bin/python -I scripts/DIST_CANDLE_ATR_2026-12-16.py [orders export]"""
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = 0.5 * 0.24375 * 5
HOLD = pd.Timestamp("2025-07-01")
BE_WR = 0.356
EXPORT = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-16_12-36-24.csv")


def zb(z):
    return np.where(z < 1.0, "LOW", np.where(z < 2.0, "MID", "HIGH"))


def pb(r):
    return np.where(r <= -7.1, "VERY BIG", np.where(r <= -3.0, "BIG", "SMALL"))


def path(day, pct, size, d0=None, d1=None):
    r = pd.Series(np.asarray(pct, float) * np.asarray(size, float) / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(d0 or r.index.min(), d1 or r.index.max())
    v = r.reindex(days).fillna(0.0).values
    e = np.r_[1.0, np.cumprod(1 + v)]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, min(v.min(), 0) * 100


def day_boot(a_net, a_day, b_net=None, b_day=None, n=2000, seed=7):
    """day-block bootstrap of mean(a) − mean(b) (or mean(a) if b is None): resample days with replacement."""
    rng = np.random.default_rng(seed)
    A = pd.DataFrame(dict(n=a_net, d=a_day, g=0))
    if b_net is not None:
        A = pd.concat([A, pd.DataFrame(dict(n=b_net, d=b_day, g=1))])
    days = A.d.unique(); grp = {d: g for d, g in A.groupby("d")}
    out = []
    for _ in range(n):
        S = pd.concat([grp[d] for d in rng.choice(days, len(days))])
        a = S[S.g == 0].n
        if b_net is None:
            out.append(a.mean())
        else:
            b = S[S.g == 1].n
            out.append(a.mean() - b.mean() if len(a) and len(b) else np.nan)
    out = np.array(out); out = out[~np.isnan(out)]
    return np.percentile(out, 2.5), np.percentile(out, 97.5), (out < 0).mean()


def tstat(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return np.nan
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


def row(g, name):
    if not len(g):
        return f"| {name} | 0 | | | | | |"
    st = (g.LIVE_k == 1); fast = st & ((g.LIVE_x - g.entry_ms) <= 2 * 3_600_000)
    return (f"| {name} | {len(g)} | {(g.net > 0).mean() * 100:.0f} % | {g.net.mean():+.2f} | {g.net.sum():+.0f} | {st.mean() * 100:.0f} % | "
            f"{fast.mean() * 100:.0f} % |")


def main(export):
    T = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False,
                    usecols=["pair", "entry_ms", "bar_ret_pct", "atr15_pct", "net_LIVE", "LIVE_k", "LIVE_x"])
    k = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    B = k.merge(T, on=["pair", "entry_ms"]).rename(columns={"net_LIVE": "net"})
    assert len(B) == 1493, len(B)
    B["d"] = pd.to_datetime(B.entry_ms, unit="ms"); B["day"] = pd.to_datetime(B.LIVE_x, unit="ms").dt.normalize()   # close day
    B["z"] = -B.bar_ret_pct / B.atr15_pct; B["zb"] = zb(B.z); B["pb"] = pb(B.bar_ret_pct)
    B["era"] = np.where(B.d < HOLD, "DESIGN", "HOLDOUT")
    B["hl"] = B.d.dt.year.astype(str) + "-H" + np.where(B.d.dt.month <= 6, "1", "2")
    H = B[B.era == "HOLDOUT"]
    L = ["# DIST — red candle in the coin's own ATR (2026-12-16)", "",
         "Pre-registered: reports/DIST_CANDLE_ATR_2026-12-16_PREREG.md. z = candle % ÷ 15m ATR % (both at the signal candle).", "",
         f"Backtest 1,493 today's-stack DIST fills · z median {B.z.median():.2f} · share LOW / MID / HIGH "
         + " / ".join(f"{(B.zb == b).mean() * 100:.0f} %" for b in ("LOW", "MID", "HIGH")), "",
         "## ① z buckets (backtest, net %, Exit B with live costs)", "",
         "| bucket | N | WR | avg % | Σ % | stopped | stopped ≤ 2 h |", "|---|---|---|---|---|---|---|"]
    for b in ("LOW", "MID", "HIGH"):
        L.append(row(B[B.zb == b], f"{b} (z {'< 1' if b == 'LOW' else '1–2' if b == 'MID' else '≥ 2'})"))
    L.append(row(B, "all"))
    L += ["", "DESIGN / HOLDOUT avg % per bucket: " + " · ".join(
        f"{b} {B[(B.zb == b) & (B.era == 'DESIGN')].net.mean():+.2f} / {H[H.zb == b].net.mean():+.2f} "
        f"({(B[(B.zb == b) & (B.era == 'DESIGN')]).shape[0]} / {(H.zb == b).sum()})" for b in ("LOW", "MID", "HIGH")), "",
        "Half-years (avg % · N), LOW / MID / HIGH:", ""]
    for h, g in B.groupby("hl"):
        L.append(f"- {h}: " + " · ".join(f"{b} {g[g.zb == b].net.mean():+.2f} ({(g.zb == b).sum()})" for b in ("LOW", "MID", "HIGH")))
    L += ["", "## ② Dose-response: z quintiles (descriptive)", "", "| quintile (z range) | N | WR | avg % | Σ % | stopped | stopped ≤ 2 h |",
          "|---|---|---|---|---|---|---|"]
    B["q"] = pd.qcut(B.z, 5, labels=False)
    for q, g in B.groupby("q"):
        L.append(row(g, f"Q{q + 1} ({g.z.min():.2f} … {g.z.max():.2f})"))

    # ③ N1 primary + N2 cells + luck test
    lo, hi = day_boot(H[H.zb == "HIGH"].net.values, H[H.zb == "HIGH"].day.values, H[H.zb == "LOW"].net.values, H[H.zb == "LOW"].day.values)[:2]
    d1 = H[H.zb == "HIGH"].net.mean() - H[H.zb == "LOW"].net.mean()
    tests = [("N1 HIGH − LOW", H.zb == "HIGH", H.zb == "LOW")]
    for p in ("VERY BIG", "BIG", "SMALL"):
        tests.append((f"N2 {p}: z ≥ 1.5 − z < 1.5", (H.pb == p) & (H.z >= 1.5), (H.pb == p) & (H.z < 1.5)))
    obs = [tstat(H[a].net, H[b].net) for _, a, b in tests]
    rng = np.random.default_rng(11); mx = []
    net = H.net.values.copy()
    for _ in range(2000):
        s = rng.permutation(net)
        mx.append(np.nanmax([tstat(s[a.values], s[b.values]) for _, a, b in tests]))
    bar = np.percentile(mx, 95)
    L += ["", "## ③ Primary reads (HOLDOUT ≥ 2025-07-01) + luck test", "",
          f"N1: HIGH − LOW = {d1:+.2f} %/fill, day-block 95 % CI {lo:+.2f} … {hi:+.2f}", "",
          "| test | N (good / bad side) | good side avg | bad side avg | Δ | DESIGN Δ | t |", "|---|---|---|---|---|---|---|"]
    Dz = B[B.era == "DESIGN"]
    dtests = [Dz.zb == "HIGH", Dz.zb == "LOW"] + sum([[(Dz.pb == p) & (Dz.z >= 1.5), (Dz.pb == p) & (Dz.z < 1.5)] for p in ("VERY BIG", "BIG", "SMALL")], [])
    for i, ((nm, a, b), t) in enumerate(zip(tests, obs)):
        da, db = dtests[2 * i], dtests[2 * i + 1]
        L.append(f"| {nm} | {a.sum()} / {b.sum()} | {H[a].net.mean():+.2f} | {H[b].net.mean():+.2f} | {H[a].net.mean() - H[b].net.mean():+.2f} | "
                 f"{Dz[da].net.mean() - Dz[db].net.mean():+.2f} | {t:+.2f} |")
    L += ["", f"Luck test: max observed t {np.nanmax(obs):+.2f} vs the shuffled 95th percentile {bar:+.2f} → "
          f"{'PASS' if np.nanmax(obs) > bar else 'FAIL'} (family of 4, one-sided)."]
    L += ["", "Converse read (descriptive): inside each z bucket, avg % by the plain % bucket (VERY BIG / BIG / SMALL, N):", ""]
    for b in ("LOW", "MID", "HIGH"):
        g = B[B.zb == b]
        L.append(f"- {b}: " + " · ".join(f"{p} {g[g.pb == p].net.mean():+.2f} ({(g.pb == p).sum()})" for p in ("VERY BIG", "BIG", "SMALL")))

    # ④ Filter bar on LOW
    lw = B[B.zb == "LOW"]
    lb = day_boot(lw.net.values, lw.day.values)
    loss = lw[lw.net < 0]
    tp = (loss.groupby("pair").net.sum().min() / loss.net.sum()) if len(loss) else np.nan
    td = (loss.groupby("day").net.sum().min() / loss.net.sum()) if len(loss) else np.nan
    wr = (lw.net > 0).mean()
    L += ["", "## ④ Locked EXPECTANCY bar on the LOW-z cell (block candidate)", "",
          f"N {len(lw)} · WR {wr * 100:.0f} % vs breakeven 35.6 % → {'✓' if wr < BE_WR else '✗'} · mean {lw.net.mean():+.2f}, "
          f"day-block CI {lb[0]:+.2f} … {lb[1]:+.2f}, P(mean < 0) {lb[2]:.2f} → {'✓' if lb[2] >= 0.95 else '✗'} · "
          f"{lw.day.nunique()} days · top pair {tp * 100:.0f} % / top day {td * 100:.0f} % of the loss"]

    # ⑤ Before → after at one size
    def scen(df, mult_low=1.0, mult_high=1.0, mult_vb=1.0):
        s = np.full(len(df), X)
        s = np.where(df.zb == "LOW", s * mult_low, s)
        s = np.where(df.zb == "HIGH", s * mult_high, s)
        s = np.where(df.pb == "VERY BIG", s * mult_vb, s)
        return s
    L += ["", "## ⑤ Before → after (one size X 0.609; DCR %/day over every calendar day · max DD · worst day)", "",
          "| set | today | block LOW z | HIGH z × 1.5 | VERY BIG × 1.5 (DL 748) |", "|---|---|---|---|---|"]
    for nm, df in (("backtest full", B), ("DESIGN", B[B.era == "DESIGN"]), ("HOLDOUT", H)):
        cells = []
        for sc in (dict(), dict(mult_low=0.0), dict(mult_high=1.5), dict(mult_vb=1.5)):
            c = path(df.day, df.net, scen(df, **sc))
            cells.append(f"{c[0]:+.3f} · {c[1]:.1f} · {c[2]:.1f}")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")

    def eq_dd(df, sc):
        """%/day of the tilt rescaled (whole DIST size × k) to the baseline's max DD (bisection on k)."""
        base = path(df.day, df.net, scen(df))[1]
        lo_, hi_ = 0.3, 1.5
        for _ in range(40):
            k_ = (lo_ + hi_) / 2
            dd = path(df.day, df.net, scen(df, **sc) * k_)[1]
            lo_, hi_ = (k_, hi_) if dd > base else (lo_, k_)
        return path(df.day, df.net, scen(df, **sc) * lo_)[0], lo_
    a_, ka = eq_dd(B, dict(mult_high=1.5)); b_, kb = eq_dd(B, dict(mult_vb=1.5))
    L += ["", f"At the SAME max DD as today ({path(B.day, B.net, scen(B))[1]:.1f} %, close-day path; whole DIST size rescaled): HIGH z × 1.5 {a_:+.3f} %/day (size × {ka:.2f}) vs "
          f"VERY BIG × 1.5 {b_:+.3f} %/day (size × {kb:.2f}) vs today +{path(B.day, B.net, scen(B))[0]:.3f}."]

    # ⑥ Real fills
    o = pd.read_csv(export, low_memory=False)
    r = o[(o.entry_strategy == "DISTRIBUTION_SHORT") & (o.status == "CLOSED")].copy()
    r["z"] = -pd.to_numeric(r.entry_dist_bar_ret_pct) / pd.to_numeric(r.entry_dist_atr_pct)
    r["zb"] = zb(r.z); r["net"] = pd.to_numeric(r.pnl_percentage)
    r["cl"] = pd.to_datetime(r.closed_at, format="mixed")
    L += ["", f"## ⑥ Real DIST fills (as traded, in-sample; {os.path.basename(export)})", "",
          "| bucket | N | WR | avg % | Σ % |", "|---|---|---|---|---|"]
    for b in ("LOW", "MID", "HIGH"):
        g = r[r.zb == b]
        L.append(f"| {b} | {len(g)} | {(g.net > 0).mean() * 100:.0f} % | {g.net.mean():+.2f} | {g.net.sum():+.1f} |" if len(g) else f"| {b} | 0 | | | |")
    L.append(f"| all | {len(r)} | {(r.net > 0).mean() * 100:.0f} % | {r.net.mean():+.2f} | {r.net.sum():+.1f} |")
    v = r[r.pair == "VTHOUSDT"]
    if len(v):
        L.append(f"\nVTHO 12-16: z {v.z.iloc[-1]:.2f} ({v.zb.iloc[-1]}).")
    d0, d1_ = r.cl.min().normalize(), r.cl.max().normalize()
    cb = path(r.cl, r.net, np.full(len(r), X), d0, d1_)
    k_ = r[r.zb != "LOW"]
    ca = path(k_.cl, k_.net, np.full(len(k_), X), d0, d1_) if len(k_) else (0, 0, 0)
    L.append(f"Batch block LOW z: DCR {cb[0]:+.3f} → {ca[0]:+.3f} %/day · max DD {cb[1]:.1f} → {ca[1]:.1f} · worst day {cb[2]:.1f} → {ca[2]:.1f}")
    r["pb"] = pb(pd.to_numeric(r.entry_dist_bar_ret_pct))
    for nm, sz in (("HIGH z × 1.5", np.where(r.zb == "HIGH", 1.5, 1.0) * X), ("VERY BIG × 1.5", np.where(r.pb == "VERY BIG", 1.5, 1.0) * X)):
        c = path(r.cl, r.net, sz, d0, d1_)
        L.append(f"Batch {nm}: DCR {cb[0]:+.3f} → {c[0]:+.3f} %/day · max DD {cb[1]:.1f} → {c[1]:.1f} · worst day {cb[2]:.1f} → {c[2]:.1f}")
    hz = B[B.zb == "HIGH"]
    L += ["", "## Verdict", "",
          f"- N1 FAIL: luck test (above) and DESIGN reversed (HIGH − LOW DESIGN {B[(B.era == 'DESIGN') & (B.zb == 'HIGH')].net.mean() - B[(B.era == 'DESIGN') & (B.zb == 'LOW')].net.mean():+.2f} vs HOLDOUT {d1:+.2f}).",
          "- N2 FAIL: z does not sort inside the VERY BIG / BIG buckets; the SMALL z ≥ 1.5 cell has 5 fills (degenerate t).",
          "- N3 (descriptive): low z is stopped faster (≤ 2 h 50 % vs 35 %) but still nets positive — not a filter.",
          f"- Block LOW z: fails the locked EXPECTANCY bar (WR {(lw.net > 0).mean() * 100:.0f} % > 35.6 %, mean {lw.net.mean():+.2f} > 0).",
          f"- HIGH z tilt: Pattern-W gate fails on WR ({(hz.net > 0).mean() * 100:.0f} % < 70 %); weaker than the DL 748 VERY BIG tilt at equal drawdown.",
          "- → NO CHANGE, no observe line."]
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(R, "reports", "DIST_CANDLE_ATR_2026-12-16.md"), "w").write(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else EXPORT)
