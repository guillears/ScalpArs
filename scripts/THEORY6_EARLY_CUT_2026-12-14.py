#!/usr/bin/env python3
"""THEORY6 ⑩ — 1-hour early cut for DIST / EXH (reports/THEORY6_ADDENDUM2_EARLY_CUT_2026-12-14_PREREG.md). Research only.
Uses the Addendum 1 ⑧ per-fill paths (pl_1h = P&L net of entry costs at the 1m close of entry + 60 min, NaN when already closed)."""
import os
import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data")
X = {"DIST": 0.609375, "EXH": 0.609375, "FB": 0.24375}
EXIT_COST = 0.15
rng = np.random.default_rng(14)


def apply(df, cut):
    hit = df.pl_1h.notna() & (df.pl_1h <= cut)
    after = np.where(hit, df.pl_1h - EXIT_COST, df.net0)
    xa = np.where(hit, df.te + 3_600_000, df.x0)
    return hit.values, after, xa


def path(net, x_ms, d0, d1, x):
    days = pd.date_range(d0, d1)
    r = pd.Series(np.asarray(net, float) * x / 100).groupby(pd.to_datetime(np.asarray(x_ms, "int64"), unit="ms").normalize()).sum()
    r = r.reindex(days).fillna(0.0); e = np.r_[1.0, (1 + r).cumprod().values]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def boot(delta, day, B=4000):
    s = pd.DataFrame(dict(d=delta, k=day)).groupby("k").d.agg(["sum", "size"])
    S, N = s["sum"].values, s["size"].values
    m = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(B))]
    return np.percentile(m, [2.5, 97.5])


def row(df, cut, x, d0, d1, label):
    hit, after, xa = apply(df, cut)
    b, a = df.net0.values, after
    dl = a - b
    db, ddb, wb = path(b, df.x0, d0, d1, x); da, dda, wa = path(a, xa, d0, d1, x)
    saved = hit & (dl > 0); cutw = hit & (dl < 0)
    lo, hi = boot(dl, pd.to_datetime(df.te, unit="ms").dt.normalize().values)
    k = max(1, int(round(0.05 * len(dl))))
    wo = np.sort(dl)[:-k].sum()
    return dict(set=label, cut=cut, N=len(df), fired=int(hit.sum()), before=f"{(b > 0).mean():.0%} · {b.mean():+.2f} · Σ {b.sum():+.1f}",
                after=f"{(a > 0).mean():.0%} · {a.mean():+.2f} · Σ {a.sum():+.1f}", d_fill=round(dl.mean(), 3), ci=f"{lo:+.2f} … {hi:+.2f}",
                woBest5=round(wo, 1), saved=f"{int(saved.sum())} · {dl[saved].sum():+.1f}", cut_w=f"{int(cutw.sum())} · {dl[cutw].sum():+.1f}",
                later_winners_cut=int((hit & (b > 0)).sum()), DCR=f"{db:+.3f} → {da:+.3f}", maxDD=f"{ddb:.1f} → {dda:.1f}", worst=f"{wb:.1f} → {wa:.1f}")


def main():
    out = []
    bf = pd.read_csv(os.path.join(D, "batch_fills.csv"), low_memory=False)
    for s in ("DIST", "EXH", "FB"):
        g = bf[(bf.sleeve == s) & bf.net0.notna()]
        for coh, m in (("batch kept (today's stack)", g.kept == True), ("batch all as traded", g.kept == g.kept)):  # noqa: E712
            for cut in (-2.0, -3.0):
                out.append({"sleeve": s, **row(g[m], cut, X[s], "2026-11-18", "2026-12-14", coh)})
    for s, f in (("DIST", "bt_dist.csv.gz"), ("EXH", "bt_exh.csv.gz")):
        g = pd.read_csv(os.path.join(D, f), low_memory=False); g = g[g.net0.notna()]
        d = pd.to_datetime(g.te, unit="ms"); d0, d1 = d.min().normalize(), pd.Timestamp("2026-12-11")
        for cut in (-2.0, -3.0):
            out.append({"sleeve": s, **row(g, cut, X[s], d0, d1, "backtest")})
        hy = d.dt.year.astype(str) + "-H" + np.where(d.dt.month <= 6, "1", "2")
        for cut in (-2.0, -3.0):
            hit, after, _ = apply(g, cut); dl = after - g.net0.values
            per = pd.Series(dl).groupby(hy.values).mean()
            print(f"{s} backtest cut {cut}: half-years better {(per > 0).sum()} / {len(per)} · " + " · ".join(f"{k} {v:+.2f}" for k, v in per.items()))
    T = pd.DataFrame(out)
    pd.set_option("display.width", 300, "display.max_colwidth", 40)
    print(T.to_string(index=False))
    T.to_csv(os.path.join(R, "reports", "THEORY6_EARLY_CUT_2026-12-14_summary.csv"), index=False)


if __name__ == "__main__":
    main()
