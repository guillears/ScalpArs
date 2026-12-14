#!/usr/bin/env python3
"""THEORY6 ⑪ — early-cut timing grid (reports/THEORY6_ADDENDUM3_CUT_TIMING_GRID_2026-12-14_PREREG.md). Research only.
Stage 'paths': re-runs the Addendum 1 walker (scripts/THEORY6_ADD1_2026-12-14.py) with checkpoints 30m / 1h / 2h / 4h into its own folder
(kline cache shared with ADD1). Stage 'grid': the 8 cells per sleeve, batch first then backtest."""
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "reports", "THEORY6_GRID_2026-12-14_data")
os.makedirs(OUT, exist_ok=True)
MIN, H1 = 60_000, 3_600_000
KS = [("30m", 30 * MIN), ("1h", H1), ("2h", 2 * H1), ("4h", 4 * H1)]
X = 0.609375
rng = np.random.default_rng(14)


def paths():
    """Writes a patched copy of the Addendum 1 walker (checkpoints 30m / 1h / 2h / 4h, outputs to OUT, kline cache shared with ADD1) into OUT and
    runs its batch / btdist / btexh stages as a SEPARATE process (its multiprocessing pool must import the walker by module name)."""
    import subprocess
    src = open(os.path.join(R, "scripts", "THEORY6_ADD1_2026-12-14.py")).read()
    rep = [('HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)', f'R = {R!r}; HERE = os.path.join(R, "scripts")'),
           ('OUT = os.path.join(R, "reports", TAG + "_data"); os.makedirs(OUT, exist_ok=True)\nKC = os.path.join(OUT, "klines"); os.makedirs(KC, exist_ok=True)',
            'OUT = os.path.join(R, "reports", "THEORY6_GRID_2026-12-14_data"); os.makedirs(OUT, exist_ok=True)\nKC = os.path.join(R, "reports", TAG + "_data", "klines")'),
           ('KS = [("15m", 15 * MIN), ("1h", H1), ("4h", 4 * H1), ("12h", 12 * H1)]', 'KS = [("30m", 30 * MIN), ("1h", H1), ("2h", 2 * H1), ("4h", 4 * H1)]')]
    for a, b in rep:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    w = os.path.join(OUT, "t6grid_walker.py")
    open(w, "w").write(src)
    for st in ("batch", "btdist", "btexh"):
        subprocess.run([sys.executable, "-I", w, st], cwd=OUT, check=True)


def path_stats(net, x_ms, d0, d1):
    days = pd.date_range(d0, d1)
    r = pd.Series(np.asarray(net, float) * X / 100).groupby(pd.to_datetime(np.asarray(x_ms, "int64"), unit="ms").normalize()).sum()
    r = r.reindex(days).fillna(0.0); e = np.r_[1.0, (1 + r).cumprod().values]
    return (e[-1] ** (1 / len(days)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def cell(g, k, ms, c, d0, d1):
    thr = c if c < 0 else -c * g["slx"]           # c < 0: fixed %; c > 0: a fraction f of the fill's own stop distance (Addendum 3b)
    hit = (g[f"pl_{k}"].notna() & (g[f"pl_{k}"] <= thr)).values
    a = np.where(hit, g[f"pl_{k}"] - 0.15, g.net0); xa = np.where(hit, g.te + ms, g.x0)
    dl = a - g.net0.values
    s = pd.DataFrame(dict(d=dl, k=pd.to_datetime(g.te, unit="ms").dt.normalize().values)).groupby("k").d.agg(["sum", "size"])
    S, N = s["sum"].values, s["size"].values
    m = [S[i].sum() / N[i].sum() for i in (rng.integers(0, len(S), len(S)) for _ in range(4000))]
    lo, hi = np.percentile(m, [0.15625, 99.84375])   # Bonferroni over 16 cells per sleeve (Addendum 3b)
    cd = np.sort(dl[hit]); kk = max(1, int(round(0.05 * len(cd)))) if len(cd) else 0
    wo = cd[:-kk].sum() if len(cd) > kk else (0.0 if not len(cd) else cd.sum() - cd.max())
    b0, dd0, w0 = path_stats(g.net0, g.x0, d0, d1); b1, dd1, w1 = path_stats(a, xa, d0, d1)
    d = pd.to_datetime(g.te, unit="ms"); hy = d.dt.year.astype(str) + "-H" + np.where(d.dt.month <= 6, "1", "2")
    per = pd.Series(dl).groupby(hy.values).mean()
    return dict(k=k, cut=(f"{c:g} %" if c < 0 else f"{c:g}×stop"), fired=int(hit.sum()), saved=f"{int((hit & (dl > 0)).sum())} · {dl[hit & (dl > 0)].sum():+.1f}",
                cut_winners=f"{int((hit & (dl < 0)).sum())} · {dl[hit & (dl < 0)].sum():+.1f}", total=f"{g.net0.sum():+.1f} → {a.sum():+.1f}",
                d_fill=round(dl.mean(), 3), ci99=f"{lo:+.3f} … {hi:+.3f}"   # (name kept for the frozen csv) = the two-sided 99.6875 % interval, hy=f"{(per > 0).sum()}/{len(per)}", wo_best5_cut=round(wo, 1),
                DCR=f"{b0:+.3f} → {b1:+.3f}", maxDD=f"{dd0:.1f} → {dd1:.1f}", worst=f"{w0:.1f} → {w1:.1f}",
                PASS=bool(dl.mean() > 0 and lo > 0 and (per > 0).sum() >= 4 and b1 >= b0 and dd1 >= dd0 and wo > 0))


def stops(s, g):
    """each backtest fill's own stop distance %: DIST sl0 from the DL 752 bt_fills, EXH sl from the B28 kept pickle (the walkers' own inputs),
    matched on pair + the nearest entry within 20 min."""
    if s == "DIST":
        src = pd.read_csv(os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14_data", "bt_fills.csv.gz"), usecols=["pair", "entry_ms", "sl0"]).rename(columns={"sl0": "sl"})
    else:
        src = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl"))[["pair", "entry_ms", "sl"]]
    src = src.drop_duplicates(["pair", "entry_ms"]).sort_values("entry_ms")
    a = g[["pair", "te"]].reset_index().sort_values("te")
    m = pd.merge_asof(a, src.rename(columns={"entry_ms": "te_src"}), left_on="te", right_on="te_src", by="pair", direction="nearest",
                      tolerance=20 * 60_000)
    return m.set_index("index").sort_index()["sl"].astype(float).values


def grid():
    pd.set_option("display.width", 320)
    B = pd.read_csv(os.path.join(OUT, "batch_fills.csv"), low_memory=False)
    for s in ("DIST", "EXH"):
        for coh, f in (("BATCH kept (today's stack, in-sample)", lambda g: g[g.kept == True]), ("BATCH all as traded", lambda g: g)):  # noqa: E712
            g = f(B[(B.sleeve == s) & B.net0.notna()])
            g = g.assign(slx=pd.to_numeric(g.sl, errors="coerce"))
            rows = [cell(g, k, ms, c, "2026-11-18", "2026-12-14") for k, ms in KS for c in (-2.0, -3.0, 0.50, 0.75)]
            print(f"\n### {s} — {coh} (N {len(g)})"); print(pd.DataFrame(rows).drop(columns=["PASS"]).to_string(index=False))
    for s, f in (("DIST", "bt_dist.csv.gz"), ("EXH", "bt_exh.csv.gz")):
        g = pd.read_csv(os.path.join(OUT, f), low_memory=False); g = g[g.net0.notna()]
        g = g.assign(slx=stops(s, g))
        print(f"{s} backtest stop-distance coverage {g.slx.notna().mean():.1%} · median {g.slx.median():.2f}")
        d0 = pd.to_datetime(g.te, unit="ms").min().normalize()
        rows = [cell(g, k, ms, c, d0, "2026-12-11") for k, ms in KS for c in (-2.0, -3.0, 0.50, 0.75)]
        T = pd.DataFrame(rows); T.to_csv(os.path.join(R, "reports", f"THEORY6_GRID_2026-12-14_{s}_backtest.csv"), index=False)
        print(f"\n### {s} — BACKTEST (N {len(g)}) — decides"); print(T.to_string(index=False))


if __name__ == "__main__":
    {"paths": paths, "grid": grid}[sys.argv[1] if len(sys.argv) > 1 else "grid"]()
