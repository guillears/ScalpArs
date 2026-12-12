#!/usr/bin/env python3
"""EXH + DIST winners vs losers on TODAY's filters, batch 11-18 → 12-12 (operator 12-12: "Analise deeply EXH and DIST with current filters in
current batch · see why today was so bad"). Research only. Extends B29_EXH_WL / B29_DIST_WL (12-11) with the 12-12 fills + two NEW variables
from today's losers: pre3h (coin % move in the 3 h before entry, futures 1m) and reentry (same pair, same sleeve, a STOP closed ≤ 24 h before).
Cohort: reports/TP45_RECHECK_2026-12-12_fills.csv kept (EXH 52 · DIST 18, reconciled) + every numeric entry_* stamp from the 18:16 export.
Targets: booked % (pnl) and WORKED (peak_pnl ≥ +1 % before the close). 1D: sign / median / terciles, Welch t; family null = 300 shuffles
of the outcome (max |t| over every cut). Coverage < 80 % → not tested (listed).
Usage: venv/bin/python -I scripts/EXH_DIST_WL_1212_2026-12-12.py"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
import scout_dist_tp_shadow as DT, scout_long_stop4 as LS   # noqa: E402
rng = np.random.default_rng(1212)
OUT = os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data"); os.makedirs(OUT, exist_ok=True)


def cuts(x):
    x = pd.to_numeric(x, errors="coerce"); out = {}
    if x.notna().mean() < 0.8 or x.nunique() < 3:
        return out
    if (x < 0).any() and (x > 0).any():
        out["sign>0"] = x > 0
    m = x.median(); out["med>"] = x > m
    lo, hi = x.quantile([1 / 3, 2 / 3]); out["ter_hi"] = x > hi; out["ter_lo"] = x <= lo
    return {k: v.fillna(False).values for k, v in out.items()}


def tstat(y, z):
    a, b = y[z], y[~z]
    if len(a) < 4 or len(b) < 4:
        return np.nan
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b) + 1e-12)


def screen(df, cols, ycol):
    C = {(c, k): z for c in cols for k, z in cuts(df[c]).items() if 5 <= z.sum() <= len(df) - 5}
    y = df[ycol].astype(float).values
    rows = [dict(col=c, cut=k, n=int(z.sum()), zone=y[z].mean(), rest=y[~z].mean(), t=tstat(y, z)) for (c, k), z in C.items()]
    mx = []
    for _ in range(300):
        ys = rng.permutation(y); mx.append(np.nanmax([abs(tstat(ys, z)) for z in C.values()]))
    T = pd.DataFrame(rows).sort_values("t", key=abs, ascending=False)
    T["family_p"] = [float(np.mean(np.array(mx) >= abs(t))) for t in T.t]
    return T, float(np.percentile(mx, 95)), len(C)


def main():
    f = pd.read_csv(os.path.join(R, "reports", "TP45_RECHECK_2026-12-12_fills.csv"))
    f = f[f.kept].copy()
    o = pd.read_csv(os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-12_18-16-53.csv"), low_memory=False)
    o = o[o.status == "CLOSED"]
    f = f.merge(o, on=["opened_at", "pair"], how="left", suffixes=("", "_o"))
    f["o"] = pd.to_datetime(f.opened_at); f["c"] = pd.to_datetime(f.closed_at, format="mixed")
    now = int(pd.Timestamp.now("UTC").value // 10**6); bud = LS.Budget(); pre = []
    for r in f.itertuples():
        te = int((r.o - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1))
        b = [q for q in (DT.fetch_bars(r.pair, te - 3 * 3_600_000, now, bud) or []) if q[0] < te // 60000 * 60000]
        pre.append((b[-1][4] / b[0][1] - 1) * 100 if len(b) > 100 else np.nan)
    f["pre3h"] = pre
    allo = o.copy(); allo["c"] = pd.to_datetime(allo.closed_at, format="mixed")
    f["reentry"] = [int(((allo.pair == r.pair) & (allo.entry_strategy == r.entry_strategy) & (allo.close_reason == "STOP_LOSS")
                         & (allo.c < r.o) & (allo.c >= r.o - pd.Timedelta(hours=24))).any()) for r in f.itertuples()]
    f["worked"] = (f.peak_pnl >= 1).astype(int)
    f["win"] = (f.pnl_percentage > 0).astype(int)
    f.to_csv(os.path.join(OUT, "cohort.csv"), index=False)
    L = []
    for s, sl in (("EXH", "EXHAUSTION_SHORT"), ("DIST", "DISTRIBUTION_SHORT")):
        g = f[f.sleeve == s].reset_index(drop=True)
        num = [c for c in g.columns if (c.startswith("entry_") or c in ("pre3h", "reentry")) and pd.api.types.is_numeric_dtype(g[c])
               and c not in ("entry_price",)]
        tested = [c for c in num if pd.to_numeric(g[c], errors="coerce").notna().mean() >= 0.8 and g[c].nunique() >= 3]
        L.append(f"\n## {s}: {len(g)} kept fills · WR {g.win.mean() * 100:.0f} % · avg {g.pnl_percentage.mean():+.2f} · worked {g.worked.mean() * 100:.0f} % · "
                 f"{len(tested)} variables tested of {len(num)} numeric stamps (+ pre3h / reentry)")
        for ycol in ("pnl_percentage", "worked"):
            T, p95, ncut = screen(g, tested + [c for c in ("pre3h",) if c not in tested], ycol)
            T.to_csv(os.path.join(OUT, f"{s}_{ycol}_1D.csv"), index=False)
            L.append(f"### target {ycol}: {ncut} cuts · null 95th max|t| {p95:.2f} · best family p {T.family_p.min():.2f}")
            for r in T.head(8).itertuples():
                L.append(f"  {r.col} {r.cut}: N {r.n} · zone {r.zone:+.2f} vs rest {r.rest:+.2f} · t {r.t:+.2f} · family p {r.family_p:.2f}")
        for v in ("pre3h", "reentry"):
            z = g[v] > (0 if v == "reentry" else g.pre3h.median())
            L.append(f"  NEW {v} {'=1' if v == 'reentry' else '> median ' + format(g.pre3h.median(), '.1f') + ' %'}: "
                     f"{int(z.sum())} · {g[z].win.mean() * 100:.0f} % · {g[z].pnl_percentage.mean():+.2f} vs {int((~z).sum())} · "
                     f"{g[~z].win.mean() * 100:.0f} % · {g[~z].pnl_percentage.mean():+.2f}")
    print("\n".join(L))
    open(os.path.join(OUT, "summary.txt"), "w").write("\n".join(L))


if __name__ == "__main__":
    main()
