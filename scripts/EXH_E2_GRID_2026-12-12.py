#!/usr/bin/env python3
"""EXH E2 on ROUND cut-offs only (operator 12-12: "7.1 % … fitted number"). Research only, DECISION_LOG 745.
The DL 739 / 741 run-up cut 7.09 % was the BATCH's lowest-tercile cut (not DESIGN) — withdrawn. Grid: run-up ≤ {5, 7.5, 10} % × 24 h high older
than {0.5, 1, 2} h. Backtest 1,672 EXH fills with a full 24 h of local futures 1m (w7 = today's exit); batch 52 today's-filter fills (booked).
Before → after: total %, DCR, max DD, and DCR at the equal-drawdown size. A real effect = a plateau across the grid.
Usage: venv/bin/python -I scripts/EXH_E2_GRID_2026-12-12.py"""
import importlib.util, os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("th", os.path.join(R, "scripts", "EXH_LOWRUNUP_THEORY_2026-12-12.py"))
TH = importlib.util.module_from_spec(sp); sp.loader.exec_module(TH)
X = 0.5 * 0.24375 * 5


def path(day, pct, x):
    r = pd.Series(np.asarray(pct, float) * x / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(r.index.min(), r.index.max()); eq = np.cumprod([1 + r.get(d, 0.0) for d in days])
    return (eq[-1] ** (1 / len(days)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1, eq])[1:] - 1).min() * 100


def eqdd(day, v, target):
    lo, hi = 0.05, 4 * X
    for _ in range(45):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if path(day, v, mid)[1] > target else (lo, mid)
    return path(day, v, lo)[0], lo / X


def main():
    C, H1 = TH.C, TH.H1
    f = os.path.join(R, "reports", "EXH_E2_GRID_2026-12-12_bt.csv")
    if os.path.exists(f):
        b = pd.read_csv(f)
    else:
        b = pd.read_csv(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "bt_tp_state.csv")); F = []
        for r in b.itertuples():
            a = C.k1m(r.pair, int(r.entry_ms) - 24 * H1, int(r.entry_ms))
            F.append(TH.feats_from(a["t"], a["o"], a["h"], a["c"], int(r.entry_ms)) if a is not None and len(a["t"]) else (np.nan,) * 3)
        b[["pre3h", "off24", "h_hi"]] = pd.DataFrame(F, index=b.index); b = b[b.pre3h.notna()]; b.to_csv(f, index=False)
    b["d"] = pd.to_datetime(b.entry_ms, unit="ms")
    e = pd.read_csv(os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data", "cohort.csv")); e = e[e.sleeve == "EXH"].copy()
    h = pd.read_csv(os.path.join(R, "reports", "EXH_LOWRUNUP_THEORY_2026-12-12_batch.csv")) if os.path.exists(os.path.join(R, "reports", "EXH_LOWRUNUP_THEORY_2026-12-12_batch.csv")) else None
    import scout_dist_tp_shadow as DT, scout_long_stop4 as LS
    now = int(pd.Timestamp.now("UTC").value // 10**6); bud = LS.Budget(); G = []
    for r in e.itertuples():
        te = int((pd.Timestamp(r.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)) // 60000 * 60000
        k = [x for x in (DT.fetch_bars(r.pair, te - 24 * H1, now, bud) or []) if te - 24 * H1 <= x[0] < te]
        G.append(TH.feats_from([x[0] for x in k], np.array([x[1] for x in k]), np.array([x[2] for x in k]), np.array([x[4] for x in k]), te) if k else (np.nan,) * 3)
    e[["p3", "off24", "h_hi"]] = pd.DataFrame(G, index=e.index)
    d0, m0 = path(b.d, b.w7, X); rows = []
    for ru in (5.0, 7.5, 10.0):
        for ag in (0.5, 1.0, 2.0):
            z = ((b.pre3h <= ru) & (b.h_hi > ag)).values; v = np.where(z, 0, b.w7)
            d1, m1 = path(b.d, v, X); de, s = eqdd(b.d, v, m0)
            hy = b.assign(z=z).groupby(["hl", "z"]).w7.mean().unstack()
            worse = int((hy[True] < hy[False]).sum()) if True in hy else 0
            ze = ((e.p3 <= ru) & (e.h_hi > ag)).fillna(False).values
            rows.append(dict(cut=f"run-up ≤ {ru:g} % ∧ high > {ag:g} h", blocked=f"{int(z.sum())} · {(b.w7[z] > 0).mean() * 100:.0f}% · {b.w7[z].mean():+.2f}",
                             kept_avg=round(b.w7[~z].mean(), 2), halves_worse=f"{worse}/{hy.shape[0]}", total=f"{b.w7.sum():+.0f} → {v.sum():+.0f}",
                             dcr=f"{d0:+.3f} → {d1:+.3f}", maxdd=f"{m0:.1f} → {m1:.1f}", dcr_eq_dd=f"{de:+.3f} ({s:.2f}×)",
                             batch=f"{int(ze.sum())} · {e.pnl_percentage[ze].mean():+.2f} → total {e.pnl_percentage.sum():+.1f} → {e.pnl_percentage[~ze].sum():+.1f}"))
    O = pd.DataFrame(rows); O.to_csv(os.path.join(R, "reports", "EXH_E2_GRID_2026-12-12.csv"), index=False)
    pd.set_option("display.width", 260); print(O.to_string(index=False))


if __name__ == "__main__":
    main()
