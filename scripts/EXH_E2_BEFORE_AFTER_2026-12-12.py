#!/usr/bin/env python3
"""EXH E2 before → after (operator 12-12: "Explain me better E2 effect in current batch and in backtest, before and after"). Research only, DL 739.
Rule tested: BLOCK an EXH signal when the coin rose ≤ 7.09 % in the 3 h before entry AND its 24 h high was set > 0.672 h before entry
(cuts frozen in DL 739 from DESIGN quantiles). Batch = 52 today's-filter fills (booked %); backtest = EXH 1,830 (w7 = today's exit) with a
full 24 h of local futures 1m. One size; DCR calendar-day compound; totals = Σ %. Usage: venv/bin/python -I scripts/EXH_E2_BEFORE_AFTER_2026-12-12.py"""
import importlib.util, os, sys
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("th", os.path.join(R, "scripts", "EXH_LOWRUNUP_THEORY_2026-12-12.py"))
TH = importlib.util.module_from_spec(sp); sp.loader.exec_module(TH)
X = 0.5 * 0.24375 * 5


def dcr(day, pct, d0, d1):
    r = pd.Series(np.asarray(pct, float) * X / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize())
    eq = np.cumprod([1 + r.get(x, 0.0) for x in days])
    return (eq[-1] ** (1 / len(days)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1, eq])[1:] - 1).min() * 100


def line(name, g, pnl, z, day, d0, d1):
    s = lambda q: f"{len(q)} · {(q[pnl] > 0).mean() * 100:.0f}% · {q[pnl].mean():+.2f}" if len(q) else "0"
    a, b = dcr(g[day], g[pnl], d0, d1), dcr(g[~z][day], g[~z][pnl], d0, d1)
    return dict(block=name, before=s(g), blocked=s(g[z]), kept=s(g[~z]), total=f"{g[pnl].sum():+.1f} → {g[~z][pnl].sum():+.1f}",
                dcr=f"{a[0]:+.3f} → {b[0]:+.3f}", maxdd=f"{a[1]:.1f} → {b[1]:.1f}")


def main():
    C = TH.C; H1 = TH.H1
    b = pd.read_csv(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "bt_tp_state.csv"))
    F = []
    for r in b.itertuples():
        a = C.k1m(r.pair, int(r.entry_ms) - 24 * H1, int(r.entry_ms))
        F.append(TH.feats_from(a["t"], a["o"], a["h"], a["c"], int(r.entry_ms)) if a is not None and len(a["t"]) else (np.nan,) * 3)
    b[["pre3h", "off24", "h_hi"]] = pd.DataFrame(F, index=b.index)
    b = b[b.pre3h.notna()].copy(); b["d"] = pd.to_datetime(b.entry_ms, unit="ms")
    z = ((b.pre3h <= 7.09) & (b.h_hi > 0.672)).values
    out = [line("backtest ALL", b, "w7", z, "d", b.d.min(), b.d.max())]
    for nm, m in (("DESIGN < 2025-07", b.d < "2025-07-01"), ("HOLDOUT ≥ 2025-07", b.d >= "2025-07-01")):
        g = b[m]; out.append(line(f"backtest {nm}", g, "w7", z[m.values], "d", g.d.min(), g.d.max()))
    for h, g in b.groupby("hl"):
        out.append(line(f"backtest {h}", g, "w7", z[b.hl.values == h], "d", g.d.min(), g.d.max()))
    c = pd.read_csv(os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data", "cohort.csv")); e = c[c.sleeve == "EXH"].copy()
    import scout_dist_tp_shadow as DT, scout_long_stop4 as LS
    now = int(pd.Timestamp.now("UTC").value // 10**6); bud = LS.Budget(); G = []
    for r in e.itertuples():
        te = int((pd.Timestamp(r.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)) // 60000 * 60000
        k = [x for x in (DT.fetch_bars(r.pair, te - 24 * H1, now, bud) or []) if te - 24 * H1 <= x[0] < te]
        G.append(TH.feats_from([x[0] for x in k], np.array([x[1] for x in k]), np.array([x[2] for x in k]), np.array([x[4] for x in k]), te) if k else (np.nan,) * 3)
    e[["p", "off24", "h_hi"]] = pd.DataFrame(G, index=e.index); e["cday"] = pd.to_datetime(e.closed_at, format="mixed")
    ze = ((e.pre3h <= 7.09) & (e.h_hi > 0.672)).fillna(False).values
    out.insert(0, line("BATCH today's filters (booked)", e, "pnl_percentage", ze, "cday", "2026-11-18", "2026-12-12"))
    print("batch blocked:", e[ze][["pair", "opened_at", "pre3h", "h_hi", "pnl_percentage"]].round(2).to_string(index=False))
    print(f"batch unscored (no 24 h of 1m): {int(e.h_hi.isna().sum())} · backtest scored {len(b)} of 1,830")
    O = pd.DataFrame(out); O.to_csv(os.path.join(R, "reports", "EXH_E2_BEFORE_AFTER_2026-12-12.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); print(O.to_string(index=False))


if __name__ == "__main__":
    main()
