#!/usr/bin/env python3
"""Backtest half of the TP 4 / TP 5 re-check (DL 732): EXH 1,830 fills (B29_EXH_TPSTATE walker, today's exit + filters − CROWDED_SHORTS,
local 1m: w7 = today, w4 / w5) · DIST 1,493 kept fills (today's stack; TP X hit before the stop and X < own TP → X − 0.07, else the
backtest's own net). Per block: ALL / DESIGN (< 2025-07) / HOLDOUT / each half-year. One size, entry-day DCR, 90 % day-block CI.
Usage: venv/bin/python -I scripts/TP45_RECHECK_BT_2026-12-12.py"""
import importlib.util, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R, os.path.join(HERE, "best_case")):
    p in sys.path or sys.path.insert(0, p)
sp = importlib.util.spec_from_file_location("rc", os.path.join(HERE, "TP45_RECHECK_2026-12-12.py"))
RC = importlib.util.module_from_spec(sp); sp.loader.exec_module(RC)
HOL = pd.Timestamp("2025-07-01")


def block_rows(sleeve, df):
    out = []
    df = df.assign(hl=df.d.dt.year.astype(str) + "-H" + np.where(df.d.dt.month <= 6, "1", "2"))
    blocks = [("ALL", df), ("DESIGN", df[df.d < HOL]), ("HOLDOUT", df[df.d >= HOL])] + [(h, g) for h, g in df.groupby("hl")]
    for nm, g in blocks:
        for x in (4, 5):
            dl = (g[f"tp{x}"] - g.base).values
            lo, hi = RC.boot(dl, g.d.dt.normalize().values)
            out.append(dict(sleeve=sleeve, block=nm, TP=x, N=len(g), WR_b=(g.base > 0).mean() * 100, WR_a=(g[f"tp{x}"] > 0).mean() * 100,
                            avg_b=g.base.mean(), avg_a=g[f"tp{x}"].mean(), dcr_b=RC.dcr(g.d, g.base, g.d.min(), g.d.max()),
                            dcr_a=RC.dcr(g.d, g[f"tp{x}"], g.d.min(), g.d.max()), d_avg=dl.mean(), ci90=f"{lo:+.2f} … {hi:+.2f}"))
    return out


def main():
    e = pd.read_csv(os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data", "bt_tp_state.csv"))
    e = e.assign(d=pd.to_datetime(e.entry_ms, unit="ms"), base=e.w7, tp4=e.w4, tp5=e.w5)
    sq = importlib.util.spec_from_file_location("qt", os.path.join(HERE, "B29_DIST_QUICKTP_2026-12-11.py"))
    QT = importlib.util.module_from_spec(sq); sys.modules["qt"] = QT
    _a = sys.argv[:]; sys.argv = sys.argv[:1]; sq.loader.exec_module(QT); sys.argv = _a
    QT.XS = (4.0, 5.0)
    B = QT.backtest(); B = B[B.ok.fillna(False).astype(bool) & B.net.notna()].copy()
    for x in (4.0, 5.0):
        hit = B[f"tq{x:g}"].notna() & (B.stop_m.isna() | (B[f"tq{x:g}"] < B.stop_m)) & (x < B.tp)
        B[f"tp{x:g}"] = B.net.where(~hit, x - QT.NET_Q)
    B = B.assign(d=pd.to_datetime(B.entry_ms, unit="ms"), base=B.net)
    T = pd.DataFrame(block_rows("EXH", e) + block_rows("DIST", B))
    T.to_csv(os.path.join(R, "reports", "TP45_RECHECK_2026-12-12_backtest.csv"), index=False)
    pd.set_option("display.width", 250); print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
