#!/usr/bin/env python3
"""DIST winners vs losers with Route B order flow at the signal (pre-registered: reports/DIST_ROUTEB_WL_2026-12-19_PREREG.md).
Cohort = the DIST_WL_2026-12-19 kept fills (today's filters) opened after the recorder start; features / tests = DL 771's EXH machinery
(scripts/EXH_ROUTEB_FLOW_2026-12-17.py features / run_tests / legs, unchanged). Research only. Needs S3 read access (Route B recorder).
Usage: venv/bin/python -I scripts/DIST_ROUTEB_WL_2026-12-19.py [orders export]"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts", "route_b_signals"), os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "DIST_ROUTEB_WL_2026-12-19.md")


def _mod(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def main(exp):
    E = _mod("E", "EXH_ROUTEB_FLOW_2026-12-17.py")
    W = _mod("W", "DIST_WL_2026-12-19.py")
    W.EXPORT = exp
    d, _ = W.load()
    K = d[~d.blocked_651].copy()
    K["t"] = pd.to_datetime(K.opened_at.str[:19]).dt.tz_localize("UTC")
    n_all = len(K)
    K = K[K.t >= E.FLOOR]
    A = pd.DataFrame(dict(pair=K.pair.values, T=K.t.dt.floor("min").values, net=K.net.values, src="real",
                          hold_h=((pd.to_datetime(K.closed_at.str[:19]).dt.tz_localize("UTC") - K.t).dt.total_seconds() / 3600).values,
                          entry=pd.to_numeric(K.entry_price, errors="coerce").values))
    A["T"] = pd.to_datetime(A["T"]).dt.tz_localize("UTC") if A["T"].dt.tz is None else A["T"]
    E.say(f"# DIST × Route B — kept fills {n_all} · after the recorder start {len(A)} (W {int((A.net > 0).sum())} / L {int((A.net <= 0).sum())}) · "
          f"{A['T'].dt.date.nunique()} days")
    F = E.features(A)
    cov = (F.cov_book >= 25).sum()
    E.say(f"coverage: book + trades ≥ 25 of 30 min on {cov} / {len(F)}; OI {int(F.F4a_oi_chg_30.notna().sum())}; top-trader {int(F.F4b_top_pos_chg_30.notna().sum())}")
    ok = F.mid_last.notna() & F.entry.notna()
    E.say(f"validation: recorder mid (T−1) vs entry price median |diff| {((F.mid_last[ok] / F.entry[ok] - 1).abs() * 100).median():.2f} % (gate < 0.5)")
    res, thr = E.run_tests(F, "DIST real fills (booked)")
    hits = [r for r in res if np.isfinite(r["t_loser"]) and r["t_loser"] >= thr]
    E.say(f"\npasses the family bar: {len(hits)}")
    for r in hits:
        E.say(f"  {r['feat']} {r['split']}: legs {E.legs(F, r)}")
    F.drop(columns=[c for c in F.columns if F[c].dtype == object and c not in ("pair", "src")], errors="ignore").to_csv(
        os.path.join(R, "reports", "DIST_WL_2026-12-19_data", "routeb_features.csv"), index=False)
    with open(OUT, "w") as fh:
        fh.write("# DIST winners vs losers — Route B order flow at the signal (pre-registered: DIST_ROUTEB_WL_2026-12-19_PREREG.md)\n\n```\n"
                 + "\n".join(E.LINES) + "\n```\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-19_12-32-13.csv"))
