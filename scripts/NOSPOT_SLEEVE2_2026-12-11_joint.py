#!/usr/bin/env python3
"""NOSPOT_SLEEVE2 (2026-12-11, research only) — JOINT ADD (information for the OBSERVE line only, not a ship read). Reuses the joint short book
of scripts/joint_short_sim.py exactly as scripts/nospot_hybrid_joint.py does (EXH + FB + L4 + DIST, one account, coin lock, book 10, margin;
WILLY out) and adds, at the lowest priority: (a) every no-spot NS0 trade at today's EXH exit, (b) only the glA_chg1h upper-tercile trades
(the follow-up observe line). Trades / nets = data/bt_trades.pkl (NOSPOT_SLEEVE2_2026-12-11_bt.py), re-costed with the joint book's flat
0.10 % slip per taker leg like the other sleeves there. Full window and HOLDOUT days (≥ 2025-07-01).
Run: venv/bin/python -I scripts/NOSPOT_SLEEVE2_2026-12-11_joint.py → reports/NOSPOT_SLEEVE2_2026-12-11_joint.csv"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(R, "scripts"))
import joint_short_sim as J  # noqa: E402
import nospot_sleeve_lib as L  # noqa: E402

spec = importlib.util.spec_from_file_location("NL", os.path.join(R, "scripts", "NOSPOT_SLEEVE2_2026-12-11_lib.py"))
NL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NL)


def rows(Y, name):
    tk = Y.exit_kind.values != 0
    gross = Y.net.values + Y.slip.values.astype(float) + 0.05 + np.where(tk, Y.slip.values.astype(float) + 0.05, 0.02)   # back to gross + funding
    net = gross - 0.10 - 0.05 - np.where(tk, 0.10 + 0.05, 0.02)
    return pd.DataFrame(dict(sleeve="NSX", pair=Y.pair.values, entry_ms=Y.entry_ms.values.astype("int64"), exit_ms=Y.exit_ms.values.astype("int64"),
                             net=net, nt=1 + tk, stop=Y.exit_kind.values == 1, depth=J.depth_of(Y.q5.values.astype(float)), name=name))


def main():
    T0, _ = J.load()
    T0 = T0[T0.sleeve != "WILLY"].reset_index(drop=True)
    Y = pd.read_pickle(os.path.join(NL.D, "bt_trades.pkl"))
    tq = pd.read_csv(os.path.join(NL.D, "design_terciles.csv")).set_index("var")
    up = Y.glA_chg1h.astype(float) > tq.q2["glA_chg1h"]
    J.PRIO["NSX"] = 5
    hd = np.arange(len(J.DAYS))[J.DAYS >= L.TS("2025-07-01") // L.DAY]
    out = []
    for nm, add in [("all four (EXH+FB+L4+DIST)", None), ("+ every no-spot NS0 trade (today's exit)", rows(Y, "NS0")),
                    ("+ glA_chg1h upper tercile only (observe line)", rows(Y[up.values], "NSG"))]:
        T = T0 if add is None else pd.concat([T0, add], ignore_index=True)
        T = T[(T.entry_ms >= J.D0ms) & (T.entry_ms < J.D1ms)].copy()
        T["prio"] = T.sleeve.map(J.PRIO)
        T = T.sort_values(["entry_ms", "prio"]).reset_index(drop=True)
        for cap in (False, True):
            s = J.sim(T, cap=cap)
            r = J.row(nm, T, s)
            hs = J.stats(s["r_day"][hd])
            m = s["taken"] & (T.sleeve.values == "NSX")
            out.append(dict(config=nm, depth_cap=cap, dcr=r["dcr"], dcr_1size=r["dcr_1size"], maxdd=r["maxdd"], worst_day=r["worst_day"], hold_dcr=hs["dcr"],
                            hold_maxdd=hs["maxdd"], added_taken=int(m.sum()), added_offered=int((T.sleeve.values == "NSX").sum()),
                            added_avg_taken=T.net.values[m].mean() if m.any() else np.nan))
            print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11_joint.csv"), index=False)


if __name__ == "__main__":
    main()
