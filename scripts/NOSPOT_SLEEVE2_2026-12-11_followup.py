#!/usr/bin/env python3
"""NOSPOT_SLEEVE2 (2026-12-11, research only) — FOLLOW-UP (data-led, NOT pre-registered): the one variable that the backtest reverse screen
and the REAL forward 1D both point at — glA_chg1h (1 h % change of the global account long/short ratio; upper DESIGN tercile = the crowd
adding longs) — read on the backtest by block, by BTC crash state and by half-year, plus the bear-crash state alone (the real cohort is
100 % crash). Same trades / costs as NOSPOT_SLEEVE2_2026-12-11_bt.py (data/bt_trades.pkl).
Run: venv/bin/python -I scripts/NOSPOT_SLEEVE2_2026-12-11_followup.py → reports/NOSPOT_SLEEVE2_2026-12-11_followup.csv"""
import importlib.util
import os

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
spec = importlib.util.spec_from_file_location("NL", os.path.join(R, "scripts", "NOSPOT_SLEEVE2_2026-12-11_lib.py"))
NL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NL)


def main():
    Y = pd.read_pickle(os.path.join(NL.D, "bt_trades.pkl"))
    tq = pd.read_csv(os.path.join(NL.D, "design_terciles.csv")).set_index("var")
    g = Y.glA_chg1h.astype(float).values
    hi = g > tq.q2["glA_chg1h"]
    sc = np.isfinite(g)
    y = Y.net.values
    rows = []
    cohorts = {"ALL trades": np.ones(len(Y), bool), "glA_chg1h upper tercile": hi & sc, "glA_chg1h lower two terciles": (~hi) & sc,
               "crash": Y.crash.values, "not crash": ~Y.crash.values, "crash ∧ glA_chg1h upper": Y.crash.values & hi,
               "crash ∧ glA_chg1h lower two": Y.crash.values & (~hi) & sc}
    for nm, m in cohorts.items():
        for b in ("DESIGN", "HOLDOUT", "ALL"):
            k = m & (np.ones(len(Y), bool) if b == "ALL" else Y.blk.values == b)
            if not k.any():
                continue
            s = NL.stats(y[k], Y.pair.values[k], Y.entry_ms.values[k], Y.half.values[k])
            s.update(cohort=nm, blk=b, crash_episodes=int(Y.crash_ep[k & Y.crash.values].nunique()))
            rows.append(s)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11_followup.csv"), index=False)
    pd.set_option("display.width", 250)
    print("glA_chg1h DESIGN q2 cut", tq.q2["glA_chg1h"])
    print(T[["cohort", "blk", "N", "WR", "BE", "avg", "ci_lo", "ci_hi", "windows", "days", "top_pair_share", "kelly_floor", "halves_pos",
             "halves_n", "crash_episodes", "halves"]].round(3).to_string())


def null_1d():
    """family-wise null for the data-led pick: every coin + market var × DESIGN tercile (1D) on HOLDOUT, t-stat, circular shift (2,000)."""
    import importlib.util as iu
    sp = iu.spec_from_file_location("BT", os.path.join(R, "scripts", "NOSPOT_SLEEVE2_2026-12-11_bt.py"))
    BT = iu.module_from_spec(sp)
    sp.loader.exec_module(BT)
    Y = pd.read_pickle(os.path.join(NL.D, "bt_trades.pkl"))
    tq = pd.read_csv(os.path.join(NL.D, "design_terciles.csv")).set_index("var")
    out = {}
    for blk in ("HOLDOUT", "DESIGN"):
        h = Y.blk.values == blk
        y = Y.net.values[h]
        cells, names = [], []
        for c in BT.COIN + BT.MKT:
            v = Y[c].astype(float).values[h]
            ok = np.isfinite(v)
            for a, m in enumerate((ok & (v <= tq.q1[c]), ok & (v > tq.q1[c]) & (v <= tq.q2[c]), ok & (v > tq.q2[c]))):
                cells.append(m)
                names.append(f"{c}:T{a}")
        C = np.array(cells, float)
        n = C.sum(1)

        def tstat(yy):
            a_ = C @ yy / np.maximum(n, 1)
            s_ = np.sqrt(np.maximum(C @ yy ** 2 / np.maximum(n, 1) - a_ ** 2, 1e-9))
            return np.where(n >= 30, a_ / (s_ / np.sqrt(np.maximum(n, 1))), -np.inf)
        t0 = tstat(y)
        rng = np.random.default_rng(31)
        mx = np.array([tstat(np.roll(y, rng.integers(len(y) // 40, len(y) - len(y) // 40))).max() for _ in range(2000)])
        i = names.index("glA_chg1h:T2")
        rank = int((t0 > t0[i]).sum()) + 1
        out[blk] = dict(cells=len(names), t=float(t0[i]), rank=rank, best=names[int(np.argmax(t0))], best_t=float(t0.max()),
                        p_fw=float((mx >= t0[i]).mean()), null95=float(np.percentile(mx, 95)))
        print(blk, out[blk])
    return out


def real_lag_check():
    """REAL cohort: glA_chg1h re-read with the ratio points ≤ T − 5 min (one bar older) — does the split survive a lag?"""
    import json
    sp = importlib.util.spec_from_file_location("RE", os.path.join(R, "scripts", "NOSPOT_SLEEVE2_2026-12-11_real.py"))
    RE = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(RE)
    A = pd.read_pickle(os.path.join(NL.D, "real_cohort.pkl"))
    P = A[A.scout_status == "PRICED"].copy()
    tq = pd.read_csv(os.path.join(NL.D, "design_terciles.csv")).set_index("var")
    lag = []
    for r in P.itertuples():
        x = RE.jl(f"gl_{r.pair}_{int(r.T)}")
        ts = np.array([int(z["timestamp"]) for z in x]); v = np.array([float(z["longShortRatio"]) for z in x])
        lag.append(RE.chg(ts, v, int(r.T) - 5 * 60_000, 3_600_000))
    P["g_lag"] = lag
    for col in ("glA_chg1h", "g_lag"):
        m = P[col].astype(float) > tq.q2["glA_chg1h"]
        print(col, "upper:", int(m.sum()), round(P.pct[m].mean(), 2), round((P.pct[m] > 0).mean() * 100), "% WR · rest:", int((~m).sum()),
              round(P.pct[~m].mean(), 2), "· winners kept", int((m & (P.pct > 0)).sum()), "of", int((P.pct > 0).sum()),
              "· losers cut", int((~m & (P.pct <= 0)).sum()), "of", int((P.pct <= 0).sum()),
              "· days kept", P["T"][m].floordiv(86_400_000).nunique(), "coins kept", P.pair[m].nunique())
        if col == "glA_chg1h":
            top = P[m].groupby("pair").pct.sum()
            print("  kept top coin share of profit", round(top.max() / P.pct[m].sum() * 100, 1), "%", "LOO-top avg",
                  round((P.pct[m].sum() - top.max()) / (m.sum() - 1), 2))
    S = A[A.sqd]
    for r in S.itertuples():
        print("SQD", pd.Timestamp(int(r.T), unit="ms"), "glA_chg1h", round(r.glA_chg1h, 3), "upper" if r.glA_chg1h > tq.q2["glA_chg1h"] else "lower",
              r.pct_hand)
    return json


if __name__ == "__main__":
    main()
    null_1d()
    real_lag_check()


if __name__ == "__main__":
    main()
    null_1d()
    real_lag_check()


def path_bt():
    """BACKTEST loser decomposition at today's exit — the TODAY cell stores no worked / rec flags (all 0 in sim_ns0.npz), so WORKED = the
    sim's REACH (best move our way before the stop / exit) ≥ +1 %; STOPPED_RECOVERED cannot be split from NEVER_WORKED here (merged as
    NEVER_WORKED*). By block and BTC crash state, share of trades and of the summed loss (% points)."""
    Y = pd.read_pickle(os.path.join(NL.D, "bt_trades.pkl"))
    los = Y.net <= 0
    g = np.where(~los, "WIN", np.where(Y.reach_t >= 1.0, "GAVE_BACK", "NEVER_WORKED*"))
    Y["grp"] = g
    rows = []
    for nm, m in (("ALL", np.ones(len(Y), bool)), ("HOLDOUT", Y.blk.values == "HOLDOUT"), ("crash", Y.crash.values),
                  ("not crash", ~Y.crash.values)):
        sub = Y[m]
        L_ = sub.net[sub.net <= 0].sum()
        for k in ("GAVE_BACK", "NEVER_WORKED*"):
            s = sub[sub.grp == k]
            rows.append(dict(cohort=nm, group=k, N=len(s), share_trades=len(s) / len(sub) * 100, share_loss=s.net.sum() / L_ * 100))
        rows.append(dict(cohort=nm, group="worked share (all trades)", N=len(sub), share_trades=(sub.reach_t >= 1.0).mean() * 100))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11_bt_paths.csv"), index=False)
    print(T.round(1).to_string())
