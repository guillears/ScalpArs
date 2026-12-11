#!/usr/bin/env python3
"""NOSPOT_SLEEVE2 (2026-12-11, research only) — PART B, BACKTEST: the frozen theories (reports/NOSPOT_SLEEVE2_2026-12-11_PREREG.md),
exhaustive market × coin 2D and theory-led 3D from 2D survivors, family-wise circular-shift nulls, on the NS0 no-spot trades priced at
TODAY's EXH exit (reports/NOSPOT_TODAY_EXIT_data/sim_ns0.npz cell TODAY; costs and one-position-per-pair exactly as
scripts/NOSPOT_TODAY_EXIT_2026-11-25_eval.py). Features = reports/NOSPOT_SLEEVE_data/X.pkl (entry-time only; mcap / turnover excluded —
look-ahead). BTC daily state from the fetched fapi 1d (closed days only).
Run: venv/bin/python -I scripts/NOSPOT_SLEEVE2_2026-12-11_bt.py → reports/NOSPOT_SLEEVE2_2026-12-11_{theory,2d,3d}.csv + data/bt_trades.pkl"""
import os
import sys

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(R, "scripts"))
import nospot_sleeve_lib as L  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("NL", os.path.join(R, "scripts", "NOSPOT_SLEEVE2_2026-12-11_lib.py"))
NL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NL)
OUTP = os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11")
DAY = 86_400_000

COIN = ["atrp", "vol24", "q5", "vd", "dd_hi", "peak_age_h", "vwap_gap", "lh2", "ret15m", "ret1h", "ret4h", "ret24h", "rsi15", "di15",
        "hrs_since_spike", "hrs_since_on", "maxup1h_24h", "volmult", "rise_on_to_hi", "rsi1h", "oi_chg15m", "oi_chg1h", "oi_chg4h",
        "oi_vs_max", "oi_usd", "oi_vol", "topP", "topP_chg1h", "topP_chg4h", "topA", "topA_chg4h", "glA", "glA_chg1h", "glA_chg4h",
        "taker1h", "taker_prev1h", "prem1h", "prem_pk", "f_last", "f_prev", "f_int_h", "f_last8", "f_prev8"]
MKT = ["btc1h", "btc4h", "btc24h", "btc_ema_gap", "btc_dd30"]
THEORY_VARS = ["glA", "f_last", "oi_chg1h", "dd_hi", "hrs_since_spike", "vol24", "atrp", "taker1h"]


def load_trades():
    H = os.path.join(R, "reports", "NOSPOT_TODAY_EXIT_data")
    Z = dict(np.load(os.path.join(H, "sim_ns0.npz"), allow_pickle=True))
    names = list(Z.pop("names"))
    Z = {k: v[Z["ok"]] for k, v in Z.items()}
    X = pd.read_pickle(os.path.join(L.ND, "X.pkl"))
    j = names.index("TODAY")
    Y = X.iloc[Z["xi"]].reset_index(drop=True)
    s = Y.slip.values.astype(float)
    tk = Z["k"][:, j] != 0
    Y["net"] = Z["r"][:, j].astype(float) + Z["f"][:, j].astype(float) - s - 0.05 - np.where(tk, s + 0.05, 0.02)
    Y["exit_ms"] = Z["xm"][:, j]
    Y["exit_kind"] = Z["k"][:, j]
    Y["reach_t"] = Z["reach"][:, j]
    Y["worked_t"] = Z["worked"][:, j]
    Y["rec_t"] = Z["rec"][:, j]
    Y["best_t"] = Z["best"][:, j]
    o = np.lexsort((Y.entry_ms.values, Y.pair.values))
    keep, lp, busy = [], None, -1
    for i in o:                                                     # one position per pair (TODAY's own exit time) — as the eval
        if Y.pair.values[i] != lp:
            lp, busy = Y.pair.values[i], -1
        if Y.entry_ms.values[i] < busy:
            continue
        keep.append(i)
        busy = Y.exit_ms.values[i]
    Y = Y.iloc[sorted(keep)].sort_values("entry_ms").reset_index(drop=True)
    Y = NL.add_btc(Y)
    for c in COIN + MKT:
        Y[c] = Y[c].astype(float)
    return Y


def theory_masks(Y):
    d = Y[Y.blk == "DESIGN"]
    q = lambda c, p: float(np.nanquantile(d[c].astype(float), p))
    cuts = dict(dd_hi_t2=q("dd_hi", 2 / 3), hrs_t1=q("hrs_since_spike", 1 / 3), vol24_med=q("vol24", 0.5), atrp_t1=q("atrp", 1 / 3))
    f = lambda c: Y[c].values.astype(float)
    M = {
        "P1 SQUEEZE_FUEL glA≥1 ∧ f_last≥0": (f("glA") >= 1.0) & (f("f_last") >= 0),
        "P2 LEVERAGE_UNWIND oi_chg1h≤0": f("oi_chg1h") <= 0,
        f"P3 ROOM_LEFT dd_hi≤{cuts['dd_hi_t2']:.1f}": f("dd_hi") <= cuts["dd_hi_t2"],
        f"P4 TOO_EARLY hrs≥{cuts['hrs_t1']:.2f}": f("hrs_since_spike") >= cuts["hrs_t1"],
        "P5 CRASH_THIN drop crash∧vol24≤48.5M": ~(Y.crash.values & (f("vol24") <= 48.5e6)),
        f"P6 LIQUIDITY vol24≥{cuts['vol24_med'] / 1e6:.1f}M": f("vol24") >= cuts["vol24_med"],
        f"P7 STOP_IN_NOISE atrp≥{cuts['atrp_t1']:.2f}": f("atrp") >= cuts["atrp_t1"],
        "P8 SELLERS taker1h<1": f("taker1h") < 1.0,
    }
    scored = {
        "P1": np.isfinite(f("glA")) & np.isfinite(f("f_last")), "P2": np.isfinite(f("oi_chg1h")), "P3": np.isfinite(f("dd_hi")),
        "P4": np.isfinite(f("hrs_since_spike")), "P5": np.isfinite(f("vol24")) & np.isfinite(f("btc_dd30")), "P6": np.isfinite(f("vol24")),
        "P7": np.isfinite(f("atrp")), "P8": np.isfinite(f("taker1h"))}
    return M, scored, cuts


def shift_null(y, masks, scored, n=2000, seed=11, min_shift=None):
    """circular shift of the outcome vector (time-ordered) against the masks: Δ = mean(kept) − mean(scored) per mask; → max over masks."""
    rng = np.random.default_rng(seed)
    N = len(y)
    min_shift = min_shift or max(1, N // 40)
    out = np.empty(n)
    for b in range(n):
        k = rng.integers(min_shift, N - min_shift)
        ys = np.roll(y, k)
        out[b] = max(ys[m & s].mean() - ys[s].mean() for m, s in zip(masks, scored))
    return out

def run_2d(Y, y, terc, disc, conf, min_n, min_n3, tag, seed):
    """exhaustive market × coin 2D on the DISCOVERY block (t-stat screen, N ≥ min_n, family-wise circular-shift null on the max t),
    survivors (discovery window-clustered CI low > 0) read on the CONFIRM block; theory-led 3D from survivors (N ≥ min_n3)."""
    blk = Y.blk.values
    cells, names = [], []
    mk = {f"{m}:T{a}": terc[m][0] == a for m in MKT for a in range(3)}
    mk["crash:1"] = Y.crash.values
    mk["crash:0"] = (~Y.crash.values) & np.isfinite(Y.btc_dd30.values)
    for mn, mm in mk.items():
        for c in COIN:
            for a in range(3):
                cells.append(mm & (terc[c][0] == a))
                names.append((mn, f"{c}:T{a}"))
    C = np.array(cells)
    Cd = C[:, disc].astype(float)
    yd = y[disc]
    n_d = Cd.sum(1)
    avg_d = (Cd @ yd) / np.maximum(n_d, 1)
    sd = np.sqrt(np.maximum((Cd @ (yd ** 2)) / np.maximum(n_d, 1) - avg_d ** 2, 1e-9))
    tst = avg_d / (sd / np.sqrt(np.maximum(n_d, 1)))
    elig = n_d >= min_n
    obs_max = tst[elig].max()
    rng = np.random.default_rng(seed)
    nmax = []
    for _ in range(500):
        k = rng.integers(len(yd) // 40, len(yd) - len(yd) // 40)
        ys = np.roll(yd, k)
        a_ = (Cd @ ys) / np.maximum(n_d, 1)
        s_ = np.sqrt(np.maximum((Cd @ (ys ** 2)) / np.maximum(n_d, 1) - a_ ** 2, 1e-9))
        nmax.append((a_ / (s_ / np.sqrt(np.maximum(n_d, 1))))[elig].max())
    nmax = np.array(nmax)
    rows2 = []
    for i in np.nonzero(elig & (avg_d > 0))[0]:
        k = C[i] & disc
        lo, hi = NL.win_ci(y[k], Y.entry_ms.values[k] // NL.WIN)
        p_fw = (nmax >= tst[i]).mean()
        kh = C[i] & conf
        rows2.append(dict(market=names[i][0], coin=names[i][1], N_d=int(n_d[i]), avg_d=avg_d[i], t_d=tst[i], ci_lo_d=lo, ci_hi_d=hi,
                          p_fw=p_fw, N_h=int(kh.sum()), avg_h=y[kh].mean() if kh.any() else np.nan))
    T2 = pd.DataFrame(rows2).sort_values("t_d", ascending=False)
    T2["design_pass"] = (T2.ci_lo_d > 0)
    T2.to_csv(OUTP + f"_2d{tag}.csv", index=False)
    print(tag, "2D cells", len(C), "eligible (N_d≥60)", int(elig.sum()), "avg>0", len(T2), "design CI>0", int(T2.design_pass.sum()),
          "obs max t", round(obs_max, 2), "null 95%", round(np.percentile(nmax, 95), 2), flush=True)
    print(T2.head(25).round(3).to_string(), flush=True)
    # ── 3D from DESIGN survivors (CI low > 0), third var = theory vars
    rows3 = []
    surv = T2[T2.design_pass]
    for r in surv.itertuples():
        base = mk[r.market] & (terc[r.coin.split(":")[0]][0] == int(r.coin.split(":T")[1]))
        for c in THEORY_VARS:
            if c == r.coin.split(":")[0]:
                continue
            for a in range(3):
                m3 = base & (terc[c][0] == a)
                k = m3 & disc
                if k.sum() < min_n3:
                    continue
                kh = m3 & conf
                lo, hi = NL.win_ci(y[k], Y.entry_ms.values[k] // NL.WIN)
                rows3.append(dict(market=r.market, coin=r.coin, third=f"{c}:T{a}", N_d=int(k.sum()), avg_d=y[k].mean(), ci_lo_d=lo,
                                  N_h=int(kh.sum()), avg_h=y[kh].mean() if kh.any() else np.nan))
    T3 = pd.DataFrame(rows3)
    if len(T3):
        T3 = T3.sort_values("avg_d", ascending=False)
    T3.to_csv(OUTP + f"_3d{tag}.csv", index=False)
    print(tag, "3D cells", len(T3), flush=True)
    if len(T3):
        print(T3.head(20).round(3).to_string(), flush=True)
    # full survivor cards (2D design-pass + 3D design CI>0 ∧ holdout>0)
    cards = []

    def card(tag, m):
        for b in ("DESIGN", "HOLDOUT"):
            k = m & (blk == b)
            st = NL.stats(y[k], Y.pair.values[k], Y.entry_ms.values[k], Y.half.values[k])
            st.update(cell=tag, blk=b)
            cards.append(st)
        k = m
        st = NL.stats(y[k], Y.pair.values[k], Y.entry_ms.values[k], Y.half.values[k])
        st.update(cell=tag, blk="ALL")
        cards.append(st)
    for r in surv.itertuples():
        card(f"{r.market} × {r.coin}", mk[r.market] & (terc[r.coin.split(":")[0]][0] == int(r.coin.split(":T")[1])))
    if len(T3):
        for r in T3[(T3.ci_lo_d > 0) & (T3.avg_h > 0)].itertuples():
            c3, a3 = r.third.split(":T")
            card(f"{r.market} × {r.coin} × {r.third}", mk[r.market] & (terc[r.coin.split(":")[0]][0] == int(r.coin.split(":T")[1]))
                 & (terc[c3][0] == int(a3)))
    CD = pd.DataFrame(cards)
    CD.to_csv(OUTP + f"_cards{tag}.csv", index=False)
    if len(CD):
        print(CD[["cell", "blk", "N", "WR", "BE", "avg", "ci_lo", "ci_hi", "windows", "days", "top_pair_share", "kelly_floor",
                  "halves_pos", "halves"]].round(3).to_string(), flush=True)


def main():
    Y = load_trades()
    Y.to_pickle(os.path.join(NL.D, "bt_trades.pkl"))
    y = Y.net.values
    blk = Y.blk.values
    print("trades", len(Y), "avg", y.mean().round(3), "HOLDOUT", y[blk == "HOLDOUT"].mean().round(3),
          "crash share", Y.crash.mean().round(3), flush=True)
    # coverage
    cov = pd.DataFrame([dict(var=c, scored_pct=np.isfinite(Y[c].values).mean() * 100,
                             scored_design=np.isfinite(Y[c].values[blk == "DESIGN"]).mean() * 100,
                             scored_holdout=np.isfinite(Y[c].values[blk == "HOLDOUT"]).mean() * 100) for c in COIN + MKT])
    cov.to_csv(OUTP + "_bt_coverage.csv", index=False)
    # ── theories
    M, SC, cuts = theory_masks(Y)
    rows = []
    allb = {b: NL.stats(y[blk == b], Y.pair.values[blk == b], Y.entry_ms.values[blk == b], Y.half.values[blk == b])
            for b in ("DESIGN", "HOLDOUT")}
    for (nm, m), (sk, s) in zip(M.items(), SC.items()):
        for b in ("DESIGN", "HOLDOUT", "ALL"):
            bb = np.ones(len(Y), bool) if b == "ALL" else blk == b
            k = m & s & bb
            st = NL.stats(y[k], Y.pair.values[k], Y.entry_ms.values[k], Y.half.values[k])
            cut = (~m) & s & bb
            st.update(theory=nm, blk=b, scored_pct=s[bb].mean() * 100, base_avg=y[s & bb].mean(),
                      delta=y[k].mean() - y[s & bb].mean(), cut_N=int(cut.sum()), cut_avg=y[cut].mean() if cut.any() else np.nan)
            rows.append(st)
    T = pd.DataFrame(rows)
    obs = np.array([T[(T.theory == nm) & (T.blk == "ALL")].delta.iloc[0] for nm in M])
    nul = shift_null(y, list(M.values()), list(SC.values()))
    T["p_fw_all"] = T.theory.map({nm: (nul >= o).mean() for nm, o in zip(M, obs)})
    hk = blk == "HOLDOUT"
    nulh = shift_null(y[hk], [m[hk] for m in M.values()], [s[hk] for s in SC.values()], seed=12)
    obsh = np.array([T[(T.theory == nm) & (T.blk == "HOLDOUT")].delta.iloc[0] for nm in M])
    T["p_fw_holdout"] = T.theory.map({nm: (nulh >= o).mean() for nm, o in zip(M, obsh)})
    T.to_csv(OUTP + "_theory.csv", index=False)
    pd.set_option("display.width", 250)
    print(T[["theory", "blk", "N", "WR", "BE", "avg", "ci_lo", "ci_hi", "delta", "cut_N", "cut_avg", "kelly_floor", "halves_pos",
             "top_pair_share", "p_fw_all", "p_fw_holdout"]].round(3).to_string(), flush=True)
    print("cuts", cuts, flush=True)
    # ── exhaustive market × coin 2D (DESIGN terciles)
    d = blk == "DESIGN"
    terc = {}
    for c in COIN + MKT:
        v = Y[c].values
        q1, q2 = np.nanquantile(v[d], [1 / 3, 2 / 3])
        t = np.full(len(v), -1)
        t[np.isfinite(v)] = np.where(v[np.isfinite(v)] <= q1, 0, np.where(v[np.isfinite(v)] <= q2, 1, 2))
        terc[c] = (t, q1, q2)
    run_2d(Y, y, terc, d, hk, 60, 40, "", 21)
    run_2d(Y, y, terc, hk, d, 150, 80, "_rev", 22)
    tq = pd.DataFrame([dict(var=c, q1=terc[c][1], q2=terc[c][2]) for c in COIN + MKT])
    tq.to_csv(os.path.join(NL.D, "design_terciles.csv"), index=False)


if __name__ == "__main__":
    main()
