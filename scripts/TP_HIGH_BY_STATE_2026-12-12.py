#!/usr/bin/env python3
"""HIGHER TP by MARKET STATE for EXH and DIST (operator 12-12: "study higher TP for EXH and DIST in each market state"). Research only, no
bot change. DECISION_LOG 731. Closes the DL 730 blind spot (TPs above today's were not walked).

PRE-REGISTERED (fixed before any result is read; same states, sides, pass bar and null as DL 730 — scripts/TP_BY_STATE_2026-12-12.py):
TPS        EXH 8 / 10 / 12 / 15 / 20 vs today 7 (flat cap: 20 × ATR > 20 on every backtest fill, so min(20 × ATR, X) = X) — same walker as
           B29_EXH_TPSTATE (real: aggTrades 5 min then 1m; backtest: local 1m; own stop first on a bar touching both; TP books X − 0.065,
           stop −SL − 0.19, 24 h close − 0.19).
           DIST cap 12 / 15 / 20 / 30 vs today's 10, TP = min(20 × ATR15, cap) (a fill whose 20 × ATR ≤ 10 is unchanged) — the same walker
           shape with DIST costs (TP X − 0.07, stop −SL − 0.20, 24 h close − 0.20); today = the same walker at min(20 × ATR, 10).
HOLD       24 h unchanged (a higher TP that is not reached exits at the 24 h close). No funding (longer holds would pay / receive more — stated).
SAMPLES    real = B28 kept fills on today's filters (EXH 45 · DIST 15) · backtest = EXH (today's exit + filters − CROWDED_SHORTS, local 1m) ·
           DIST 1,493 kept (today's stack, local 1m via dist_exit_sim.load1m).
PASS BAR   as DL 730: backtest in-side Δ one-sided 95 % day-block lower bound > 0 ∧ ≥ 2 / 3 half-years (≥ 10 fills) better ∧ ≥ 8 state
           episodes (distinct state runs) ∧ B28 in-side Δ ≥ 0 when ≥ 3 fills. Family 5 states × 2 sides × (5 + 4) = 90 cells. Null = BTC state
           paths shifted in time. Unconditional rows (all fills) shown for reference, never deciding.
Usage: venv/bin/python -I scripts/TP_HIGH_BY_STATE_2026-12-12.py"""
import importlib
import importlib.util
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R, os.path.join(HERE, "best_case")):
    p in sys.path or sys.path.insert(0, p)
sp = importlib.util.spec_from_file_location("tps730", os.path.join(HERE, "TP_BY_STATE_2026-12-12.py"))
TS = importlib.util.module_from_spec(sp); sys.modules["tps730"] = TS; sp.loader.exec_module(TS)
import scout_willy_timecap as WT   # noqa: E402

E_D = TS.E_D
B28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
OUT = os.path.join(R, "reports", "TP_HIGH_BY_STATE_2026-12-12_data"); os.makedirs(OUT, exist_ok=True)
DAY, MIN = 86_400_000, 60_000
EXH_TPS = (8.0, 10.0, 12.0, 15.0, 20.0)
DIST_CAPS = (12.0, 15.0, 20.0, 30.0)
rng = np.random.default_rng(1213)


def walk(t, lo, hi, E, sl, tp, qfee, sfee):
    """short from E: first stop index s (adverse ≥ sl) wins a shared bar; TP if favourable > tp before s; else the stop; else the 24 h close."""
    fav, adv = (E - lo) / E * 100, (hi - E) / E * 100
    s = np.nonzero(adv >= sl)[0]; s = s[0] if len(s) else len(t)
    if len(np.nonzero(fav[:s] > tp)[0]):
        return tp - qfee
    if s < len(t):
        return -sl - sfee
    return (E - (lo[-1] + hi[-1]) / 2) / E * 100 - sfee


def ms_of(s):
    return int((pd.Timestamp(s) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1))


def real_path(pair, te, ticks_file):
    tk = pd.read_csv(ticks_file) if os.path.exists(ticks_file) else None
    if tk is not None and "src" in tk:                       # (DL 732) futures ticks only — the DIST cache falls back to SPOT 1s for old fills
        tk = tk[tk.src == "fut_ticks"]
    k = WT.load_1m(pair)
    if k is None or not len(k):                              # (review) load_1m returns an EMPTY frame on no data
        return None
    k = k[(k.open_time >= (te + 300_000) // MIN * MIN) & (k.open_time + MIN <= te + DAY)]
    if tk is not None and len(tk):
        tcol = "T"; pcol = "p" if "p" in tk else None
        lo_t = tk[pcol].to_numpy(float) if pcol else tk["lo"].to_numpy(float)
        hi_t = tk[pcol].to_numpy(float) if pcol else tk["hi"].to_numpy(float)
        t = np.r_[tk[tcol].to_numpy(np.int64), k.open_time.to_numpy(np.int64) + MIN]
        return t, np.r_[lo_t, k.l.to_numpy(float)], np.r_[hi_t, k.h.to_numpy(float)]
    k = WT.load_1m(pair); k = k[(k.open_time >= te // MIN * MIN + MIN) & (k.open_time + MIN <= te + DAY)]
    return k.open_time.to_numpy(np.int64) + MIN, k.l.to_numpy(float), k.h.to_numpy(float)


def exh():
    K = pd.read_csv(os.path.join(E_D, "cohort.csv"))
    K["o"] = pd.to_datetime(K.opened_at); K = K[K.o <= TS.B28_END].reset_index(drop=True)
    K["te"] = [ms_of(x) for x in K.opened_at]
    rows = []
    for r in K.itertuples():
        pth = real_path(r.pair, r.te, os.path.join(E_D, "aggtrades", f"{r.pair}_{r.te}.csv"))
        E0, sl = float(r.entry_price), float(r.entry_exh_sl_pct)
        rows.append({x: walk(*pth, E0, sl, x, TS_QF, TS_SF) for x in (7.0,) + EXH_TPS} if pth else None)
    K["ok"] = [x is not None for x in rows]
    for x in (7.0,) + EXH_TPS:
        K[f"t{x:g}"] = [d[x] if d else np.nan for d in rows]
    K = K[K.ok].rename(columns={"t7": "base"}).copy()
    K["ms"] = K.te
    K = TS.attach(K, "ms", K.entry_bear_pct)
    C = importlib.import_module("STATE_EXIT_2026-11-21_common")
    Eb = pd.read_pickle(os.path.join(B28, "exh_crowded_2d.pkl")).reset_index(drop=True)
    Eb = Eb[~(Eb.btc_fund < 0)].reset_index(drop=True)
    out = []
    for r in Eb.itertuples():
        a = C.k1m(r.pair, int(r.entry_ms), int(r.entry_ms) + DAY)
        if a is None or not len(a["t"]) or int(a["t"][0]) != int(r.entry_ms) or len(a["t"]) < 600:
            out.append(None); continue
        t = a["t"] + MIN; E0 = float(a["o"][0])
        out.append({x: walk(t, a["l"], a["h"], E0, float(r.sl), x, TS_QF, TS_SF) for x in (7.0,) + EXH_TPS})
    Eb["ok"] = [x is not None for x in out]
    for x in (7.0,) + EXH_TPS:
        Eb[f"t{x:g}"] = [d[x] if d else np.nan for d in out]
    B = Eb[Eb.ok].rename(columns={"t7": "base"}).reset_index(drop=True)
    B = TS.attach(B, "entry_ms", B.bear)
    B["d"] = pd.to_datetime(B.entry_ms, unit="ms")
    par = float(((B.base > 0) == (B.net > 0)).mean())
    return K, B, par


TS_QF, TS_SF = 0.065, 0.19           # EXH costs (B29_EXH_TPSTATE)
DQ, DS_ = 0.07, 0.20                 # DIST costs (maker TP / taker stop + slip floor, as scout_dist_tp_shadow)


def _dist_bt_pair(a):
    pair, rows = a
    import dist_exit_sim as DSIM
    days = sorted({int(T) // DAY + k for T in rows.entry_ms for k in range(2)})
    one, _ = DSIM.load1m(pair, days)
    out = []
    for r in rows.itertuples():
        if one is None:
            out.append((r.Index, None)); continue
        t, o, h, l, c = one
        i = int(np.searchsorted(t, r.entry_ms))
        if i >= len(t) or t[i] != r.entry_ms:
            out.append((r.Index, None)); continue
        j = min(len(t), i + 1440)
        E0, atr = o[i], float(r.atr15_pct)
        sl = min(1.5 * atr, 6.0)
        tt, ll, hh = t[i:j] + MIN, l[i:j], h[i:j]
        out.append((r.Index, {cap: walk(tt, ll, hh, E0, sl, min(20 * atr, cap), DQ, DS_) for cap in (10.0,) + DIST_CAPS}))
    return out


def dist():
    sp2 = importlib.util.spec_from_file_location("qt", os.path.join(HERE, "B29_DIST_QUICKTP_2026-12-11.py"))
    QT = importlib.util.module_from_spec(sp2); sys.modules["qt"] = QT
    _a = sys.argv[:]; sys.argv = sys.argv[:1]; sp2.loader.exec_module(QT); sys.argv = _a
    d, _ = QT.WL.load()
    Kd = d[~d.blocked_651].reset_index(drop=True)
    Kd["o"] = pd.to_datetime(Kd.opened_at); Kd = Kd[Kd.o <= TS.B28_END].reset_index(drop=True)
    rows = []
    for r in Kd.itertuples():
        te = ms_of(r.opened_at)
        f = os.path.join(QT.TICKS, f"{r.pair}_{te}.csv")
        pth = real_path(r.pair, te, f)
        E0, sl, atr = float(r.entry_price), float(r.entry_dist_sl_pct), float(r.entry_dist_atr_pct)
        rows.append({cap: walk(*pth, E0, sl, min(20 * atr, cap), DQ, DS_) for cap in (10.0,) + DIST_CAPS} if pth else None)
    Kd["ok"] = [x is not None for x in rows]
    for cap in (10.0,) + DIST_CAPS:
        Kd[f"t{cap:g}"] = [x[cap] if x else np.nan for x in rows]
    Kd = Kd[Kd.ok].rename(columns={"t10": "base"}).copy()
    Kd["ms"] = [ms_of(x) for x in Kd.opened_at]
    Kd = TS.attach(Kd, "ms", Kd.entry_bear_pct)
    par_r = float(np.nanmedian(np.abs(Kd.base - Kd.net)))
    BTK = QT.WL.backtest()
    import multiprocessing as mp
    res = {}
    with mp.get_context("fork").Pool(6) as pool:
        for o in pool.imap_unordered(_dist_bt_pair, [(p, g) for p, g in BTK.groupby("pair")], chunksize=4):
            res.update(dict(o))
    BTK["ok"] = [res.get(i) is not None for i in BTK.index]
    for cap in (10.0,) + DIST_CAPS:
        BTK[f"t{cap:g}"] = [res[i][cap] if res.get(i) else np.nan for i in BTK.index]
    B = BTK[BTK.ok].rename(columns={"t10": "base"}).reset_index(drop=True)
    B["d"] = pd.to_datetime(B.entry_ms, unit="ms")
    B["hl"] = B.d.dt.year.astype(str) + "-H" + np.where(B.d.dt.month <= 6, "1", "2")
    B = TS.attach(B, "entry_ms", (1 - B.breadth) * 100)
    par = float(((B.base > 0) == (B.net > 0)).mean())
    return Kd, B, par, par_r


def overall(sleeve, B, K, tps):
    rows = []
    for x in tps:
        c = f"t{x:g}"; dl = (B[c] - B.base).values
        hy = B.assign(dl=dl).groupby("hl").dl.mean()
        rows.append(dict(sleeve=sleeve, tp=x, bt_n=len(B), bt_d=dl.mean(), bt_lo95=TS.boot_lo(dl, B.day_i.values),
                         hy_better=int((hy > 0).sum()), hy_n=len(hy), real_n=len(K), real_d=(K[c] - K.base).mean(),
                         dcr_b=TS.dcr(B.d, B.base, B.d.min(), B.d.max()), dcr_a=TS.dcr(B.d, B[c], B.d.min(), B.d.max())))
    return rows


def main():
    K, B, par = exh()
    Kd, Bd, pard, pard_r = dist()
    print(f"EXH real {len(K)} · bt {len(B)} (walker sign parity {par:.0%}) · DIST real {len(Kd)} (walk vs booked median |diff| {pard_r:.2f}) · "
          f"bt {len(Bd)} (sign parity vs net_LIVE {pard:.0%})")
    O = pd.DataFrame(overall("EXH", B, K, EXH_TPS) + overall("DIST", Bd, Kd, DIST_CAPS))
    O.to_csv(os.path.join(OUT, "overall.csv"), index=False)
    T = pd.DataFrame(TS.cells("EXH", B, K, EXH_TPS) + TS.cells("DIST", Bd, Kd, DIST_CAPS))
    T.to_csv(os.path.join(OUT, "cells.csv"), index=False)
    nd = TS.d1[["S1", "S2", "S3", "S4"]].values; nul = []
    for b in range(200):
        sh = int(rng.integers(60, len(TS.d1) - 60)); rolled = np.roll(nd, sh, axis=0)
        runs = {s: pd.Series(rolled[:, j]).ne(pd.Series(rolled[:, j]).shift()).cumsum().values for j, s in enumerate(("S1", "S2", "S3", "S4"))}
        cnt = 0
        for bt, re_, tps in ((B, K, EXH_TPS), (Bd, Kd, DIST_CAPS)):
            b2, r2 = bt.copy(), re_.copy()
            for j, s in enumerate(("S1", "S2", "S3", "S4")):
                b2[s] = np.where(b2.day_i >= 0, rolled[np.clip(b2.day_i, 0, None), j], np.nan)
                r2[s] = np.where(r2.day_i >= 0, rolled[np.clip(r2.day_i, 0, None), j], np.nan)
            cnt += sum(r["pass"] for r in TS.cells("x", b2, r2, tps, full=False, run=runs) if r["state"] != "S5")
        nul.append(cnt)
        if b == 19 and np.mean(nul) == 0 and int(T[T.state != "S5"]["pass"].sum()) == 0:
            break
    obs = int(T[T.state != "S5"]["pass"].sum())
    json.dump(dict(null_draws=len(nul), null_mean=float(np.mean(nul)), null_p95=float(np.percentile(nul, 95)), observed_S1_S4=obs,
                   p_ge=float(np.mean(np.array(nul) >= max(obs, 1))), exh_parity=par, dist_parity=pard, dist_real_parity=pard_r),
              open(os.path.join(OUT, "null.json"), "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(O.round(3).to_string(index=False)); print(T.round(2).to_string(index=False))
    print(f"\npasses {int(T['pass'].sum())} (S1–S4 {obs}) · null {len(nul)} draws mean {np.mean(nul):.2f} p95 {np.percentile(nul, 95):.0f}")


if __name__ == "__main__":
    main()
