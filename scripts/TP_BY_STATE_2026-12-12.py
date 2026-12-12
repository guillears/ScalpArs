#!/usr/bin/env python3
"""TP by MARKET STATE for EXH and DIST (operator 12-12: "What if in different market conditions the TP should be different for EXH and DIST?"
→ "yes run it"). Research only, no bot change. DECISION_LOG 730.

PRE-REGISTERED (fixed before any result is read):
STATES     read at entry from the LAST CLOSED BTC daily bar (reports/B29_EXH_WL_2026-12-11_data/btc_1d.json) + market breadth:
             S1 BTC daily EMA50 < EMA200 (daily bear trend)          S2 BTC close ≤ −20 % under its 30-day high (crash)
             S3 BTC 7-day return < 0                                  S4 BTC 14-day realised vol > its trailing 180-day median (high vol)
             S5 > 50 % of coins bearish (DIST backtest `breadth` × 100 · EXH backtest `bear` · real `entry_bear_pct`)
           each state is read ON and OFF (the TP changes only on that side; the other side keeps today's TP).
TPS        EXH 3 / 4 / 5 / 6 vs today 7 (B29_EXH_TPSTATE walker, real + backtest; nothing above 7 exists in that walk).
           DIST 3 / 4 / 5 / 6 / 7 / 8 vs today's Exit B (min(20 × ATR, 10)); a level ≥ the fill's own TP keeps today's result.
SAMPLES    real = B28 kept fills on today's filters (EXH 45 · DIST 15; B28 = opened ≤ 2026-12-09 12:29) · backtest = EXH 1,830 (today's exit +
           filters − CROWDED_SHORTS) · DIST 1,493 kept (today's stack; TP X hit → X − 0.07, else the backtest's own net).
PASS BAR   a cell (sleeve × state × side × TP) passes only if ALL: ① backtest in-side Δ / fill one-sided 95 % day-block lower bound > 0
           ② ≥ 2 / 3 of the half-years with ≥ 10 in-side fills have Δ > 0 ③ ≥ 8 state episodes (runs of consecutive state days) hold fills
           ④ B28 in-side Δ ≥ 0 when B28 has ≥ 3 in-side fills. Family: 5 states × 2 sides × (4 + 6) TPs = 100 cells → ≈ 5 pass ① by luck;
           the shuffle null (states re-drawn as whole episodes shifted in time, 200 draws) gives the expected count of full passes.
           A passing cell still needs the 30–50 % haircut and the observe-first rule (market-wide variable = sleeve switch, window units).
Usage: venv/bin/python -I scripts/TP_BY_STATE_2026-12-12.py"""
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
E_D = os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data")
OUT = os.path.join(R, "reports", "TP_BY_STATE_2026-12-12_data"); os.makedirs(OUT, exist_ok=True)
MD = os.path.join(R, "reports", "TP_BY_STATE_2026-12-12.md")
B28_END = pd.Timestamp("2026-12-09 12:29")
X = 0.5 * 0.24375 * 5
DAY = 86_400_000
STATES = ("S1", "S2", "S3", "S4", "S5")
SNAME = {"S1": "BTC daily EMA50 < EMA200", "S2": "BTC ≤ −20 % under 30d high", "S3": "BTC 7-day return < 0",
         "S4": "BTC 14d vol > 180d median", "S5": "> 50 % of coins bearish"}
rng = np.random.default_rng(1212)

# ───────── BTC daily states (last CLOSED day: close time = open + 1 day ≤ entry)
K = json.load(open(os.path.join(E_D, "btc_1d.json")))
d1 = pd.DataFrame([[int(k[0]), float(k[2]), float(k[4])] for k in K], columns=["t", "h", "c"])
d1["e50"] = d1.c.ewm(span=50, adjust=False).mean(); d1["e200"] = d1.c.ewm(span=200, adjust=False).mean()
d1["hi30"] = d1.h.rolling(30, min_periods=30).max()            # (review) the daily HIGH, as the DL 724 crash state
lr = np.log(d1.c).diff()
d1["vol14"] = lr.rolling(14).std(); d1["volmed"] = d1.vol14.rolling(180, min_periods=90).median()
d1["S1"] = np.where(d1.index >= 400, d1.e50 < d1.e200, np.nan)   # (review) EMA200 warm-up: seed weight < 2 % from day 400
d1["S2"] = np.where(d1.hi30.notna(), d1.c / d1.hi30 - 1 <= -0.20, np.nan)
d1["S3"] = np.where(d1.index >= 7, d1.c < d1.c.shift(7), np.nan)
d1["S4"] = np.where(d1.volmed.notna(), d1.vol14 > d1.volmed, np.nan)
close_t = d1.t.values + DAY
RUN = {s: (d1[s].ne(d1[s].shift())).cumsum().values for s in ("S1", "S2", "S3", "S4")}   # (review) state-run ids → episodes

def _futures_only(QT):
    """(DL 732) the B29 tick cache falls back to SPOT 1s klines for fills older than the fapi aggTrades window (13 of 15 DIST B28 files) —
    spot prints are not our futures fills (KERNEL / SENT touched +4 % on spot, never on futures) → keep futures ticks only, else the
    walk starts on futures 1m bars from the minute after the fill."""
    _agg = QT.agg
    def agg(pair, t0, t1, E):
        import time as _t
        if not os.path.exists(os.path.join(QT.TICKS, f"{pair}_{t0}.csv")) and _t.time() * 1000 - t0 > 1.9 * 86_400_000:
            return pd.DataFrame(columns=["T", "lo", "hi", "src"])   # (review) old fill, no cache → no spot fetch to discard
        tk = _agg(pair, t0, t1, E)
        return tk[tk.src == "fut_ticks"].reset_index(drop=True) if len(tk) and "src" in tk else tk
    QT.agg = agg


def btc_states(ms):
    i = np.searchsorted(close_t, np.asarray(ms, np.int64), side="right") - 1
    out = {}
    for s in ("S1", "S2", "S3", "S4"):
        v = d1[s].values
        out[s] = np.where(i >= 0, v[np.clip(i, 0, None)], np.nan)
    out["day_i"] = i
    return out


def attach(df, ms_col, bear):
    st = btc_states(df[ms_col].values)
    for s in ("S1", "S2", "S3", "S4"):
        df[s] = st[s]
    df["S5"] = np.where(pd.notna(bear), np.asarray(bear, float) > 50, np.nan)
    df["day_i"] = st["day_i"]
    return df


def boot_lo(dl, day, B=2000):
    dl = np.asarray(dl, float); day = np.asarray(day)
    u, inv = np.unique(day, return_inverse=True)
    s = np.bincount(inv, dl); n = np.bincount(inv)
    m = np.empty(B)
    for b in range(B):
        k = rng.integers(0, len(u), len(u)); m[b] = s[k].sum() / n[k].sum()
    return np.percentile(m, 5)


def episodes(day_i, mask, s, run=None):
    """(review) distinct STATE RUNS (consecutive BTC days with the same state value) that hold ≥ 1 in-side fill; S5 (breadth, per fill)
    has no daily path → runs of consecutive fill days instead (an upper bound, stated)."""
    di = np.asarray(day_i)[np.asarray(mask, bool)]
    r = (run or RUN).get(s)
    if r is not None:
        return int(len(np.unique(r[np.clip(di, 0, None)]))) if len(di) else 0
    d = np.unique(di)
    return int(1 + (np.diff(d) > 1).sum()) if len(d) else 0


def dcr(day, pct, d0, d1_):
    r = pd.Series(np.asarray(pct, float) * X / 100).groupby(pd.to_datetime(pd.Series(day).values).normalize()).sum()
    days = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1_).normalize())
    return (np.prod([1 + r.get(d, 0.0) for d in days]) ** (1 / len(days)) - 1) * 100


def cells(sleeve, bt, real, tps, base="base", full=True, run=None):
    for nm, f_ in (("bt", bt), ("real", real)):
        assert not f_.columns.duplicated().any(), (sleeve, nm, f_.columns[f_.columns.duplicated()].tolist())
    rows = []
    for s in STATES:
        for side in (True, False):
            mb = (bt[s] == side).values if side else (bt[s] == 0).values   # NaN = unread → out of both sides
            mr = (real[s] == side).values if side else (real[s] == 0).values
            for x in tps:
                c = f"t{x:g}"
                dlb = (bt[c] - bt[base]).values[mb]
                dlr = (real[c] - real[base]).values[mr]
                hy = bt[mb].assign(dl=dlb).groupby("hl").dl.agg(["size", "mean"])
                hy = hy[hy["size"] >= 10]
                ep = episodes(bt.day_i.values, mb, s, run)
                cand = len(dlb) >= 10 and dlb.mean() > 0 and ep >= 8 and len(hy) and (hy["mean"] > 0).sum() >= 2 / 3 * len(hy)
                lo = boot_lo(dlb, bt.day_i.values[mb]) if (full or cand) and len(dlb) >= 10 else np.nan
                alt = np.where(mb, bt[c], bt[base])
                r = dict(sleeve=sleeve, state=s, side="ON" if side else "OFF", tp=x, bt_n=int(mb.sum()), bt_eps=ep, bt_d=dlb.mean() if len(dlb) else np.nan,
                         bt_lo95=lo, hy_better=int((hy["mean"] > 0).sum()), hy_n=len(hy), real_n=int(mr.sum()),
                         real_d=dlr.mean() if len(dlr) else np.nan,
                         bt_dcr_b=dcr(bt.d, bt[base], bt.d.min(), bt.d.max()) if full else np.nan,
                         bt_dcr_a=dcr(bt.d, alt, bt.d.min(), bt.d.max()) if full else np.nan)
                r["pass"] = bool(np.isfinite(lo) and lo > 0 and r["hy_n"] and r["hy_better"] >= 2 / 3 * r["hy_n"] and ep >= 8
                                 and (r["real_n"] < 3 or r["real_d"] >= 0))
                rows.append(r)
    return rows


def main():
    # ───── EXH
    st = pd.read_csv(os.path.join(E_D, "real_tp_state.csv")); co = pd.read_csv(os.path.join(E_D, "cohort.csv"))
    assert len(st) == len(co) and (st.pair.values == co.pair.values).all()
    st["o"] = pd.to_datetime(st.opened_at); st = st.assign(bear=co.entry_bear_pct.values)
    er = st[st.o <= B28_END].copy()
    er["ms"] = (er.o - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    er = attach(er, "ms", er.bear).rename(columns={"w7": "base", **{f"w{x}": f"t{x}" for x in (3, 4, 5, 6)}})
    eb = pd.read_csv(os.path.join(E_D, "bt_tp_state.csv"))
    pk = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl"))[["pair", "entry_ms", "bear"]]
    eb = eb.merge(pk.drop_duplicates(["pair", "entry_ms"]), on=["pair", "entry_ms"], how="left")
    eb = attach(eb, "entry_ms", eb.bear).rename(columns={"w7": "base", **{f"w{x}": f"t{x}" for x in (3, 4, 5, 6)}})
    eb["d"] = pd.to_datetime(eb.entry_ms, unit="ms")
    # ───── DIST
    sp = importlib.util.spec_from_file_location("qt", os.path.join(HERE, "B29_DIST_QUICKTP_2026-12-11.py"))
    QT = importlib.util.module_from_spec(sp); sys.modules["qt"] = QT
    _a = sys.argv[:]; sys.argv = sys.argv[:1]; sp.loader.exec_module(QT); sys.argv = _a
    DX = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
    QT.XS = DX; QT.TS = (1440,); _futures_only(QT)
    Rl = QT.real()
    Rl = Rl.drop(columns=[c for c in ("t1", "t2", "t3", "t4") if c in Rl])     # speed columns (minutes to +X) — not prices
    Rl["o"] = pd.to_datetime(Rl.opened_at)
    od = pd.read_csv(os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-11_20-37-53.csv"),
                     usecols=["opened_at", "pair", "entry_bear_pct"], low_memory=False)
    Rl = Rl.merge(od.drop_duplicates(["opened_at", "pair"]), on=["opened_at", "pair"], how="left")
    dr = Rl[Rl.o <= B28_END].copy(); dr["ms"] = (dr.o - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    dr = attach(dr, "ms", dr.entry_bear_pct).rename(columns={"today": "base", **{f"q{x:g}_1440": f"t{x:g}" for x in DX}})
    B = QT.backtest(); ok = B.ok.fillna(False).astype(bool) & B.net.notna(); Bk = B[ok].copy()
    for x in DX:
        hit = Bk[f"tq{x:g}"].notna() & (Bk.stop_m.isna() | (Bk[f"tq{x:g}"] < Bk.stop_m)) & (x < Bk.tp)
        Bk[f"t{x:g}"] = Bk.net.where(~hit, x - QT.NET_Q)
    Bk["base"] = Bk.net; Bk["d"] = pd.to_datetime(Bk.entry_ms, unit="ms")
    Bk["hl"] = Bk.d.dt.year.astype(str) + "-H" + np.where(Bk.d.dt.month <= 6, "1", "2")
    # (review) the DIST table's `breadth` = share of coins UP over 24 h → bearish share ≈ (1 − breadth) × 100 (horizon differs from the live 5m stamp)
    db = attach(Bk, "entry_ms", (1 - Bk.breadth) * 100 if "breadth" in Bk else np.nan)
    print(f"EXH real {len(er)} · bt {len(eb)} (bear read {eb.bear.notna().sum()}) · DIST real {len(dr)} (bear {dr.entry_bear_pct.notna().sum()}) · "
          f"bt {len(db)} (breadth read {db.S5.notna().sum()})")
    rows = cells("EXH", eb, er, (3, 4, 5, 6)) + cells("DIST", db, dr, DX)
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "cells.csv"), index=False)
    # ───── null: whole BTC-day state paths shifted in time (keeps episode structure, breaks the link to outcomes), 200 draws
    nd = d1[list(("S1", "S2", "S3", "S4"))].values; nul = []
    for b in range(200):
        sh = int(rng.integers(60, len(d1) - 60))
        rolled = np.roll(nd, sh, axis=0)
        runs = {s: pd.Series(rolled[:, j]).ne(pd.Series(rolled[:, j]).shift()).cumsum().values for j, s in enumerate(("S1", "S2", "S3", "S4"))}
        cnt = 0
        for bt, re_, tps in ((eb, er, (3, 4, 5, 6)), (db, dr, DX)):
            b2, r2 = bt.copy(), re_.copy()
            for j, s in enumerate(("S1", "S2", "S3", "S4")):
                b2[s] = np.where(b2.day_i >= 0, rolled[np.clip(b2.day_i, 0, None), j], np.nan)
                r2[s] = np.where(r2.day_i >= 0, rolled[np.clip(r2.day_i, 0, None), j], np.nan)
            cnt += sum(r["pass"] for r in cells("x", b2, r2, tps, full=False, run=runs) if r["state"] != "S5")
        nul.append(cnt)
        if b == 19 and np.mean(nul) == 0 and T["pass"].sum() == 0:
            break                                                # nothing passed and the null is 0 → more draws change nothing
    real_pass = int(T[T.state != "S5"]["pass"].sum())
    p_null = float(np.mean(np.array(nul) >= max(real_pass, 1)))
    json.dump(dict(null_draws=len(nul), null_mean=float(np.mean(nul)), null_p95=float(np.percentile(nul, 95)), real_pass_S1_S4=real_pass,
                   p_ge=p_null), open(os.path.join(OUT, "null.json"), "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(T.round(2).to_string(index=False))
    print(f"\npasses: {int(T['pass'].sum())} (S1–S4: {real_pass}) · null {len(nul)} draws mean {np.mean(nul):.2f} p95 {np.percentile(nul, 95):.0f} · "
          f"P(null ≥ observed) {p_null:.2f}")


if __name__ == "__main__":
    main()
