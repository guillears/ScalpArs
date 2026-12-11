#!/usr/bin/env python3
"""NOSPOT_SLEEVE2 (2026-12-11, research only) — PART A / C / D, REAL forward cohort.
Cohort: the scout_exh_nospot_630 PRICED setups (real entry at T + 8 s + 0.10 %, today's EXH exit, fees + funding; reports/.exh_nospot_630_cache.json)
joined to their EXHAUSTION journal rows; + the 4 SQDUSDT 12-09 / 12-11 signals (operator's by-hand prices). Features rebuilt from the fetched
public data (scripts/NOSPOT_SLEEVE2_2026-12-11_fetch.py) with the NOSPOT_SLEEVE X.pkl definitions where possible.
A: coverage · dedup (one setup per coin per holding period) + market-window units · path decomposition (scripts/path_labels.py label_from_bars /
   finish, X = +1 %, Y = the setup's own stop) · 1D (sign + cohort terciles) · every 2D pair (median / sign splits) · day-block shuffled null.
C: the frozen backtest theories + the reverse-screen top cells applied to the real cohort and to the SQD signals.
D: Route B recorder coverage (cached S3 per-minute features) and, if ≥ 20 signals are covered, squeeze-vs-dump on book / flow / liquidations.
Run: venv/bin/python -I scripts/NOSPOT_SLEEVE2_2026-12-11_real.py"""
import glob
import importlib.util
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(R, "scripts"))
import path_labels as PL  # noqa: E402

spec = importlib.util.spec_from_file_location("NL", os.path.join(R, "scripts", "NOSPOT_SLEEVE2_2026-12-11_lib.py"))
NL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NL)
D, RAW = NL.D, os.path.join(NL.D, "raw")
OUTP = os.path.join(R, "reports", "NOSPOT_SLEEVE2_2026-12-11")
H, M5, M1, DAY, WIN = 3_600_000, 300_000, 60_000, 86_400_000, 900_000
SQD_PX = {"2026-12-09T19:15:00": 6.9, "2026-12-11T03:15:00": -6.2, "2026-12-11T16:45:00": -4.1, "2026-12-11T17:45:00": 6.9}


def jl(k):
    fn = os.path.join(RAW, k + ".json")
    if not os.path.exists(fn):
        return None
    with open(fn) as f:
        return json.load(f)


def kl(rows):
    if not rows:
        return None
    a = np.array([[float(x) for x in r[:8]] for r in rows])
    return pd.DataFrame(dict(t=a[:, 0].astype("int64"), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], qv=a[:, 7]))


def chg(ts, v, T, m):
    """% change of series v between the last point ≤ T and the last point ≤ T − m (within 15 min)."""
    i = np.searchsorted(ts, T, side="right") - 1
    j = np.searchsorted(ts, T - m, side="right") - 1
    if i < 0 or j < 0 or T - m - ts[j] > 15 * M1 or v[j] == 0:
        return np.nan
    return (v[i] / v[j] - 1) * 100


def btc_1h():
    b = kl(jl("btc1h"))
    return b


def features(r, c, btch):
    p, T = r["pair"], int(r["T"])
    f = dict(pair=p, T=T, rsi=r["exh_rsi"], rsi_prev=r["exh_rsi_prev"], rsi_drop=r["exh_rsi_prev"] - r["exh_rsi"],
             hrs_since_spike=r["exh_hours_after_spike"], universe=r["exh_universe"],
             vol24=c.get("vol24"), vd=c.get("vol_decay"), atrp=c.get("atr_pct"), sl=c.get("sl"))
    k5 = kl(jl(f"k5_{p}_{T}"))
    if k5 is not None and len(k5) > 60:
        k5 = k5[k5.t + M5 <= T]                                    # bars closed ≤ T
        cl = k5.c.values
        rr = lambda m: (cl[-1] / cl[-1 - m] - 1) * 100 if len(cl) > m else np.nan
        f.update(ret15m=rr(3), ret1h=rr(12), ret4h=rr(48), ret24h=rr(288) if len(cl) > 288 else np.nan)
        sp = int(pd.Timestamp(r["exh_spike_at"]).value // 10**6)
        w = k5[k5.t >= sp - 2 * H]
        if len(w):
            im = int(np.argmax(w.h.values))
            f["dd_hi"] = (1 - cl[-1] / w.h.values[im]) * 100
            f["peak_age_h"] = (T - w.t.values[im] - M5) / H
        f["q5"] = float(np.median(k5.qv.values[-12:]))
        hv = pd.Series(k5.qv.values).rolling(12).sum().values
        f["volmult"] = hv[-1] / np.nanmedian(hv[-288:-12]) if len(hv) > 300 else np.nan
        r1 = (cl[12:] / cl[:-12] - 1) * 100
        f["maxup1h_24h"] = np.nanmax(r1[-288:]) if len(r1) else np.nan
    pr = jl(f"pr_{p}_{T}")
    if pr:
        pc = np.array([float(x[4]) for x in pr if int(x[0]) + M5 <= T]) * 100
        f["prem1h"] = pc[-12:].mean() if len(pc) else np.nan
    oi = jl(f"oi_{p}_{T}")
    if oi:
        ts = np.array([int(x["timestamp"]) for x in oi]); v = np.array([float(x["sumOpenInterest"]) for x in oi])
        vv = np.array([float(x["sumOpenInterestValue"]) for x in oi])
        f.update(oi_chg15m=chg(ts, v, T, 15 * M1), oi_chg1h=chg(ts, v, T, H), oi_chg4h=chg(ts, v, T, 4 * H))
        i = np.searchsorted(ts, T, side="right") - 1
        if i >= 0:
            f["oi_usd"] = vv[i]
            f["oi_vol"] = vv[i] / f["vol24"] if f.get("vol24") else np.nan
    for nm, key in (("gl", "glA"), ("tp", "topP")):
        x = jl(f"{nm}_{p}_{T}")
        if x:
            ts = np.array([int(z["timestamp"]) for z in x]); v = np.array([float(z["longShortRatio"]) for z in x])
            i = np.searchsorted(ts, T, side="right") - 1
            if i >= 0:
                f[key] = v[i]
                f[key + "_chg1h"] = chg(ts, v, T, H)
                f[key + "_chg4h"] = chg(ts, v, T, 4 * H)
    tk = jl(f"tk_{p}_{T}")
    if tk:
        ts = np.array([int(z["timestamp"]) for z in tk]); v = np.array([float(z["buySellRatio"]) for z in tk])
        i = np.searchsorted(ts, T, side="right")
        if i >= 12:
            f["taker1h"] = v[i - 12:i].mean()
        if i >= 24:
            f["taker_prev1h"] = v[i - 24:i - 12].mean()
    fr = jl(f"fr_{p}")
    if fr:
        ft = np.array([int(z["fundingTime"]) for z in fr]); rt = np.array([float(z["fundingRate"]) for z in fr]) * 100
        i = np.searchsorted(ft, T, side="right") - 1
        if i >= 1:
            ih = float(np.clip(round((ft[i] - ft[i - 1]) / H), 1, 8))
            f.update(f_last=rt[i], f_prev=rt[i - 1], f_int_h=ih, f_last8=rt[i] * 8 / ih)
    if btch is not None:
        k = np.searchsorted(btch.t.values, T, side="right") - 1        # bars with open < T; the last CLOSED bar has open ≤ T − 1 h
        k = k - 1 if btch.t.values[k] + H > T else k
        cl = btch.c.values
        f.update(btc1h=(cl[k] / cl[k - 1] - 1) * 100, btc4h=(cl[k] / cl[k - 4] - 1) * 100, btc24h=(cl[k] / cl[k - 24] - 1) * 100)
    return f


def path_group(r, c):
    """path_labels on the setup's own 1m path (te = T + 8 s, tc = the scout's exit minute)."""
    p, T = r["pair"], int(r["T"])
    rows = (jl(f"k1_{p}_{T}_0") or []) + (jl(f"k1_{p}_{T}_1") or [])
    if not rows or c.get("pct") is None:
        return dict(group="PENDING")
    b = kl(rows).rename(columns={"t": "open_time"})
    te, tc = T + 8000, int(c["exit_ms"])
    facts = PL.label_from_bars(b, te, tc, float(c["entry"]), "SHORT", float(c["pct"]), 1.0, float(c["sl"]),
                                           stopped=c.get("exit") == "SL")
    out = dict(facts)
    out.update(PL.finish(facts, float(c["pct"])))
    return out


def block_shuffle(y, day, rng):
    """day-block shuffle of the time-ordered outcome vector: whole days re-ordered, outcomes re-laid on the original positions."""
    ud = np.unique(day)
    blocks = [y[day == d] for d in ud]
    o = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in o])


VARS = ["rsi", "rsi_prev", "rsi_drop", "hrs_since_spike", "vol24", "vd", "atrp", "ret15m", "ret1h", "ret4h", "ret24h", "dd_hi", "peak_age_h",
        "q5", "volmult", "maxup1h_24h", "prem1h", "oi_chg15m", "oi_chg1h", "oi_chg4h", "oi_usd", "oi_vol", "glA", "glA_chg1h", "glA_chg4h",
        "topP", "topP_chg1h", "topP_chg4h", "taker1h", "taker_prev1h", "f_last", "f_prev", "f_int_h", "btc1h", "btc4h", "btc24h",
        "btc_ema_gap", "btc_dd30", "fill_drift"]
SIGN_AT = {"glA": 1.0, "topP": 1.0, "taker1h": 1.0, "taker_prev1h": 1.0, "volmult": 1.0, "vd": 0.6366}
NOSIGN = {"rsi", "rsi_prev", "hrs_since_spike", "vol24", "atrp", "dd_hi", "peak_age_h", "q5", "maxup1h_24h", "oi_usd", "oi_vol", "f_int_h"}


def main():
    cache = json.load(open(os.path.join(R, "reports", ".exh_nospot_630_cache.json")))
    J = pd.read_pickle(os.path.join(D, "journal_rows.pkl")).reset_index(drop=True)
    J["key"] = J.pair + "|" + J["T"].astype(str)
    btch = btc_1h()
    st = NL.btc_state_by_day()
    rows = []
    for r in J.to_dict("records"):
        c = dict(cache.get(r["key"], {}))
        sqd = r["pair"] == "SQDUSDT" and r["exh_signal_at"] in SQD_PX
        f = features(r, c, btch)
        s = st.get(int(r["T"]) // DAY, [np.nan, np.nan, False, -1])
        f.update(btc_ema_gap=s[0], btc_dd30=s[1], crash=s[2], crash_ep=s[3], sqd=sqd, scout_status=c.get("status"),
                 pct=c.get("pct"), exit=c.get("exit"), exit_ms=c.get("exit_ms"), funding=c.get("funding"),
                 fill_drift=((1 - c["entry"] / r["exh_decision_price"]) * -100) if c.get("entry") and r.get("exh_decision_price") else np.nan)
        if sqd:
            f["pct_hand"] = SQD_PX[r["exh_signal_at"]]
        if c.get("status") == "PRICED":
            pg = path_group(r, c)
            f.update(path_label=pg.get("label"), path_group=pg.get("group"), reach=pg.get("reach"), best=pg.get("best"),
                     recovered=pg.get("recovered"))
        rows.append(f)
    A = pd.DataFrame(rows).sort_values("T").reset_index(drop=True)
    A.to_pickle(os.path.join(D, "real_cohort.pkl"))
    P = A[A.scout_status == "PRICED"].copy()
    # dedup: one setup per coin per holding period
    keep, busy = [], {}
    for i, r in P.iterrows():
        if busy.get(r.pair, -1) >= r["T"]:
            continue
        keep.append(i)
        busy[r.pair] = int(r.exit_ms)
    P["kept"] = P.index.isin(keep)
    print("priced", len(P), "after coin-period dedup", int(P.kept.sum()), flush=True)
    P = P[P.kept].reset_index(drop=True)
    y = P.pct.values.astype(float)
    P["win"] = P["T"] // WIN
    P["day"] = P["T"] // DAY
    out = {}
    s = NL.stats(y, P.pair.values, P["T"].values)
    W = P.groupby("win").pct.mean()
    out["cohort"] = dict(N=len(P), coins=P.pair.nunique(), days=P.day.nunique(), windows=P.win.nunique(), WR=s["WR"], BE=s["BE"],
                         avg=s["avg"], ci_lo=s["ci_lo"], ci_hi=s["ci_hi"], kelly_floor=s["kelly_floor"], top_pair=s["top_pair"],
                         win_units_WR=(W > 0).mean() * 100, win_units_avg=W.mean(), crash_share=P.crash.mean() * 100,
                         crash_episodes=sorted(P.crash_ep[P.crash].unique().tolist()), tp=int((P.exit == "TP").sum()),
                         sl=int((P.exit == "SL").sum()), funding_avg=P.funding.mean(), first=str(pd.Timestamp(P["T"].min(), unit="ms")),
                         last=str(pd.Timestamp(P["T"].max(), unit="ms")))
    print(out["cohort"], flush=True)
    # coverage
    cov = pd.DataFrame([dict(var=v, scored=int(np.isfinite(P[v].astype(float)).sum()), of=len(P)) for v in VARS])
    cov.to_csv(OUTP + "_real_coverage.csv", index=False)
    # path decomposition
    g = P.groupby("path_group").pct.agg(["count", "sum", "mean"])
    loss = P.pct[P.pct <= 0].sum()
    gain = P.pct[P.pct > 0].sum()
    g["share_of_loss_pct"] = np.where(g["sum"] < 0, g["sum"] / loss * 100, np.nan)
    g["share_of_gain_pct"] = np.where(g["sum"] > 0, g["sum"] / gain * 100, np.nan)
    g.to_csv(OUTP + "_real_paths.csv")
    print(g.round(2).to_string(), flush=True)
    print("worked share (+1 % before the stop):", (P.path_label == "WORKED").mean().round(3), "reach median",
          np.nanmedian(P.reach.astype(float)), flush=True)
    # 1D
    rows1 = []
    masks = {}
    for v in VARS:
        x = P[v].astype(float).values
        ok = np.isfinite(x)
        if ok.sum() < 12:
            continue
        cuts = []
        if v not in NOSIGN:
            c0 = SIGN_AT.get(v, 0.0)
            cuts.append(("sign", [(f"{v}<{c0:g}", ok & (x < c0)), (f"{v}≥{c0:g}", ok & (x >= c0))]))
        q1, q2 = np.nanquantile(x[ok], [1 / 3, 2 / 3])
        cuts.append(("tercile", [(f"{v}≤{q1:.4g}", ok & (x <= q1)), (f"{v} mid", ok & (x > q1) & (x <= q2)), (f"{v}>{q2:.4g}", ok & (x > q2))]))
        for gran, cl in cuts:
            for lab, m in cl:
                if m.sum() == 0:
                    continue
                ww = P[m].groupby("win").pct.mean()
                rows1.append(dict(var=v, gran=gran, bucket=lab, N=int(m.sum()), WR=(y[m] > 0).mean() * 100, avg=y[m].mean(),
                                  rest_avg=y[ok & ~m].mean() if (ok & ~m).any() else np.nan, windows=len(ww), win_avg=ww.mean(),
                                  days=P.day[m].nunique()))
                masks[lab] = m
    T1 = pd.DataFrame(rows1)
    T1["spread"] = T1.avg - T1.rest_avg
    T1.to_csv(OUTP + "_real_1d.csv", index=False)
    # 2D (median / natural-cut splits, every pair)
    half = {}
    for v in VARS:
        x = P[v].astype(float).values
        ok = np.isfinite(x)
        if ok.sum() < 12:
            continue
        c0 = SIGN_AT.get(v, 0.0) if v not in NOSIGN else np.nanmedian(x[ok])
        if (ok & (x < c0)).sum() < 6 or (ok & (x >= c0)).sum() < 6:
            c0 = np.nanmedian(x[ok])
        half[v] = (ok & (x < c0), ok & (x >= c0), c0)
    rows2 = []
    for a, b in itertools.combinations(half, 2):
        for ia, ib in itertools.product(range(2), range(2)):
            m = half[a][ia] & half[b][ib]
            if m.sum() < 8:
                continue
            lab = f"{a}{'<' if ia == 0 else '≥'}{half[a][2]:.4g} ∧ {b}{'<' if ib == 0 else '≥'}{half[b][2]:.4g}"
            rows2.append(dict(cell=lab, N=int(m.sum()), WR=(y[m] > 0).mean() * 100, avg=y[m].mean(), days=P.day[m].nunique(),
                              windows=P.win[m].nunique(), coins=P.pair[m].nunique()))
            masks[lab] = m
    T2 = pd.DataFrame(rows2).sort_values("avg", ascending=False)
    T2.to_csv(OUTP + "_real_2d.csv", index=False)
    # family null: max avg over every 1D (N ≥ 8) + 2D (N ≥ 8) cell, day-block shuffle
    fam = [m for m in masks.values() if m.sum() >= 8]
    Fm = np.array(fam, float)
    nn = Fm.sum(1)
    obs = (Fm @ y / nn).max()
    rng = np.random.default_rng(630)
    nul = np.array([(Fm @ block_shuffle(y, P.day.values, rng) / nn).max() for _ in range(2000)])
    out["null"] = dict(cells=len(fam), obs_max_avg=obs, null95=np.percentile(nul, 95), p_fw=(nul >= obs).mean())
    best = T2.iloc[0].to_dict() if len(T2) else {}
    out["best2d"] = best
    best1 = T1[T1.N >= 8].sort_values("avg", ascending=False).head(1).to_dict("records")
    out["best1d"] = best1[0] if best1 else {}
    print("null", out["null"], flush=True)
    print(T1.sort_values("spread", ascending=False).head(12).round(2).to_string(), flush=True)
    print(T2.head(12).round(2).to_string(), flush=True)
    # C: backtest theories + reverse-screen cells on the real cohort and the SQD signals
    tq = pd.read_csv(os.path.join(D, "design_terciles.csv")).set_index("var")
    th = pd.read_csv(OUTP + "_theory.csv")
    cuts = dict(dd_hi=float(th.theory[th.theory.str.startswith("P3")].iloc[0].split("≤")[1]),
                hrs=float(th.theory[th.theory.str.startswith("P4")].iloc[0].split("≥")[1]),
                vol=float(th.theory[th.theory.str.startswith("P6")].iloc[0].split("≥")[1].rstrip("M")) * 1e6,
                atrp=float(th.theory[th.theory.str.startswith("P7")].iloc[0].split("≥")[1]))

    def rules(F):
        f = lambda c: F[c].astype(float).values
        t = lambda c, a: (f(c) <= tq.q1[c]) if a == 0 else ((f(c) > tq.q1[c]) & (f(c) <= tq.q2[c])) if a == 1 else (f(c) > tq.q2[c])
        nc = ~F.crash.values.astype(bool)
        return {
            "P1 glA≥1 ∧ f_last≥0": ((f("glA") >= 1) & (f("f_last") >= 0), np.isfinite(f("glA")) & np.isfinite(f("f_last"))),
            "P2 oi_chg1h≤0": (f("oi_chg1h") <= 0, np.isfinite(f("oi_chg1h"))),
            "P3 dd_hi≤cut": (f("dd_hi") <= cuts["dd_hi"], np.isfinite(f("dd_hi"))),
            "P4 hrs≥cut": (f("hrs_since_spike") >= cuts["hrs"], np.isfinite(f("hrs_since_spike"))),
            "P5 not(crash ∧ vol24≤48.5M)": (~(F.crash.values.astype(bool) & (f("vol24") <= 48.5e6)), np.isfinite(f("vol24"))),
            "P6 vol24≥median": (f("vol24") >= cuts["vol"], np.isfinite(f("vol24"))),
            "P7 atrp≥cut": (f("atrp") >= cuts["atrp"], np.isfinite(f("atrp"))),
            "P8 taker1h<1": (f("taker1h") < 1, np.isfinite(f("taker1h"))),
            "rev crash:0 × ret15m:T0": (nc & t("ret15m", 0), np.isfinite(f("ret15m"))),
            "rev crash:0 × rsi15:T0 (engine RSI)": (nc & (f("rsi") <= tq.q1["rsi15"]), np.isfinite(f("rsi"))),
            "rev btc4h:T1 × ret15m:T0": (t("btc4h", 1) & t("ret15m", 0), np.isfinite(f("ret15m")) & np.isfinite(f("btc4h"))),
            "rev btc4h:T1 × oi_chg15m:T0": (t("btc4h", 1) & t("oi_chg15m", 0), np.isfinite(f("oi_chg15m")) & np.isfinite(f("btc4h"))),
            "rev btc_ema_gap:T0 × glA_chg1h:T2": (t("btc_ema_gap", 0) & t("glA_chg1h", 2), np.isfinite(f("glA_chg1h"))),
            "rev ret15m:T0 alone": (t("ret15m", 0), np.isfinite(f("ret15m"))),
            "rev glA_chg1h:T2 alone": (t("glA_chg1h", 2), np.isfinite(f("glA_chg1h"))),
        }
    rc = []
    for nm, (m, sc) in rules(P).items():
        k, cmask = m & sc, (~m) & sc
        rc.append(dict(rule=nm, scored=int(sc.sum()), kept_N=int(k.sum()), kept_WR=(y[k] > 0).mean() * 100 if k.any() else np.nan,
                       kept_avg=y[k].mean() if k.any() else np.nan, cut_N=int(cmask.sum()),
                       cut_avg=y[cmask].mean() if cmask.any() else np.nan, kept_winners=int((k & (y > 0)).sum()),
                       cut_winners=int((cmask & (y > 0)).sum()), kept_losers=int((k & (y <= 0)).sum()), cut_losers=int((cmask & (y <= 0)).sum())))
    RC = pd.DataFrame(rc)
    RC.to_csv(OUTP + "_real_rules.csv", index=False)
    print(RC.round(2).to_string(), flush=True)
    S = A[A.sqd].copy().reset_index(drop=True)
    sq = []
    for nm, (m, sc) in rules(S).items():
        sq.append(dict(rule=nm, **{f"{t[11:16]} ({S.pct_hand[i]:+.1f})": ("keep" if m[i] else "cut") if sc[i] else "n/a"
                                   for i, t in enumerate(S["T"].map(lambda z: str(pd.Timestamp(z, unit="ms"))))}))
    SQ = pd.DataFrame(sq)
    SQ.to_csv(OUTP + "_sqd.csv", index=False)
    print(SQ.to_string(), flush=True)
    print(S[["T", "scout_status", "vol24", "vd", "atrp", "rsi", "hrs_since_spike", "crash", "glA", "f_last", "oi_chg1h", "taker1h",
             "ret15m", "dd_hi"]].round(3).to_string(), flush=True)
    out["sqd"] = S[["scout_status", "vol24", "vd", "crash"]].to_dict("records")
    # D: Route B coverage (cached S3 per-minute features)
    rb = []
    cache_h = {}
    for r in A.itertuples():
        if not (r.scout_status == "PRICED" or r.sqd):
            continue
        T = int(r.T)
        need = sorted({(pd.Timestamp(t, unit="ms").strftime("%Y-%m-%d"), pd.Timestamp(t, unit="ms").strftime("%H"))
                       for t in (T - 60 * M1, T - M1)})
        fr = []
        for d_, h_ in need:
            fn = os.path.join(R, "reports", "ROUTE_B_SIGNALS_data", "s3", "features", d_, f"{h_}.csv.gz")
            if fn not in cache_h:
                cache_h[fn] = pd.read_csv(fn) if os.path.exists(fn) else None
            x = cache_h[fn]
            if x is not None:
                fr.append(x[x.sym == r.pair])
        x = pd.concat(fr) if fr else pd.DataFrame()
        x = x[(x.minute >= T - 60 * M1) & (x.minute < T)] if len(x) else x
        x15 = x[x.minute >= T - 15 * M1] if len(x) else x
        rb.append(dict(pair=r.pair, T=T, pct=r.pct if r.scout_status == "PRICED" else r.pct_hand, priced=r.scout_status == "PRICED",
                       minutes=len(x), book_minutes=int((x.n_book > 0).sum()) if len(x) else 0,
                       fbook_minutes=int((x.n_fbook.fillna(0) > 0).sum()) if len(x) else 0,
                       trade_minutes=int((x.n_trades > 0).sum()) if len(x) else 0,
                       oi_minutes=int(x.oi.notna().sum()) if len(x) else 0,
                       imb_05=x15.imb_05.mean() if len(x15) else np.nan,
                       ask_bid_05=(x15.ask_usd_05.sum() / x15.bid_usd_05.sum()) if len(x15) and x15.bid_usd_05.sum() > 0 else np.nan,
                       fb_ask_bid_1=(x15.fb_ask_usd_1.sum() / x15.fb_bid_usd_1.sum()) if len(x15) and x15.fb_bid_usd_1.sum() > 0 else np.nan,
                       cost_buy_10k=x15.cost_buy_10000.mean() if len(x15) else np.nan,
                       buy_share15=(x15.buy_usd.sum() / (x15.buy_usd.sum() + x15.sell_usd.sum()))
                       if len(x15) and (x15.buy_usd.sum() + x15.sell_usd.sum()) > 0 else np.nan,
                       liq_short60=x.liq_short_usd.sum() if len(x) else np.nan, liq_long60=x.liq_long_usd.sum() if len(x) else np.nan,
                       oi_chg_15m_rb=((x15.oi.dropna().iloc[-1] / x15.oi.dropna().iloc[0] - 1) * 100)
                       if len(x15) and x15.oi.notna().sum() > 1 else np.nan,
                       vol15_usd=(x15.buy_usd.sum() + x15.sell_usd.sum()) if len(x15) else np.nan))
    RB = pd.DataFrame(rb)
    RB.to_csv(OUTP + "_routeb.csv", index=False)
    pr_ = RB[RB.priced]
    out["routeb"] = dict(signals=len(RB), priced=len(pr_), any_minutes=int((pr_.minutes > 0).sum()),
                         book=int((pr_.book_minutes > 0).sum()), fullbook=int((pr_.fbook_minutes > 0).sum()),
                         trades=int((pr_.trade_minutes > 0).sum()), oi=int((pr_.oi_minutes > 0).sum()))
    print("routeB", out["routeb"], flush=True)
    rbw = []
    for v in ["imb_05", "ask_bid_05", "fb_ask_bid_1", "cost_buy_10k", "buy_share15", "liq_short60", "liq_long60", "oi_chg_15m_rb", "vol15_usd"]:
        x = pr_[v].astype(float).values
        ok = np.isfinite(x)
        yy = pr_.pct.values.astype(float)
        if ok.sum() < 10:
            rbw.append(dict(var=v, scored=int(ok.sum())))
            continue
        wv, lv = x[ok & (yy > 0)], x[ok & (yy <= 0)]
        auc = np.mean([(a > b) + 0.5 * (a == b) for a in wv for b in lv]) if len(wv) and len(lv) else np.nan
        rng = np.random.default_rng(1)
        lab = yy[ok] > 0
        xs = x[ok]
        na = []
        for _ in range(2000):
            pm = rng.permutation(lab)
            a_, b_ = xs[pm], xs[~pm]
            na.append(np.mean(a_[:, None] > b_[None, :]) + 0.5 * np.mean(a_[:, None] == b_[None, :]))
        na = np.abs(np.array(na) - 0.5)
        rbw.append(dict(var=v, scored=int(ok.sum()), winners_median=np.median(wv) if len(wv) else np.nan,
                        losers_median=np.median(lv) if len(lv) else np.nan, auc_win_higher=auc, p_two_sided=(na >= abs(auc - 0.5)).mean()))
    RBW = pd.DataFrame(rbw)
    RBW.to_csv(OUTP + "_routeb_wl.csv", index=False)
    print(RBW.round(3).to_string(), flush=True)
    with open(os.path.join(D, "real_summary.json"), "w") as f:
        json.dump(out, f, default=lambda o: o.item() if hasattr(o, "item") else str(o), indent=1)


if __name__ == "__main__":
    main()
