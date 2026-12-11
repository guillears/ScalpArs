#!/usr/bin/env python3
"""B29_DIST_QUICKTP_2026-12-11 — DIST time-conditional quick take-profit (operator follow-up: "if +1 % or +2 % in less than a minute then
exit"). Research only, no bot change.

RULE   exit at +X % (resting maker limit, needs 0.05 % trade-through, net = X − 0.05 entry − 0.02 maker) IF the price reaches it within T
       minutes of the fill and before the fill's own stop; else today's Exit B. Grid X ∈ {1, 1.5, 2, 3, 4} × T ∈ {1, 2, 5, 15, 60} min.
REAL   the 17 kept DIST fills of B29_DIST_WL (DL 651 blocks out). First 5 min after each fill read on Binance fapi aggTrades from the
       recorded fill time / entry_price (ticks before the fill dropped; cached in reports/B29_DIST_WL_2026-12-11_data/ticks/); after 5 min
       the shared 1m cache. Today's exit = the scout_dist_tp_shadow walk (parity vs booked shown). Δ = rule − today, two-sided.
SPEED  time from the fill to the first +1 / +2 / +3 / +4 % our way (gross), ticks ≤ 5 min, then 1m bar opens, by path group.
BACKTEST the 1,493 kept fills (today's stack, B29_DIST_WL.backtest) on the DIST_EXIT 1m caches: entry = open of the signal-close bar,
       Exit B levels from atr15_pct, stop first on a bar touching both; T ≥ 2 min only (bar k covers minute k; "within T" = bars k < T);
       Δ = (X − 0.07) − net_LIVE on triggered rows (funding / slip of the replaced exit dropped → bias toward the rule ≈ +0.1).
Usage: venv/bin/python -I scripts/B29_DIST_QUICKTP_2026-12-11.py   (Binance: ≤ 1,200 weight/min, stops on 418 / 429)
"""
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
import path_labels as PL                       # noqa: E402
import review_math as RM                       # noqa: E402
import scout_willy_timecap as WT               # noqa: E402
import scout_dist_tp_shadow as TDS             # noqa: E402
from best_case import one_size as OS           # noqa: E402

sp = importlib.util.spec_from_file_location("wl", os.path.join(HERE, "B29_DIST_WL_2026-12-11.py"))
WL = importlib.util.module_from_spec(sp); _a = sys.argv[:]; sys.argv = sys.argv[:1]; sp.loader.exec_module(WL); sys.argv = _a
OUT = WL.OUT; TICKS = os.path.join(OUT, "ticks")
XS = (1.0, 1.5, 2.0, 3.0, 4.0); TS = (1, 2, 5, 15, 60)
THRU, NET_Q = 0.05, 0.07
MIN = 60_000
P = print
_w = {"used": 0}


def _get(url):
    if _w["used"] > 1000:
        time.sleep(61); _w["used"] = 0
    req = urllib.request.Request(url, headers={"User-Agent": "research-client/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            _w["used"] = int(r.headers.get("x-mbx-used-weight-1m") or 0)
            _w["req"] = _w.get("req", 0) + 1
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code in (418, 429):
            raise SystemExit(f"Binance {e.code} — stop")
        raise


def _find_id(pair, t0):
    """aggTrades time search is limited to the last 2 days → search on the aggregate trade id (fromId, limit 1): step back by doubling
    until a trade precedes t0, then interpolation / bisection until the bracket is < 20 s or 1 id wide. → an id at or before t0."""
    B = "https://fapi.binance.com/fapi/v1/aggTrades?symbol=" + pair
    one = lambda i: (lambda js: (int(js[0]["a"]), int(js[0]["T"])) if js else None)(_get(B + f"&fromId={max(int(i), 0)}&limit=1"))  # noqa: E731
    last = _get(B + "&limit=1")
    hi = (int(last[-1]["a"]), int(last[-1]["T"]))
    k, lo = 100_000, None
    while lo is None:
        pt = one(hi[0] - k)
        if pt[1] <= t0 or pt[0] == 0:
            lo = pt
        else:
            hi, k = pt, k * 2
    for i in range(40):
        if hi[0] - lo[0] <= 1 or t0 - lo[1] < 20_000:
            return lo[0]
        f = (t0 - lo[1]) / max(hi[1] - lo[1], 1)
        g = lo[0] + (hi[0] - lo[0]) * (f if i % 2 == 0 else 0.5)
        g = int(min(max(g, lo[0] + 1), hi[0] - 1))
        pt = one(g)
        if pt[1] <= t0:
            lo = pt
        else:
            hi = pt
    return lo[0]


def agg(pair, t0, t1, E):
    """first 5 min after the fill at sub-minute resolution → DataFrame(T, lo, hi, src) in FUTURES price units.
    ① fapi aggTrades when the fill is < 1.9 days old (Binance restricts aggTrades time / id search to the last 2 days);
    ② else SPOT 1s klines (api/v3, weight 2), rescaled so the spot price at the fill second = the futures fill price E (basis removed);
    ③ else empty (→ the 1m bars decide; the minute-1 read is then marked unresolved). Cached."""
    os.makedirs(TICKS, exist_ok=True)
    f = os.path.join(TICKS, f"{pair}_{t0}.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    d = pd.DataFrame(columns=["T", "lo", "hi", "src"])
    if time.time() * 1000 - t0 < 1.9 * 86_400_000:
        B = "https://fapi.binance.com/fapi/v1/aggTrades?symbol=" + pair
        url, rows = B + f"&startTime={t0}&endTime={t1}&limit=1000", []
        for _ in range(60):
            js = _get(url)
            rows += [(int(j["T"]), float(j["p"])) for j in js]
            if len(js) < 1000 or rows[-1][0] >= t1:
                break
            url = B + f"&fromId={js[-1]['a'] + 1}&limit=1000"
        x = pd.DataFrame(rows, columns=["T", "p"])
        x = x[(x["T"] >= t0) & (x["T"] <= t1)]
        d = pd.DataFrame(dict(T=x["T"], lo=x.p, hi=x.p, src="fut_ticks"))
    else:
        try:
            js = _get(f"https://api.binance.com/api/v3/klines?symbol={pair}&interval=1s&startTime={t0 // 1000 * 1000}&endTime={t1}&limit=1000")
        except urllib.error.HTTPError:
            js = []
        if js:
            k = pd.DataFrame([(int(q[0]), float(q[1]), float(q[2]), float(q[3])) for q in js], columns=["T", "o", "h", "l"])
            sc = E / k.o.iloc[0]
            d = pd.DataFrame(dict(T=k["T"], lo=k.l * sc, hi=k.h * sc, src="spot_1s"))
    if len(d):
        d.to_csv(f, index=False)
    return d


def first_times(tk, bars, te, E, levels_dn, stop):
    """→ dict level → first ms the price is ≤ level (short our way), and the first ms ≥ stop; ticks ≤ te + 5 min, then 1m bars (open ms)."""
    out = {lv: None for lv in levels_dn}; ts = None
    for T_, lo_, hi_ in zip(tk["T"].values, tk["lo"].values, tk["hi"].values):
        if ts is None and hi_ >= stop:
            ts = int(T_)
        for lv in levels_dn:
            if out[lv] is None and lo_ <= lv:
                out[lv] = int(T_)
    t5 = te + 5 * MIN if len(tk) else te   # no sub-minute data → 1m bars from the minute after the fill (TDS convention)
    for q in bars:
        if int(q[0]) < t5 // MIN * MIN + (MIN if t5 % MIN else 0) or int(q[0]) >= te + 24 * 3_600_000:
            continue
        if ts is None and q[2] >= stop:
            ts = int(q[0])
        for lv in levels_dn:
            if out[lv] is None and q[3] <= lv:
                out[lv] = int(q[0])
        if ts is not None and all(v is not None for v in out.values()):
            break
    return out, ts


def real():
    d, _ = WL.load()
    K = d[~d.blocked_651].reset_index(drop=True)
    lab = PL.label_frame(K, fetch=False)
    K["group"] = lab.group
    recs = []
    for r in K.itertuples():
        te = int(pd.Timestamp(r.opened_at).value // 10**6)
        E, tp, sl = float(r.entry_price), float(r.entry_dist_tp_pct), float(r.entry_dist_sl_pct)
        tk = agg(r.pair, te, te + 5 * MIN, E)
        b = WT.load_1m(r.pair)
        bars = b[["open_time", "o", "h", "l", "c"]].values.tolist() if b is not None and len(b) else []
        today = TDS.walk_x(bars, E, te, tp, sl)[1]
        stop = E * (1 + sl / 100)
        lv_g = {x: E * (1 - x / 100) for x in (1, 2, 3, 4)}                 # speed (gross touch)
        lv_q = {x: E * (1 - (x + THRU) / 100) for x in XS}                  # quick TP fill (trade-through)
        ft, ts = first_times(tk, bars, te, E, list(lv_g.values()) + list(lv_q.values()), stop)
        rec = dict(pair=r.pair, opened_at=r.opened_at, closed_at=r.closed_at, group=r.group, booked=r.net, today=today,
                   n_ticks=len(tk), src=(tk["src"].iloc[0] if len(tk) else "1m_only"), stop_min=(ts - te) / MIN if ts else np.nan)
        for x, lv in lv_g.items():
            rec[f"t{x}"] = (ft[lv] - te) / MIN if ft[lv] is not None else np.nan
        for x, lv in lv_q.items():
            tq = (ft[lv] - te) / MIN if ft[lv] is not None else np.nan
            for T in TS:
                hit = np.isfinite(tq) and tq < T and (not np.isfinite(rec["stop_min"]) or tq < rec["stop_min"]) and x < tp
                rec[f"q{x:g}_{T}"] = (x - NET_Q) if hit else today
        recs.append(rec)
    return pd.DataFrame(recs)


def _bt_pair(a):
    pair, rows = a
    import dist_exit_sim as DS
    days = sorted({int(T) // 86_400_000 + k for T in rows.entry_ms for k in range(2)})
    one, _ = DS.load1m(pair, days)
    out = []
    for r in rows.itertuples():
        rec = dict(idx=r.Index, ok=False)
        if one is None:
            out.append(rec); continue
        t, o, h, l, c = one
        a_ = int(np.searchsorted(t, r.entry_ms))
        if a_ >= len(t) or t[a_] != r.entry_ms:
            out.append(rec); continue
        E = o[a_]; atr = float(r.atr15_pct)
        tp, sl = min(20 * atr, 10.0), min(1.5 * atr, 6.0)
        stop, tpl = E * (1 + sl / 100), E * (1 - (tp + THRU) / 100)
        rec.update(ok=True, tp=tp)
        ref = None; ks = None; tq = {x: None for x in XS}
        for k in range(a_, min(len(t), a_ + 1440)):
            m = (t[k] - r.entry_ms) // MIN
            if h[k] >= stop:
                ks = m
                if ref is None:
                    ref = "STOP"
                break
            for x in XS:
                if tq[x] is None and l[k] <= E * (1 - (x + THRU) / 100):
                    tq[x] = m
            if l[k] <= tpl:
                ref = "TP"; break
        rec.update(ref=ref or "TIME", stop_m=ks, **{f"tq{x:g}": tq[x] for x in XS})
        out.append(rec)
    return out


def backtest():
    BTK = WL.backtest()
    jobs = [(p, g) for p, g in BTK.groupby("pair")]
    res = []
    with mp.get_context("fork").Pool(6) as pool:
        for o in pool.imap_unordered(_bt_pair, jobs, chunksize=4):
            res += o
    S = pd.DataFrame(res).set_index("idx").sort_index()
    return BTK.join(S)


def grid(df, base_col, alt, label, closed, t0, t1, stopped):
    rows = []
    for x in XS:
        for T in TS:
            c = alt(x, T)
            if c is None:
                continue
            dl = (c - df[base_col]).fillna(0.0)
            rows.append(dict(set=label, X=x, T=T, changed=int((dl.abs() > 1e-9).sum()), sum_delta=dl.sum(),
                             saved=int((stopped & (dl > 0)).sum()), d_stopped=dl[stopped].sum(), cut=int((~stopped & (dl < 0)).sum()),
                             d_winners=dl[~stopped].sum(), loo=RM.loo(dl.values, list(df.get("pair", df.index)))["without_top"],
                             dcr_b=OS.dcr(closed, OS.frac(df[base_col], WL.X), np.ones(len(df), bool), t0, t1) if t0 else np.nan,
                             dcr_a=OS.dcr(closed, OS.frac(c, WL.X), np.ones(len(df), bool), t0, t1) if t0 else np.nan))
    return pd.DataFrame(rows)


def main():
    import warnings
    warnings.filterwarnings("ignore")
    Rl = real()
    Rl.to_csv(os.path.join(OUT, "quicktp_real.csv"), index=False)
    P(f"# DIST quick TP — real {len(Rl)} fills · ticks per fill (first 5 min) median {Rl.n_ticks.median():.0f} · parity today vs booked "
      f"median |diff| {np.nanmedian(np.abs(Rl.today - Rl.booked)):.2f}")
    P("\n## Speed: minutes from fill to first +X % our way (median · reached / N)")
    for g, s in Rl.groupby("group"):
        P(f"  {g:<14} N {len(s)} · " + " · ".join(f"+{x}: {s[f't{x}'].median():.1f} min ({s[f't{x}'].notna().sum()}/{len(s)}, "
                                                   f"≤1 min {(s[f't{x}'] < 1).sum()}, ≤5 min {(s[f't{x}'] < 5).sum()})" for x in (1, 2, 3, 4)))
    P(f"  stop reached (losers): median {Rl.stop_min[Rl.booked < 0].median():.1f} min")
    st = Rl.booked < 0
    G = grid(Rl, "today", lambda x, T: Rl[f"q{x:g}_{T}"], "real", Rl.closed_at, WL.T0, WL.T1, st)
    G.to_csv(os.path.join(OUT, "quicktp_real_grid.csv"), index=False)
    P("\n## Real grid (Δ vs today's Exit B walk, pts; two-sided)")
    P(G.round(2).to_string(index=False))

    B = backtest()
    ok = B.ok.fillna(False).astype(bool) & B.net.notna()
    Bk = B[ok].copy()
    Bk["pair"] = Bk.pair
    P(f"\n## Backtest: {ok.sum()} of {len(B)} kept fills on 1m · REF parity: TP rows booked > 5 % {((Bk.ref == 'TP') == (Bk.net > 5)).mean() * 100:.0f} % agree")
    def alt(x, T):
        if T < 2:
            return None
        tq = Bk[f"tq{x:g}"]; sm = Bk.stop_m
        hit = tq.notna() & (tq < T) & (sm.isna() | (tq < sm)) & (x < Bk.tp)
        return Bk.net.where(~hit, x - NET_Q)
    bst = Bk.net < 0
    rows = []
    for era in ("ALL", "DESIGN", "HOLDOUT"):
        m = np.ones(len(Bk), bool) if era == "ALL" else (Bk.era == era).values
        sub = Bk[m]
        for x in XS:
            for T in TS[1:]:
                a = alt(x, T)[m]
                dl = a - sub.net
                day = pd.to_datetime(sub.entry_ms, unit="ms").dt.normalize().values
                lo, hi, pn = WL.boot_day(dl.values, day, 1000) if era != "ALL" else (np.nan, np.nan, np.nan)
                rows.append(dict(era=era, X=x, T=T, changed=int((dl.abs() > 1e-9).sum()), mean_delta=dl.mean(), sum_delta=dl.sum(),
                                 saved=int((bst[m] & (dl > 0)).sum()), cut=int((~bst[m] & (dl < 0)).sum()),
                                 ci_lo=lo, ci_hi=hi))
    BG = pd.DataFrame(rows)
    BG.to_csv(os.path.join(OUT, "quicktp_backtest_grid.csv"), index=False)
    P(BG.round(3).to_string(index=False))
    # speed by outcome in the backtest (T to +2 for GAVE_BACK vs CAPTURED)
    Bk["t2"] = Bk.tq2
    for g in ("GAVE_BACK", "CAPTURED", "LEFT_ON_TABLE"):
        s = Bk.t2[Bk.group == g]
        P(f"  backtest {g}: minutes to +2.05 median {s.median():.0f} · ≤ 1 bar {(s < 1).mean() * 100:.0f} % · ≤ 5 {(s < 5).mean() * 100:.0f} % of {len(s)}")


if __name__ == "__main__":
    main()
