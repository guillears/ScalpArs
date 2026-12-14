#!/usr/bin/env python3
"""DIST_EXIT_PARITY_2026-12-14 — does the DIST backtest model the exit like real time? 11 exit variants walked on the SAME futures data at
three resolutions (ticks · 1m · 5m backtest convention) on the real DIST fills, plus the same variants on the 1,493 backtest fills (1m and 5m).
Operator 12-14. Research only, no bot / config change. PREREG reports/DIST_EXIT_PARITY_2026-12-14_PREREG.md (written before any outcome).

Stages:  data   — futures aggTrades per fill (data.binance.vision daily files; fapi aggTrades for the not-yet-archived tail) + fapi fundingRate
         batch  — booked parity + the 3-resolution walks of every variant (per-fill csv)
         bt     — the 1,493 backtest fills × variants on 1m (DIST_EXIT k1m caches) and 5m (backtest 5m source), backtest cost model
         report — tables → reports/DIST_EXIT_PARITY_2026-12-14.md
Usage: venv/bin/python -I scripts/DIST_EXIT_PARITY_2026-12-14.py data|batch|bt|report|all
Binance: data.binance.vision files (no weight) + fapi (≤ 1,000 used weight/min read from the header, stop on 418 / 429)."""
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for _p in (HERE, R):
    _p in sys.path or sys.path.insert(0, _p)
OUT = os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14_data"); TK = os.path.join(OUT, "ticks")
ZIPS = os.environ.get("DEP_ZIPS", "/private/tmp/claude-501/s/048524435416/scratchpad/zips")
EXPORT = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-14_11-43-16.csv")
STACK = os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv")
MIN, M5, H1, DAY = 60_000, 300_000, 3_600_000, 86_400_000
FEE_IN, FEE_MK, FEE_TK, SLIP = 0.05, 0.02, 0.05, 0.10
X_SIZE = 0.609
D0, D1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-14")
VARIANTS = ["V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10"]
VNAME = {"V0": "today Exit B", "V1": "TP 4", "V2": "TP 5", "V3": "TP 7", "V4": "quick TP +4 % ≤ 5 min", "V5": "BE after +3 %",
         "V6": "trail arm 4 / 2 %", "V7": "time stop 12 h", "V8": "time stop 4 h", "V9": "stop 4 % fixed", "V10": "stop 8 % fixed"}
P = print
_w = {"used": 0, "req": 0}


# ------------------------------------------------------------------ cohort
def cohort():
    a = pd.read_csv(EXPORT, low_memory=False)
    a = a[(a.entry_strategy == "DISTRIBUTION_SHORT") & (a.status == "CLOSED")].copy()
    a["o"] = pd.to_datetime(a.opened_at, format="ISO8601")
    a["te"] = a.o.values.astype("datetime64[ms]").astype(np.int64)
    s = pd.read_csv(STACK, low_memory=False)
    s = s[s.s == "DISTRIBUTION_SHORT"]
    blk = {(p, pd.Timestamp(o).floor("s")) for p, o, b in zip(s.pair, s.o, s.blk) if isinstance(b, str) and b}
    a["kept"] = [(p, o.floor("s")) not in blk for p, o in zip(a.pair, a.o)]
    a["fund_booked"] = a.funding_fee_usd.fillna(0) / a.notional_value * 100
    return a.sort_values("o").reset_index(drop=True)


# ------------------------------------------------------------------ Binance
def _get(url):
    if _w["used"] > 1000:
        P("  weight", _w["used"], "→ sleep 61 s"); time.sleep(61); _w["used"] = 0
    req = urllib.request.Request(url, headers={"User-Agent": "research-client/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            _w["used"] = int(r.headers.get("x-mbx-used-weight-1m") or 0); _w["req"] += 1
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code in (418, 429):
            raise SystemExit(f"Binance {e.code} — stop")
        raise


def _vision_day(pair, day):
    """→ (T ms, price) arrays of one futures daily aggTrades file, or None if not archived yet."""
    ds = pd.Timestamp(day * DAY, unit="ms").strftime("%Y-%m-%d")
    f = os.path.join(ZIPS, f"{pair}-aggTrades-{ds}.zip")
    if not os.path.exists(f):
        url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{pair}/{pair}-aggTrades-{ds}.zip"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client/1.0"}), timeout=300) as r:
                b = r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        with open(f + ".tmp", "wb") as fh:
            fh.write(b)
        os.replace(f + ".tmp", f)
    with zipfile.ZipFile(f) as z:
        nm = z.namelist()[0]
        with z.open(nm) as fh:
            raw = fh.read()
    first = raw[:200].split(b"\n")[0]
    x = pd.read_csv(io.BytesIO(raw), header=0 if first.startswith(b"agg") else None, usecols=[1, 5])
    x.columns = ["p", "T"]
    return x["T"].values.astype(np.int64), x["p"].values.astype(float)


def _fapi_trades(pair, t0, t1):
    """fapi aggTrades by time, 1 h windows (recent hours only)."""
    out = []
    B = "https://fapi.binance.com/fapi/v1/aggTrades?symbol=" + pair
    s = t0
    while s < t1:
        e = min(s + H1 - 1, t1)
        url = B + f"&startTime={s}&endTime={e}&limit=1000"
        while True:
            js = _get(url)
            out += [(int(j["T"]), float(j["p"])) for j in js]
            if len(js) < 1000:
                break
            if int(js[-1]["T"]) >= e:
                break
            url = B + f"&fromId={js[-1]['a'] + 1}&limit=1000"
        s = e + 1
    x = np.array(out) if out else np.zeros((0, 2))
    return x[:, 0].astype(np.int64), x[:, 1].astype(float)


def ticks_for(pair, te, t0=None, t1=None):
    t0 = te // M5 * M5 if t0 is None else t0
    t1 = te + 24 * H1 + 10 * MIN if t1 is None else t1
    f = os.path.join(TK, f"{pair}_{te}.npz")
    if os.path.exists(f):
        z = np.load(f); return z["T"], z["p"], bool(z["complete"])
    Ts, Ps, complete = [], [], True
    for d in range(t0 // DAY, t1 // DAY + 1):
        r = _vision_day(pair, d)
        if r is None:                                   # not archived yet → fapi aggTrades for that day's part of the window
            a, b = max(t0, d * DAY), min(t1, d * DAY + DAY - 1, int(time.time() * 1000) - 60_000)
            if a >= b:
                complete = False; continue
            r = _fapi_trades(pair, a, b)
            complete &= b >= min(t1, d * DAY + DAY - 1)
        T, p = r
        m = (T >= t0) & (T <= t1)
        Ts.append(T[m]); Ps.append(p[m])
    T = np.concatenate(Ts); p = np.concatenate(Ps)
    o = np.argsort(T, kind="stable"); T, p = T[o], p[o]
    np.savez_compressed(f, T=T, p=p, complete=complete)
    return T, p, complete


def funding_for(pair, t0, t1):
    js = _get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={pair}&startTime={t0}&endTime={t1}&limit=1000")
    return [(int(j["fundingTime"]), float(j["fundingRate"])) for j in js]


def stage_data():
    a = cohort(); os.makedirs(TK, exist_ok=True); os.makedirs(ZIPS, exist_ok=True)
    fund = {}
    for r in a.itertuples():
        T, p, ok = ticks_for(r.pair, r.te)
        P(f"  {r.pair} {r.o:%m-%d %H:%M} ticks {len(T):,} complete {ok} weight {_w['used']}", flush=True)
        fund[f"{r.pair}_{r.te}"] = funding_for(r.pair, r.te - H1, r.te + 25 * H1)
    with open(os.path.join(OUT, "funding.json"), "w") as fh:
        json.dump(fund, fh)
    # 1m kline sample check (fapi) — the tick-built bars must equal Binance's own klines
    chk = []
    for r in a.iloc[::5].itertuples():
        js = _get(f"https://fapi.binance.com/fapi/v1/klines?symbol={r.pair}&interval=1m&startTime={r.te // MIN * MIN}&limit=240")
        T, p, _ = ticks_for(r.pair, r.te)
        b = bars(T, p, MIN, r.te // MIN * MIN)
        k = pd.DataFrame([(int(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4])) for q in js], columns=["t", "o", "h", "l", "c"])
        m = k.merge(pd.DataFrame(dict(t=b[0], o=b[1], h=b[2], l=b[3], c=b[4])), on="t", suffixes=("_k", "_b"))
        eq = np.mean([np.allclose(m[f"{c}_k"], m[f"{c}_b"], rtol=1e-9, atol=0) for c in "ohlc"]) if len(m) else np.nan
        chk.append(dict(pair=r.pair, te=r.te, kline_bars=len(k), matched=len(m), all_ohlc_equal=bool(eq == 1.0),
                        max_rel_diff=float(max((abs(m[f"{c}_k"] / m[f"{c}_b"] - 1)).max() for c in "ohlc")) if len(m) else np.nan))
    pd.DataFrame(chk).to_csv(os.path.join(OUT, "kline_check.csv"), index=False)
    P(pd.DataFrame(chk).to_string()); P("fapi requests", _w["req"])


# ------------------------------------------------------------------ bars + walker
def bars(T, p, step, start):
    """OHLC bars of `step` ms from trades, bars with no trade omitted (as Binance klines carry the last price; omitted bars change
    nothing for a level walk). → (t, o, h, l, c)."""
    m = T >= start
    T, p = T[m], p[m]
    g = (T - start) // step
    st = np.r_[0, np.nonzero(np.diff(g))[0] + 1] if len(g) else np.array([], int)
    en = np.r_[st[1:], len(T)] - 1 if len(g) else np.array([], int)
    if not len(st):
        return (np.array([], np.int64),) + (np.array([]),) * 4
    return (start + g[st] * step, p[st], np.maximum.reduceat(p, st), np.minimum.reduceat(p, st), p[en])


def tick_of(*arrs):
    v = np.unique(np.round(np.concatenate([np.asarray(a, float) for a in arrs]), 12))
    d = np.diff(v)
    d = d[d > 0]
    return float(np.min(d)) if len(d) else 0.0


def vparams(v, tp0, sl0):
    """→ dict(tp, sl, hold_h, quick, be_arm, tr_arm, tr_gap) for variant v (tp0 / sl0 = the fill's Exit B levels)."""
    d = dict(tp=tp0, sl=sl0, hold=24.0, quick=None, be=None, tr=None)
    if v == "V1": d["tp"] = min(4.0, tp0)
    if v == "V2": d["tp"] = min(5.0, tp0)
    if v == "V3": d["tp"] = min(7.0, tp0)
    if v == "V4": d["quick"] = (4.0, 5 * MIN)
    if v == "V5": d["be"] = 3.0
    if v == "V6": d["tr"] = (4.0, 2.0)
    if v == "V7": d["hold"] = 12.0
    if v == "V8": d["hold"] = 4.0
    if v == "V9": d["sl"] = 4.0
    if v == "V10": d["sl"] = 8.0
    return d


def walk(t, o, h, l, c, E, te, prm, tick, step):
    """one short, bars (or trades as 1-print bars, step 0). Stop first on the HIGH at max(open, stop) (gap-aware), then TP on the LOW
    ≤ line − tick (maker, books the line); dynamic stop from the best low of EARLIER bars; quick TP active on bars opening < te + window;
    time exit = close of the last bar opening < te + hold. → (kind, gross %, exit ms); kind TP / QTP / STOP / BE / TRAIL / TIME / PENDING."""
    end = te + prm["hold"] * H1
    own = E * (1 + prm["sl"] / 100); tpl = E * (1 - prm["tp"] / 100)
    q = prm["quick"]; qtl = E * (1 - q[0] / 100) if q else None
    best = E; last = None
    for i in range(len(t)):
        if t[i] >= end:
            break
        stop, why = own, "STOP"
        fav = (1 - best / E) * 100
        if prm["be"] is not None and fav >= prm["be"] and E < stop:
            stop, why = E, "BE"
        if prm["tr"] is not None and fav >= prm["tr"][0]:
            ts = best * (1 + prm["tr"][1] / 100)
            if ts < stop:
                stop, why = ts, "TRAIL"
        if h[i] >= stop:
            return why, -(max(o[i], stop) / E - 1) * 100, int(t[i])
        if q and t[i] < te + q[1] and l[i] <= qtl - tick:
            return "QTP", q[0], int(t[i])
        if l[i] <= tpl - tick:
            return "TP", prm["tp"], int(t[i])
        best = min(best, l[i]); last = i
    if last is None:
        return "PENDING", np.nan, None
    return "TIME", -(c[last] / E - 1) * 100, int(min(end, t[last] + max(step, 1)))


def cost(kind, gross, fund=0.0, entry_slip=0.0):
    if kind in ("TP", "QTP"):
        return gross - FEE_IN - FEE_MK - entry_slip + fund
    return gross - FEE_IN - FEE_TK - SLIP - entry_slip + fund


def fund_between(fl, t0, t1):
    return sum(r for ft, r in fl if t0 < ft <= t1) * 100


# ------------------------------------------------------------------ stage batch
def stage_batch():
    import scout_dist_tp_shadow as TDS
    a = cohort()
    with open(os.path.join(OUT, "funding.json")) as fh:
        FUND = json.load(fh)
    rows = []
    for r in a.itertuples():
        T, p, ok = ticks_for(r.pair, r.te)
        fl = FUND.get(f"{r.pair}_{r.te}", [])
        E, tp0, sl0 = float(r.entry_price), float(r.entry_dist_tp_pct), float(r.entry_dist_sl_pct)
        b1c = bars(T, p, MIN, r.te // MIN * MIN); b5c = bars(T, p, M5, r.te // M5 * M5)   # pre-registered: bars CONTAINING the fill
        b1 = bars(T, p, MIN, r.te); b5 = bars(T, p, M5, r.te)                              # main: bars ANCHORED at the fill second
        # (the containing bar holds prints from BEFORE the fill; at the real fill price they stopped 2 kept fills at a 4 % stop that
        #  ticks never stopped — the backtest itself enters at its bar OPEN, so its entry bar is all post-entry = the anchored form)
        tick = tick_of(b1c[1][:2000], b1c[2][:2000], b1c[3][:2000], b1c[4][:2000])
        mt = T >= r.te
        tt, pp = T[mt], p[mt]
        rec = dict(pair=r.pair, opened=r.o, te=r.te, kept=r.kept, E=E, tp0=tp0, sl0=sl0, atr=r.entry_dist_atr_pct, booked=r.pnl_percentage,
                   booked_reason=r.close_reason, closed=r.closed_at, fund_booked=r.fund_booked, n_ticks=len(T), complete=ok, tick=tick)
        # parity: the scout's own walk_x on the tick-built 1m bars (from the minute after the fill, 0.05 % through) → booked model
        bl = [[int(x), y, z, w, u] for x, y, z, w, u in zip(*b1c)]
        w0, v0, x0 = TDS.walk_x(bl, E, r.te, tp0, sl0, 0.0, 0.0)
        rec.update(par_1m_kind=w0, par_1m=(v0 + r.fund_booked) if v0 == v0 else np.nan, par_1m_x=x0)
        for v in VARIANTS:
            prm = vparams(v, tp0, sl0)
            for res, (bt, bo, bh, bl_, bc), step in (("tick", (tt, pp, pp, pp, pp), 0), ("1m", b1, MIN), ("5m", b5, M5),
                                                     ("1mC", b1c, MIN), ("5mC", b5c, M5)):
                k, g, x = walk(bt, bo, bh, bl_, bc, E, r.te, prm, tick, step)
                f = fund_between(fl, r.te, x) if x else 0.0
                rec[f"{v}_{res}_k"] = k; rec[f"{v}_{res}"] = cost(k, g, f) if g == g else np.nan; rec[f"{v}_{res}_x"] = x
                rec[f"{v}_{res}_f"] = f
        # booked-model tick parity: same tick walk of V0, booked funding
        k0 = rec["V0_tick_k"]
        rec["par_tick"] = rec["V0_tick"] - rec["V0_tick_f"] + r.fund_booked
        rows.append(rec)
        P(f"  {r.pair} {r.o:%m-%d %H:%M} booked {r.pnl_percentage:+.2f} {r.close_reason} · tick {k0} {rec['V0_tick']:+.2f} · 1m-scout {w0} "
          f"{rec['par_1m']:+.2f} · 1m {rec['V0_1m_k']} · 5m {rec['V0_5m_k']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "batch_fills.csv"), index=False)
    return df


# ------------------------------------------------------------------ stage bt (1,493 backtest fills)
def _bt_pair(job):
    """one pair's backtest fills × variants on 1m (DIST_EXIT k1m caches, the backtest's 1m source) and 5m (the backtest's 5m source);
    entry = the open of the bar at entry_ms (backtest convention), backtest cost model (0.10 slip / side, real funding, DS formula)."""
    pair, sub = job
    import dist_exit_sim as DS
    import nospot_exit_sim as NS
    last_day = pd.Timestamp("2026-11-18").value // 10**6 // DAY
    days = sorted({int(T) // DAY + k for T in sub.entry_ms.values for k in range(3)})
    one, okd = DS.load1m(pair, days)
    five = NS.TB.load(pair)
    ft, fc, months = NS.TB.funding_for(pair)
    ft = np.asarray(ft, "int64"); fc = np.asarray(fc, float)
    srcs = {}
    if one is not None:
        srcs["1m"] = (one, MIN, NS.tick_of(*one[1:5]))
    if five is not None:
        srcs["5m"] = (five[:5], M5, NS.tick_of(*five[1:5]))
    out = []
    for r in sub.itertuples():
        T = int(r.entry_ms); atr = float(r.atr15_pct)
        tp0, sl0 = min(20 * atr, 10.0), min(1.5 * atr, 6.0)
        rec = dict(pair=pair, entry_ms=T, era=r.era, net_bt=r.net, tp0=tp0, sl0=sl0)
        for res, ((t, o, h, l, c), step, tick) in srcs.items():
            if res == "1m":
                need = {T // DAY, T // DAY + 1}
                if not {d for d in need if d < last_day} <= okd:
                    continue
            a = int(np.searchsorted(t, T))
            if a >= len(t) or t[a] != T:
                continue
            b = int(np.searchsorted(t, T + 25 * H1))
            tt, oo, hh, ll, cc = t[a:b], o[a:b], h[a:b], l[a:b], c[a:b]
            if len(tt) < 2:
                continue
            E = float(oo[0])
            for v in VARIANTS:
                prm = vparams(v, tp0, sl0)
                k, g, x = walk(tt, oo, hh, ll, cc, E, T, prm, tick, step)
                if k == "TIME" and tt[-1] + step < T + prm["hold"] * H1:
                    k, g = "CENS", np.nan
                f = 0.0
                if g == g:
                    if len(ft):
                        f = (fc[np.searchsorted(ft, x, "right")] - fc[np.searchsorted(ft, T, "right")]) * 100
                    me, mx = (pd.Timestamp(int(y), unit="ms").strftime("%Y-%m") for y in (T, x))
                    if me not in months or mx not in months:
                        f = -(x - T) / (8 * H1) * NS.TB.FUND_MISS
                rec[f"{v}_{res}_k"] = k; rec[f"{v}_{res}_x"] = x; rec[f"{v}_{res}_g"] = g
                rec[f"{v}_{res}"] = cost(k, g, f, entry_slip=SLIP) if g == g else np.nan
        out.append(rec)
    return out


def stage_bt(procs=4):
    import multiprocessing as mp
    import nospot_sleeve_lib as NL
    K = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))
    W = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), usecols=["pair", "entry_ms", "atr15_pct", "q5", "net_LIVE",
                                                                                              "LIVE_r", "LIVE_k", "LIVE_f"])
    M = K.merge(W, on=["pair", "entry_ms"], how="left")
    assert M.atr15_pct.notna().all(), "kept fills missing in the trades file"
    M["slip"] = SLIP             # the backtest's net(): 0.10 / side (unified_short_lib.net)
    jobs = [(p, g) for p, g in M.groupby("pair")]
    jobs.sort(key=lambda j: -len(j[1]))
    rows = []
    with mp.get_context("fork").Pool(procs) as pool:
        for i, o in enumerate(pool.imap_unordered(_bt_pair, jobs, chunksize=2)):
            rows += o
            if i % 100 == 0:
                P("  bt", i, len(jobs), flush=True)
    df = pd.DataFrame(rows).merge(M[["pair", "entry_ms", "net_LIVE", "LIVE_r", "LIVE_k", "LIVE_f"]], on=["pair", "entry_ms"], how="left")
    df.to_csv(os.path.join(OUT, "bt_fills.csv.gz"), index=False)
    P("bt rows", len(df))
    return df


# ------------------------------------------------------------------ stage report
def _spear(a, b):
    a, b = pd.Series(a).rank().values, pd.Series(b).rank().values
    return float(np.corrcoef(a, b)[0, 1])


def _dcr(net, xms, d0, d1, size=X_SIZE):
    """one-size daily compound over every calendar day d0..d1 (exit-day booking) → (dcr %/day, max DD %, worst day %)."""
    days = pd.date_range(d0, d1, freq="D")
    s = pd.Series(np.asarray(net, float) * size / 100).groupby(pd.to_datetime(np.asarray(xms, np.int64), unit="ms").normalize()).sum()
    r = s.reindex(days, fill_value=0.0).values
    eq = np.cumprod(np.maximum(1 + r, 1e-9))
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, r.min() * 100


def _boot(delta, day, d0, d1, block=3, nb=4000, seed=7):
    """two-sided 95 % day-block bootstrap of the mean Δ per fill (calendar days d0..d1, blocks of `block` days)."""
    days = pd.date_range(d0, d1, freq="D"); nd = len(days)
    di = np.searchsorted(days.values, pd.DatetimeIndex(pd.to_datetime(np.asarray(day))).normalize().values)
    s = np.bincount(di, weights=delta, minlength=nd); c = np.bincount(di, minlength=nd).astype(float)
    rng = np.random.default_rng(seed); nblk = int(np.ceil(nd / block))
    st = rng.integers(0, nd - block + 1, (nb, nblk))
    idx = (st[:, :, None] + np.arange(block)[None, None, :]).reshape(nb, -1)[:, :nd]
    m = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def _cls(k):
    return {"TP": "TP", "QTP": "TP", "STOP": "STOP", "BE": "STOP", "TRAIL": "STOP"}.get(k, k)


def stage_report():
    B = pd.read_csv(os.path.join(OUT, "batch_fills.csv"), parse_dates=["opened", "closed"])
    T = pd.read_csv(os.path.join(OUT, "bt_fills.csv.gz"))
    KC = pd.read_csv(os.path.join(OUT, "kline_check.csv"))
    L = []; A = L.append
    A("# DIST exit parity — does the backtest model the exit like real time? (2026-12-14, research only, no bot / config change)\n")
    A("**Question (operator 12-14):** \"In DIST I want to see the different exit strategies — I still think the backtest might be wrong and "
      "might not capture the real-time exit the same as the current batch.\" Pre-registration: `reports/DIST_EXIT_PARITY_2026-12-14_PREREG.md` "
      "(written before any variant outcome). Script `scripts/DIST_EXIT_PARITY_2026-12-14.py`; per-fill rows `reports/DIST_EXIT_PARITY_2026-12-14_data/` "
      "(`batch_fills.csv`, `bt_fills.csv.gz`).\n")
    A("**Prior work re-used, not repeated:** DL 726 (B29 parity: the backtest chain re-run on the batch, booked live vs 5m backtest, 12 matched fills "
      "−1.62 vs −1.74 — it never walked each exit variant at each resolution) · `scout_dist_tp_shadow.walk_x` (the booked-parity walk) · "
      "`unified_short_build.exits` / `dist_exit_sim.sim_trade` conventions (re-implemented in one walker and checked against the backtest file exactly) · "
      "verdicts already on file for single variants: TP 4 / 5 (DL 728 / 732: 0 / 7 half-years), quick TP (DL 721), trail (DL 645 / 647), TP by state (DL 730). "
      "NEW here: every variant walked at three resolutions on the same futures trades, and the same variants on the 1,493 backtest fills at 1m and 5m.\n")
    A("## Method\n")
    A("- **Data — one source for all three resolutions:** Binance USDⓈ-M FUTURES aggTrades (data.binance.vision daily files; fapi aggTrades for "
      "12-14 00:00 → 01:40, 44 fapi requests in all, weight header read), from the 5m bar holding each fill to fill + 24 h 10 min; "
      f"{int(B.n_ticks.sum()):,} trades for the 25 fills, every window complete. 1m and 5m bars are BUILT FROM THESE TRADES. Check vs fapi 1m klines "
      f"(5 fills × 240 bars): highs and closes identical; {KC.shape[0]} samples max rel. diff {KC.max_rel_diff.max() * 100:.2f} % (a few bar OPENS "
      "differ — trade order inside one ms — and 1 low of 1,200; immaterial to a level walk). Never spot.")
    A("- **Walk conventions:** ticks = every trade from the fill second, stop when a trade ≥ the stop (exit at that trade), TP when a trade ≤ line − 1 tick "
      "(books the line). 1m / 5m = the BACKTEST convention (`unified_short_build.exits`): stop checked first on the high (exit max(open, stop)), "
      "then TP on the low ≤ line − 1 tick, a bar touching both = STOP; BE / trail stops from the best low of EARLIER bars; time exit = close of "
      "the last bar opening before the hold ends. Bars are ANCHORED at the fill second (bar k = [fill + k·step, fill + (k+1)·step)), exactly as the "
      "backtest's bars start at its entry (the bar open). **Deviation from the pre-registration, disclosed:** the pre-registered bars CONTAINING the "
      "fill hold prints from the seconds BEFORE the fill; walked from the real fill price they stopped 2 kept fills (ROBO, CKB) at the 4 % stop "
      "(V9) on prints before the fill — fills already ~4 % below the 15m close — and stretched V4's 5-minute window to the next whole bar. The "
      "backtest never sees pre-entry prints (it enters at its bar open), so the anchored form is the faithful one; the pre-registered form is shown "
      "as a sensitivity table under ②.")
    A("- **Costs (same for all three):** real fill price, −0.05 entry fee, exit maker 0.02 (TP) or taker 0.05 + 0.10 slip (stop / BE / trail / time), "
      "+ real funding (fapi fundingRate between fill and the variant's exit). Backtest: its own model (bar open + 0.10 entry slip, same fees / exit "
      "slip, its funding source).")
    A("- **Variants:** " + " · ".join(f"{v} {VNAME[v]}" for v in VARIANTS) + ". Exit B = TP min(20 × ATR, 10) / stop min(1.5 × ATR, 6) / 24 h; every "
      "real fill's own TP was 10 %.\n")

    # ---------------- parity
    B = B.copy()
    cms = pd.to_datetime(B.closed).values.astype("datetime64[ms]").astype(np.int64)
    dtx = (B.V0_tick_x - cms) / 1000
    same = (B.V0_tick_k.map(_cls) == np.where(B.booked_reason.str.contains("TP"), "TP", "STOP"))
    same1 = (B.par_1m_kind.map(_cls) == np.where(B.booked_reason.str.contains("TP"), "TP", "STOP"))
    d_t = (B.par_tick - B.booked).abs(); d_1 = (B.par_1m - B.booked).abs()
    A("## ① Validation\n")
    A("| check | result |\n|---|---|")
    A(f"| backtest walker = the backtest file (1,493 kept fills, 5m) | exit kind {int((T.V0_5m_k.map({'TP': 0, 'STOP': 1, 'TIME': 2}) == T.LIVE_k).sum())} / 1,493 · "
      f"gross % within 0.01 on {int(((T.V0_5m_g - T.LIVE_r).abs() <= 0.01).sum())} / 1,493 · net within 0.01 on {int(((T.V0_5m - T.net_bt).abs() <= 0.01).sum())} / 1,493 "
      "(9 differ only in funding: the trades file's funding source / cap) |")
    for nm, ss, dd in (("tick walk (V0) vs booked", same, d_t), ("`walk_x` 1m (scout convention) vs booked", same1, d_1)):
        for lab, m in (("ALL 25", np.ones(len(B), bool)), ("KEPT 21", B.kept.values)):
            A(f"| {nm} — {lab} | same outcome {int(ss[m].sum())} / {int(m.sum())} · |walk − booked| ≤ 0.5 on {int((dd[m] <= 0.5).sum())} / {int(m.sum())} · "
              f"median |diff| {dd[m].median():.2f} · max {dd[m].max():.2f} |")
    A(f"| tick-walk exit time vs booked close | median {dtx.median():+.0f} s · |Δt| ≤ 60 s on {int((dtx.abs() <= 60).sum())} / 25 · max |Δt| {dtx.abs().max():.0f} s |")
    A("")
    A("Every booked outcome is reproduced (7 TP · 18 stops). The level differences are the stop slip: the walk books stop + 0.10 slip + 0.10 fees "
      "(−6.20 at a 6 % stop); paper booked its own polled exit price (−5.97 … −6.26), and EVAA's booked % carries −0.07 funding the walk "
      "prices separately — the largest |diff| (EVAA 0.40, VANA 0.27) are paper stop fills a little better than the model. Parity holds; the "
      "variant numbers below use this walker.\n")

    # ---------------- 3-resolution table
    def res_table(m, lab):
        A(f"### {lab}\n")
        A("| variant | ticks N · WR · avg · Σ | 1m N · WR · avg · Σ | 5m (BT conv.) N · WR · avg · Σ | gap tick − 5m (mean) | gap 1m − 5m | outcome changes tick↔5m · 1m↔5m |")
        A("|---|---|---|---|---|---|---|")
        out = {}
        for v in VARIANTS:
            c = []
            for r_ in ("tick", "1m", "5m"):
                x = B.loc[m, f"{v}_{r_}"]
                c.append(f"{len(x)} · {100 * (x > 0).mean():.0f} % · {x.mean():+.2f} · {x.sum():+.1f}")
            g1 = (B.loc[m, f"{v}_tick"] - B.loc[m, f"{v}_5m"]); g2 = (B.loc[m, f"{v}_1m"] - B.loc[m, f"{v}_5m"])
            ch1 = int((B.loc[m, f"{v}_tick_k"] != B.loc[m, f"{v}_5m_k"]).sum()); ch2 = int((B.loc[m, f"{v}_1m_k"] != B.loc[m, f"{v}_5m_k"]).sum())
            ok = "✅" if abs(g1.mean()) <= 0.30 else "❌"
            A(f"| {v} {VNAME[v]} | {c[0]} | {c[1]} | {c[2]} | {g1.mean():+.2f} {ok} | {g2.mean():+.2f} | {ch1} · {ch2} |")
            out[v] = dict(tick=B.loc[m, f"{v}_tick"].mean(), m1=B.loc[m, f"{v}_1m"].mean(), m5=B.loc[m, f"{v}_5m"].mean(), gap=g1.mean())
        A("")
        return out
    A("## ② The same exits at three resolutions on the same futures trades (real fills)\n")
    A("Pre-registered tolerance: |mean(tick − 5m)| ≤ 0.30 %/fill = FAITHFUL (✅). Outcome change = the exit kind differs (e.g. TP ↔ STOP, TRAIL ↔ STOP).\n")
    o21 = res_table(B.kept.values, "KEPT 21 (decides)")
    o25 = res_table(np.ones(len(B), bool), "ALL 25")
    A("### Sensitivity — the pre-registered bars CONTAINING the fill (KEPT 21)\n")
    A("| variant | tick − 1m (containing) | tick − 5m (containing) | outcome changes tick↔5m |\n|---|---|---|---|")
    m = B.kept.values
    for v in VARIANTS:
        A(f"| {v} {VNAME[v]} | {(B.loc[m, f'{v}_tick'] - B.loc[m, f'{v}_1mC']).mean():+.2f} | {(B.loc[m, f'{v}_tick'] - B.loc[m, f'{v}_5mC']).mean():+.2f} | "
          f"{int((B.loc[m, f'{v}_tick_k'] != B.loc[m, f'{v}_5mC_k']).sum())} |")
    A("")

    def rank_read(o, lab, a_key="tick", b_key="m5"):
        a_ = np.array([o[v][a_key] for v in VARIANTS]); b_ = np.array([o[v][b_key] for v in VARIANTS])
        rho = _spear(a_, b_)
        da, db = a_[1:] - a_[0], b_[1:] - b_[0]
        agree = int((np.sign(np.round(da, 6)) == np.sign(np.round(db, 6))).sum())
        oa = [VARIANTS[i] for i in np.argsort(-a_)]; ob = [VARIANTS[i] for i in np.argsort(-b_)]
        return rho, agree, oa, ob
    A("## ③ Does the 5m backtest convention RANK the exits like ticks?\n")
    A("Pre-registered: Spearman ρ ≥ 0.80 AND the sign of Δ vs V0 agrees on ≥ 9 of 10 variants.\n")
    A("| comparison | Spearman ρ | Δ-vs-V0 sign agreement | order (best → worst) |\n|---|---|---|---|")
    rk = {}
    for lab, o, ak, bk in (("KEPT 21: ticks vs 5m", o21, "tick", "m5"), ("KEPT 21: ticks vs 1m", o21, "tick", "m1"), ("ALL 25: ticks vs 5m", o25, "tick", "m5")):
        rho, ag, oa, ob = rank_read(o, lab, ak, bk); rk[lab] = (rho, ag)
        A(f"| {lab} | {rho:.2f} {'✅' if rho >= 0.8 else '❌'} | {ag} / 10 {'✅' if ag >= 9 else '❌'} | {' > '.join(oa)} vs {' > '.join(ob)} |")
    # backtest 1m vs 5m
    ok = T[[f"{v}_1m" for v in VARIANTS] + [f"{v}_5m" for v in VARIANTS]].notna().all(axis=1)
    TT = T[ok].copy()
    ob = {v: dict(tick=TT[f"{v}_1m"].mean(), m5=TT[f"{v}_5m"].mean()) for v in VARIANTS}
    rho, ag, oa, ob_ = rank_read(ob, "bt")
    A(f"| BACKTEST {len(TT):,} fills: 1m vs 5m | {rho:.2f} {'✅' if rho >= 0.8 else '❌'} | {ag} / 10 {'✅' if ag >= 9 else '❌'} | {' > '.join(oa)} vs {' > '.join(ob_)} |")
    A("")
    A(f"### Backtest {len(TT):,} fills — the same variants on 1m vs 5m (big-N resolution check, backtest cost model)\n")
    A("| variant | 1m WR · avg | 5m WR · avg | gap 1m − 5m (mean) | fills changing outcome |\n|---|---|---|---|---|")
    for v in VARIANTS:
        g = TT[f"{v}_1m"] - TT[f"{v}_5m"]; ch = int((TT[f"{v}_1m_k"] != TT[f"{v}_5m_k"]).sum())
        A(f"| {v} {VNAME[v]} | {100 * (TT[f'{v}_1m'] > 0).mean():.0f} % · {TT[f'{v}_1m'].mean():+.2f} | {100 * (TT[f'{v}_5m'] > 0).mean():.0f} % · "
          f"{TT[f'{v}_5m'].mean():+.2f} | {g.mean():+.2f} {'✅' if abs(g.mean()) <= 0.30 else '❌'} | {ch} ({100 * ch / len(TT):.1f} %) |")
    A(f"\n({len(T) - len(TT)} of {len(T):,} fills lack a full 1m path in the DIST_EXIT caches and are out of this table only.)\n")

    # ---------------- before → after, batch
    A("## ④ Before → after vs today's Exit B (V0)\n")
    A("### Current batch — ticks, KEPT 21 (11-18 → 12-14, 27 calendar days, one size X = 0.609, r_d = Σ net × X / 100 on the exit day)\n")
    A("| variant | Σ % (V0 → var) | avg %/fill | Δ Σ | Δ / fill (95 % day-block CI) | leave-one-out Δ / fill | losers saved · winners cut (Σ Δ) | DCR %/day V0 → var | max DD % V0 → var |")
    A("|---|---|---|---|---|---|---|---|---|")
    K = B[B.kept].copy()
    b0 = K.V0_tick.values
    d0_, dd0, _ = _dcr(b0, K.V0_tick_x.values, D0, D1)
    bres = {}
    for v in VARIANTS[1:]:
        a_ = K[f"{v}_tick"].values; dl = a_ - b0
        lo, hi = _boot(dl, K.opened, D0, D1)
        loo = [np.delete(dl, i).mean() for i in range(len(dl))]
        sv = dl[b0 < 0].sum(); ct = dl[b0 > 0].sum()
        d1_, dd1, _ = _dcr(a_, K[f"{v}_tick_x"].values, D0, D1)
        bres[v] = dl.sum()
        A(f"| {v} {VNAME[v]} | {b0.sum():+.1f} → {a_.sum():+.1f} | {b0.mean():+.2f} → {a_.mean():+.2f} | {dl.sum():+.1f} | {dl.mean():+.2f} ({lo:+.2f} … {hi:+.2f}) | "
          f"{min(loo):+.2f} … {max(loo):+.2f} | {sv:+.1f} · {ct:+.1f} | {d0_:+.2f} → {d1_:+.2f} | {dd0:.1f} → {dd1:.1f} |")
    A("")
    Aall = B.V0_tick.values
    A("ALL 25 (ticks): " + " · ".join(f"{v} Δ Σ {(B[f'{v}_tick'] - Aall).sum():+.1f}" for v in VARIANTS[1:]) + f" (V0 Σ {Aall.sum():+.1f}).\n")

    # ---------------- before → after, backtest
    A("### Backtest — 1,493 kept fills (today's stack), 2023-07 → 2026-11-18, 1m path (pre-registered decider), 5m beside\n")
    A("| variant | 1m avg %/fill V0 → var | Δ / fill 1m | 5m Δ / fill | half-years beating V0 (1m) | DCR %/day V0 → var (1m) | max DD % V0 → var |")
    A("|---|---|---|---|---|---|---|")
    HV = [("23-H2", "2023-07-01", "2024-01-01"), ("24-H1", "2024-01-01", "2024-07-01"), ("24-H2", "2024-07-01", "2025-01-01"),
          ("25-H1", "2025-01-01", "2025-07-01"), ("25-H2", "2025-07-01", "2026-01-01"), ("26-H1", "2026-01-01", "2026-07-01"),
          ("26-H2", "2026-07-01", "2026-11-18")]
    ems = TT.entry_ms.values
    s0, s1 = pd.Timestamp("2023-07-01"), pd.Timestamp("2026-11-18")
    c0, ddb0, _ = _dcr(TT.V0_1m.values, TT.V0_1m_x.values, s0, s1)
    btres = {}
    for v in VARIANTS[1:]:
        dl = TT[f"{v}_1m"].values - TT.V0_1m.values; dl5 = TT[f"{v}_5m"].values - TT.V0_5m.values
        nh = 0
        for _, a, b in HV:
            mm = (ems >= pd.Timestamp(a).value // 10**6) & (ems < pd.Timestamp(b).value // 10**6)
            nh += int(mm.any() and dl[mm].mean() > 0)
        c1, ddb1, _ = _dcr(TT[f"{v}_1m"].values, TT[f"{v}_1m_x"].values, s0, s1)
        btres[v] = (dl.mean(), nh)
        A(f"| {v} {VNAME[v]} | {TT.V0_1m.mean():+.2f} → {TT[f'{v}_1m'].mean():+.2f} | {dl.mean():+.2f} | {dl5.mean():+.2f} | {nh} / 7 | "
          f"{c0:+.3f} → {c1:+.3f} | {ddb0:.1f} → {ddb1:.1f} |")
    A("")
    # ---------------- verdict
    win = [v for v in VARIANTS[1:] if bres[v] > 0 and btres[v][0] > 0 and btres[v][1] >= 5]
    faithful21 = [v for v in VARIANTS if abs(o21[v]["gap"]) <= 0.30]
    A("## ⑤ Verdict\n")
    A(f"- **Level:** {len(faithful21)} of 11 variants within the pre-registered ±0.30 %/fill tick − 5m tolerance on KEPT 21"
      + ("" if len(faithful21) == 11 else f" (outside: {', '.join(v for v in VARIANTS if v not in faithful21)})") + ".")
    r1 = rk["KEPT 21: ticks vs 5m"]
    A(f"- **Ranking:** ticks vs 5m ρ {r1[0]:.2f}, Δ-sign agreement {r1[1]} / 10; backtest 1m vs 5m ρ {rho:.2f}, {ag} / 10.")
    A(f"- **Beats Exit B on BOTH (batch ticks Δ Σ > 0 ∧ backtest 1m Δ > 0 ∧ ≥ 5 / 7 half-years):** {', '.join(win) if win else 'none'}.")
    A("")
    A("**What it means.**")
    A("- **The backtest's exit modelling is faithful for DIST.** On the real fills, the 5m backtest convention lands within 0.02 %/fill of the tick "
      "walk for every fixed-level exit (V0–V3, V7–V10: identical outcomes on every fill). The only places resolution matters are the exits that "
      "react INSIDE a bar — breakeven (V5) and trail (V6): one fill each flips (a +3 % / +4 % move and the round trip back inside one 5m bar), "
      "−0.29 / +0.24 %/fill at N 21, inside the tolerance; on 1,493 backtest fills 1m vs 5m these flip 2.0 % / 2.9 % of fills and move the "
      "average by ≤ 0.04. The ranking of the 11 exits is the same on ticks and on 5m (ρ 0.92, all 10 signs vs Exit B agree), and the same on "
      "1m and 5m over the whole backtest (ρ 0.99).")
    A("- **Live (paper) books the exit the backtest models:** 25 / 25 same outcome, exit time within 2 s, level within 0.5 on every fill (the "
      "difference is the paper stop fill vs the model's +0.10 slip). The batch's weak result (+0.32 %/fill kept vs the backtest's +1.00) is "
      "NOT an exit-modelling gap — the backtest convention gives the batch's own fills +0.33 — it is the period (DL 726 / 750: the backtest "
      "reads these days as badly).")
    A("- **No exit beats Exit B on both.** Four variants are better in the batch (V4 quick TP +0.48, V8 4 h time stop +0.30, V9 4 % stop "
      "+0.12, V1 TP 4 +0.06 %/fill — every CI crosses or touches 0, N 21) and every one of them is worse over the backtest (−0.15 … −0.54 "
      "%/fill, 0–2 of 7 half-years). V4 is the DL 721 rule, built on this batch's first 17 fills (in-sample) and already running as the "
      "DIST_QUICK_TP observe line — its forward read continues there. TP 4 is the DL 728 DIST_TP4_SHADOW line (DL 732: 0 / 7). **Keep Exit B; "
      "no change.** Re-open trigger: the DL 721 / 728 observe lines reaching their frozen reads, or a new exit idea that reacts inside a bar "
      "(the only kind the 5m backtest can mis-price — read it on 1m).")
    with open(os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    P("\n".join(L))


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    if st in ("data", "all"):
        stage_data()
    if st in ("batch", "all"):
        stage_batch()
    if st in ("bt", "all"):
        stage_bt()
    if st in ("report", "all"):
        stage_report()
