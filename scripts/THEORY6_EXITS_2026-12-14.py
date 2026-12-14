#!/usr/bin/env python3
"""THEORY6 ① + ⑤ — thesis-invalidation exits for DIST and EXH, run EXACTLY as pre-registered in
reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md (§1 common rules, §2 ① / ⑤). Operator 12-14: "can we re study the exit in DIST and in EXH
please! the gave up was massive!". Research only — no bot / config change.

Variants (frozen):  DIST  R-OPEN     a closed 15m close > the signal candle's OPEN            → exit at that close (taker + slip)
                          R-MID      a closed 15m close > (O + C) / 2 of the signal candle
                          R-OPEN-1H  R-OPEN, no exit on the first 4 bars after the signal bar (first eligible close = signal close + 75 min)
                    EXH   H-HIGH     a closed 15m close > the signal bar's HIGH
                          H-RSI      15m RSI(14) (Wilder, services/exhaustion.rsi) closes back > 70
                          H-HIGH-1H  H-HIGH, no exit on the first 4 bars after the signal bar
Benchmarks: DIST Exit B (TP min(20×ATR, 10) maker / stop min(1.5×ATR, 6) / 24 h) · EXH today (TP min(20×ATR, 7) / SL min(1.5×ATR, 6) / 24 h).
Signal bar = the 15m bar whose close fired the signal (real fills: the 15m bar closing at floor(fill, 15 min) — every DIST / EXH fill opens
10–81 s after a 15m close; backtest: the bar closing at entry_ms, every entry_ms is on a 15m boundary). Futures data only.
Within a bar: stop (high) → TP (low) → the 15m-close check (the close is the bar's last print).

Stages:  batch   — B30 real fills (DIST 25 / EXH 66; kept = today_stack blk empty): fapi 1m (scout cache), fapi 15m, fapi fundingRate
         btdist  — 1,493 DIST backtest fills on 1m + 5m (the DL 752 walker, verified = its bt_fills V0 exactly)
         btexh   — 1,672 EXH backtest fills on 1m + 5m (the B29 walker, verified = bt_tp_state w7)
         report  — reports/THEORY6_EXITS_2026-12-14.md
Usage: venv/bin/python -I scripts/THEORY6_EXITS_2026-12-14.py batch|btdist|btexh|report|all
Binance: ≤ 1,000 used weight/min (header read), stop on 418 / 429."""
import importlib
import importlib.util
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for _p in (HERE, R):
    _p in sys.path or sys.path.insert(0, _p)
OUT = os.path.join(R, "reports", "THEORY6_EXITS_2026-12-14_data"); os.makedirs(OUT, exist_ok=True)
K15 = os.path.join(OUT, "k15"); os.makedirs(K15, exist_ok=True)
FUNDJ = os.path.join(OUT, "funding.json")
EXPORT = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-14_11-43-16.csv")
STACK = os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv")
DEP = os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14_data")
MIN, M5, M15, H1, DAY = 60_000, 300_000, 900_000, 3_600_000, 86_400_000
X_SIZE = 0.609
D0, D1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-14")
NB, SEED = 4000, 14
DVARS = ["R-OPEN", "R-MID", "R-OPEN-1H"]
EVARS = ["H-HIGH", "H-RSI", "H-HIGH-1H"]
P = print
_w = {"used": 0, "req": 0}


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


# ------------------------------------------------------------------ Binance (15m klines + fundingRate)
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


def k15_for(pair, sig):
    """fapi 15m klines [sig − 75 h, sig + 24 h 15 min] (400 bars, weight 2), cached. → (t, o, h, l, c) arrays."""
    f = os.path.join(K15, f"{pair}_{sig}.json")
    if not os.path.exists(f):
        js = _get(f"https://fapi.binance.com/fapi/v1/klines?symbol={pair}&interval=15m&startTime={sig - 75 * H1}&limit=400")
        with open(f, "w") as fh:
            json.dump(js, fh)
    js = json.load(open(f))
    a = np.array([[float(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4])] for q in js])
    return a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3], a[:, 4]


def rsi_series(c):
    from services.exhaustion import rsi
    return np.array([np.nan if v is None else v for v in rsi(list(map(float, c)), 14)])


# ------------------------------------------------------------------ cohort
def cohort():
    a = pd.read_csv(EXPORT, low_memory=False)
    a = a[a.entry_strategy.isin(["DISTRIBUTION_SHORT", "EXHAUSTION_SHORT"]) & (a.status == "CLOSED")].copy()
    a["o"] = pd.to_datetime(a.opened_at, format="ISO8601"); a["c"] = pd.to_datetime(a.closed_at, format="mixed")
    a["te"] = a.o.values.astype("datetime64[ms]").astype(np.int64)
    s = pd.read_csv(STACK, low_memory=False)
    blk = {(p, pd.Timestamp(o).floor("s")) for p, o, b in zip(s.pair, s.o, s.blk) if isinstance(b, str) and b}
    a["kept"] = [(p, o.floor("s")) not in blk for p, o in zip(a.pair, a.o)]
    a["sleeve"] = np.where(a.entry_strategy == "EXHAUSTION_SHORT", "EXH", "DIST")
    a["fund_booked"] = a.funding_fee_usd.fillna(0) / a.notional_value * 100
    return a.sort_values("o").reset_index(drop=True)


# ------------------------------------------------------------------ batch walker (= scout_dist_tp_shadow.walk_x + the 15m-close check)
def walk_xi(bars, E, te, tp, sl, slip, es, inv=None, step=MIN):
    """walk_x convention: bars [open, o, h, l, c] from the minute after the fill minute; stop first (gap books the open), maker TP ≥ THRU
    through; 24 h → open of the first bar opening ≥ te + 24 h (taker). inv = (flag(bar_close_ms, close) → bool, first eligible close ms):
    checked on a bar whose CLOSE is a 15m boundary, after stop / TP → exit at that close (taker). → (why, net %, exit ms)."""
    import scout_dist_tp_shadow as DT
    b = [q for q in bars if int(q[0]) >= int(te) // MIN * MIN + MIN] if step == MIN else list(bars)   # 5m bars come pre-filtered (to5)
    if not b:
        return "UNPRICED", np.nan, None
    s = max(float(slip or 0.0), 0.0); se = s if es is None else max(float(es), 0.0); sx = max(s, DT.EXIT_SLIP_MIN)
    stop, tpl = E * (1 + sl / 100), E * (1 - (tp + DT.THRU) / 100)
    taker = lambda px: float(-(px / E - 1) * 100 - DT.FEE_IN - DT.FEE_TK - se - sx)
    for q in b:
        t0 = int(q[0])
        if t0 >= te + DT.HOLD_H * H1:
            return "TIME", taker(float(q[1])), t0
        if q[2] >= stop:
            return "STOP", taker(max(float(q[1]), stop)), t0
        if q[3] <= tpl:
            return "TP", float(tp - DT.FEE_IN - DT.FEE_MK - se), t0
        tc = t0 + step
        if inv is not None and tc % M15 == 0 and tc >= inv[1] and inv[0](tc, float(q[4])):
            return "INV", taker(float(q[4])), tc
    return "PENDING", np.nan, None


def to5(bars, te):
    """clock 5m bars from the walk's 1m bars (those opening ≥ the minute after the fill)."""
    b = [q for q in bars if int(q[0]) >= int(te) // MIN * MIN + MIN]
    out = []
    for q in b:
        g = int(q[0]) // M5 * M5
        if out and out[-1][0] == g:
            out[-1][2] = max(out[-1][2], q[2]); out[-1][3] = min(out[-1][3], q[3]); out[-1][4] = q[4]
        else:
            out.append([g, q[1], q[2], q[3], q[4]])
    return out                       # the first clock 5m bar holds only post-fill minutes (its open = the first post-fill 1m open)


def stage_batch():
    import scout_dist_tp_shadow as DT
    import scout_long_stop4 as LS
    from types import SimpleNamespace
    from services import exhaustion as EX
    from services import distribution as DI
    TH = SimpleNamespace(**DT._thresholds())
    a = cohort()
    FUND = json.load(open(FUNDJ)) if os.path.exists(FUNDJ) else {}
    dfund = json.load(open(os.path.join(DEP, "funding.json")))
    now = int(pd.Timestamp.now("UTC").value // 10**6); bud = LS.Budget(); rows = []
    for r in a.itertuples():
        exh = r.sleeve == "EXH"
        tp0, sl = (EX.row_levels(r, TH) if exh else DI.row_levels(r, TH))
        slip = DT._f(getattr(r, "entry_exh_model_slip_pct" if exh else "entry_dist_model_slip_pct", None)) or 0.0
        es = EX.entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), DT._f(getattr(r, "entry_depth_walk_pct", None)))
        te, E = int(r.te), float(r.entry_price)
        key = f"{r.pair}_{te}"
        if key in dfund:
            fl = dfund[key]
        else:
            if key not in FUND:
                js = _get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={r.pair}&startTime={te - H1}&endTime={te + 25 * H1}&limit=1000")
                FUND[key] = [(int(j["fundingTime"]), float(j["fundingRate"])) for j in js]
                json.dump(FUND, open(FUNDJ, "w"))
            fl = FUND[key]
        fb = lambda x: sum(rr for ft, rr in fl if te < ft <= x) * 100 if x else 0.0
        bars = DT.fetch_bars(r.pair, te, now, bud)
        sig = te // M15 * M15
        t15, o15, h15, l15, c15 = k15_for(r.pair, sig)
        k = int(np.searchsorted(t15, sig - M15))
        assert t15[k] == sig - M15, (r.pair, te)
        O, Hh, Lo, C = o15[k], h15[k], l15[k], c15[k]
        rs = rsi_series(c15); rmap = dict(zip((t15 + M15).tolist(), rs.tolist()))
        rec = dict(sleeve=r.sleeve, pair=r.pair, opened=r.o, closed=r.c, te=te, kept=r.kept, E=E, tp0=tp0, sl=sl, booked=r.pnl_percentage,
                   reason=r.close_reason, fund_booked=r.fund_booked, sigO=O, sigH=Hh, sigL=Lo, sigC=C, sig_rsi=rs[k], sig_rsi_prev=rs[k - 1],
                   stamp_rsi=getattr(r, "entry_exh_rsi", np.nan), stamp_barret=getattr(r, "entry_dist_bar_ret_pct", np.nan))
        if exh:
            V = {"H-HIGH": ((lambda tc, cc, H=Hh: cc > H), sig + M15), "H-RSI": ((lambda tc, cc: rmap.get(tc, np.nan) > 70), sig + M15),
                 "H-HIGH-1H": ((lambda tc, cc, H=Hh: cc > H), sig + 5 * M15)}
        else:
            V = {"R-OPEN": ((lambda tc, cc, O=O: cc > O), sig + M15), "R-MID": ((lambda tc, cc, m=(O + C) / 2: cc > m), sig + M15),
                 "R-OPEN-1H": ((lambda tc, cc, O=O: cc > O), sig + 5 * M15)}
        b5 = to5(bars, te) if bars else None
        for res, bb, step in (("1m", bars, MIN), ("5m", b5, M5)):
            k0, v0, x0 = walk_xi(bb, E, te, tp0, sl, slip, es, None, step) if bb else ("UNPRICED", np.nan, None)
            rec[f"base_{res}_k"], rec[f"base_{res}_x"], rec[f"base_{res}"] = k0, x0, v0 + fb(x0) if v0 == v0 else np.nan
            if res == "1m":
                w0, vv, _ = DT.walk_x(bars, E, te, tp0, sl, slip, es)
                rec["walkx_same"] = bool((w0 == k0) and abs(vv - v0) < 1e-9)
                rec["par"] = v0 + r.fund_booked
            for v, inv in V.items():
                kk, vv, xx = walk_xi(bb, E, te, tp0, sl, slip, es, inv, step) if bb else ("UNPRICED", np.nan, None)
                rec[f"{v}_{res}_k"], rec[f"{v}_{res}_x"], rec[f"{v}_{res}"] = kk, xx, vv + fb(xx) if vv == vv else np.nan
        rows.append(rec)
        P(f"  {r.sleeve} {r.pair} {r.o:%m-%d %H:%M} booked {r.pnl_percentage:+.2f} · base {rec['base_1m_k']} {rec['base_1m']:+.2f} · "
          + " · ".join(f"{v} {rec[f'{v}_1m_k']} {rec[f'{v}_1m']:+.2f}" for v in V), flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "batch_fills.csv"), index=False)
    P("fapi requests", _w["req"])
    return df


# ------------------------------------------------------------------ DIST backtest (the DL 752 walker + the 15m-close check)
def walk_dist(t, o, h, l, c, E, te, prm, tick, step, inv=None):
    """= DIST_EXIT_PARITY walk() (V0 params) + after stop / TP on a bar whose close is a 15m boundary: close > level → INV at that close."""
    end = te + prm["hold"] * H1
    own = E * (1 + prm["sl"] / 100); tpl = E * (1 - prm["tp"] / 100)
    last = None
    for i in range(len(t)):
        if t[i] >= end:
            break
        if h[i] >= own:
            return "STOP", -(max(o[i], own) / E - 1) * 100, int(t[i])
        if l[i] <= tpl - tick:
            return "TP", prm["tp"], int(t[i])
        tc = int(t[i]) + step
        if inv is not None and tc % M15 == 0 and tc >= inv[1] and c[i] > inv[0]:
            return "INV", -(c[i] / E - 1) * 100, tc
        last = i
    if last is None:
        return "PENDING", np.nan, None
    return "TIME", -(c[last] / E - 1) * 100, int(min(end, t[last] + max(step, 1)))


def _btd_pair(job):
    pair, sub = job
    import dist_exit_sim as DS
    import nospot_exit_sim as NS
    DEPM = _load("dep", "DIST_EXIT_PARITY_2026-12-14.py")
    last_day = pd.Timestamp("2026-11-18").value // 10**6 // DAY
    days = sorted({int(T) // DAY + k for T in sub.entry_ms.values for k in range(-1, 3)})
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
        T = int(r.entry_ms)
        rec = dict(pair=pair, entry_ms=T, net_bt=r.net_bt, tp0=r.tp0, sl0=r.sl0, V0_1m_ref=r.V0_1m, V0_5m_ref=r.V0_5m)
        # signal candle (bar closing at T) from the 5m backtest source (= the 15m bar: 3 × 5m), cross-checked on 1m where cached
        sigO = sigC = np.nan
        if five is not None:
            ft5 = five[0]; a = int(np.searchsorted(ft5, T - M15))
            if a + 2 < len(ft5) and ft5[a] == T - M15 and ft5[a + 2] == T - M5:
                sigO, sigC = float(five[1][a]), float(five[4][a + 2])
        if one is not None and sigO != sigO:
            t1 = one[0]; a = int(np.searchsorted(t1, T - M15)); b = int(np.searchsorted(t1, T))
            if b > a and t1[a] == T - M15 and t1[b - 1] == T - MIN:
                sigO, sigC = float(one[1][a]), float(one[4][b - 1])
        rec.update(sigO=sigO, sigC=sigC)
        V = {"R-OPEN": (sigO, T + M15), "R-MID": ((sigO + sigC) / 2, T + M15), "R-OPEN-1H": (sigO, T + 5 * M15)}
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
            prm = DEPM.vparams("V0", r.tp0, r.sl0)
            for v, inv in [("base", None)] + list(V.items()):
                if inv is not None and inv[0] != inv[0]:
                    rec[f"{v}_{res}"] = np.nan; continue
                k, g, x = walk_dist(tt, oo, hh, ll, cc, E, T, prm, tick, step, inv)
                if k == "TIME" and tt[-1] + step < T + prm["hold"] * H1:
                    k, g = "CENS", np.nan
                f = 0.0
                if g == g:
                    if len(ft):
                        f = (fc[np.searchsorted(ft, x, "right")] - fc[np.searchsorted(ft, T, "right")]) * 100
                    me, mx = (pd.Timestamp(int(y), unit="ms").strftime("%Y-%m") for y in (T, x))
                    if me not in months or mx not in months:
                        f = -(x - T) / (8 * H1) * NS.TB.FUND_MISS
                rec[f"{v}_{res}_k"] = k; rec[f"{v}_{res}_x"] = x
                rec[f"{v}_{res}"] = DEPM.cost(k, g, f, entry_slip=DEPM.SLIP) if g == g else np.nan
        out.append(rec)
    return out


def stage_btdist(procs=4):
    import multiprocessing as mp
    M = pd.read_csv(os.path.join(DEP, "bt_fills.csv.gz"))
    jobs = sorted([(p, g) for p, g in M.groupby("pair")], key=lambda j: -len(j[1]))
    rows = []
    with mp.get_context("fork").Pool(procs) as pool:
        for i, o in enumerate(pool.imap_unordered(_btd_pair, jobs, chunksize=2)):
            rows += o
            if i % 100 == 0:
                P("  btdist", i, len(jobs), flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "bt_dist.csv.gz"), index=False)
    P("btdist rows", len(df), "· V0 1m = DL 752 file within 1e-6:", int(((df.base_1m - df.V0_1m_ref).abs() < 1e-6).sum()),
      "· 5m:", int(((df.base_5m - df.V0_5m_ref).abs() < 1e-6).sum()))
    return df


# ------------------------------------------------------------------ EXH backtest (the B29 walker + the 15m-close check)
QFEE, SFEE = 0.065, 0.19


def walk_exh(tc, o, lo, hi, cl, E, sl, tp, flag):
    """B29 walker (bar-close times tc): stop = first bar with high ≥ E(1 + sl); TP = a bar BEFORE it with low < E(1 − tp) (books tp − 0.065);
    stop −sl − 0.19; else 24 h → (lo + hi) / 2 of the last bar − 0.19. flag[i] = the 15m-close condition on bar i (its close is a boundary,
    eligible, true) → INV at cl[i] − 0.19 when no stop / TP on bar ≤ i first (same-bar priority stop > TP > close). → (kind, net, exit ms)."""
    fav, adv = (E - lo) / E * 100, (hi - E) / E * 100
    s = np.nonzero(adv >= sl)[0]; s = s[0] if len(s) else len(tc)
    h = np.nonzero(fav[:s] > tp)[0]; h = h[0] if len(h) else len(tc)
    j = np.nonzero(flag)[0] if flag is not None else np.array([], int); j = j[0] if len(j) else len(tc)
    if h < s and h <= j:
        return "TP", tp - QFEE, int(tc[h])
    if j < s and j < h:
        return "INV", (E - cl[j]) / E * 100 - SFEE, int(tc[j])
    if s < len(tc):
        return "STOP", -sl - SFEE, int(tc[s])
    return "TIME", (E - (lo[-1] + hi[-1]) / 2) / E * 100 - SFEE, int(tc[-1])


def _bte_one(job):
    C = importlib.import_module("STATE_EXIT_2026-11-21_common")
    out = []
    for r in job:
        T = int(r["entry_ms"]); rec = dict(pair=r["pair"], entry_ms=T, w7=r["w7"], hl=r["hl"], e2=r["e2"])
        a = C.k1m(r["pair"], T - 48 * H1, T + DAY)
        if a is None or not len(a["t"]):
            out.append(rec); continue
        t, o, h, l, c = a["t"], a["o"], a["h"], a["l"], a["c"]
        pre = t < T; post = (t >= T) & (t < T + DAY)
        tp_, ho, lo_, hi_, cl_ = t[post], o[post], l[post], h[post], c[post]
        if not len(tp_) or int(tp_[0]) != T or len(tp_) < 600:
            out.append(rec); continue
        E = float(ho[0]); sl = float(r["sl"]); tpv = min(20 * float(r["atrp"]), 7.0)
        # 15m bars on a continuous grid from the 1m bars (missing 15m bar = flat at the previous close), [T − 48 h, T + 24 h)
        g = t // M15 * M15
        s15 = pd.DataFrame(dict(g=g, h=h, c=c)).groupby("g").agg(h=("h", "max"), c=("c", "last"))
        grid = np.arange(int(g.min()), int(T + DAY), M15, dtype=np.int64)
        s15 = s15.reindex(grid); s15["c"] = s15.c.ffill(); s15["h"] = s15.h.fillna(s15.c)
        c15 = s15.c.values; h15 = s15.h.values
        ks = int(np.searchsorted(grid, T - M15))
        if grid[ks] != T - M15 or not np.isfinite(c15[ks]) or ks < 30:
            out.append(rec); continue
        rs = rsi_series(c15)
        rec.update(sigH=float(h15[ks]), sig_rsi=rs[ks], sig_rsi_prev=rs[ks - 1], warm_bars=ks)
        close15 = dict(zip((grid + M15).tolist(), c15.tolist())); rsi15 = dict(zip((grid + M15).tolist(), rs.tolist()))
        tcl = tp_ + MIN; bnd = (tcl % M15 == 0)
        H = float(h15[ks])
        flags = {"H-HIGH": bnd & (tcl >= T + M15) & (cl_ > H),
                 "H-RSI": bnd & (tcl >= T + M15) & np.array([rsi15.get(int(x), np.nan) > 70 for x in tcl]),
                 "H-HIGH-1H": bnd & (tcl >= T + 5 * M15) & (cl_ > H)}
        # 5m convention: clock 5m bars from the same 1m path
        g5 = (tp_ - T) // M5
        st = np.r_[0, np.nonzero(np.diff(g5))[0] + 1]
        t5c = T + (g5[st] + 1) * M5; lo5 = np.minimum.reduceat(lo_, st); hi5 = np.maximum.reduceat(hi_, st)
        en = np.r_[st[1:], len(tp_)] - 1; cl5 = cl_[en]; o5 = ho[st]
        b5 = (t5c % M15 == 0)
        f5 = {"H-HIGH": b5 & (t5c >= T + M15) & (cl5 > H),
              "H-RSI": b5 & (t5c >= T + M15) & np.array([rsi15.get(int(x), np.nan) > 70 for x in t5c]),
              "H-HIGH-1H": b5 & (t5c >= T + 5 * M15) & (cl5 > H)}
        for res, (tc, oo, ll, hh, cc, fl) in (("1m", (tcl, ho, lo_, hi_, cl_, flags)), ("5m", (t5c, o5, lo5, hi5, cl5, f5))):
            for v, fg in [("base", None)] + list(fl.items()):
                k, n, x = walk_exh(tc, oo, ll, hh, cc, E, sl, tpv, fg)
                rec[f"{v}_{res}_k"], rec[f"{v}_{res}"], rec[f"{v}_{res}_x"] = k, n, x
        out.append(rec)
    return out


def stage_btexh(procs=4):
    import multiprocessing as mp
    G = pd.read_csv(os.path.join(R, "reports", "EXH_E2_GRID_2026-12-12_bt.csv"))           # the 1,672 (24 h of futures 1m before entry)
    Kp = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl"))
    Kp = Kp[~(Kp.btc_fund < 0)].drop_duplicates(["pair", "entry_ms"])
    G = G.merge(Kp[["pair", "entry_ms", "sl", "atrp"]], on=["pair", "entry_ms"], how="left")
    assert G.sl.notna().all()
    G["e2"] = (G.pre3h <= 5.0) & (G.h_hi > 1.0)                                                   # DL 747 round cuts (armed 12-12)
    recs = G[["pair", "entry_ms", "w7", "hl", "sl", "atrp", "e2"]].to_dict("records")
    jobs = [recs[i::procs * 8] for i in range(procs * 8)]
    rows = []
    with mp.get_context("fork").Pool(procs) as pool:
        for i, o in enumerate(pool.imap_unordered(_bte_one, jobs)):
            rows += o; P("  btexh chunk", i, flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "bt_exh.csv.gz"), index=False)
    P("btexh rows", len(df), "priced", int(df.base_1m.notna().sum()), "· base = w7 within 0.005:", int(((df.base_1m - df.w7).abs() < 0.005).sum()))
    return df


# ------------------------------------------------------------------ Route B DESCRIPTIVE supplement (batch fills only; nothing decided here)
def stage_routeb():
    """For every batch fill where a variant FIRED (1m): ① tick confirmation (DIST — the DL 752 aggTrades): the 15m close from ticks (last trade
    before the boundary) vs the kline close, and whether any trade reached the stop before the boundary · ② Route B order flow in the 15 min
    ending at the invalidation close (buy share of taker $, short-liquidation $, ask $ within 0.5 % vs the 5 min before entry), saved
    losers vs cut winners. Coverage stated. No trigger is tested."""
    sys.path.insert(0, os.path.join(HERE, "route_b_signals"))
    import sources as S
    B = pd.read_csv(os.path.join(OUT, "batch_fills.csv"))
    rows = []
    for r in B.itertuples():
        vs = DVARS if r.sleeve == "DIST" else EVARS
        for v in vs:
            if B.loc[r.Index, f"{v}_1m_k"] == "INV":
                rows.append(dict(sleeve=r.sleeve, pair=r.pair, te=int(r.te), kept=r.kept, var=v, x=int(B.loc[r.Index, f"{v}_1m_x"]),
                                 base=r.base_1m, after=B.loc[r.Index, f"{v}_1m"], base_k=r.base_1m_k, E=r.E, sl=r.sl,
                                 lvl=(r.sigO if v in ("R-OPEN", "R-OPEN-1H") else (r.sigO + r.sigC) / 2 if v == "R-MID" else r.sigH if "HIGH" in v else np.nan)))
    F = pd.DataFrame(rows)
    if not len(F):
        P("no fired fills"); return
    F["cls"] = np.where((F.base < 0) & (F.after > F.base), "saved loser", np.where((F.base > 0) & (F.after < F.base), "cut winner", "other"))
    # ① ticks (DIST only — aggTrades on disk from DL 752)
    tc, stop_before = [], []
    for r in F.itertuples():
        f = os.path.join(DEP, "ticks", f"{r.pair}_{r.te}.npz")
        if r.sleeve != "DIST" or not os.path.exists(f):
            tc.append(np.nan); stop_before.append(np.nan); continue
        z = np.load(f); T, p = z["T"], z["p"]
        m = (T >= r.te) & (T < r.x)
        tc.append(float(p[T < r.x][-1]) if (T < r.x).any() else np.nan)
        stop_before.append(bool((p[m] >= r.E * (1 + r.sl / 100)).any()))
    F["tick_close"] = tc; F["tick_stop_before"] = stop_before
    # ② Route B
    hours = sorted({(x - 20 * MIN) // H1 * H1 for x in F.x} | {(x - MIN) // H1 * H1 for x in F.x} | {(t - 6 * MIN) // H1 * H1 for t in F.te}
                   | {t // H1 * H1 for t in F.te})
    listed = set(S.feature_keys()); books, liqs, loaded = [], [], set()
    syms = set(F.pair)
    for h in hours:
        ts = pd.Timestamp(h, unit="ms", tz="UTC"); k = f"features/{ts:%Y-%m-%d}/{ts:%H}.csv.gz"
        if k not in listed:
            continue
        q = S.compact_hour(k); S._HOUR_MEMO.clear()
        if q is None:
            continue
        loaded.add(h)
        bk = q["book"]; books.append(bk[bk.sym.isin(syms)][["sym", "minute", "n_book", "ask_usd_05", "buy_usd", "sell_usd"]])
        lq = q["liq"]; liqs.append(lq[lq.sym.isin(syms)][["sym", "minute", "liq_short_usd"]])
    book = pd.concat(books, ignore_index=True) if books else pd.DataFrame(columns=["sym", "minute", "ask_usd_05", "buy_usd", "sell_usd"])
    liq = pd.concat(liqs, ignore_index=True) if liqs else pd.DataFrame(columns=["sym", "minute", "liq_short_usd"])
    for x in (book, liq):
        x["minute"] = x.minute.astype("int64")
    out = []
    for r in F.itertuples():
        b = book[book.sym == r.pair]
        w = b[(b.minute >= r.x - 15 * MIN) & (b.minute < r.x)]
        pre = b[(b.minute >= r.te - 5 * MIN) & (b.minute < r.te)]
        hrs_ok = all(h in loaded for h in {(r.x - 15 * MIN) // H1 * H1, (r.x - MIN) // H1 * H1})
        cov = w.minute.nunique() / 15
        lw = liq[(liq.sym == r.pair) & (liq.minute >= r.x - 15 * MIN) & (liq.minute < r.x)]
        bs = w.buy_usd.sum() / (w.buy_usd.sum() + w.sell_usd.sum()) if (w.buy_usd.sum() + w.sell_usd.sum()) > 0 else np.nan
        ar = w.ask_usd_05.median() / pre.ask_usd_05.median() if len(pre) >= 3 and pre.ask_usd_05.median() > 0 and len(w) else np.nan
        out.append(dict(rb_cov=cov if hrs_ok else 0.0, buy_share=bs, liq_short_usd=lw.liq_short_usd.sum() if hrs_ok else np.nan, ask_ratio=ar))
    F = pd.concat([F, pd.DataFrame(out, index=F.index)], axis=1)
    F.to_csv(os.path.join(OUT, "routeb_supplement.csv"), index=False)
    P(F.groupby(["sleeve", "var", "cls"]).agg(n=("pair", "size"), cov=("rb_cov", "mean"), buy=("buy_share", "median"),
                                              liq=("liq_short_usd", "median"), ask=("ask_ratio", "median")).round(3).to_string())


# ------------------------------------------------------------------ report maths
def path_stats(net, xms, d0, d1, size=X_SIZE):
    days = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize(), freq="D")
    s = pd.Series(np.asarray(net, float) * size / 100).groupby(pd.to_datetime(np.asarray(xms, np.int64), unit="ms").normalize()).sum()
    r = s.reindex(days, fill_value=0.0).values
    eq = np.cumprod(np.maximum(1 + r, 1e-9))
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, r.min() * 100


def boot_ci(delta, day, nb=NB, seed=SEED):
    """two-sided 95 % day-cluster bootstrap of the mean Δ per fill (resample entry days with replacement)."""
    d = np.asarray(delta, float); u, inv = np.unique(np.asarray(day), return_inverse=True)
    s, n = np.bincount(inv, d), np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), (nb, len(u)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def wo_best(delta, frac=0.05):
    d = np.sort(np.asarray(delta, float)); cut = int(np.ceil(frac * len(d)))
    return d[:-cut].sum() if cut else d.sum()


def fmt_n(x):
    x = np.asarray(x, float)
    return f"{len(x)} · {100 * (x > 0).mean():.0f} % · {x.mean():+.2f} · {x.sum():+.1f}"


def cmp_block(g, base, var, bx, vx, kcol_b, kcol_v, d0, d1, day):
    """→ dict of every before → after quantity for one variant on one cohort."""
    b, v = g[base].values, g[var].values; dl = v - b
    s0 = path_stats(b, g[bx].values, d0, d1); s1 = path_stats(v, g[vx].values, d0, d1)
    lo, hi = boot_ci(dl, day)
    touched = g[kcol_v].values == "INV"
    stopped = np.isin(g[kcol_b].values, ["STOP"])
    sv = touched & (b < 0) & (dl > 0); ct = touched & (b > 0) & (dl < 0)
    return dict(before=fmt_n(b), after=fmt_n(v), dcr=(s0[0], s1[0]), dd=(s0[1], s1[1]), worst=(s0[2], s1[2]), d=dl.mean(), ci=(lo, hi),
                dsum=dl.sum(), wob=wo_best(dl), fired=int(touched.sum()), saved=(int(sv.sum()), dl[sv].sum()), cut=(int(ct.sum()), dl[ct].sum()),
                other=(int((touched & ~sv & ~ct).sum()), dl[touched & ~sv & ~ct].sum()),
                stop_saved=(int((touched & stopped & (dl > 0)).sum()), dl[touched & stopped & (dl > 0)].sum()),
                stop_deeper=(int((touched & stopped & (dl < 0)).sum()), dl[touched & stopped & (dl < 0)].sum()),
                untouched_max=float(np.abs(dl[~touched]).max()) if (~touched).any() else 0.0, n_untouched=int((~touched).sum()), dl=dl)


def stage_report():
    L = []; A = L.append
    B = pd.read_csv(os.path.join(OUT, "batch_fills.csv"), parse_dates=["opened", "closed"])
    TD = pd.read_csv(os.path.join(OUT, "bt_dist.csv.gz"))
    TE = pd.read_csv(os.path.join(OUT, "bt_exh.csv.gz"))
    A("# THEORY6 ① + ⑤ — thesis-invalidation exits for DIST and EXH (2026-12-14, research only, no bot / config change)\n")
    A("**Question (operator 12-14):** \"can we re study the exit in DIST and in EXH please! the gave up was massive!\" — B30 give-back losers "
      "DIST 11 · −$2,801, EXH 24 · −$6,006 as traded. Theory (pre-registered, `reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md` §2 ① / ⑤, "
      "committed before any outcome): exit when a CLOSED 15m bar says the trade's thesis is broken, instead of waiting for the price stop. "
      "Script `scripts/THEORY6_EXITS_2026-12-14.py`; per-fill rows `reports/THEORY6_EXITS_2026-12-14_data/` (batch_fills.csv, bt_dist.csv.gz, bt_exh.csv.gz).\n")
    A("**Prior-study check (DL 623):** PREREG §0 — DIST exits by price distance / timer / trail / BE / order flow (DL 721–733, 746, 752) and EXH lower "
      "TP / lock / BE (726, 732) are refuted; none keyed the exit to the signal candle or to RSI re-asserting. New here: the three DIST and three EXH "
      "thesis exits, nothing else.\n")
    A("## Method\n")
    A("- **Variants (frozen):** DIST — **R-OPEN** a 15m close > the signal candle's open · **R-MID** a 15m close > (O + C) / 2 · **R-OPEN-1H** R-OPEN "
      "with no exit on the first 4 bars after the signal bar. EXH — **H-HIGH** a 15m close > the signal bar's high · **H-RSI** 15m RSI(14) closes "
      "back > 70 · **H-HIGH-1H** H-HIGH with no exit on the first 4 bars. Exit at that 15m close, taker + slip. Benchmarks: DIST Exit B (TP min(20 × ATR, 10) "
      "maker / stop min(1.5 × ATR, 6) / 24 h), EXH today (TP min(20 × ATR, 7) / SL min(1.5 × ATR, 6) / 24 h); TP / stop / 24 h unchanged in every variant.")
    A("- **Signal bar:** the 15m bar whose close fired the signal. Real fills: the bar closing at floor(fill time, 15 min) (every DIST fill opens 10–81 s, "
      "every EXH fill 11–69 s after a 15m close); its O / H / L / C from fapi 15m klines. Backtest: the bar closing at entry_ms (all on 15m boundaries) — "
      "DIST from the backtest's 5m source (3 × 5m), EXH from its 1m path. \"First 4 bars\" = the 15m closes at +15 … +60 min after the signal close; "
      "first eligible close +75 min.")
    A("- **Within a bar:** stop (high) → TP (low) → the 15m-close check (the close is the bar's last print). A 15m close is read on the 1m (or 5m) bar "
      "whose close is a 15m boundary. RSI = services/exhaustion.rsi (Wilder, d prepended 0, EWM α 1/14) on 15m closes — real fills: fapi 15m "
      "klines from signal − 75 h (≈ 300 warm-up bars); backtest: 15m bars built from the futures 1m cache from entry − 48 h (≈ 190 warm-up bars; "
      "(13/14)^190 ≈ 10⁻⁶ seed weight), missing 15m bars flat at the previous close.")
    A("- **Walkers (re-used, each reproduced exactly before any variant):** real fills — `scout_dist_tp_shadow.walk_x` (1m from the minute after "
      "the fill, real fill price, own stop first, maker TP ≥ 0.05 % through, 24 h, fill's modelled slip ≥ 0.10 on a taker exit, entry leg per DL 584) "
      "+ fapi fundingRate between fill and exit. DIST backtest — the DL 752 walker (bar open + 0.10 entry slip, fees 0.05 / maker 0.02 / taker 0.05 + 0.10, "
      "its funding source). EXH backtest — the B29 walker behind `bt_tp_state.w7` (TP books tp − 0.065, stop / time / invalidation −0.19, no funding — "
      "as w7). 5m convention = the same walker on clock 5m bars.")
    A("- **Cohorts:** A = B30 real fills 11-18 → 12-14 (**IN-SAMPLE**: the give-back that motivated the study came from them), today's stack kept "
      "(B30_TODAY_STACK blk empty: DIST 21, EXH 53) and ALL as traded (25 / 66). B = backtest (decides): DIST 1,493 kept (2023-07 → 2026-11-18), "
      "EXH 1,672 (today's exit + filters − CROWDED, full 24 h of 1m before entry; 2024 → 2026-11). One size X = 0.609, r_d = Σ net × X / 100 on "
      "the UTC exit day, every calendar day. CI = two-sided 95 % day-cluster bootstrap (4,000, seed 14). Saved = a loser the exit closed at a "
      "smaller loss; cut = a winner the exit closed for less; 'live-stopped' = the benchmark exit is the stop.\n")

    # ---------------- validation
    A("## Validation / parity\n")
    A("| check | result |\n|---|---|")
    for s in ("DIST", "EXH"):
        g = B[B.sleeve == s]
        for lab, m in (("ALL", np.ones(len(g), bool)), ("KEPT", g.kept.values)):
            d = (g.par - g.booked).abs()[m]
            same = (g.base_1m_k.map({"TP": "TP", "STOP": "STOP", "TIME": "TIME"}).values[m] ==
                    np.where(g.reason.str.contains("TP"), "TP", np.where(g.reason.str.contains("STOP"), "STOP", "TIME"))[m])
            A(f"| {s} {lab} {int(m.sum())}: today-walk (1m) vs booked | median |Δ| {d.median():.2f} · max {d.max():.2f} · ≤ 0.5 on {int((d <= 0.5).sum())} / {int(m.sum())} · same outcome {int(same.sum())} / {int(m.sum())} |")
        A(f"| {s}: extended walker with no invalidation = `walk_x` | {int(g.walkx_same.sum())} / {len(g)} identical |")
    ex = cohort(); ex = ex[ex.sleeve == "EXH"][["pair", "te", "entry_exh_tp_pct"]]
    ge7 = B[B.sleeve == "EXH"].merge(ex, on=["pair", "te"], how="left")
    t7 = ge7.entry_exh_tp_pct <= 7.0 + 1e-9; d7 = (ge7.par - ge7.booked).abs()[t7]
    A(f"| EXH fills stamped TP ≤ 7 (today's exit era, {int(t7.sum())} of {len(ge7)}): today-walk vs booked | median |Δ| {d7.median():.2f} · max {d7.max():.2f} · "
      f"≤ 0.5 on {int((d7 <= 0.5).sum())} / {int(t7.sum())} — the larger EXH gaps are the {int((~t7).sum())} TP-10 / TP-5-era fills walked at TODAY's TP 7 by design "
      "(booked +9.96 → +6.93; RARE / ENSO reached −7 % then stopped under TP 10) and 3 paper stop fills booked better than the model's stop + slip |")
    gd = B[B.sleeve == "DIST"]
    br = ((gd.sigC / gd.sigO - 1) * 100 - gd.stamp_barret).abs()
    A(f"| DIST signal candle: (C / O − 1) from klines vs the `entry_dist_bar_ret_pct` stamp | median |Δ| {br.median():.3f} pts · max {br.max():.3f} (25 fills) |")
    ge = B[B.sleeve == "EXH"]
    rr = (ge.sig_rsi - ge.stamp_rsi).abs()
    A(f"| EXH signal bar: our RSI(14) vs the `entry_exh_rsi` stamp | median |Δ| {rr.median():.2f} · max {rr.max():.2f} · cross (prev > 70 ≥ now) on {int(((ge.sig_rsi_prev > 70) & (ge.sig_rsi <= 70)).sum())} / {len(ge)} |")
    okd = TD.base_1m.notna()
    A(f"| DIST backtest: base walk = DL 752 V0 | 1m {int(((TD.base_1m - TD.V0_1m_ref).abs() < 1e-6).sum())} / {int(TD.V0_1m_ref.notna().sum())} · "
      f"5m {int(((TD.base_5m - TD.V0_5m_ref).abs() < 1e-6).sum())} / {int(TD.V0_5m_ref.notna().sum())} identical · signal candle read on {int(TD.sigO.notna().sum())} / {len(TD)} |")
    oke = TE.base_1m.notna()
    A(f"| EXH backtest: base walk = `bt_tp_state.w7` | {int(((TE.base_1m - TE.w7).abs() < 0.005).sum())} / {int(oke.sum())} within 0.005 (priced {int(oke.sum())} / {len(TE)}) · "
      f"signal cross (prev > 70 ≥ now) on our RSI {int(((TE.sig_rsi_prev > 70) & (TE.sig_rsi <= 70)).sum())} / {int(TE.sig_rsi.notna().sum())} |")
    A("")

    def section_rows(g, base, vars_, res, d0, d1, xcol=lambda v, r: f"{v}_{r}_x"):
        out = {}
        for v in vars_:
            m = g[f"{v}_{res}"].notna() & g[f"base_{res}"].notna()
            gg = g[m]
            day = pd.to_datetime(gg["_entry_ms"], unit="ms").dt.normalize().values
            out[v] = cmp_block(gg, f"base_{res}", f"{v}_{res}", f"base_{res}_x", f"{v}_{res}_x", f"base_{res}_k", f"{v}_{res}_k", d0, d1, day)
            out[v]["g"] = gg
        return out

    def table(res_d, lab):
        A(f"#### {lab}\n")
        A("| variant | before N · WR · avg · TOTAL % | after N · WR · avg · TOTAL % | Δ / fill (95 % day CI) | Σ Δ · without best 5 % | DCR %/day | max DD % | worst day % | fired · saved (n, Σ) · cut (n, Σ) · other | live-stopped: earlier (n, Σ) · deeper | untouched Δ |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        for v, q in res_d.items():
            A(f"| {v} | {q['before']} | {q['after']} | {q['d']:+.2f} ({q['ci'][0]:+.2f} … {q['ci'][1]:+.2f}) | {q['dsum']:+.1f} · {q['wob']:+.1f} | "
              f"{q['dcr'][0]:+.3f} → {q['dcr'][1]:+.3f} | {q['dd'][0]:.1f} → {q['dd'][1]:.1f} | {q['worst'][0]:.1f} → {q['worst'][1]:.1f} | "
              f"{q['fired']} · {q['saved'][0]}, {q['saved'][1]:+.1f} · {q['cut'][0]}, {q['cut'][1]:+.1f} · {q['other'][0]}, {q['other'][1]:+.1f} | "
              f"{q['stop_saved'][0]}, {q['stop_saved'][1]:+.1f} · {q['stop_deeper'][0]}, {q['stop_deeper'][1]:+.1f} | max {q['untouched_max']:.0e} on {q['n_untouched']} |")
        A("")

    # ---------------- A: batch
    A("## A · Current batch B30 real fills 11-18 → 12-14 (IN-SAMPLE — shown, never decides alone)\n")
    A("1m walk (walk_x convention + funding); 27 calendar days; one size X = 0.609.\n")
    B["_entry_ms"] = B.te
    batch_res = {}
    for s, vars_ in (("DIST", DVARS), ("EXH", EVARS)):
        A(f"### {s}\n")
        for lab, m in (("today's stack KEPT", B.kept), ("ALL as traded", B.kept | True)):
            g = B[(B.sleeve == s) & m]
            rd = section_rows(g, "base", vars_, "1m", D0, D1)
            batch_res[(s, lab)] = rd
            table(rd, f"{s} — {lab} ({len(g)} fills), 1m")
        g = B[(B.sleeve == s) & B.kept]
        rd5 = section_rows(g, "base", vars_, "5m", D0, D1)
        A(f"5m convention beside (KEPT): " + " · ".join(f"{v} Δ / fill {rd5[v]['d']:+.2f} (Σ {rd5[v]['dsum']:+.1f}) vs 1m {batch_res[(s, 'today' + chr(39) + 's stack KEPT')][v]['d']:+.2f}" for v in vars_) + "\n")

    # ---------------- B: backtest
    A("## B · Backtest (decides, PREREG §1 exit pass bar)\n")
    HV = {"DIST": [("23-H2", "2023-07-01", "2024-01-01"), ("24-H1", "2024-01-01", "2024-07-01"), ("24-H2", "2024-07-01", "2025-01-01"),
                   ("25-H1", "2025-01-01", "2025-07-01"), ("25-H2", "2025-07-01", "2026-01-01"), ("26-H1", "2026-01-01", "2026-07-01"),
                   ("26-H2", "2026-07-01", "2026-12-01")],
          "EXH": [("24-H1", "2024-01-01", "2024-07-01"), ("24-H2", "2024-07-01", "2025-01-01"), ("25-H1", "2025-01-01", "2025-07-01"),
                  ("25-H2", "2025-07-01", "2026-01-01"), ("26-H1", "2026-01-01", "2026-07-01"), ("26-H2", "2026-07-01", "2026-12-01")]}
    verdict = {}
    for s, T, vars_, need_h in (("DIST", TD, DVARS, 4), ("EXH", TE, EVARS, 4)):
        T = T.copy(); T["_entry_ms"] = T.entry_ms
        d0 = pd.to_datetime(T.entry_ms.min(), unit="ms"); d1 = pd.to_datetime(np.nanmax(T[[c for c in T.columns if c.endswith("_1m_x")]].values), unit="ms")
        A(f"### {s} — {int(T.base_1m.notna().sum())} fills, {d0:%Y-%m-%d} → {d1:%Y-%m-%d}\n")
        r1 = section_rows(T, "base", vars_, "1m", d0, d1)
        table(r1, f"{s} backtest, 1m (decides)")
        r5 = section_rows(T, "base", vars_, "5m", d0, d1)
        table(r5, f"{s} backtest, 5m convention (beside)")
        A(f"#### {s} — per half-year Δ / fill (1m) · N\n")
        A("| variant | " + " | ".join(h for h, _, _ in HV[s]) + " | better |\n|---|" + "---|" * (len(HV[s]) + 1))
        for v in vars_:
            g = r1[v]["g"]; dl = r1[v]["dl"]; ems = g.entry_ms.values; cells = []; nb_ = 0; nh = 0
            for h, a, b in HV[s]:
                mm = (ems >= pd.Timestamp(a).value // 10**6) & (ems < pd.Timestamp(b).value // 10**6)
                if mm.any():
                    nh += 1; nb_ += int(dl[mm].mean() > 0); cells.append(f"{dl[mm].mean():+.2f} · {int(mm.sum())}")
                else:
                    cells.append("—")
            r1[v]["halves"] = (nb_, len(HV[s]))
            A(f"| {v} | " + " | ".join(cells) + f" | {nb_} / {len(HV[s])} |")
        A("")
        if s == "EXH" and "e2" in T.columns:
            A("EXH sensitivity — the 1,672 minus the DL 747 E2 zone (armed 12-12; round cuts run-up ≤ 5 % ∧ high > 1 h): "
              + " · ".join(f"{v} Δ / fill {r1[v]['dl'][~r1[v]['g'].e2.astype(bool).values].mean():+.2f} on {int((~r1[v]['g'].e2.astype(bool)).sum())}" for v in vars_) + "\n")
        for v in vars_:
            q = r1[v]; bq = batch_res[(s, "today's stack KEPT")][v]
            checks = [("Δ / fill > 0, CI above 0", q["d"] > 0 and q["ci"][0] > 0),
                      (f"half-years ≥ {need_h} / {q['halves'][1]}", q["halves"][0] >= need_h),
                      ("Σ Δ without best 5 % > 0", q["wob"] > 0),
                      ("DCR not worse", q["dcr"][1] >= q["dcr"][0]),
                      ("max DD not worse", q["dd"][1] >= q["dd"][0]),
                      ("real fills Δ ≥ 0 (batch, in-sample; fresh = none yet)", bq["dsum"] >= 0)]
            verdict[(s, v)] = checks
    # ---------------- Route B descriptive supplement
    fs = os.path.join(OUT, "routeb_supplement.csv")
    if os.path.exists(fs):
        F = pd.read_csv(fs)
        A("## C · Supplement — tick confirmation + Route B order flow at the invalidation close (B30 batch fills only, DESCRIPTIVE)\n")
        A(f"Operator 12-14 \"use route B if necessary\". Nothing here is tested or decides; no new trigger. Fired (variant × fill) pairs on the batch 1m walk: "
          f"{len(F)} ({F[F.sleeve == 'DIST'].te.nunique()} DIST fills, {F[F.sleeve == 'EXH'].te.nunique()} EXH fills, ALL as traded). Route B (recorder from 11-19) "
          f"covers ≥ 80 % of the 15 minutes before the close on {int((F.rb_cov >= 0.8).sum())} / {len(F)} pairs (the 11-18 / 11-19 fills predate it).\n")
        dd = F[F.sleeve == "DIST"]
        okt = dd.tick_close.notna()
        A(f"- **Ticks (DIST, the DL 752 futures aggTrades):** on {int(okt.sum())} / {len(dd)} DIST fired pairs the last trade before the 15m boundary is above the "
          f"level on {int((dd.tick_close[okt] > dd.lvl[okt]).sum())} / {int(okt.sum())}, and no trade reached the stop before that close on "
          f"{int((dd.tick_stop_before[okt] == False).sum())} / {int(okt.sum())} — the 1m walk's invalidation timing is what real time shows. (EXH ticks exist only for the "
          "first 5 min after entry (B29 cache) — not read.)")
        g = F[F.rb_cov >= 0.8].groupby(["sleeve", "cls"]).agg(n=("pair", "size"), buy=("buy_share", "median"), liq=("liq_short_usd", "median"), ask=("ask_ratio", "median"))
        A("")
        A("| sleeve · class (covered pairs, all variants pooled; a fill fired by 2 variants counts twice) | n | taker buy share, 15 min before the close (median) | short liquidations $ (median) | ask $ ≤ 0.5 % vs pre-entry (median) |")
        A("|---|---|---|---|---|")
        for (sl_, c_), q in g.iterrows():
            A(f"| {sl_} · {c_} | {int(q.n)} | {q.buy:.2f} | {q.liq:,.0f} | {q.ask:.2f} |")
        A("\nReading: the taker buy share at the invalidation close is ≈ 0.48–0.51 in every cell — aggressive buying does not tell the saved losers "
          "from the cut winners. Short liquidations and ask depth differ between cells, but each cell is 2–6 pairs from 1–4 coins (one CYBER fill "
          "is both DIST 'cut winner' pairs) — noise at this N, recorded for the fresh-fill read, not a lead.\n")
    A("## Deviations / blind spots (disclosed)\n")
    A("- EXH backtest carries no funding (as `bt_tp_state.w7`, the reference it reproduces 1,672 / 1,672); DIST backtest and the real fills carry funding. "
      "An earlier exit on a squeezed coin usually SAVES funding, so the EXH variants are, if anything, priced slightly against themselves.")
    A("- RSI warm-up differs from the live 1,500 × 5m read (real fills ≈ 300 × 15m, backtest ≈ 190 × 15m); the stamped signal RSI is reproduced to 0.00 on 66 / 66 "
      "real fills and the cross on 1,671 / 1,672 backtest fills.")
    A("- 'Live-stopped, deeper' is structurally 0 here: the exit fires at a close below the stop (a close above it means the stop already filled), so "
      "live-stopped fills can only exit earlier. The cost of every variant sits in the winners it closes early (the 'cut' column).")
    A("- Fresh fills (opened after the PREREG commit): none yet — the 'real fills Δ ≥ 0' leg is read on the in-sample batch only.")
    A("- The 15m close inside the fill minute is not checked (walks start the minute after the fill) — no fill opens in a 15m bar's last minute (10–81 s after a close).")
    A("- EXH sensitivity with the DL 747 E2 zone removed is shown; the PREREG cohort (1,672) decides.\n")
    A("## Verdict against the PREREG exit pass bar\n")
    A("| sleeve · variant | Δ/fill > 0 & CI > 0 | half-years | Σ Δ w/o best 5 % | DCR | max DD | batch Δ ≥ 0 | verdict |")
    A("|---|---|---|---|---|---|---|---|")
    for (s, v), ch in verdict.items():
        ok = all(c[1] for c in ch)
        A(f"| {s} {v} | " + " | ".join("✅" if c[1] else "❌" for c in ch) + f" | {'PASS (backtest) → OBSERVE candidate pending fresh fills' if ok else 'FAIL'} |")
    A("")
    A("## What it means\n")
    A("- **No thesis-invalidation exit passes — 0 of 6.** Every variant does what the theory says on the losers (the backtest's live-stopped fills it "
      "touches all exit earlier: DIST R-MID saves 273 stops +610 pts, EXH H-RSI 191 stops +441 pts) but closes more than that in winners that "
      "were still going to TP (R-MID cuts 82 winners −858, H-RSI 80 winners −691). A 15m close back above the signal level is not a reliable "
      "'the sellers lost' signal: a large share of DIST / EXH winners make exactly that round trip first and then fall to TP.")
    A("- **The best rows are ≈ 0, not an edge:** EXH H-HIGH-1H +0.01 / fill (CI −0.04 … +0.05, 5 / 6 half-years, but negative without the best "
      "5 %, max DD a hair worse, fires on 0 batch fills); DIST R-OPEN −0.06 (CI crosses 0, 2 / 7). R-MID and H-RSI are worse with the whole CI below 0.")
    A("- **The batch agrees (in-sample):** the rule that fires most (H-RSI) costs EXH −0.56 / fill on the 53 kept (DCR +1.12 → +0.46 %/day); DIST "
      "R-MID saves 5 stops (+8.3) but cuts one +10 winner (−11.5). Most stopped losers never closed a 15m bar back above the signal level before "
      "the stop (kept stops touched by any variant: DIST 5 of 13, EXH 3 of 23) — the stop came inside one 15m bar, which a close-based exit "
      "cannot catch.")
    A("- **Keep Exit B (DIST) and today's EXH exit; no change.** 1m and the 5m convention give the same Δ to ±0.01 (the exits key on 15m closes). "
      "Re-open trigger: a fresh-fill read of the same frozen variants at the next batch review is NOT warranted (backtest fails); re-open only with a new "
      "pre-registered exit idea.\n")
    with open(os.path.join(OUT, "verdict.json"), "w") as fh:
        json.dump({f"{s} {v}": [[c[0], bool(c[1])] for c in ch] for (s, v), ch in verdict.items()}, fh, indent=1)
    md = os.path.join(R, "reports", "THEORY6_EXITS_2026-12-14.md")
    with open(md, "w") as fh:
        fh.write("\n".join(L) + "\n")
    P("\n".join(L))


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    if st in ("batch", "all"):
        stage_batch()
    if st in ("btdist", "all"):
        stage_btdist()
    if st in ("btexh", "all"):
        stage_btexh()
    if st in ("routeb", "all"):
        stage_routeb()
    if st in ("report", "all"):
        stage_report()
