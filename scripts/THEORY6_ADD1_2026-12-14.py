#!/usr/bin/env python3
"""THEORY6 Addendum 1 — ⑦ FLATBASE VWAP-reclaim exit · ⑧ PATH ANATOMY (DIST · EXH · FLATBASE) · ⑨ MARKET-SHIFT (BTC) exit — run EXACTLY as
pre-registered in reports/THEORY6_ADDENDUM1_FB_EXIT_PATH_2026-12-14_PREREG.md with the common rules of
reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md §1. Research only — no bot / config change. Futures prices only.

Operator 12-14: "the duration of the trades are TOO long … jumping between profitable and non profitable … more luck than a technical
analysis bot" · "we detect a good signal, but then we might be staying too long in the trade, in the middle market might shift easily".

Cohorts (report order: CURRENT BATCH → master (Flatbase) → backtest, the backtest decides):
  batch   B30 real fills 11-18 → 12-14 (export 2026-12-14_11-43-16): DIST 25 · EXH 66 · FB 19 as traded; today's-stack kept subsets from
          reports/B30_TODAY_STACK_2026-12-14_data/today_stack.csv (blk empty; FB 21 incl. the 3 HH re-admit shadows) — IN-SAMPLE
  master  FB: the DL 723 pin (20) from reports/FLATBASE_REDESIGN_2026-12-12_data (paths.pkl, src master)
  bt      DIST 1,493 (reports/DIST_EXIT_PARITY_2026-12-14_data/bt_fills.csv.gz, Exit B V0 on 1m = DL 752) · EXH 1,672
          (reports/EXH_E2_GRID_2026-12-12_bt.csv, the B29 walker w7) · FB 610 (FLATBASE_REDESIGN paths.pkl, today's walk net0)
Walkers (today's exit reproduced first, parity printed):
  DIST / EXH batch : scout_dist_tp_shadow.walk_x convention (1m, real fill price, own stop first, maker TP ≥ 0.05 % through, 24 h)
  DIST bt          : DIST_EXIT_PARITY walk() V0 + cost() + funding (= bt_fills V0_1m)        EXH bt: the B29 walker (= w7)
  FB (all cohorts) : FLATBASE_REDESIGN walk() on 5m paths with funding (= net0; today's net TP +5 / price stop +10 / 72 h)
⑦ V-1H / V-4H / V-1H-AFTER4H: first closed UTC 1h (4h) bar after the fill whose close > the spike-anchored running VWAP (services/flatbase.py:
   q = v × tp, VWAP = Σ tp·q / Σ q from the spike bar, 5m bars) → exit at that close (taker 0.05 + 0.10 slip + funding to then).
⑨ BTC +1.0 % (+2.0 % sensitivity): first closed UTC 1h bar after the fill with BTC futures close ≥ BTC at the fill × (1 + x) → exit the short at
   that close (taker + 0.10 slip). BTC at the fill = BTC 1m open of the fill's minute (backtest entries: the entry bar's open).
⑧ per fill on the futures 1m path from the fill to today's-exit close (FB backtest / master: 1m caches where present, else not in ⑧).
Stages: batch · btdist · btexh · btfb · report     Usage: venv/bin/python -I scripts/THEORY6_ADD1_2026-12-14.py <stage>|all"""
import glob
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
TAG = "THEORY6_ADD1_2026-12-14"
OUT = os.path.join(R, "reports", TAG + "_data"); os.makedirs(OUT, exist_ok=True)
KC = os.path.join(OUT, "klines"); os.makedirs(KC, exist_ok=True)
EXPORT = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-14_11-43-16.csv")
STACK = os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv")
FBR = os.path.join(R, "reports", "FLATBASE_REDESIGN_2026-12-12_data")
DEP = os.path.join(R, "reports", "DIST_EXIT_PARITY_2026-12-14_data")
MIN, M5, M15, H1, H4, DAY = 60_000, 300_000, 900_000, 3_600_000, 14_400_000, 86_400_000
XS = {"DIST": 0.609375, "EXH": 0.609375, "FB": 0.24375}       # one size = invest × 0.24375 × lev of today (today_stack X column)
NB, SEED = 4000, 14
KS = [("15m", 15 * MIN), ("1h", H1), ("4h", 4 * H1), ("12h", 12 * H1)]
HYST = 0.2
B0, B1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-14")
NOW = int(time.time() * 1000)
P = print
K1DIRS = [os.path.join(R, "reports", d, "k1m") for d in
          ("STATE_EXIT_2026-11-21_data", "FB_THEORY_EXIT_2026-11-21_data", "TP_GRID_2026-11-20_FB_data", "FLATBASE_BASE_TREND_2026-11-26_data",
           "DIST_EXIT_data", "EXH_EXIT_GRID_data", "EXH_EXIT2_data", "NOSPOT_EXIT_data", "ASK_VACUUM_BT_2026-11-30_data", "FAST_TP_2026-11-20_data",
           "TP_GRID_2026-11-20_EXH_data", "DIST_ENTRY_TIMING_data", "B29_EXH_PARITY_2026-12-12_data")]


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(sp)
    argv = list(sys.argv)
    try:
        sp.loader.exec_module(m)
    finally:
        sys.argv[:] = argv
    return m


# ------------------------------------------------------------------ Binance (public fapi, ≤ 1,000 used weight / min, header read)
_W = {"used": 0, "req": 0}


def _get(url):
    if _W["used"] >= 1000:
        time.sleep(61 - time.time() % 60); _W["used"] = 0
    time.sleep(0.12)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=20) as r:
            _W["used"] = int(r.headers.get("X-MBX-USED-WEIGHT-1M") or _W["used"]); _W["req"] += 1
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        if e.code in (418, 429, 403):
            raise SystemExit(f"Binance HTTP {e.code} — stopped")
        return None


def klines(sym, interval, start, limit=1500):
    """fapi klines [open, o, h, l, c, v] CLOSED only, cached when complete."""
    step = {"1m": MIN, "5m": M5, "1h": H1}[interval]
    f = os.path.join(KC, f"{sym}_{interval}_{int(start)}_{limit}.json")
    if os.path.exists(f):
        with open(f) as fh:
            return json.load(fh)
    rows = _get(f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval={interval}&startTime={int(start)}&limit={limit}")
    if rows is None:
        return []
    out = [[int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5])] for x in rows if int(x[0]) + step <= NOW]
    if len(out) == limit:
        with open(f, "w") as fh:
            json.dump(out, fh)
    return out


def klines_range(sym, interval, t0, t1):
    step = {"1m": MIN, "5m": M5, "1h": H1}[interval]
    s = int(t0) // step * step; out = []
    while s < min(t1, NOW):
        pg = klines(sym, interval, s, 1500)
        if not pg:
            break
        out += pg
        if len(pg) < 1500:
            break
        s = pg[-1][0] + step
    a = np.array(out, float) if out else np.zeros((0, 6))
    if len(a):
        _, ix = np.unique(a[:, 0], return_index=True); a = a[ix]
    return a


# ------------------------------------------------------------------ 1m loaders (local caches first)
def k1m_local(pair, t0, t1):
    parts = []
    for d in range(int(t0) // DAY, (int(t1) - 1) // DAY + 1):
        ds = pd.Timestamp(d * DAY, unit="ms").strftime("%Y-%m-%d"); got = None
        for kd in K1DIRS:
            f = os.path.join(kd, pair, ds + ".npz")
            if os.path.exists(f):
                try:
                    z = np.load(f)
                    if "t" in z.files and len(z["t"]):
                        got = np.c_[z["t"].astype(float), z["o"], z["h"], z["l"], z["c"]]; break
                except Exception:
                    pass
            f = os.path.join(kd, pair, ds + ".csv")
            if os.path.exists(f) and os.path.getsize(f) > 20:
                x = pd.read_csv(f)
                if len(x):
                    got = x[["t", "o", "h", "l", "c"]].values.astype(float); break
        if got is None:
            return None
        parts.append(got)
    a = np.concatenate(parts); a[:, 0] = np.where(a[:, 0] > 1e14, a[:, 0] // 1000, a[:, 0])
    _, ix = np.unique(a[:, 0], return_index=True); a = a[ix]
    return a[(a[:, 0] >= t0) & (a[:, 0] < t1)]


_BTC = {}


def btc1m():
    """BTCUSDT futures 1m 2023-06-28 → now: STATE_EXIT cache + fapi for missing days / the tail."""
    if "a" in _BTC:
        return _BTC["a"]
    fp = os.path.join(OUT, "btc1m.npy")
    if os.path.exists(fp) and os.path.getmtime(fp) > NOW / 1000 - 6 * 3600:
        _BTC["a"] = np.load(fp); return _BTC["a"]
    d0 = int(pd.Timestamp("2023-06-25").value // 10**6) // DAY; d1 = NOW // DAY
    parts = []
    for d in range(d0, d1 + 1):
        ds = pd.Timestamp(d * DAY, unit="ms").strftime("%Y-%m-%d")
        f = os.path.join(R, "reports", "STATE_EXIT_2026-11-21_data", "k1m", "BTCUSDT", ds + ".npz")
        if os.path.exists(f) and d < d1 - 25:
            z = np.load(f)
            if len(z["t"]) >= 1430:
                parts.append(np.c_[z["t"].astype(float), z["o"], z["h"], z["l"], z["c"]]); continue
        a = klines_range("BTCUSDT", "1m", d * DAY, (d + 1) * DAY)
        if len(a):
            parts.append(a[:, :5])
    a = np.concatenate(parts); _, ix = np.unique(a[:, 0], return_index=True); a = a[ix]
    np.save(fp, a); _BTC["a"] = a
    P("BTC 1m bars", len(a), pd.Timestamp(int(a[0, 0]), unit="ms"), "→", pd.Timestamp(int(a[-1, 0]), unit="ms"), "· weight req", _W["req"])
    return a


def btc_ref(te):
    a = btc1m(); i = int(np.searchsorted(a[:, 0], int(te) // MIN * MIN))
    return float(a[i, 1]) if i < len(a) and a[i, 0] == int(te) // MIN * MIN else np.nan


def btc_trigger(te, x_end, pct):
    """first UTC hour close H > te (H < x_end) with BTC close(H) ≥ ref × (1 + pct) → H ms or None."""
    a = btc1m(); ref = btc_ref(te)
    if ref != ref:
        return None
    H = (int(te) // H1 + 1) * H1
    while H < x_end:
        j = int(np.searchsorted(a[:, 0], H - MIN))
        if j < len(a) and a[j, 0] == H - MIN and a[j, 4] >= ref * (1 + pct / 100):
            return H
        H += H1
    return None


def btc_hold(te, x):
    a = btc1m(); ref = btc_ref(te)
    i0 = int(np.searchsorted(a[:, 0], int(te) // MIN * MIN)); i1 = int(np.searchsorted(a[:, 0], int(x) // MIN * MIN))
    if ref != ref or i1 <= i0 or i1 >= len(a):
        return np.nan, np.nan
    return (a[i1, 1] / ref - 1) * 100, (a[i0:i1, 2].max() / ref - 1) * 100


# ------------------------------------------------------------------ breadth (share of coins with a positive 24 h return, hourly)
def breadth_series():
    """backtest: FLATBASE_REDESIGN breadth_hourly.pkl (whole cached futures universe, ≥ 50 coins) · batch: today's top-150 USDT perps by 24 h
    quote volume, fapi 1h klines 11-14 → now (same definition: 24 h return > 0). Batch overrides where both exist."""
    fp = os.path.join(OUT, "breadth_top150.pkl")
    if not os.path.exists(fp):
        tk = _get("https://fapi.binance.com/fapi/v1/ticker/24hr")
        info = _get("https://fapi.binance.com/fapi/v1/exchangeInfo")
        ok = {s["symbol"] for s in info["symbols"] if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING"}
        top = [x["symbol"] for x in sorted([x for x in tk if x["symbol"] in ok], key=lambda x: -float(x["quoteVolume"]))][:150]
        t0 = int(pd.Timestamp("2026-11-14").value // 10**6)
        pos = cnt = None
        for s in top:
            a = klines_range(s, "1h", t0, NOW)
            if len(a) < 30:
                continue
            c = pd.Series(a[:, 4], index=(a[:, 0] + H1).astype("int64"))
            r = (c / c.shift(24) - 1).dropna()
            pp = (r > 0).astype(int); oo = pd.Series(1, index=r.index)
            pos = pp if pos is None else pos.add(pp, fill_value=0); cnt = oo if cnt is None else cnt.add(oo, fill_value=0)
        br = ((pos / cnt).where(cnt >= 50) * 100).sort_index()
        pd.to_pickle(dict(br=br, top=top), fp)
    d = pd.read_pickle(fp)
    old = pd.read_pickle(os.path.join(FBR, "breadth_hourly.pkl"))
    return old.sort_index(), d["br"]


_BR = {}


def breadth_at(ms, batch):
    if "x" not in _BR:
        _BR["x"] = breadth_series()
    s = _BR["x"][1] if batch else _BR["x"][0]
    j = int(np.searchsorted(s.index.values, int(ms), "right")) - 1
    return float(s.values[j]) if j >= 0 and int(ms) - int(s.index.values[j]) <= 2 * H1 else np.nan


# ------------------------------------------------------------------ ⑧ path anatomy (one fill)
def anatomy(tt, cc, hh, ll, E, ent_cost, final_net, x_ms, te):
    """tt = 1m bar OPEN ms (post-fill bars with open < exit), closes / highs / lows; P&L % net of entry cost (short). final_net appended."""
    if len(tt) == 0:
        pl = np.array([final_net], float); tcl = np.array([x_ms], float)
    else:
        pl = np.r_[(E - cc) / E * 100 - ent_cost, final_net]; tcl = np.r_[tt + MIN, x_ms]
    st, zc = 0, 0
    for v in pl:
        s = 1 if v > HYST else (-1 if v < -HYST else 0)
        if s and st and s != st:
            zc += 1
        if s:
            st = s
    win = final_net > 0
    fs = 1 if win else -1
    bad = np.nonzero(np.sign(pl) != fs)[0]
    settle = 0.0 if not len(bad) else (tcl[bad[-1]] - te) / MIN
    if len(tt):
        fav = (E - ll) / E * 100 - ent_cost; adv = (E - hh) / E * 100 - ent_cost
        mfe, mae = max(float(fav.max()), final_net), min(float(adv.min()), final_net)
        first = "MFE" if int(np.argmax(fav)) <= int(np.argmin(adv)) else "MAE"
    else:
        mfe = mae = final_net; first = "MFE" if win else "MAE"
    rec = dict(zc=zc, tip=float((pl > 0).mean()), settle_min=settle, dur_h=(x_ms - te) / H1, mfe=mfe, mae=mae, first=first)
    for k, ms in KS:
        if x_ms > te + ms and len(tt):
            j = int(np.searchsorted(tt + MIN, te + ms, "right")) - 1
            rec[f"pl_{k}"] = float(pl[j]) if j >= 0 else np.nan
        else:
            rec[f"pl_{k}"] = np.nan
    return rec


# ------------------------------------------------------------------ batch walkers
def walk_x_trig(bars, E, te, tp, sl, slip, es, trig=None, step=MIN):
    """= scout_dist_tp_shadow.walk_x + an exit at the CLOSE of the bar ending at ms `trig` (after stop / TP of that bar) → (why, net, exit ms)."""
    import scout_dist_tp_shadow as DT
    b = [q for q in bars if int(q[0]) >= int(te) // MIN * MIN + MIN]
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
        if trig is not None and t0 + step == trig:
            return "TRIG", taker(float(q[4])), trig
    return "PENDING", np.nan, None


FB_SLIP, FB_ENTRY, FB_TAKER, FB_MAKER, FB_THRU = 0.10, 0.05, 0.05, 0.02, 0.05


def fb_walk(p, trig=None, tp=5.0, sl=10.0):
    """= FLATBASE_REDESIGN walk() (NTP_PSL: net TP 5 counting funding, price stop 10, 72 h) + an exit at the close of the 5m bar ending at
    ms `trig` (after that bar's stop / TP). → (net, why, exit ms)."""
    t, o, h, l, c, Fj, E = p["t"], p["o"], p["h"], p["l"], p["c"], p["F"], p["E"]
    n = len(t)
    paid = np.maximum(-Fj, 0.0)
    ln = E * (1 + sl / 100.0); tpl = E * (1 - (tp + paid) / 100.0)
    a = h >= ln; b = l <= tpl * (1 - FB_THRU / 100.0)
    ks = int(np.argmax(a)) if a.any() else n
    kt = int(np.argmax(b)) if b.any() else n
    kg = n
    if trig is not None:
        j = int(np.searchsorted(t, int(trig) - M5))
        if j < n and t[j] == int(trig) - M5:
            kg = j
    if ks < n and ks <= kt and ks <= kg:
        Xx = max(ln, o[ks]) * (1 + FB_SLIP / 100); k, why, fe = ks, "STOP", FB_TAKER
    elif kt < n and kt <= kg:
        Xx = tpl[kt]; k, why, fe = kt, "TP", FB_MAKER
    elif kg < n:
        Xx = c[kg] * (1 + FB_SLIP / 100); k, why, fe = kg, "TRIG", FB_TAKER
    else:
        Xx = c[-1] * (1 + FB_SLIP / 100); k, why, fe = n - 1, "TIME", FB_TAKER
    net = (1 - Xx / E) * 100 - FB_ENTRY - fe * Xx / E + Fj[k]
    return net, why, int(t[k]) + M5


def vwap_triggers(t5, h5, l5, c5, v5, spike_ts, te, x_end):
    """⑦ the three frozen VWAP-reclaim triggers on 5m bars [open ms] with base volume v: VWAP = Σ tp·q / Σ q from the spike bar (open =
    spike_ts − 5 min), q = v × tp. Hour close H (> te, < x_end) = close of the 5m bar opening H − 5 min. → dict variant → H or None, + vwap at
    the entry bar (sanity)."""
    a0 = int(spike_ts) - M5
    m = t5 >= a0
    t, h, l, c, v = t5[m], h5[m], l5[m], c5[m], v5[m]
    if not len(t) or int(t[0]) != a0:
        return None
    tp_ = (h + l + c) / 3.0; q = v * tp_
    cq, cpq = np.cumsum(q), np.cumsum(tp_ * q)
    vw = np.where(cq > 0, cpq / np.where(cq > 0, cq, 1), c)
    out = {"V-1H": None, "V-4H": None, "V-1H-AFTER4H": None}
    je = int(np.searchsorted(t, int(te) // M5 * M5 - M5))
    out["vwap_entry"] = float(vw[je]) if je < len(t) else np.nan
    H = (int(te) // H1 + 1) * H1
    while H < x_end and not all(out[k] for k in ("V-1H", "V-4H", "V-1H-AFTER4H")):
        j = int(np.searchsorted(t, H - M5))
        if j >= len(t) or t[j] != H - M5:
            break
        if c[j] > vw[j]:
            if out["V-1H"] is None:
                out["V-1H"] = H
            if out["V-4H"] is None and H % H4 == 0:
                out["V-4H"] = H
            if out["V-1H-AFTER4H"] is None and H >= int(te) + H4:
                out["V-1H-AFTER4H"] = H
        H += H1
    return out


def fb_parity_arrays():
    import oos_real_flatbase_recon as RC
    W = RC.W
    tail = os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "k5m")
    if tail not in W.SRC:
        W.SRC = W.SRC + [tail]
    return W


def fb_5m_vol(pair, a0, x_end, W=None, _cache={}):
    """5m bars [open, h, l, c, v] covering [a0, x_end): the study sources (W.load) first, the fapi tail if they stop short."""
    if pair not in _cache:
        x = (W or fb_parity_arrays()).load(pair)
        _cache.clear(); _cache[pair] = x
    x = _cache[pair]
    if x is not None and int(x[0][0]) <= a0 and int(x[0][-1]) >= x_end - M5:
        m = (x[0] >= a0) & (x[0] < x_end)
        return x[0][m].astype("int64"), x[2][m], x[3][m], x[4][m], x[5][m]
    a = klines_range(pair, "5m", a0, x_end)
    if not len(a):
        return None
    return a[:, 0].astype("int64"), a[:, 2], a[:, 3], a[:, 4], a[:, 5]


# ------------------------------------------------------------------ stage batch
def stage_batch():
    import scout_dist_tp_shadow as DT
    import scout_long_stop4 as LS
    from types import SimpleNamespace
    from services import exhaustion as EX
    from services import distribution as DI
    TH = SimpleNamespace(**DT._thresholds())
    a = pd.read_csv(EXPORT, low_memory=False)
    a = a[(a.status == "CLOSED") & a.entry_strategy.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT", "FLATBASE_SHORT"])].copy()
    a["o"] = pd.to_datetime(a.opened_at); a["c"] = pd.to_datetime(a.closed_at, format="mixed")
    S = pd.read_csv(STACK)
    blk = {(r.pair, str(r.o)[:16]) for r in S.itertuples() if str(r.blk) not in ("", "nan")}
    btc1m()
    rows = []
    bud = LS.Budget()
    for r in a[a.entry_strategy != "FLATBASE_SHORT"].sort_values("o").itertuples():
        exh = r.entry_strategy == "EXHAUSTION_SHORT"
        tp0, sl = (EX.row_levels(r, TH) if exh else DI.row_levels(r, TH))
        slip = DT._f(getattr(r, "entry_exh_model_slip_pct" if exh else "entry_dist_model_slip_pct", None)) or 0.0
        es = EX.entry_leg_slip(slip, getattr(r, "entry_depth_mode", None), DT._f(getattr(r, "entry_depth_walk_pct", None)))
        te = int((r.o - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)); E = float(r.entry_price)
        bars = DT.fetch_bars(r.pair, te, NOW, bud)
        if not bars:
            arr = klines_range(r.pair, "1m", te // MIN * MIN, te + 24 * H1 + 2 * MIN)
            bars = [list(q[:5]) for q in arr]
        w0, v0, x0 = walk_x_trig(bars, E, te, tp0, sl, slip, es)
        wr, vr, _ = DT.walk_x(bars, E, te, tp0, sl, slip, es)
        se = slip if es is None else es
        rec = dict(sleeve="EXH" if exh else "DIST", pair=r.pair, te=te, E=E, booked=r.pnl_percentage, reason=r.close_reason, tp0=tp0, sl=sl,
                   why0=w0, net0=v0, x0=x0, scout_net=vr, kept=(r.pair, str(r.o)[:16]) not in blk)
        if x0 is not None:
            b = np.array([q for q in bars if te // MIN * MIN + MIN <= int(q[0]) < x0], float).reshape(-1, 5)
            rec.update(anatomy(b[:, 0], b[:, 4], b[:, 2], b[:, 3], E, DT.FEE_IN + se, v0, x0 + (MIN if w0 in ("STOP", "TP") else 0), te))
            xx = x0 + (MIN if w0 in ("STOP", "TP") else 0)
            rec["btc_ret"], rec["btc_maxup"] = btc_hold(te, xx)
            rec["br_in"], rec["br_out"] = breadth_at(te, True), breadth_at(xx, True)
            rec["br_in_old"], rec["br_out_old"] = breadth_at(te, False), breadth_at(xx, False)
            for pct in (1.0, 2.0):
                H = btc_trigger(te, xx, pct)
                w, v, x = walk_x_trig(bars, E, te, tp0, sl, slip, es, trig=H) if H else (w0, v0, x0)
                rec[f"B{pct:g}"], rec[f"B{pct:g}_why"], rec[f"B{pct:g}_x"] = v, w, x
        rows.append(rec)
    D = pd.DataFrame(rows)
    P("DIST/EXH batch", D.sleeve.value_counts().to_dict(), "· walker = scout walk_x on", int((D.net0 - D.scout_net).abs().lt(1e-9).sum()), "of", len(D),
      "· |today − booked| median", round(float((D.net0 - D.booked).abs().median()), 3))
    # ---- FLATBASE batch: 20 kept fills in FLATBASE_REDESIGN paths.pkl (src batch) + JOE / PHAROS built here (scout walk_fill sources)
    import scout_fb_net_tp_653 as SF
    BT = SF._imp("fsb", "FUNDING_STUDY_ALL_2026-11-21_bt.py")
    F_ = pd.read_pickle(os.path.join(FBR, "fills.pkl")); PA = pd.read_pickle(os.path.join(FBR, "paths.pkl"))
    fb = a[a.entry_strategy == "FLATBASE_SHORT"].copy()
    fb["te"] = ((fb.o - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)).astype("int64")
    fb["spk"] = (pd.to_datetime(fb.entry_frenzy_spike_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    recon = pd.read_pickle(os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "recon.pkl"))
    W = fb_parity_arrays()
    fbrows = []
    items = []
    for r in fb.itertuples():
        items.append(dict(pair=r.pair, te=int(r.te), E=float(r.entry_price), booked=r.pnl_percentage, reason=r.close_reason, spk=int(r.spk),
                          kept=(r.pair, str(r.o)[:16]) not in blk, real=True, vwap_stamp=r.entry_frenzy_vwap))
    for r in S[(S.s == "FLATBASE_SHORT") & (S.note == "HH re-admit")].itertuples():
        te = int(pd.Timestamp(r.o).value // 10**6)
        cand = recon[(recon.pair == r.pair) & (recon.spike_ts <= te) & (recon.spike_ts >= te - 8 * DAY)].sort_values("spike_ts")
        items.append(dict(pair=r.pair, te=te, E=np.nan, booked=np.nan, reason="HH shadow", spk=int(cand.spike_ts.iloc[-1]) if len(cand) else -1,
                          kept=True, real=False, vwap_stamp=np.nan))
    for it in items:
        key = f"{it['pair']}|{it['te']}"
        if key in PA:
            p = PA[key]
        else:
            b0 = it["te"] // M5 * M5 + (M5 if it["real"] else 0)
            try:
                SF.walk_fill(it["pair"], it["te"], it["E"], now_ms=b0 + 80 * H1)
            except RuntimeError as e:
                P("FB build fail", key, e); continue
            t, o, h, l, c, fs_t, fs_r = SF._PATHS[(it["pair"], b0)]
            i0 = int(np.searchsorted(t, b0)); E = float(it["E"]) if it["real"] else float(o[i0])
            Fj = BT.C.settle_on_bars(t, o, E, it["te"] + 10_000, fs_t, fs_r, 5, markscale=True)
            last = int(np.searchsorted(t, min(it["te"] + 72 * H1, int(t[-1]) + M5), "left"))
            p = dict(t=t[i0:last], o=o[i0:last], h=h[i0:last], l=l[i0:last], c=c[i0:last], F=Fj[i0:last], E=E, full=int(t[-1]) + M5 >= it["te"] + 72 * H1)
        n0, w0, x0 = fb_walk(p)
        rec = dict(sleeve="FB", pair=it["pair"], te=it["te"], E=p["E"], booked=it["booked"], reason=it["reason"], kept=it["kept"], real=it["real"],
                   why0=w0, net0=n0, x0=x0, spk=it["spk"], full=bool(p.get("full", True)))
        fbrows.append((rec, p, it))
    # 1m for ⑧ (fapi, cached), VWAP for ⑦, BTC for ⑨ / item 6
    out = []
    for rec, p, it in fbrows:
        te, x0, E = rec["te"], rec["x0"], rec["E"]
        b = klines_range(rec["pair"], "1m", te // MIN * MIN, x0 + MIN)
        b = b[(b[:, 0] >= te // MIN * MIN + (MIN if it["real"] else 0)) & (b[:, 0] < x0)] if len(b) else np.zeros((0, 6))
        rec.update(anatomy(b[:, 0], b[:, 4], b[:, 2], b[:, 3], E, FB_ENTRY, rec["net0"], x0, te))
        rec["btc_ret"], rec["btc_maxup"] = btc_hold(te, x0)
        rec["br_in"], rec["br_out"] = breadth_at(te, True), breadth_at(x0, True)
        rec["br_in_old"], rec["br_out_old"] = breadth_at(te, False), breadth_at(x0, False)
        for pct in (1.0, 2.0):
            H = btc_trigger(te, x0, pct)
            n, w, x = fb_walk(p, trig=H) if H else (rec["net0"], rec["why0"], x0)
            rec[f"B{pct:g}"], rec[f"B{pct:g}_why"], rec[f"B{pct:g}_x"] = n, w, x
        vv = fb_5m_vol(rec["pair"], rec["spk"] - M5, x0 + M5, W) if rec["spk"] > 0 else None
        trg = vwap_triggers(*vv, rec["spk"], te, x0) if vv is not None else None
        rec["vwap_entry"] = trg["vwap_entry"] if trg else np.nan
        rec["vwap_stamp"] = it["vwap_stamp"]
        if vv is not None and it["vwap_stamp"] == it["vwap_stamp"]:   # the stamp = the VWAP at the S4 bar (4 … 24 h before the confirm fill)
            t5, h5, l5, c5, v5 = vv; m = t5 >= rec["spk"] - M5
            tq = (h5[m] + l5[m] + c5[m]) / 3; qq = v5[m] * tq; vw = np.cumsum(tq * qq) / np.cumsum(qq)
            ds = [vw[int(np.searchsorted(t5[m], te // M5 * M5 - M5 - lag * H1))] / it["vwap_stamp"] * 100 - 100 for lag in range(0, 25, 4)]
            rec["vwap_s4_diff"] = float(min(ds, key=abs))
        for v in ("V-1H", "V-4H", "V-1H-AFTER4H"):
            if trg is None:
                rec[v] = np.nan; continue
            H = trg[v]
            n, w, x = fb_walk(p, trig=H) if H else (rec["net0"], rec["why0"], x0)
            rec[v], rec[v + "_why"], rec[v + "_x"] = n, w, x
        out.append(rec)
    FBD = pd.DataFrame(out)
    D = pd.concat([D, FBD], ignore_index=True)
    D.to_csv(os.path.join(OUT, "batch_fills.csv"), index=False)
    f = FBD
    P("FB batch", len(f), "kept", int(f.kept.sum()), "· |today − booked| (real) median", round(float((f.net0 - f.booked).abs().median()), 3),
      "· vwap rebuilt vs stamp median rel diff %", round(float(((f.vwap_entry / f.vwap_stamp - 1).abs() * 100).median()), 3))
    P(f[["pair", "te", "booked", "net0", "why0", "vwap_entry", "vwap_stamp", "V-1H", "V-4H", "V-1H-AFTER4H", "B1"]].round(3).to_string())


# ------------------------------------------------------------------ stage btdist (DIST_EXIT_PARITY walk V0 = bt_fills V0_1m)
_MODS = {}


def _btd_pair(job):
    pair, sub = job
    import dist_exit_sim as DS
    import nospot_exit_sim as NS
    if "DEPM" not in _MODS:
        _MODS["DEPM"] = _load("dep", "DIST_EXIT_PARITY_2026-12-14.py")
    DEPM = _MODS["DEPM"]
    last_day = pd.Timestamp("2026-11-18").value // 10**6 // DAY
    days = sorted({int(T) // DAY + k for T in sub.entry_ms.values for k in range(-1, 3)})
    one, okd = DS.load1m(pair, days)
    ft, fc, months = NS.TB.funding_for(pair)
    ft = np.asarray(ft, "int64"); fc = np.asarray(fc, float)
    out = []
    if one is None:
        return out
    t, o, h, l, c = one
    tick = NS.tick_of(*one[1:5])

    def fund(T, x):
        f = 0.0
        if len(ft):
            f = (fc[np.searchsorted(ft, x, "right")] - fc[np.searchsorted(ft, T, "right")]) * 100
        me, mx = (pd.Timestamp(int(y), unit="ms").strftime("%Y-%m") for y in (T, x))
        if me not in months or mx not in months:
            f = -(x - T) / (8 * H1) * NS.TB.FUND_MISS
        return f
    for r in sub.itertuples():
        T = int(r.entry_ms)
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
        E = float(oo[0]); prm = DEPM.vparams("V0", r.tp0, r.sl0)
        k, g, x = DEPM.walk(tt, oo, hh, ll, cc, E, T, prm, tick, MIN)
        if k == "TIME" and tt[-1] + MIN < T + prm["hold"] * H1:
            continue
        if g != g:
            continue
        net0 = DEPM.cost(k, g, fund(T, x), entry_slip=DEPM.SLIP)
        xe = int(x) + (MIN if k in ("STOP", "TP", "QTP") else 0)
        rec = dict(sleeve="DIST", pair=pair, te=T, E=E, ref=r.V0_1m, why0=k, net0=net0, x0=xe)
        m = tt < int(x)
        rec.update(anatomy(tt[m], cc[m], hh[m], ll[m], E, DEPM.FEE_IN + DEPM.SLIP, net0, xe, T))
        rec["btc_ret"], rec["btc_maxup"] = btc_hold(T, xe)
        rec["br_in"], rec["br_out"] = breadth_at(T, False), breadth_at(xe, False)
        for pct in (1.0, 2.0):
            H = btc_trigger(T, xe, pct)      # H < xe ⇒ the trigger bar (opening H − 1 min) closes before the base exit bar (stop / TP first on a shared bar)
            if H is not None:
                j = int(np.searchsorted(tt, H - MIN))
                gg = -(cc[j] / E - 1) * 100
                rec[f"B{pct:g}"] = DEPM.cost("TIME", gg, fund(T, H), entry_slip=DEPM.SLIP); rec[f"B{pct:g}_why"] = "TRIG"; rec[f"B{pct:g}_x"] = H
            else:
                rec[f"B{pct:g}"], rec[f"B{pct:g}_why"], rec[f"B{pct:g}_x"] = net0, k, xe
        out.append(rec)
    return out


def stage_btdist(procs=4):
    import multiprocessing as mp
    btc1m(); breadth_series()
    M = pd.read_csv(os.path.join(DEP, "bt_fills.csv.gz"))
    jobs = sorted([(p, g) for p, g in M.groupby("pair")], key=lambda j: -len(j[1]))
    rows = []
    with mp.get_context("fork").Pool(procs) as pool:
        for i, o in enumerate(pool.imap_unordered(_btd_pair, jobs, chunksize=2)):
            rows += o
            if i % 100 == 0:
                P("  btdist", i, len(jobs), flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "bt_dist.csv.gz"), index=False)
    P("btdist", len(df), "of", len(M), "· today = DL 752 V0_1m within 1e-6:", int(((df.net0 - df.ref).abs() < 1e-6).sum()))


# ------------------------------------------------------------------ stage btexh (the B29 walker = w7)
QFEE, SFEE = 0.065, 0.19


def walk_exh(tc, o, lo, hi, cl, E, sl, tp, trig=None):
    """B29 walker (bar CLOSE times tc): stop = first bar high ≥ E(1 + sl) (−sl − 0.19); TP = a bar BEFORE it with low < E(1 − tp) (tp − 0.065);
    trig = an exit at cl of the bar closing at trig (after that bar's stop / TP) at −0.19; else 24 h → mid of the last bar − 0.19."""
    fav, adv = (E - lo) / E * 100, (hi - E) / E * 100
    s = np.nonzero(adv >= sl)[0]; s = s[0] if len(s) else len(tc)
    h = np.nonzero(fav[:s] > tp)[0]; h = h[0] if len(h) else len(tc)
    j = len(tc)
    if trig is not None:
        jj = np.nonzero(tc == trig)[0]; j = jj[0] if len(jj) else len(tc)
    if h < s and h <= j:
        return "TP", tp - QFEE, int(tc[h]), h
    if j < s and j < h:
        return "TRIG", (E - cl[j]) / E * 100 - SFEE, int(tc[j]), j
    if s < len(tc):
        return "STOP", -sl - SFEE, int(tc[s]), s
    return "TIME", (E - (lo[-1] + hi[-1]) / 2) / E * 100 - SFEE, int(tc[-1]), len(tc) - 1


def _bte_one(job):
    C = importlib.import_module("STATE_EXIT_2026-11-21_common")
    out = []
    for r in job:
        T = int(r["entry_ms"])
        a = C.k1m(r["pair"], T, T + DAY)
        if a is None or not len(a["t"]):
            continue
        t, o, h, l, c = a["t"], a["o"], a["h"], a["l"], a["c"]
        if int(t[0]) != T or len(t) < 600:
            continue
        E = float(o[0]); sl = float(r["sl"]); tpv = min(20 * float(r["atrp"]), 7.0); tc = t + MIN
        k, n0, x0, i0 = walk_exh(tc, o, l, h, c, E, sl, tpv)
        rec = dict(sleeve="EXH", pair=r["pair"], te=T, E=E, ref=r["w7"], hl=r["hl"], e2=r["e2"], why0=k, net0=n0, x0=x0)
        rec.update(anatomy(t[:i0], c[:i0], h[:i0], l[:i0], E, QFEE - 0.02, n0, x0, T))
        rec["btc_ret"], rec["btc_maxup"] = btc_hold(T, x0)
        rec["br_in"], rec["br_out"] = breadth_at(T, False), breadth_at(x0, False)
        for pct in (1.0, 2.0):
            H = btc_trigger(T, x0, pct)
            kk, nn, xx, _ = walk_exh(tc, o, l, h, c, E, sl, tpv, trig=H) if H else (k, n0, x0, 0)
            rec[f"B{pct:g}"], rec[f"B{pct:g}_why"], rec[f"B{pct:g}_x"] = nn, kk, xx
        out.append(rec)
    return out


def stage_btexh(procs=4):
    import multiprocessing as mp
    btc1m(); breadth_series()
    G = pd.read_csv(os.path.join(R, "reports", "EXH_E2_GRID_2026-12-12_bt.csv"))
    Kp = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl"))
    Kp = Kp[~(Kp.btc_fund < 0)].drop_duplicates(["pair", "entry_ms"])
    G = G.merge(Kp[["pair", "entry_ms", "sl", "atrp"]], on=["pair", "entry_ms"], how="left")
    G["e2"] = (G.pre3h <= 5.0) & (G.h_hi > 1.0)
    recs = G[["pair", "entry_ms", "w7", "hl", "sl", "atrp", "e2"]].to_dict("records")
    jobs = [recs[i::procs * 8] for i in range(procs * 8)]
    rows = []
    with mp.get_context("fork").Pool(procs) as pool:
        for i, o in enumerate(pool.imap_unordered(_bte_one, jobs)):
            rows += o
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "bt_exh.csv.gz"), index=False)
    P("btexh", len(df), "of", len(G), "· today = w7 within 0.005:", int(((df.net0 - df.ref).abs() < 0.005).sum()))


# ------------------------------------------------------------------ stage btfb (backtest 610 + master 20; 5m paths.pkl; 1m caches for ⑧)
def stage_btfb():
    btc1m(); breadth_series()
    F_ = pd.read_pickle(os.path.join(FBR, "fills.pkl")); PA = pd.read_pickle(os.path.join(FBR, "paths.pkl"))
    G = pd.read_pickle(os.path.join(FBR, "grid.pkl"))[["key", "net0", "why0", "tx0"]].rename(columns={"net0": "ref", "why0": "ref_why0", "tx0": "ref_tx"})
    F_ = F_[F_.src.isin(["bt", "master"])].merge(G, on="key", how="left")
    ext = pd.read_csv(os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "backtest_extended.csv"), usecols=["key", "spike_ts"]).drop_duplicates("key")
    recon = pd.read_pickle(os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "recon.pkl"))
    W = fb_parity_arrays()
    rows = []
    for r in F_.sort_values("pair").itertuples():
        if r.key not in PA:
            continue
        p = PA[r.key]
        te = int(r.te)
        if r.src == "bt":
            spk = int(r.key.split("|")[1])
        else:
            cand = recon[(recon.pair == r.pair) & (recon.spike_ts <= te) & (recon.spike_ts >= te - 8 * DAY)]
            m1 = cand[(cand.cf_entry_t == te) | ((cand.s4_entry_t - te).abs() <= 10 * MIN)]
            cand = m1 if len(m1) else cand.sort_values("spike_ts").tail(1)
            spk = int(cand.spike_ts.iloc[0]) if len(cand) else -1
        n0, w0, x0 = fb_walk(p)
        rec = dict(sleeve="FB", src=r.src, pair=r.pair, te=te, E=p["E"], ref=r.ref, why0=w0, net0=n0, x0=x0, spk=spk, kind=r.kind)
        b0 = int(p["t"][0])
        a1 = k1m_local(r.pair, b0, x0)
        if a1 is not None and len(a1) >= 0.9 * (x0 - b0) / MIN:
            m = a1[:, 0] < x0
            rec.update(anatomy(a1[m, 0], a1[m, 4], a1[m, 2], a1[m, 3], p["E"], FB_ENTRY, n0, x0, te)); rec["path_src"] = "1m"
        else:
            rec["path_src"] = "none"
        rec["btc_ret"], rec["btc_maxup"] = btc_hold(te, x0)
        rec["br_in"], rec["br_out"] = breadth_at(te, False), breadth_at(x0, False)
        for pct in (1.0, 2.0):
            H = btc_trigger(te, x0, pct)
            n, w, x = fb_walk(p, trig=H) if H else (n0, w0, x0)
            rec[f"B{pct:g}"], rec[f"B{pct:g}_why"], rec[f"B{pct:g}_x"] = n, w, x
        vv = fb_5m_vol(r.pair, spk - M5, x0 + M5, W) if spk > 0 else None
        trg = vwap_triggers(*vv, spk, te, x0) if vv is not None else None
        rec["vwap_entry"] = trg["vwap_entry"] if trg else np.nan
        for v in ("V-1H", "V-4H", "V-1H-AFTER4H"):
            if trg is None:
                rec[v] = np.nan; continue
            H = trg[v]
            n, w, x = fb_walk(p, trig=H) if H else (n0, w0, x0)
            rec[v], rec[v + "_why"], rec[v + "_x"] = n, w, x
        rows.append(rec)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "bt_fb.csv.gz"), index=False)
    for s in ("bt", "master"):
        g = df[df.src == s]
        P("btfb", s, len(g), "· today = net0 within 1e-6:", int(((g.net0 - g.ref).abs() < 1e-6).sum()), "· 1m paths", int((g.path_src == "1m").sum()),
          "· VWAP priced", int(g["V-1H"].notna().sum()))


# ------------------------------------------------------------------ report maths
def daily(net, xms, d0, d1, size):
    days = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize(), freq="D")
    s = pd.Series(np.asarray(net, float) * size / 100).groupby(pd.to_datetime(np.asarray(xms, np.int64), unit="ms").normalize()).sum()
    return s.reindex(days, fill_value=0.0)


def path_stats(net, xms, d0, d1, size):
    r = daily(net, xms, d0, d1, size)
    eq = np.cumprod(1 + r.values)
    dcr = (eq[-1] ** (1 / len(r)) - 1) * 100
    dd = float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100)
    return dcr, dd, float(r.min() * 100)


def boot_ci(delta, day, nb=NB, seed=SEED):
    rng = np.random.default_rng(seed)
    d = np.asarray(delta, float); u, inv = np.unique(np.asarray(day), return_inverse=True)
    s, n = np.bincount(inv, d), np.bincount(inv)
    m = []
    for _ in range(nb):
        k = rng.integers(0, len(u), len(u)); m.append(s[k].sum() / n[k].sum())
    return np.percentile(m, [2.5, 97.5])


def wo_best(delta, frac=0.05):
    d = np.sort(np.asarray(delta, float)); k = int(np.ceil(frac * len(d)))
    return float(d[:len(d) - k].sum()) if len(d) > k else np.nan


def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    rk = pd.Series(x).rank(method="average").values
    return (rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def auc_ci(x, y, day, nb=NB, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float); y = np.asarray(y, bool); day = np.asarray(day)
    u = np.unique(day); idx = {d: np.nonzero(day == d)[0] for d in u}
    vals = []
    for _ in range(nb):
        k = rng.integers(0, len(u), len(u)); ii = np.concatenate([idx[u[j]] for j in k])
        a = auc(x[ii], y[ii])
        if a == a:
            vals.append(a)
    return (np.percentile(vals, [2.5, 97.5]) if len(vals) > 50 else (np.nan, np.nan))


def halves(g, base, var):
    hl = pd.to_datetime(g.te, unit="ms")
    h = hl.dt.year.astype(str) + "-H" + np.where(hl.dt.month <= 6, "1", "2")
    d = (g[var] - g[base]).groupby(h.values).mean()
    return int((d > 0).sum()), len(d), d


def compare(g, var, size, d0=None, d1=None, need_halves=None):
    g = g[g.net0.notna() & g[var].notna()]
    if not len(g):
        return None
    d0 = d0 or pd.to_datetime(min(g.x0.min(), g[var + "_x"].min()), unit="ms"); d1 = d1 or pd.to_datetime(max(g.x0.max(), g[var + "_x"].max()), unit="ms")
    dl = (g[var] - g.net0).values
    day = pd.to_datetime(g.te, unit="ms").dt.normalize().values
    b = path_stats(g.net0, g.x0, d0, d1, size); a = path_stats(g[var], g[var + "_x"], d0, d1, size)
    lo, hi = boot_ci(dl, day)
    fired = g[var + "_why"].eq("TRIG").values
    hb, hn, _ = halves(g, "net0", var)
    stop = g.why0.eq("STOP").values
    rec = dict(N=len(g), fired=int(fired.sum()), WR0=(g.net0 > 0).mean() * 100, WR1=(g[var] > 0).mean() * 100, avg0=g.net0.mean(), avg1=g[var].mean(),
               tot0=g.net0.sum(), tot1=g[var].sum(), dcr0=b[0], dcr1=a[0], dd0=b[1], dd1=a[1], wd0=b[2], wd1=a[2], d_avg=dl.mean(), lo=lo, hi=hi,
               halves=f"{hb}/{hn}", hb=hb, hn=hn, wob=wo_best(dl),
               saved=int(((g.net0 < 0).values & (dl > 1e-9)).sum()), saved_sum=dl[(g.net0 < 0).values & (dl > 1e-9)].sum(),
               cut=int(((g.net0 > 0).values & (dl < -1e-9)).sum()), cut_sum=dl[(g.net0 > 0).values & (dl < -1e-9)].sum(),
               deeper=int(((g.net0 < 0).values & (dl < -1e-9)).sum()), deeper_sum=dl[(g.net0 < 0).values & (dl < -1e-9)].sum(),
               st_saved=int((stop & (dl > 1e-9)).sum()), st_saved_sum=dl[stop & (dl > 1e-9)].sum(), st_deeper=int((stop & (dl < -1e-9)).sum()),
               st_deeper_sum=dl[stop & (dl < -1e-9)].sum(), untouched_maxabs=float(np.abs(dl[~fired]).max()) if (~fired).any() else 0.0)
    if need_halves:
        rec["pass_bt"] = bool(rec["d_avg"] > 0 and lo > 0 and hb >= need_halves and rec["wob"] > 0 and a[0] >= b[0] and a[1] >= b[1])
    return rec


def fmt_cmp(name, c):
    if c is None:
        return f"| {name} | — |"
    return (f"| {name} | {c['N']} | {c['fired']} | {c['WR0']:.0f}% → {c['WR1']:.0f}% | {c['avg0']:+.2f} → {c['avg1']:+.2f} | {c['tot0']:+.1f} → {c['tot1']:+.1f} | "
            f"{c['dcr0']:+.3f} → {c['dcr1']:+.3f} | {c['dd0']:.1f} → {c['dd1']:.1f} | {c['wd0']:.1f} → {c['wd1']:.1f} | {c['d_avg']:+.3f} [{c['lo']:+.2f}, {c['hi']:+.2f}] | "
            f"{c['halves']} | {c['wob']:+.1f} | {c['saved']} / {c['saved_sum']:+.1f} | {c['cut']} / {c['cut_sum']:+.1f} | {c['deeper']} / {c['deeper_sum']:+.1f} | "
            f"{c['st_saved']} / {c['st_saved_sum']:+.1f} · {c['st_deeper']} / {c['st_deeper_sum']:+.1f} | {c['untouched_maxabs']:.0e} |")


CMP_HDR = ("| variant | N | fired | WR | avg % | TOTAL % | DCR %/day | max DD % | worst day % | Δ/fill [95 % day CI] | half-yrs better | ΣΔ w/o best 5 % | "
           "saved (n / ΣΔ) | cut winners (n / ΣΔ) | deeper losers (n / ΣΔ) | live-stopped saved · deeper | max |Δ| untouched |\n|" + "---|" * 17)


def anat_table(g):
    rows = []
    for lab, m in (("winners", g.net0 > 0), ("losers", g.net0 <= 0)):
        x = g[m & g.zc.notna()]
        if not len(x):
            continue
        rows.append(f"| {lab} | {len(x)} | {x.zc.median():.0f} ({x.zc.mean():.1f}) | {(x.zc >= 2).mean() * 100:.0f}% | {x.tip.median() * 100:.0f}% | "
                    f"{x.settle_min.median() / 60:.1f} h ({(x.settle_min / (x.dur_h * 60)).median() * 100:.0f}% of hold) | {x.mfe.median():+.2f} | {x.mae.median():+.2f} | "
                    f"{(x['first'] == 'MFE').mean() * 100:.0f}% | {x.dur_h.median():.1f} h (mean {x.dur_h.mean():.1f}) | "
                    f"{((x.mae <= -2) if lab == 'winners' else (x.mfe >= 2)).mean() * 100:.0f}% |")
    return ("| group | N | zero-crossings median (mean) | ≥ 2 crossings | time in profit (median) | time to settle (median) | MFE med | MAE med | "
            "MFE first | duration median | winners ≤ −2 % at some point / losers ≥ +2 % at some point |\n|" + "---|" * 11 + "\n" + "\n".join(rows))


def auc_table(g, decides=False):
    out = ["| checkpoint | N open | win share | AUC | 95 % day CI |", "|---|---|---|---|---|"]
    res = {}
    day = pd.to_datetime(g.te, unit="ms").dt.normalize().values
    for k, _ in KS:
        m = g[f"pl_{k}"].notna().values
        if m.sum() < 6:
            out.append(f"| {k} | {int(m.sum())} | — | — | — |"); res[k] = (np.nan, np.nan, np.nan); continue
        y = (g.net0.values > 0)[m]; x = g[f"pl_{k}"].values[m]
        a = auc(x, y); lo, hi = auc_ci(x, y, day[m])
        res[k] = (a, lo, hi)
        out.append(f"| {k} | {int(m.sum())} | {y.mean() * 100:.0f}% | {a:.3f} | [{lo:.3f}, {hi:.3f}] |")
    a1, lo1, _ = res["1h"]
    if a1 == a1 and a1 >= 0.70 and lo1 > 0.60:
        rd = "**decided EARLY** (AUC(1 h) ≥ 0.70, CI lower > 0.60)"
    elif all((res[k][0] == res[k][0]) and res[k][0] < 0.65 for k in ("15m", "1h", "4h")):
        rd = "**decided LATE** (AUC < 0.65 through 4 h)"
    else:
        rd = "**MIXED** (neither pre-registered reading)"
    return "\n".join(out), rd, res


def shift_table(g, batch=False):
    rows = []
    for lab, m in (("winners", g.net0 > 0), ("losers", g.net0 <= 0)):
        x = g[m]
        if not len(x):
            continue
        rows.append(f"| {lab} | {len(x)} | {x.btc_ret.median():+.2f} | {x.btc_maxup.median():+.2f} | {(x.btc_maxup >= 1).mean() * 100:.0f}% | "
                    f"{(x.btc_maxup >= 2).mean() * 100:.0f}% | {x.br_in.median():.0f} → {x.br_out.median():.0f} ({(x.br_out - x.br_in).median():+.0f}) |")
    return ("| group | N | BTC fill → exit % (median) | BTC max rise in hold % (median) | BTC rise ≥ +1 % | BTC rise ≥ +2 % | breadth % up, entry → exit (median Δ) |\n"
            "|---|---|---|---|---|---|---|\n" + "\n".join(rows))


def stage_report():
    L = []
    say = L.append
    B = pd.read_csv(os.path.join(OUT, "batch_fills.csv"))
    BD = pd.read_csv(os.path.join(OUT, "bt_dist.csv.gz")); BE = pd.read_csv(os.path.join(OUT, "bt_exh.csv.gz")); BF = pd.read_csv(os.path.join(OUT, "bt_fb.csv.gz"))
    MF = BF[BF.src == "master"].copy(); BF = BF[BF.src == "bt"].copy()
    say("# THEORY6 Addendum 1 — ⑦ Flatbase VWAP-reclaim exit · ⑧ path anatomy · ⑨ BTC market-shift exit (2026-12-14)")
    say("")
    say("Pre-registration: reports/THEORY6_ADDENDUM1_FB_EXIT_PATH_2026-12-14_PREREG.md (+ §1 of THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md). Script "
        "scripts/THEORY6_ADD1_2026-12-14.py; per-fill CSVs in reports/THEORY6_ADD1_2026-12-14_data/. Research only — no bot / config change. "
        "Order (operator): CURRENT BATCH (B30 11-18 → 12-14, **in-sample** — the give-back observation came from it) → master (Flatbase) → backtest "
        "(decides). One-size DCR: X = 0.609 (DIST, EXH) / 0.244 (FB), every UTC calendar day of the cohort's span, by exit day.")
    say("")
    # ---------------- parity
    say("## 0 · Today's exit reproduced first (parity)")
    say("")
    say("| cohort | N | replica = reference | median |today − booked| | note |")
    say("|---|---|---|---|---|")
    for s in ("DIST", "EXH"):
        g = B[B.sleeve == s]
        say(f"| batch {s} (real) | {len(g)} | walk_x identical on {int((g.net0 - g.scout_net).abs().lt(1e-9).sum())} | {(g.net0 - g.booked).abs().median():.3f} | "
            f"booked paper vs re-priced (modelled slip, maker TP); WR booked {(g.booked > 0).mean() * 100:.0f}% vs today walk {(g.net0 > 0).mean() * 100:.0f}% |")
    g = B[(B.sleeve == "FB") & B.real.astype(bool)]
    say(f"| batch FB (real) | {len(g)} | — | {(g.net0 - g.booked).abs().median():.3f} | 5m replica (FLATBASE_REDESIGN walk) vs booked; same outcome on "
        f"{int((np.sign(g.net0) == np.sign(g.booked)).sum())} / {len(g)} |")
    say(f"| backtest DIST | {len(BD)} | {int(((BD.net0 - BD.ref).abs() < 1e-6).sum())} = DL 752 V0_1m | — | of 1,493 (rest: 1m path incomplete) |")
    say(f"| backtest EXH | {len(BE)} | {int(((BE.net0 - BE.ref).abs() < 0.005).sum())} = w7 (±0.005) | — | of 1,672 |")
    say(f"| backtest FB | {len(BF)} | {int(((BF.net0 - BF.ref).abs() < 1e-6).sum())} = net0 | — | of 610 |")
    say(f"| master FB | {len(MF)} | {int(((MF.net0 - MF.ref).abs() < 1e-6).sum())} = net0 | — | DL 750 disclosed: 2 HH real fills replicate as stops (LIGHT) |")
    say("")
    fbv = B[(B.sleeve == "FB") & B.vwap_stamp.notna()]
    if len(fbv):
        say(f"VWAP reconstruction check (⑦): the engine stamps `entry_frenzy_vwap` = the spike VWAP at the S4 bar (4–24 h before the confirm fill). "
            f"The rebuilt VWAP (services/flatbase.py convention) at the S4 bar matches the stamp on {int((fbv.vwap_s4_diff.abs() < 0.01).sum())} / {len(fbv)} "
            f"real Flatbase fills (max |diff| {fbv.vwap_s4_diff.abs().max():.1e} %) → the ⑦ trigger series is the engine's own VWAP.")
        say("")
    # ---------------- ⑧
    say("## ⑧ Path anatomy — when is the outcome decided?")
    say("")
    say("P&L % of notional net of the entry cost on the futures 1m close path from the fill to today's-exit close (exit point = the booked net). "
        f"Zero-crossings with ±{HYST} % hysteresis. Win / loss = today's exit net > 0. AUC = P(P&L(k) of a winner > a loser's) among fills still "
        "open at k; day-block bootstrap 4,000, seed 14.")
    say("")
    readings = {}
    for title, sets in (("CURRENT BATCH (B30, in-sample)", [("DIST", B[B.sleeve == "DIST"]), ("EXH", B[B.sleeve == "EXH"]), ("FB", B[B.sleeve == "FB"])]),
                        ("MASTER (Flatbase, DL 723 pin)", [("FB", MF[MF.path_src == "1m"])]),
                        ("BACKTEST (decides)", [("DIST", BD), ("EXH", BE), ("FB", BF[BF.path_src == "1m"])])):
        say(f"### {title}")
        say("")
        for s, g in sets:
            subs = [("as traded", g[g.real.astype(bool)] if "real" in g and s == "FB" and title.startswith("CURRENT") else g)]
            if title.startswith("CURRENT"):
                subs = [("as traded", g[g.real.astype(bool)] if s == "FB" else g), ("today's stack kept", g[g.kept.astype(bool)])]
            for lab, x in subs:
                x = x[x.zc.notna()]
                if not len(x):
                    continue
                say(f"**{s} — {lab}** (N {len(x)}, WR {(x.net0 > 0).mean() * 100:.0f}%, avg {x.net0.mean():+.2f} %)")
                say("")
                say(anat_table(x))
                say("")
                t, rd, res = auc_table(x)
                say(t)
                say("")
                say(f"Pre-registered reading: {rd}" + ("" if title.startswith("BACKTEST") else " — descriptive here; the backtest decides."))
                say("")
                if title.startswith("BACKTEST"):
                    readings[s] = (rd, res)
    # item 6
    say("### ⑧ item 6 — market shift during the hold (descriptive, post-entry; feeds ⑨)")
    say("")
    say("BTC futures 1m: fill → exit return and max rise during the hold (adverse for a short). Breadth = share of coins with a positive 24 h return "
        "(batch: today's top-150 USDT perps by quote volume, 1h klines; backtest: the FLATBASE_REDESIGN hourly breadth over the whole cached futures "
        "universe — a stated deviation from 'top-150' for the backtest; today's top-150 carries survivorship).")
    say("")
    for title, sets in (("CURRENT BATCH", [("DIST", B[B.sleeve == "DIST"]), ("EXH", B[B.sleeve == "EXH"]), ("FB", B[(B.sleeve == "FB") & B.real.astype(bool)])]),
                        ("MASTER", [("FB", MF)]), ("BACKTEST", [("DIST", BD), ("EXH", BE), ("FB", BF)])):
        for s, g in sets:
            say(f"**{title} · {s}** (N {len(g)})")
            say("")
            say(shift_table(g))
            say("")
    # ---------------- ⑨
    say("## ⑨ Market-shift exit — BTC ≥ +1.0 % (decisive) / +2.0 % (sensitivity) above the fill price at a closed UTC 1h bar")
    say("")
    say("Exit the short at that hour's close (taker + 0.10 slip); each sleeve's own exit otherwise. Pass bar (THEORY6 §1, backtest decides): Δ/fill > 0 "
        "with the 95 % day-block CI above 0 · better in ≥ 4/7 (DIST) / ≥ 4/6 (EXH, FB) half-years · ΣΔ without the best 5 % > 0 · DCR and max DD "
        "not worse · AND real fills Δ ≥ 0. 'saved' = losers the exit improves · 'cut' = winners it closes early · 'deeper' = losers it worsens · "
        "live-stopped split = today's STOP fills only · untouched fills must show Δ = 0.")
    say("")
    verdict9 = {}
    for s, BTX, hneed in (("DIST", BD, 4), ("EXH", BE, 4), ("FB", BF, 4)):
        say(f"### ⑨ {s}")
        say("")
        say(CMP_HDR)
        gb = B[B.sleeve == s]
        res = {}
        for pct in ("B1", "B2"):
            lab = "+1 %" if pct == "B1" else "+2 % (sens.)"
            ga = gb[gb.real.astype(bool)] if s == "FB" else gb
            say(fmt_cmp(f"batch as traded · {lab}", compare(ga, pct, XS[s], B0, B1)))
            ck = compare(gb[gb.kept.astype(bool)], pct, XS[s], B0, B1)
            say(fmt_cmp(f"batch kept · {lab}", ck))
            if s == "FB":
                cm = compare(MF, pct, XS[s])
                say(fmt_cmp(f"master · {lab}", cm))
            else:
                cm = None
            cb = compare(BTX, pct, XS[s], need_halves=hneed)
            say(fmt_cmp(f"**backtest · {lab}**", cb))
            res[pct] = (ck, cm, cb)
        say("")
        ck, cm, cb = res["B1"]
        real_ok = (ck is None or ck["tot1"] - ck["tot0"] >= 0) and (cm is None or cm["tot1"] - cm["tot0"] >= 0)
        ok = cb is not None and cb.get("pass_bt") and real_ok
        fails = []
        if cb is not None:
            if not cb["d_avg"] > 0: fails.append("Δ/fill ≤ 0")
            if not cb["lo"] > 0: fails.append("CI lower ≤ 0")
            if cb["hb"] < hneed: fails.append(f"half-years {cb['halves']}")
            if not cb["wob"] > 0: fails.append("ΣΔ w/o best 5 % ≤ 0")
            if cb["dcr1"] < cb["dcr0"]: fails.append("DCR worse")
            if cb["dd1"] < cb["dd0"]: fails.append("max DD worse")
        if not real_ok: fails.append("real fills Δ < 0")
        verdict9[s] = ("PASS" if ok else "FAIL") + ("" if ok else " (" + "; ".join(fails) + ")")
        say(f"**Verdict ⑨ {s} (+1 %, decisive): {verdict9[s]}.**")
        say("")
    # ---------------- ⑦
    say("## ⑦ Flatbase — VWAP-reclaim (thesis-invalidation) exit")
    say("")
    say("Exit at the close of the first closed UTC 1h (V-1H) / 4h (V-4H) bar after the fill whose close is back above the spike-anchored running VWAP "
        "(V-1H-AFTER4H: hour bars closing ≥ 4 h after the fill only); market exit (taker 0.05 + 0.10 slip + funding to then); net TP +5 / 72 h "
        "unchanged, replacing reliance on the +10 % stop. FB walker on 5m (the validated replica; the trigger reacts at a bar close, so 1m does not "
        "change the trigger time; stop / TP priority inside the trigger bar = stop / TP first). Pass bar as ⑨ with ≥ 4/6 half-years.")
    say("")
    say(CMP_HDR)
    gb = B[B.sleeve == "FB"]
    res7 = {}
    for v in ("V-1H", "V-4H", "V-1H-AFTER4H"):
        say(fmt_cmp(f"batch as traded · {v}", compare(gb[gb.real.astype(bool)], v, XS["FB"], B0, B1)))
        ck = compare(gb[gb.kept.astype(bool)], v, XS["FB"], B0, B1); say(fmt_cmp(f"batch kept · {v}", ck))
        cm = compare(MF, v, XS["FB"]); say(fmt_cmp(f"master · {v}", cm))
        cb = compare(BF, v, XS["FB"], need_halves=4); say(fmt_cmp(f"**backtest · {v}**", cb))
        res7[v] = (ck, cm, cb)
    say("")
    verdict7 = {}
    for v, (ck, cm, cb) in res7.items():
        real_ok = (ck is None or ck["tot1"] - ck["tot0"] >= 0) and (cm is None or cm["tot1"] - cm["tot0"] >= 0)
        fails = []
        if cb is not None:
            if not cb["d_avg"] > 0: fails.append("Δ/fill ≤ 0")
            if not cb["lo"] > 0: fails.append("CI lower ≤ 0")
            if cb["hb"] < 4: fails.append(f"half-years {cb['halves']}")
            if not cb["wob"] > 0: fails.append("ΣΔ w/o best 5 % ≤ 0")
            if cb["dcr1"] < cb["dcr0"]: fails.append("DCR worse")
            if cb["dd1"] < cb["dd0"]: fails.append("max DD worse")
        if not real_ok: fails.append("real fills Δ < 0")
        verdict7[v] = "PASS" if not fails else "FAIL (" + "; ".join(fails) + ")"
        say(f"- **{v}: {verdict7[v]}**")
    say("")
    # half-year detail for the backtest
    say("### Backtest Δ/fill by half-year (⑦ / ⑨)")
    say("")
    hy = {}
    for s, BTX, vars_ in (("DIST", BD, ["B1", "B2"]), ("EXH", BE, ["B1", "B2"]), ("FB", BF, ["B1", "B2", "V-1H", "V-4H", "V-1H-AFTER4H"])):
        for v in vars_:
            g = BTX[BTX.net0.notna() & BTX[v].notna()]
            _, _, d = halves(g, "net0", v)
            hy[f"{s} {v}"] = d
    H = pd.DataFrame(hy).T
    say("| sleeve · variant | " + " | ".join(H.columns) + " |")
    say("|---|" + "---|" * len(H.columns))
    for i, r in H.iterrows():
        say(f"| {i} | " + " | ".join("" if x != x else f"{x:+.3f}" for x in r.values) + " |")
    say("")
    say("### ⑧ what the AUC means — final win rate by the P&L at 1 h / 4 h (backtest, fills still open; descriptive)")
    say("")
    say("| sleeve | checkpoint | P&L ≤ −2 % | −2 … 0 % | 0 … +2 % | > +2 % |")
    say("|---|---|---|---|---|---|")
    for s, g in (("DIST", BD), ("EXH", BE), ("FB", BF[BF.path_src == "1m"])):
        for k in ("1h", "4h"):
            x = g[g[f"pl_{k}"].notna()]
            cells = []
            for lo_, hi_ in ((-1e9, -2), (-2, 0), (0, 2), (2, 1e9)):
                m = (x[f"pl_{k}"] > lo_) & (x[f"pl_{k}"] <= hi_)
                cells.append(f"{(x[m].net0 > 0).mean() * 100:.0f}% WR · avg {x[m].net0.mean():+.2f} (N {int(m.sum())})" if m.sum() else "—")
            say(f"| {s} | {k} | " + " | ".join(cells) + " |")
    say("")
    say("## Deviations / blind spots (stated)")
    say("")
    say("- Breadth for item 6: batch = today's top-150 USDT perps by 24 h quote volume (1h klines; survivorship: today's list); backtest = the "
        "FLATBASE_REDESIGN hourly breadth over the whole cached futures universe (≥ 50 coins), not a point-in-time top-150.")
    say("- ⑦ / ⑨ Flatbase are walked on the validated 5m replica (610 / 610 = net0) — the triggers fire at an hour close (a bar close), so the trigger "
        "time is identical on 1m; only the stop-vs-TP order inside a 5m bar could differ. ⑧ Flatbase backtest uses 1m caches: 593 / 610 fills (17 "
        "without a complete local 1m path are out of ⑧ only). Batch Flatbase 1m from fapi (all 22).")
    say("- ⑧ path: closes of the 1m bars before the exit bar + the booked exit net as the last point; MFE / MAE from intrabar highs / lows. "
        "'MFE first' for losers is near-trivial (a stop is the worst point and comes last) — read it for winners.")
    say("- EXH backtest = the pre-registered 1,672 (includes the 39 fills the E2 filter armed on 12-12 now blocks). DIST backtest 1,493 = DL 752 set.")
    say("- Batch Flatbase: the 3 HH re-admits are shadows at the 5m open (no real fill); JOE replicates at −10.38 vs booked −12.73 (live stop gap); "
        "MOVE / LAYER booked stops under the then-armed funding-counted stop (DL 607) replicate as TP under today's price-only stop (DL 685).")
    say("- No fresh (post-pre-registration) fills exist yet: every batch number is in-sample. Route B (operator: 'use route B if necessary') was not "
        "needed: the futures 1m paths covered 100 % of the batch fills and the backtest decides; no Route B read was made.")
    say("")
    say("## Verdicts")
    say("")
    for s, (rd, res) in readings.items():
        say(f"- ⑧ {s} (backtest): {rd} — AUC 15m {res['15m'][0]:.2f} · 1h {res['1h'][0]:.2f} [{res['1h'][1]:.2f}, {res['1h'][2]:.2f}] · 4h {res['4h'][0]:.2f} · 12h {res['12h'][0]:.2f}")
    for s, v in verdict9.items():
        say(f"- ⑨ {s} BTC +1 %: {v}")
    for v, t in verdict7.items():
        say(f"- ⑦ FB {v}: {t}")
    say("")
    with open(os.path.join(R, "reports", TAG + ".md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    P("\n".join(L))


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    for s in (["batch", "btdist", "btexh", "btfb", "report"] if st == "all" else [st]):
        P("== stage", s, flush=True)
        {"batch": stage_batch, "btdist": stage_btdist, "btexh": stage_btexh, "btfb": stage_btfb, "report": stage_report}[s]()
