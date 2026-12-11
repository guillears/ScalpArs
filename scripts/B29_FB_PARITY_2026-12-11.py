#!/usr/bin/env python3
"""B29 FLATBASE_SHORT parity — is the batch loss (11-18 → 12-11) the MARKET or a live-vs-backtest GAP? Research only, no bot / config change.

The 545-fill backtest (reports/FLATBASE_NOPROGRESS_STOP_2026-11-27_data/base.csv src=='BT') is the chain
  study_frenzy_swing_short_walk (FRENZY episodes) → oos_real_flatbase_recon.one (FLAT14 · S4 · turnover route · FB_CONFIRM · HIGHER_HIGH)
  → oos_real_flatbase_report status (flat · TRADE route · confirm · HH · funding guard · new listing 90 d · one per pair · 4 Flatbase slots)
  → oos_real_flatbase_wl_features (dist_base, entry funding rate, X0 exit) → FLATBASE_ENTRY_TIMING LIVE (NEAR_BASE > 2.09 · funding ≤ 0.005 %
  · no HH) → FLATBASE_NOPROGRESS_STOP price() (TP −5 maker / stop +10 taker / 72 h, real funding).
This script re-uses those modules UNCHANGED (imported, not copied: RC.one / W.walk / C.fund / C.funding_table / RC.walk_exit) with one data
source appended (5m klines 11-01 → 12-11 for every live universe pair: the HT_UNIVERSE 12-09 data.binance.vision cache + a fapi tail), re-runs
the whole chain over 2024-06 → 2026-12-11, and
  ① VALIDATES: the extended run must reproduce the 545 rows (entry ≤ 2026-11-17) — key, entry, exit reason, net;
  ② prices every backtest episode AND every real batch fill on TODAY's exit with ONE pricer (scout_fb_net_tp_653.walk_arrays = net TP DL 653,
     price-only stop +10 DL 685, real funding settlements, 72 h) — two backtest stacks: RULE545 (HH refused, as the 545) and TODAY (HH off, DL 692);
  ③ same-day parity vs the 20 real batch fills (reports/B29_FB_WL_2026-12-11_data/cohort.csv src=='batch'): matched / real-only / backtest-only,
     gap per matched fill split entry / exit / fees / funding (CLAUDE.md GO-LIVE ③);
  ④ backtest by BTC regime (1d EMA50 vs EMA200 × BTC ≤ −20 % from its 30-day high) incl. the new days, day units, 90 % day bootstrap.
Network (stage data only): fapi 5m klines tail + BTC 1d + fundingRate — used-weight header read on every call, pause > 700, stop on 418 / 429,
the shared cooldown file honoured. Outputs: reports/B29_FB_PARITY_2026-12-11.md, reports/B29_FB_PARITY_2026-12-11_data/*.
Usage: venv/bin/python -I scripts/B29_FB_PARITY_2026-12-11.py --stage data|recon|run"""
import argparse
import glob
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "scripts"))
sys.path.insert(0, R)
import oos_real_flatbase_recon as RC      # noqa: E402  (sets W.SRC / W.T0 exactly as the rebuild)
import oos_real_flatbase_common as C      # noqa: E402

TAG = "B29_FB_PARITY_2026-12-11"
OUTD = os.path.join(R, "reports", TAG + "_data")
K5 = os.path.join(OUTD, "k5m")
FUND = os.path.join(OUTD, "funding")
W = RC.W
W.SRC = W.SRC + [K5]                       # the ONE change to the rebuild: an extra (latest, overriding) 5m source → 12-11
BAR, HR, DAY = 300_000, 3_600_000, 86_400_000
HT_ADD = os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_data", "k5m_add")
CUT_VALID = int(pd.Timestamp("2026-11-17 23:59").value // 10**6)
BATCH0 = int(pd.Timestamp("2026-11-18 00:00").value // 10**6)
UA = {"User-Agent": "Mozilla/5.0 (research client)"}


# ───────────────────────────── network (budgeted) ─────────────────────────────
class Budget:
    used = 0


def fapi(path):
    import binance_cooldown as BC
    if BC.active():
        raise SystemExit("shared Binance cooldown active — stopping")
    if Budget.used > 700:
        time.sleep(61 - time.time() % 60)
        Budget.used = 0
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request("https://fapi.binance.com" + path, headers=UA), timeout=30) as r:
                w = r.headers.get("X-MBX-USED-WEIGHT-1M") or r.headers.get("x-mbx-used-weight-1m")
                body = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code in (418, 429, 403):
                raise SystemExit(f"fapi {e.code} — stopped (Retry-After {e.headers.get('Retry-After')})")
            if e.code == 400:
                return None
            if k == 3:
                raise
            time.sleep(5 * (k + 1))
        except (TimeoutError, urllib.error.URLError, ConnectionError, OSError):
            if k == 3:
                raise
            time.sleep(5 * (k + 1))
    if w is None:
        if "fundingRate" not in path:                       # fundingRate carries no weight header (own 500 / 5 min / IP limit, paced 0.6 s)
            raise SystemExit("no used-weight header — stopped")
        w = Budget.used
    Budget.used = int(w)
    time.sleep(0.12)
    return body


def universe():
    pairs = sorted({os.path.basename(f)[:-4] for d in W.SRC[:-1] for f in glob.glob(os.path.join(d, "*USDT.csv"))} - {"BTCUSDT", "ETHUSDT"})
    try:
        tradfi = set(json.load(open(os.path.join(R, "reports", "FRENZY_FLATBASE_SHORT_2026-10-22_data", "symbols.json"))).get("tradfi", []))
    except Exception:
        tradfi = set()
    return [p for p in pairs if p not in tradfi]


def last_bar(pair):
    m = 0
    for d in W.SRC[:-1]:
        f = os.path.join(d, pair + ".csv")
        if os.path.exists(f):
            with open(f, "rb") as fh:
                fh.seek(0, 2)
                fh.seek(max(0, fh.tell() - 300))
                ln = fh.read().decode(errors="ignore").strip().splitlines()[-1]
            try:
                m = max(m, int(ln.split(",")[0]))
            except ValueError:
                pass
    return m


def stage_data():
    os.makedirs(K5, exist_ok=True)
    os.makedirs(FUND, exist_ok=True)
    alive_from = int(pd.Timestamp("2026-11-14").value // 10**6)
    pairs = [p for p in universe() if p.isascii() and last_bar(p) >= alive_from]   # non-ASCII symbols never trade (W.walk short_ok)
    now = int(time.time() * 1000) // BAR * BAR
    print("universe alive", len(pairs), flush=True)
    for k, p in enumerate(pairs):
        f = os.path.join(K5, p + ".csv")
        if os.path.exists(f + ".done"):
            continue
        parts = []
        h = os.path.join(HT_ADD, p + ".csv")
        if os.path.exists(h):
            x = pd.read_csv(h)
            parts.append(x[x.open_time >= int(pd.Timestamp("2026-11-01").value // 10**6)])
        st = int(parts[0].open_time.max()) + BAR if parts and len(parts[0]) else int(pd.Timestamp("2026-11-10").value // 10**6)
        rows = []
        while st < now - BAR:
            r = fapi(f"/fapi/v1/klines?symbol={p}&interval=5m&startTime={st}&limit=1000")
            if not r:
                break
            rows += r
            if len(r) < 1000:
                break
            st = int(r[-1][0]) + BAR
        if rows:
            parts.append(pd.DataFrame([(int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]), float(x[7])) for x in rows],
                                      columns=["open_time", "o", "h", "l", "c", "vol", "qvol"]))
        if parts:
            d = pd.concat(parts).drop_duplicates("open_time", keep="last").sort_values("open_time")
            d = d[d.open_time + BAR <= now]                       # closed bars only
            d.to_csv(f, index=False)
        open(f + ".done", "w").close()
        if k % 50 == 0:
            print(time.strftime("%H:%M:%S"), k, len(pairs), p, "weight", Budget.used, flush=True)
    # BTC 1d (regime) + BTC 5m tail is not needed (1d only)
    s0 = int(pd.Timestamp("2023-01-01").value // 10**6)
    r = fapi(f"/fapi/v1/klines?symbol=BTCUSDT&interval=1d&startTime={s0}&limit=1500")
    pd.DataFrame([(int(x[0]), float(x[2]), float(x[3]), float(x[4])) for x in r], columns=["open_time", "h", "l", "c"]).to_csv(
        os.path.join(OUTD, "btc1d.csv"), index=False)
    print("data done", flush=True)


def fetch_funding(pairs):
    s0 = int(pd.Timestamp("2026-10-25").value // 10**6)
    for p in sorted(pairs):
        f = os.path.join(FUND, p + ".csv")
        if os.path.exists(f):
            continue
        out, st = [], s0
        while True:
            r = fapi(f"/fapi/v1/fundingRate?symbol={p}&startTime={st}&limit=1000") or []
            out += [(int(a["fundingTime"]), float(a["fundingRate"])) for a in r]
            if len(r) < 1000:
                break
            st = int(r[-1]["fundingTime"]) + 1
        pd.DataFrame(out, columns=["t", "rate"]).to_csv(f, index=False)
        time.sleep(0.6)                                     # fundingRate shares a 500 / 5 min / IP limit


# ───────────────────────────── recon (unchanged module, all pairs) ─────────────────────────────
def _one(args):
    return RC.one(args)


def stage_recon(procs):
    import multiprocessing as mp
    skip, sup, dist = W.blacklist(), RC.supply(), RC.slip_dist()
    pairs = universe()
    rows = []
    t0 = time.time()
    with mp.Pool(procs) as pool:
        for k, (rr, _) in enumerate(pool.imap_unordered(_one, [(p, skip, sup, dist) for p in pairs], chunksize=2)):
            rows += rr
            if k % 200 == 0:
                print(k, len(pairs), len(rows), f"{time.time() - t0:.0f}s", flush=True)
    E = pd.DataFrame(rows)
    E["spike"] = pd.to_datetime(E.spike_ts, unit="ms")
    E.to_pickle(os.path.join(OUTD, "recon.pkl"))
    print("episodes", len(E), "s4", int(E.s4_t.notna().sum()), flush=True)


# ───────────────────────────── run: statuses (oos_real_flatbase_report logic, verbatim rules) ─────────────────────────────
def fund_table():
    """C.funding_table() + this study's fundingRate fetches (2026-10-25 → now) merged per pair."""
    F0 = C.funding_table()
    for f in glob.glob(os.path.join(FUND, "*.csv")):
        p = os.path.basename(f)[:-4]
        x = pd.read_csv(f)
        if not len(x):
            continue
        if p in F0 and len(F0[p][0]):
            old = pd.DataFrame({"t": F0[p][0], "rate": F0[p][3]})
            x = pd.concat([old, x]).drop_duplicates("t", keep="last")
        x = x.sort_values("t")
        t = x.t.values.astype("int64"); rt = x.rate.values.astype(float)
        F0[p] = (t, np.r_[0.0, np.cumsum(rt)], set(pd.to_datetime(t, unit="ms").strftime("%Y-%m")), rt)
    return F0


def statuses(E0, F, hh_block):
    E = E0[E0.s4_t.notna()].copy()
    E["key"] = E.pair + "|" + E.spike_ts.astype("int64").astype(str)
    E["cf_entry_dt"] = pd.to_datetime(E.cf_entry_t, unit="ms")
    E["s4_entry_dt"] = pd.to_datetime(E.s4_entry_t, unit="ms")

    def status(r):
        if not r.flat:
            return "NOT_FLAT"
        if r.route == "SHADOW":
            return "SHADOW"
        if r.conf_pending:
            return "PENDING"
        if r.conf_skip or pd.isna(r.cf_entry_t):
            return "SKIP_CONFIRM" if r.conf_skip else "PENDING"
        if hh_block and r.hh is True:
            return "SKIP_HH"
        return "TRADE"
    E["status"] = [status(r) for r in E.itertuples()]
    E["block"] = np.select([(E.spike >= C.H24_0) & (E.spike < C.H24_1),
                            (E.spike >= C.DES0) & (E.cf_entry_dt.fillna(E.s4_entry_dt) < C.V3),
                            (E.spike >= C.DES0) & (E.cf_entry_dt.fillna(E.s4_entry_dt) >= C.FWD0)], ["H2024", "DESIGN", "FWD"], "OUT")
    fu, mi, gu = [], [], []
    for r in E.itertuples():
        a, b = r.cf_entry_t, r.cf_today_x
        if not (a == a and b == b):
            fu.append(np.nan); mi.append(True); gu.append(False)
            continue
        f, m = C.fund(F, r.pair, int(a) + 10_000, int(b))
        fu.append(f); mi.append(m); gu.append(C.funding_guard_hit(F, r.pair, int(a) + 10_000))
    E["cf_fund"], E["cf_fund_missing"], E["cf_guard"] = fu, mi, gu
    E.loc[(E.status == "TRADE") & E.cf_guard, "status"] = "FUNDING_GUARD"
    ob = {s["symbol"]: int(s["onboardDate"]) for s in json.load(open(os.path.join(C.D, "exchangeInfo.json")))["symbols"] if s.get("onboardDate")}
    cache0 = pd.Timestamp("2024-06-01").value // 10**6 + DAY

    def onboard(p):
        if p in ob:
            return ob[p]
        firsts = []
        for d in W.SRC[:-1]:
            f = os.path.join(d, p + ".csv")
            if os.path.exists(f):
                try:
                    firsts.append(int(pd.read_csv(f, usecols=["open_time"]).open_time.min()))
                except Exception:
                    pass
        m = min(firsts) if firsts else None
        return None if (m is None or m <= cache0) else m
    obm = {p: onboard(p) for p in E.pair.unique()}
    E["listing_age_s4_d"] = [((s - obm[p]) / DAY) if obm.get(p) else np.nan for p, s in zip(E.pair, E.s4_t)]
    E.loc[(E.status == "TRADE") & (E.listing_age_s4_d < 90), "status"] = "NEW_LISTING_90D"
    E = E.sort_values("cf_entry_t")
    busy, openx = {}, []
    for i, r in E[E.status == "TRADE"].iterrows():
        if busy.get(r.pair, -1) > r.cf_entry_t:
            E.at[i, "status"] = "REFUSED_HELD"
            continue
        openx = [x for x in openx if x > r.cf_entry_t]
        if len(openx) >= 4:
            E.at[i, "status"] = "SLOTS_FULL"
            continue
        openx.append(r.cf_today_x)
        busy[r.pair] = r.cf_today_x
    return E


def features(E, F):
    """wl_features' dist_base + entry funding rate (same formulas) for every confirm-entered episode."""
    db, fr = {}, {}
    for pair, g in E[E.cf_entry_t.notna()].groupby("pair"):
        x = W.load(pair)
        if x is None:
            continue
        t, c = x[0], x[4]
        for r in g.itertuples():
            on = int(np.searchsorted(t, int(r.on_t)))
            db[r.key] = (float(r.cf_entry_px) / c[on - 6] - 1) * 100 if on >= 6 and on < len(t) and t[on] == int(r.on_t) else np.nan
            T = int(r.cf_entry_t)
            y = F.get(pair)
            if y is None or not len(y[0]):
                fr[r.key] = np.nan
                continue
            j = np.searchsorted(y[0], T + 10_000, side="right") - 1
            fr[r.key] = np.nan if (j < 1 or T - y[0][j] > 9 * HR) else float(y[3][j]) * 100
    E["dist_base"] = E.key.map(db)
    E["funding_rate_pct"] = E.key.map(fr)
    return E


# ───────────────────────────── pricers ─────────────────────────────
def price_545(pair, arr, te, E, sx, F):
    """FLATBASE_NOPROGRESS_STOP_2026-11-27 walk(T=None) + price(): the 545's own pricer."""
    import importlib.util
    t, o, h, l_, c = arr
    j0 = int(np.searchsorted(t, te))
    n = len(t)
    S, P = E * 1.10, E * 0.95
    sxs = max(sx, 0.10)
    last = min(n - 1, j0 + 864 - 1)
    for j in range(j0, last + 1):
        if h[j] >= S:
            X_ = max(S, o[j]) * (1 + sxs / 100)
            g, fx, why, jx = (1 - X_ / E) * 100, RC.TAKER, "STOP", j
            break
        if l_[j] <= P:
            X_ = min(P, o[j])
            g, fx, why, jx = (1 - X_ / E) * 100, RC.MAKER, "TP", j
            break
    else:
        X_ = c[last] * (1 + sx / 100)
        g, fx, why, jx = (1 - X_ / E) * 100, RC.TAKER, ("TIME" if last == j0 + 864 - 1 else "OPEN"), last
    tx = int(t[jx]) + BAR
    fu, miss = C.fund(F, pair, te + 10_000, tx)
    return dict(why545=why, net545=g - RC.TAKER - fx + fu, tx545=tx, fund545=fu, fund_missing=miss)


_FB = {}


def price_today(pair, arr, i0, E, t_fill, end_t, F):
    """today's Flatbase exit — the scouts' ONE pricer (scout_fb_net_tp_653.walk_arrays): net TP DL 653 + price-only stop DL 685, real
    funding settlements after t_fill, entry 0.05 / taker 0.05 / maker 0.02, 0.10 slip, 0.05 % trade-through, 72 h."""
    if "m" not in _FB:
        import scout_fb_net_tp_653 as FBm
        _FB["m"] = FBm
    FBm = _FB["m"]
    t, o, h, l_, c = arr
    y = F.get(pair)
    fs_t = y[0] if y is not None else np.array([], "int64")
    fs_r = y[3] if y is not None else np.array([])
    w = FBm.walk_arrays(t, o, h, l_, c, i0, E, t_fill, fs_t, fs_r, 5.0, 10.0, end_t)
    if w is None:
        return None
    full = int(t[-1]) + BAR >= end_t
    why = w["NTP_PSL_why"]
    if why == "TIME" and not full:
        why = "OPEN"
    k = int(round((w["NTP_PSL_hold"] - 1 / 60) * 12))
    BT = FBm._imp("fsb", "FUNDING_STUDY_ALL_2026-11-21_bt.py")
    Fj = BT.C.settle_on_bars(t, o, E, t_fill, fs_t, fs_r, 5, markscale=True)
    fund = float(Fj[i0 + k]) if i0 + k < len(Fj) else np.nan
    net = float(w["NTP_PSL_net"])
    fees = 0.05 + (0.02 if why == "TP" else 0.05)          # ≈ (exit fee × X / E; < 0.01 pt difference)
    return dict(why=why, net=net, fund=fund, gross=net + fees - fund, fees=fees, hold_h=float(w["NTP_PSL_hold"]),
                tx=int(t[min(i0 + k, len(t) - 1)]) + BAR, reach=float(w.get("reach", np.nan)), label=w.get("label"))


MD = []


def say(x=""):
    print(x)
    MD.append(x)


def md(df, fl=2):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:+.{fl}f}")
    out = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.values]
    return "\n".join(out)


def stats(x, day=None):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(N=0, WR="", avg=np.nan, sum=np.nan)
    return dict(N=len(x), WR=f"{(x > 0).mean() * 100:.0f} %", avg=x.mean(), sum=x.sum())


def day_boot(net, day, B=5000, seed=1211):
    """90 % CI of the per-fill mean, resampling DAYS (market-wide effects are one observation per day)."""
    s = pd.DataFrame({"n": net, "d": day}).groupby("d").n.agg(["sum", "size"])
    if len(s) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (B, len(s)))
    m = s["sum"].values[idx].sum(1) / s["size"].values[idx].sum(1)
    return float(np.percentile(m, 5)), float(np.percentile(m, 95))


def arr_of(pair):
    x = W.load(pair)
    return None if x is None else (x[0], x[1], x[2], x[3], x[4])


def win(arr, a, b):
    t = arr[0]
    i, j = int(np.searchsorted(t, a)), int(np.searchsorted(t, b))
    return tuple(z[i:j] for z in arr)


def stage_run():
    F = fund_table()
    E0 = pd.read_pickle(os.path.join(OUTD, "recon.pkl"))
    # funding for every pair with a confirm entry since 11-10 or a real fill (fetched once, budgeted)
    new_pairs = set(E0[(E0.cf_entry_t.fillna(0) >= int(pd.Timestamp("2026-11-10").value // 10**6))].pair)
    coh = pd.read_csv(os.path.join(R, "reports", "B29_FB_WL_2026-12-11_data", "cohort.csv"), low_memory=False)
    real = coh[coh.src == "batch"].copy()
    fetch_funding(new_pairs | set(real.pair))
    F = fund_table()
    out = {}
    for mode, hhb in (("RULE545", True), ("TODAY", False)):
        E = statuses(E0, F, hhb)
        E = features(E, F)
        K = E[(E.status == "TRADE") & E.block.isin(["DESIGN", "H2024", "FWD"]) & E.cf_today_why.isin(["TP", "STOP", "TIME"])
              & (E.dist_base > 2.09) & (E.funding_rate_pct <= 0.005)].copy()
        out[mode] = (E, K)
    E545, K545 = out["RULE545"]
    ET, KT = out["TODAY"]
    # ── ① validation vs the 545
    base = pd.read_csv(os.path.join(R, "reports", "FLATBASE_NOPROGRESS_STOP_2026-11-27_data", "base.csv"))
    B = base[base.src == "BT"].rename(columns={"ep": "key"})
    rows = []
    cache = {}
    for r in K545.itertuples():
        if r.pair not in cache:
            cache = {r.pair: arr_of(r.pair)}
        arr = cache[r.pair]
        d = price_545(r.pair, arr, int(r.cf_entry_t), float(r.cf_entry_px), float(r.slip_x), F)
        rows.append(dict(key=r.key, pair=r.pair, te=int(r.cf_entry_t), **d))
    P5 = pd.DataFrame(rows)
    V = P5[P5.te <= CUT_VALID]
    m = B.merge(V, on="key", how="outer", indicator=True)
    both = m[m._merge == "both"]
    same_te = (both.te_x == both.te_y).mean()
    same_why = (both.why == both.why545).mean()
    dnet = (both.net - both.net545).abs()
    say(f"# B29 FLATBASE_SHORT parity — backtest extended to 2026-12-11 vs the 20 real batch fills\n")
    say("## ① Validation — the extended chain must reproduce the 545 (entries ≤ 2026-11-17)\n")
    say(f"- 545 rows (base.csv BT) · extended run, entries ≤ 11-17: {len(V)} · in both: {len(both)} · only in the 545: {(m._merge == 'left_only').sum()} · "
        f"only in the extension: {(m._merge == 'right_only').sum()}")
    say(f"- of the {len(both)} common rows: same entry bar {same_te:.1%} · same exit reason {same_why:.1%} · |Δ net| ≤ 0.01 pt {(dnet <= 0.01).mean():.1%}"
        f" · ≤ 0.10 pt {(dnet <= 0.10).mean():.1%} · max {dnet.max():.3f}")
    say(f"- 545 mean net {B.net.mean():+.3f} · extension on the same keys {both.net545.mean():+.3f} (545 on the same keys {both.net.mean():+.3f})")
    lo = m[m._merge == "left_only"][["key", "te_x", "why", "net"]]
    ro = m[m._merge == "right_only"][["key", "te_y", "why545", "net545"]]
    if len(lo):
        st = ET.set_index("key").reindex(lo.key)
        st5 = E545.set_index("key").reindex(lo.key)
        lo = lo.assign(status_now=st5.status.values, dist_base=st5.dist_base.values, fr=st5.funding_rate_pct.values,
                       entry=pd.to_datetime(lo.te_x, unit="ms").dt.strftime("%Y-%m-%d %H:%M"))
        say("\nonly in the 545 (why the extension drops them):\n\n" + md(lo[["key", "entry", "why", "net", "status_now", "dist_base", "fr"]]))
    if len(ro):
        st5 = E545.set_index("key").reindex(ro.key)
        ro = ro.assign(entry=pd.to_datetime(ro.te_y, unit="ms").dt.strftime("%Y-%m-%d %H:%M"))
        say("\nonly in the extension:\n\n" + md(ro[["key", "entry", "why545", "net545"]]))
    out_valid = dict(n545=len(B), both=len(both), same_why=same_why, dnet_ok=(dnet <= 0.10).mean())
    # ── ② today's pricer on both backtest stacks, every fill
    pr = []
    for mode, K in (("RULE545", K545), ("TODAY", KT)):
        for pair, g in K.groupby("pair"):
            arr = arr_of(pair)
            for r in g.itertuples():
                te = int(r.cf_entry_t)
                a = win(arr, te - 2 * HR, te + 74 * HR)
                i0 = int(np.searchsorted(a[0], te))
                d = price_today(pair, a, i0, float(r.cf_entry_px), te + 10_000, te + 72 * HR, F)
                if d is None:
                    continue
                p5 = price_545(pair, arr, te, float(r.cf_entry_px), float(r.slip_x), F)
                pr.append(dict(mode=mode, key=r.key, pair=pair, te=te, spike_ts=int(r.spike_ts), E=float(r.cf_entry_px), hh=r.hh,
                               dist_base=r.dist_base, funding_rate_pct=r.funding_rate_pct, turnover=r.turnover, **d,
                               why545=p5["why545"], net545=p5["net545"]))
    P = pd.DataFrame(pr)
    P["day"] = P.te // DAY
    P["entry"] = pd.to_datetime(P.te, unit="ms")
    # BTC regime: 1d EMA50 vs EMA200 on the last CLOSED day + dd30 (services.distribution.btc_dd30, the engine's read)
    from services import distribution as DI
    b1 = pd.read_csv(os.path.join(OUTD, "btc1d.csv"))
    b1["d"] = pd.to_datetime(b1.open_time, unit="ms")
    dc = b1.set_index("d").c
    reg = (dc.ewm(span=50, adjust=False).mean() > dc.ewm(span=200, adjust=False).mean())
    D1 = [[int(t), c, h, l, c] for t, h, l, c in zip(b1.open_time, b1.h, b1.l, b1.c)]
    P["bull1d"] = (P.entry.dt.floor("D") - pd.Timedelta(days=1)).map(reg)
    P["dd30"] = [DI.btc_dd30(D1, int(t)) for t in P.te]
    P["crash"] = P.dd30.astype(float) <= -20
    P["regime"] = np.where(P.bull1d, "BULL", "BEAR") + np.where(P.crash, " ∧ dd30 ≤ −20", " ∧ dd30 > −20")
    P.drop(columns=["entry"]).to_csv(os.path.join(OUTD, "backtest_extended.csv"), index=False)
    say(f"\nextended rows saved: reports/{TAG}_data/backtest_extended.csv ({len(P)} rows; mode RULE545 = the 545's filters incl. HH, TODAY = HH off)")
    # ── ③ real batch fills, re-priced on the same pricer from their own fill
    real["te"] = real.real_te.astype("int64")
    rr = []
    for r in real.itertuples():
        arr = arr_of(r.pair)
        shadow = str(r.kind).startswith("HH")
        a = win(arr, r.te - 2 * HR, r.te + 74 * HR)
        b0 = r.te // BAR * BAR if shadow else r.te // BAR * BAR + BAR
        i0 = int(np.searchsorted(a[0], b0))
        E = float(a[1][i0]) if shadow else float(r.E)
        d = price_today(r.pair, a, i0, E, r.te + 10_000, (b0 if shadow else r.te) + 72 * HR, F)
        rr.append(dict(pair=r.pair, te=r.te, E=E, kind=("HH shadow" if shadow else "real fill"), cohort_net=float(r.net),
                       **{f"rp_{k}": v for k, v in (d or {}).items()}))
    RF = pd.DataFrame(rr)
    exp = sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-11_*.csv")))[-1]
    X = pd.read_csv(exp, low_memory=False)
    X = X[(X.entry_strategy == "FLATBASE_SHORT") & (X.status == "CLOSED")].copy()
    X["te"] = pd.to_datetime(X.opened_at).values.astype("datetime64[ms]").astype("int64")
    X["notional"] = X.entry_price * X.quantity
    X["b_gross"] = (1 - X.exit_price / X.entry_price) * 100
    X["b_fees"] = X.total_fee / X.notional * 100
    X["b_fund"] = X.funding_fee_usd.fillna(0) / X.notional * 100
    RF = RF.merge(X[["pair", "te", "pnl_percentage", "close_reason", "b_gross", "b_fees", "b_fund", "entry_slippage_pct", "exit_slippage_pct"]],
                  on=["pair", "te"], how="left")
    return finish(P, RF, E545, ET, X, F, out_valid)


def live_ledger():
    """the engine's FLATBASE decision rows from the archived decisions exports since 11-17 (final gate per pair × spike)."""
    fs = [f for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_decisions_*_2026-1[12]-*.csv")))
          if os.path.basename(f).split("_")[3] >= "2026-11-17"]
    fr = []
    for f in fs:
        try:
            x = pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("t", "e", "pair", "gate", "fb_spike_at", "fb_reason", "fb_entry_bar_at"))
        except Exception:
            continue
        x = x[x.e.astype(str) == "FLATBASE"]
        if len(x):
            fr.append(x)
    d = pd.concat(fr, ignore_index=True).drop_duplicates()
    d["spike_ms"] = pd.to_datetime(d.fb_spike_at, format="mixed", utc=True).dt.tz_convert(None).values.astype("datetime64[ms]").astype("int64")
    d["t_ms"] = pd.to_datetime(d.t, format="mixed", utc=True).dt.tz_convert(None).values.astype("datetime64[ms]").astype("int64")
    return d, (pd.to_datetime(d.t_ms.min(), unit="ms"), pd.to_datetime(d.t_ms.max(), unit="ms"))


def finish(P, RF, E545, ET, X, F, VAL):
    T = P[P["mode"] == "TODAY"].copy()
    T5 = P[P["mode"] == "RULE545"].copy()
    win_t = T[T.te >= BATCH0].copy()
    win5 = T5[T5.te >= BATCH0].copy()
    real_ok = RF.copy()
    say("\n## ② Backtest on the batch days (entries 2026-11-18 → 12-11) vs the real batch fills\n")
    rows = []
    for lab, x, col in (("backtest TODAY stack (HH off) — today's pricer", win_t, "net"), ("backtest TODAY stack — the 545's pricer (price TP)", win_t, "net545"),
                        ("backtest RULE545 (HH refused) — today's pricer", win5, "net"),
                        ("real batch 20 (cohort.csv: 17 fills + 3 HH shadows, today's stack)", real_ok, "cohort_net"),
                        ("real batch 20 re-priced here from their own fills", real_ok, "rp_net")):
        st = stats(x[col])
        dd = x.te // DAY
        lo, hi = day_boot(x[col].values, dd.values) if len(x) else (np.nan, np.nan)
        rows.append(dict(set=lab, N=st["N"], days=int(dd.nunique()), WR=st["WR"], avg=st["avg"], sum=st["sum"], ci90_lo=lo, ci90_hi=hi))
    say(md(pd.DataFrame(rows)))
    chk = (RF.cohort_net - RF.rp_net).abs()
    say(f"\npricer check: re-pricing the 20 real rows here vs cohort.csv — |Δ| ≤ 0.05 pt on {(chk <= 0.05).sum()} / {chk.notna().sum()} (max {chk.max():.2f})")
    # ── matching (same pair, entry within ± 1 h = the same confirm close; ± 48 h = a different bar)
    used, M = set(), []
    for r in RF.itertuples():
        c = win_t[(win_t.pair == r.pair)]
        c = c.assign(gap=(c.te - r.te).abs()).sort_values("gap")
        c = c[~c.key.isin(used)]
        if len(c) and c.gap.iloc[0] <= 48 * HR:
            b = c.iloc[0]
            used.add(b.key)
            M.append(dict(pair=r.pair, kind=r.kind, match=("same bar" if b.gap <= HR else f"{(r.te - b.te) / HR:+.1f} h"), te_real=r.te, te_bt=int(b.te),
                          E_real=r.E, E_bt=b.E, bt_why=b.why, bt_net=b.net, rp_why=r.rp_why, rp_net=r.rp_net, rp_gross=r.rp_gross, rp_fees=r.rp_fees,
                          rp_fund=r.rp_fund, bt_fund=b.fund, booked=r.pnl_percentage, booked_why=r.close_reason, b_gross=r.b_gross, b_fees=r.b_fees,
                          b_fund=r.b_fund, cohort_net=r.cohort_net))
        else:
            M.append(dict(pair=r.pair, kind=r.kind, match="REAL-ONLY", te_real=r.te, E_real=r.E, rp_why=r.rp_why, rp_net=r.rp_net, cohort_net=r.cohort_net,
                          booked=r.pnl_percentage, booked_why=r.close_reason))
    M = pd.DataFrame(M)
    btonly = win_t[~win_t.key.isin(used)].copy()
    mt = M[M.match != "REAL-ONLY"].copy()
    ro = M[M.match == "REAL-ONLY"].copy()
    say("\n### Parity table (batch window, TODAY stack)\n")
    tab = [dict(group="matched — backtest side", **stats(mt.bt_net)), dict(group="matched — real side (re-priced, today's exit)", **stats(mt.rp_net)),
           dict(group="real-only (live took it, backtest didn't)", **stats(ro.cohort_net)),
           dict(group="backtest-only (backtest took it, live didn't)", **stats(btonly.net))]
    say(md(pd.DataFrame(tab)))
    # backtest-only: why live did not take it
    L, span = live_ledger()
    reas = []
    for r in btonly.itertuples():
        g = L[(L.pair == r.pair) & ((L.spike_ms - (int(r.spike_ts))).abs() <= 3 * HR)]
        if not len(g):
            g2 = L[(L.pair == r.pair) & ((L.t_ms - r.te).abs() <= 4 * DAY)]
            rs = "no live FLATBASE ledger row for this spike" + (f" (pair seen: {', '.join(sorted(set(g2.gate)))})" if len(g2) else "")
        else:
            last = g.sort_values("t_ms").iloc[-1]
            rs = f"{last.gate}: {str(last.fb_reason)[:110]}" if str(last.fb_reason) != "nan" else str(last.gate)
        reas.append(rs)
    btonly["live_reason"] = reas
    if len(btonly):
        say(f"\nbacktest-only fills and the live ledger's reason (decisions exports {span[0]:%m-%d %H:%M} → {span[1]:%m-%d %H:%M} UTC):\n")
        say(md(btonly.assign(entry=pd.to_datetime(btonly.te, unit="ms").dt.strftime("%m-%d %H:%M"))[
            ["pair", "entry", "why", "net", "hh", "dist_base", "funding_rate_pct", "live_reason"]]))
    # real-only: why the backtest did not take it
    if len(ro):
        rsn = []
        for r in ro.itertuples():
            g = ET[(ET.pair == r.pair) & (ET.cf_entry_t.fillna(ET.s4_t).sub(r.te_real).abs() <= 48 * HR)]
            if not len(g):
                g0 = ET[(ET.pair == r.pair) & (ET.spike_ts.between(r.te_real - 6 * DAY, r.te_real))]
                rsn.append("no episode in the walk" if not len(g0) else f"episode {g0.iloc[-1].status} (no confirm entry within 48 h)")
            else:
                q = g.iloc[0]
                why = q.status
                if why == "TRADE":
                    why = f"TRADE but dist_base {q.dist_base:.2f} / funding {q.funding_rate_pct} / exit {q.cf_today_why}"
                rsn.append(f"{why}; bt entry {pd.to_datetime(q.cf_entry_t, unit='ms'):%m-%d %H:%M}" if q.cf_entry_t == q.cf_entry_t else why)
        ro["bt_reason"] = rsn
        say("\nreal-only fills and why the backtest did not take them:\n")
        say(md(ro.assign(entry=pd.to_datetime(ro.te_real, unit="ms").dt.strftime("%m-%d %H:%M"))[["pair", "kind", "entry", "rp_why", "cohort_net", "bt_reason"]]))
    # matched: gap decomposition (GO-LIVE ③)
    if len(mt):
        mt["entry_gap_px"] = (mt.E_real / mt.E_bt - 1) * 100            # + = live sold higher (better for a short)
        mt["g_entry"] = mt.rp_net - mt.bt_net                             # price + timing of the entry, both on today's exit
        rf = mt.kind == "real fill"
        mt["g_exit"] = np.where(rf, mt.b_gross - mt.rp_gross, np.nan)
        mt["g_fees"] = np.where(rf, -(mt.b_fees - mt.rp_fees), np.nan)
        mt["g_fund"] = np.where(rf, mt.b_fund - mt.rp_fund, np.nan)
        mt["g_total_booked"] = np.where(rf, mt.booked - mt.bt_net, np.nan)
        mt["flip"] = np.select([(mt.bt_why == "TP") & (mt.rp_why == "STOP"), (mt.bt_why == "STOP") & (mt.rp_why == "TP")], ["bt TP → live STOP", "bt STOP → live TP"], "")
        say("\n### Matched fills — gap per fill (real − backtest, % of notional)\n")
        say(md(mt.assign(entry=pd.to_datetime(mt.te_real, unit="ms").dt.strftime("%m-%d %H:%M"))[
            ["pair", "kind", "entry", "match", "entry_gap_px", "bt_why", "bt_net", "rp_why", "rp_net", "booked_why", "booked", "g_entry", "g_exit", "g_fees", "g_fund", "flip"]]))
        s_ = mt[["g_entry", "g_exit", "g_fees", "g_fund"]].mean()
        say(f"\nmean gap (matched {len(mt)}; exit / fees / funding on the {int(rf.sum())} real fills only): entry {s_.g_entry:+.2f} · exit {s_.g_exit:+.2f} · "
            f"fees {s_.g_fees:+.2f} · funding {s_.g_fund:+.2f} · entry price {mt.entry_gap_px.mean():+.3f} % · "
            f"net flips bt TP → live STOP {int((mt.flip == 'bt TP → live STOP').sum())} · bt STOP → live TP {int((mt.flip == 'bt STOP → live TP').sum())} · "
            f"same exit reason {(mt.bt_why == mt.rp_why).mean():.0%}")
        same = mt[mt.bt_why == mt.rp_why]
        say(f"same-outcome mean gap (booked − backtest, real fills): {(same.booked - same.bt_net)[same.kind == 'real fill'].mean():+.2f} pt on "
            f"{int((same.kind == 'real fill').sum())} fills (GO-LIVE ③ bar: ≥ −0.15)")
    M.to_csv(os.path.join(OUTD, "parity_matches.csv"), index=False)
    btonly.to_csv(os.path.join(OUTD, "backtest_only.csv"), index=False)
    # ── ④ regime table
    say("\n## ④ Backtest by BTC regime (1d EMA50 vs EMA200 on the last closed day × BTC ≤ −20 % from its 30-day high), day units\n")
    for lab, x in (("TODAY stack (HH off), today's pricer", T), ("RULE545 (HH refused), the 545's pricer — the table B29_FB_3D used", T5)):
        rows = []
        col = "net" if lab.startswith("TODAY") else "net545"
        for reg_, g in x.groupby("regime"):
            for per, gg in (("≤ 11-17", g[g.te < BATCH0]), ("11-18 → 12-11", g[g.te >= BATCH0]), ("all", g)):
                if not len(gg):
                    continue
                st = stats(gg[col])
                lo, hi = day_boot(gg[col].values, (gg.te // DAY).values)
                rows.append(dict(regime=reg_, period=per, N=st["N"], days=int((gg.te // DAY).nunique()), WR=st["WR"], avg=st["avg"], ci90_lo=lo, ci90_hi=hi))
        say(f"\n**{lab}**\n\n" + md(pd.DataFrame(rows)))
    return M, btonly


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="run")
    ap.add_argument("--procs", type=int, default=8)
    A = ap.parse_args()
    if A.stage == "data":
        stage_data()
    elif A.stage == "recon":
        stage_recon(A.procs)
    else:
        stage_run()
        with open(os.path.join(OUTD, "tables.md"), "w") as f:
            f.write("\n".join(MD) + "\n")
