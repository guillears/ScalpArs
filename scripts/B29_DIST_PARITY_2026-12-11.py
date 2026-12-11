#!/usr/bin/env python3
"""B29 DISTRIBUTION_SHORT parity — is the batch result (11-18 → 12-11: 17 kept real fills, 35 % · −0.02 %/fill) the MARKET or a
live-vs-backtest GAP? Research only, no bot / config change.  CLAUDE.md GO-LIVE PROTOCOL ③.

The DIST backtest (reports/DIST_WL_2026-11-18_trades.csv.gz, kept on today's stack = reports/B29_DIST_WL_2026-12-11_data/
backtest_kept_ids.csv, 1,493 fills) is the chain
  exh_expand_realis.spikes_one (every bar-rule spike, 72 h windows) → unified_short_build._work (every 15m close in the window: VSW15,
  vol24 ≥ $20 M, ATR15, rsi1h, metrics top_pos_chg4h, funding at entry, LIVE exit = TP min(20×ATR15, 10 %) maker through by 1 tick /
  stop min(1.5×ATR15, 6 %) gap-aware / 24 h, real funding) → dist_wl_build (L1 = g_VSW15 ∧ top_pos_chg4h ≤ −0.01097, one position per pair
  on the LIVE exit, unified_short_lib.net: slip 0.10 / side taker, fees 0.05 + 0.05 taker | 0.02 maker) → B29_DIST_WL.backtest (today's stack:
  rsi1h ≥ 74.07, DL 651 crash-funding block = BTC ≤ −20 % under its 30 d high (prior day) ∧ fund_last ≥ 0.005 %).
This script re-uses those modules UNCHANGED (imported, not copied) with data sources APPENDED (5m klines 11-01 → 12-11: the
HT_UNIVERSE 12-09 data.binance.vision cache + the B29_FB_PARITY fapi tail, read-only + an own fapi tail for pairs neither holds;
data.binance.vision daily metrics; fapi fundingRate), re-runs the whole chain over 2023-07 → 2026-12-11 and
  ① VALIDATES: the extended run must reproduce the 1,493 kept rows with entry < 2026-11-18 (pair, entry_ms, net);
  ② same-day parity vs the 17 real kept fills + the 4 real fills DL 651 blocks today (flagged): matched / real-only / backtest-only and why;
     matched: entry time + price gap, exit reason, P&L gap split entry / exit / fees / funding, net flips;
  ③ backtest 11-18 → 12-11 overall vs real;
  ④ backtest by BTC daily trend (1d EMA50 vs EMA200, prior day) × BTC ≤ −20 % under its 30 d high, day units, 90 % day bootstrap.
Network (data stages only): fapi 5m klines tail / BTC 1d / fundingRate / exchangeInfo (used-weight header read on every call, pause > 700,
stop on 418 / 429, the shared cooldown file honoured) + data.binance.vision daily metrics zips (no weight).
Usage: venv/bin/python -I scripts/B29_DIST_PARITY_2026-12-11.py --stage data|spikes|rows|meta|rows2|run [--procs 6]"""
import argparse
import glob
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

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "scripts"))
sys.path.insert(0, R)
import unified_short_build as UB          # noqa: E402  (patches TB.K5M_SRC / FUND_SRC exactly like the builder)
import unified_short_lib as L             # noqa: E402

TB = UB.TB
TAG = "B29_DIST_PARITY_2026-12-11"
OUTD = os.path.join(R, "reports", TAG + "_data")
K5 = os.path.join(OUTD, "k5m")
FUND = os.path.join(OUTD, "funding")
MET = os.path.join(OUTD, "metrics")       # reports/*/metrics* → read by ta_wl_features.metrics_frame like every other cache
ROWS = os.path.join(OUTD, "rows")
TB.K5M_SRC.append(K5)                     # the change to the rebuild: an extra (latest, overriding) 5m source → 12-11
TB.FUND_SRC.append(FUND)                  # + the Nov / Dec funding settlements
HT_ADD = os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_data", "k5m_add")
FB_K5 = os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "k5m")   # read-only (another study's cache)
EXPORT = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-11_13-20-11.csv")
B28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "today_stack.csv")
KEPT = os.path.join(R, "reports", "B29_DIST_WL_2026-12-11_data", "backtest_kept_ids.csv")
BAR, M15, HR, DAY = 300_000, 900_000, 3_600_000, 86_400_000
B0 = int(pd.Timestamp("2026-11-18").value // 10**6)
B1 = int(pd.Timestamp("2026-12-11 13:21").value // 10**6)      # the export time
THR, RSI_MIN, CRASH_DD, CRASH_F = -0.01097, 74.07, -20.0, 0.005
UA = {"User-Agent": "Mozilla/5.0 (research client)"}
os.makedirs(OUTD, exist_ok=True)


# ───────────────────────────── network (budgeted) ─────────────────────────────
class Budget:
    used = 0


def fapi(path, tries=4):
    for k in range(tries):
        try:
            return _fapi(path)
        except (TimeoutError, urllib.error.URLError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) or k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def _fapi(path):
    import binance_cooldown as BC
    if BC.active():
        raise SystemExit("shared Binance cooldown active — stopping")
    if Budget.used > 700:
        time.sleep(61 - time.time() % 60)
        Budget.used = 0
    try:
        with urllib.request.urlopen(urllib.request.Request("https://fapi.binance.com" + path, headers=UA), timeout=30) as r:
            w = r.headers.get("X-MBX-USED-WEIGHT-1M") or r.headers.get("x-mbx-used-weight-1m")
            body = json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code in (418, 429):
            raise SystemExit(f"fapi {e.code} — stopped (Retry-After {e.headers.get('Retry-After')})")
        if e.code == 400:
            return None
        raise
    if w is None:
        if not path.startswith(("/futures/data/", "/fapi/v1/fundingRate")):
            raise SystemExit("no used-weight header — stopped")
        time.sleep(0.5)                                     # /futures/data/* carries no weight header (own 1000 / 5 min / IP limit)
        return body
    Budget.used = int(w)
    time.sleep(0.12)
    return body


def vision(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def tradfi():
    try:
        return set(json.load(open(os.path.join(R, "reports", "FRENZY_FLATBASE_SHORT_2026-10-22_data", "symbols.json"))).get("tradfi", []))
    except Exception:
        return set()


def universe():
    have = set()
    for d in TB.K5M_SRC[:-1] + [HT_ADD]:
        have |= {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(d, "*USDT.csv"))}
    return sorted(p for p in have - {"BTCUSDT", "ETHUSDT"} - tradfi() if p.isascii())


# ───────────────────────────── stage data: 5m klines 11-01 → now ─────────────────────────────
def stage_data():
    os.makedirs(K5, exist_ok=True)
    now = int(time.time() * 1000) // BAR * BAR
    nov1 = int(pd.Timestamp("2026-11-01").value // 10**6)
    pairs = universe()
    print("universe", len(pairs), flush=True)
    nfetch = 0
    for k, p in enumerate(pairs):
        f = os.path.join(K5, p + ".csv")
        if os.path.exists(f + ".done"):
            continue
        parts = []
        for src in (HT_ADD, FB_K5):
            s = os.path.join(src, p + ".csv")
            if os.path.exists(s) and (src != FB_K5 or os.path.exists(s + ".done")):
                x = pd.read_csv(s)
                parts.append(x[x.open_time >= nov1])
        if not parts or not sum(len(x) for x in parts):
            open(f + ".done", "w").close()          # not alive in November (HT 12-09 cache holds every live pair) → nothing to add
            continue
        d = pd.concat(parts)
        st = int(d.open_time.max()) + BAR
        rows = []
        while st < now - BAR:
            r = fapi(f"/fapi/v1/klines?symbol={p}&interval=5m&startTime={st}&limit=1000")
            nfetch += 1
            if not r:
                break
            rows += r
            if len(r) < 1000:
                break
            st = int(r[-1][0]) + BAR
        if rows:
            parts.append(pd.DataFrame([(int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]), float(x[7])) for x in rows],
                                      columns=["open_time", "o", "h", "l", "c", "vol", "qvol"]))
        d = pd.concat(parts).drop_duplicates("open_time", keep="last").sort_values("open_time")
        d = d[d.open_time + BAR <= now]
        d[["open_time", "o", "h", "l", "c", "vol", "qvol"]].to_csv(f, index=False)
        open(f + ".done", "w").close()
        if k % 50 == 0:
            print(time.strftime("%H:%M:%S"), k, len(pairs), p, "own fapi calls", nfetch, "weight", Budget.used, flush=True)
    s0 = int(pd.Timestamp("2023-01-01").value // 10**6)
    r = fapi(f"/fapi/v1/klines?symbol=BTCUSDT&interval=1d&startTime={s0}&limit=1500")
    pd.DataFrame([(int(x[0]), float(x[2]), float(x[3]), float(x[4])) for x in r], columns=["open_time", "h", "l", "c"]).to_csv(
        os.path.join(OUTD, "btc1d.csv"), index=False)
    print("data done · own fapi kline calls", nfetch, flush=True)


# ───────────────────────────── stage spikes: exh_expand_realis.spikes_one unchanged ─────────────────────────────
def stage_spikes(procs):
    import multiprocessing as mp
    import exh_expand_realis as XR
    import study_frenzy_swing_short_walk as W
    skip = W.blacklist()
    have = set()
    for d in TB.K5M_SRC:
        have |= {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(d, "*USDT.csv"))}
    out = []
    with mp.get_context("fork").Pool(procs) as pool:
        for r in pool.imap_unordered(XR.spikes_one, [(p, skip) for p in sorted(have)], chunksize=4):
            out += r
    df = pd.DataFrame(out)
    df = df[df.spike_ms >= pd.Timestamp("2023-07-01").value // 10**6].sort_values(["pair", "on_ms"])
    df["off_ms"] = df.spike_ms + 24 * HR; df["chk_ms"] = df.on_ms; df["chk_vwap"] = np.nan; df["src"] = "allspikes"
    df.to_csv(os.path.join(OUTD, "allspk_ext.csv"), index=False)
    old = pd.read_csv(os.path.join(R, "reports", "EXHAUSTION_EXPAND_data", "allspk_meta.csv"))
    cut = int(pd.Timestamp("2026-11-15").value // 10**6)
    a = set(zip(old.pair[old.spike_ms < cut], old.on_ms[old.spike_ms < cut]))
    b = set(zip(df.pair[df.spike_ms < cut], df.on_ms[df.spike_ms < cut]))
    msg = (f"spikes ext {len(df)} (pairs {df.pair.nunique()}) · before 11-15: old {len(a)} · new {len(b)} · both {len(a & b)} · "
           f"old-only {len(a - b)} · new-only {len(b - a)} · after 11-15 new {int((df.spike_ms >= cut).sum())}")
    print(msg, flush=True)
    open(os.path.join(OUTD, "spikes_check.txt"), "w").write(msg + "\n")


# ───────────────────────────── stage rows: unified_short_build._work unchanged ─────────────────────────────
def _job(a):
    p, eps = a
    fo = os.path.join(ROWS, p + ".pkl")
    if os.path.exists(fo):
        os.remove(fo)
    try:
        return UB._work(p, eps, None, fo)
    except Exception as e:  # noqa
        print("ERR", p, repr(e), flush=True)
        return p, 0


def stage_rows(procs, only=None):
    import multiprocessing as mp
    import study_frenzy_swing_short_walk as W
    os.makedirs(ROWS, exist_ok=True)
    skip = W.blacklist()
    E = pd.read_csv(os.path.join(OUTD, "allspk_ext.csv"))
    E = E[~E.pair.isin(skip) & ~E.pair.isin(["BTCUSDT", "ETHUSDT"]) & E.pair.map(lambda s: s.isascii())]
    pairs = sorted(E.pair.unique()) if only is None else sorted(set(only) & set(E.pair))
    jobs = [(q, E[E.pair == q]) for q in pairs]
    jobs.sort(key=lambda j: -len(j[1]))
    t0 = time.time(); tot = 0
    with mp.get_context("fork").Pool(procs) as pool:
        for k, (q, n) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
            tot += max(n, 0)
            if k % 50 == 0:
                print(time.strftime("%H:%M:%S"), k, len(jobs), q, n, tot, f"{time.time() - t0:.0f}s", flush=True)
    print("rows done", tot, flush=True)


def load_rows(paths=None):
    fs = paths or sorted(glob.glob(os.path.join(ROWS, "*.pkl")))
    X = pd.concat([pd.read_pickle(f) for f in fs], ignore_index=True)
    X = X[X.entry_ms >= L.TS("2023-07-01")].reset_index(drop=True)
    X["day"] = (X.entry_ms // DAY).astype(np.int64)
    X["pair"] = X.pair.astype("category")
    return X


# ───────────────────────────── stage meta: metrics + funding for the new-period candidates ─────────────────────────────
def stage_meta():
    os.makedirs(MET, exist_ok=True); os.makedirs(FUND, exist_ok=True)
    X = load_rows()
    C = X[X.g_VSW15.values & (X.entry_ms.values >= B0 - DAY)]
    need = sorted({(str(p), d) for p, T in zip(C.pair, C.entry_ms)
                   for d in {pd.Timestamp(T - 5 * HR, unit="ms").strftime("%Y-%m-%d"), pd.Timestamp(T, unit="ms").strftime("%Y-%m-%d")}})
    print("VSW15 candidates ≥ 11-17:", len(C), "pairs", C.pair.nunique(), "metric pair-days", len(need), flush=True)
    miss = []
    for k, (p, d) in enumerate(need):
        f = os.path.join(MET, f"{p}.{d}.csv")
        if os.path.exists(f + ".none"):
            miss.append((p, d)); continue
        if os.path.exists(f):
            continue
        z = vision(f"https://data.binance.vision/data/futures/um/daily/metrics/{p}/{p}-metrics-{d}.zip")
        if z is None:
            open(f + ".none", "w").close(); miss.append((p, d)); continue
        with zipfile.ZipFile(io.BytesIO(z)) as zz:
            open(f, "wb").write(zz.read(zz.namelist()[0]))
    # days the archive does not hold yet → fapi top-position ratio (5m) in the archive's column layout (other metrics NaN)
    for p in sorted({p for p, _ in miss}):
        days = sorted(d for q, d in miss if q == p)
        s = int(pd.Timestamp(days[0]).value // 10**6); e = int(pd.Timestamp(days[-1]).value // 10**6) + DAY
        out = []
        while s < e:
            r = fapi(f"/futures/data/topLongShortPositionRatio?symbol={p}&period=5m&startTime={s}&endTime={min(e, s + 500 * BAR) - 1}&limit=500")
            if not r:
                s += 500 * BAR; continue
            out += r; s = int(r[-1]["timestamp"]) + BAR
        if out:
            df = pd.DataFrame(dict(create_time=pd.to_datetime([int(a["timestamp"]) for a in out], unit="ms").strftime("%Y-%m-%d %H:%M:%S"),
                                   symbol=p, sum_open_interest=np.nan, sum_open_interest_value=np.nan,
                                   count_toptrader_long_short_ratio=np.nan,
                                   sum_toptrader_long_short_ratio=[float(a["longShortRatio"]) for a in out],
                                   count_long_short_ratio=np.nan, sum_taker_long_short_vol_ratio=np.nan))
            df.to_csv(os.path.join(MET, f"{p}.fapi_tail.csv"), index=False)
    # metrics_frame globs PAIR.YYYY-MM-DD.csv → store the fapi tail per day
    for f in glob.glob(os.path.join(MET, "*.fapi_tail.csv")):
        df = pd.read_csv(f); p = os.path.basename(f).split(".")[0]
        for d, g in df.groupby(df.create_time.str[:10]):
            o = os.path.join(MET, f"{p}.{d}.csv")
            if not os.path.exists(o):
                g.to_csv(o, index=False)
    print("metrics: archive misses", len(miss), "(fapi tail used)", flush=True)
    s0 = int(pd.Timestamp("2026-10-25").value // 10**6)
    for p in sorted({str(p) for p in C.pair}):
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
    json.dump(sorted({str(p) for p in C.pair}), open(os.path.join(OUTD, "meta_pairs.json"), "w"))
    print("meta done", flush=True)


# ───────────────────────────── run: selection on today's stack, validation, parity, regimes ─────────────────────────────
def btc_daily():
    b = pd.read_csv(os.path.join(OUTD, "btc1d.csv"))
    b["d"] = pd.to_datetime(b.open_time, unit="ms")
    b = b.set_index("d")
    dd = ((b.c / b.h.rolling(30).max() - 1) * 100).shift(1)        # DIST_DEEP_DIVE.btc_dd (prior closed day)
    e50 = b.c.ewm(span=50, adjust=False).mean(); e200 = b.c.ewm(span=200, adjust=False).mean()
    bull = (e50 > e200).shift(1)                                      # prior closed day
    return dd, bull


def select(X, dd):
    vsw = X.g_VSW15.values
    frozen = vsw & (X.top_pos_chg4h.values <= THR)
    ii = L.one_pos(X, np.nonzero(frozen)[0], "LIVE")
    S = X.iloc[ii].copy()
    S["net"] = L.net(X, ii, "LIVE")
    S["fee_slip"] = S.net - S.LIVE_r.astype(float) - S.LIVE_f.astype(float)
    S["d"] = pd.to_datetime(S.entry_ms, unit="ms").dt.floor("D")
    S["dd30"] = S.d.map(dd)
    S["rsi_ok"] = S.rsi1h >= RSI_MIN
    S["crash_blk"] = (S.dd30 <= CRASH_DD).fillna(False) & (S.fund_last >= CRASH_F - 1e-9)
    S["kept"] = S.rsi_ok & ~S.crash_blk
    return S.reset_index(drop=True), frozen


def line(v):
    v = pd.Series(v, dtype=float).dropna()
    return f"{len(v)} · WR {(v > 0).mean() * 100:.0f} % · avg {v.mean():+.2f}" if len(v) else "0"


def dayboot(v, day, B=4000, seed=11):
    v = np.asarray(v, float); day = np.asarray(day)
    if len(v) == 0:
        return np.nan, np.nan
    u = np.unique(day); g = {d: v[day == d] for d in u}
    rng = np.random.default_rng(seed); m = np.empty(B)
    for b in range(B):
        pick = rng.choice(u, len(u))
        x = np.concatenate([g[d] for d in pick]); m[b] = x.mean()
    return np.quantile(m, 0.05), np.quantile(m, 0.95)


def real_fills():
    o = pd.read_csv(EXPORT, low_memory=False)
    d = o[(o.entry_strategy == "DISTRIBUTION_SHORT") & (o.status == "CLOSED")].copy()
    d["op"] = pd.to_datetime(d.opened_at)
    d = d[d.op >= pd.Timestamp("2026-11-18")]
    b = pd.read_csv(B28); b = b[b.s == "DISTRIBUTION_SHORT"].copy()
    b["k"] = b.op.astype(str).str.replace(" ", "T").str[:19]
    blk = set(zip(b.k[b.blk.notna()], b.pair[b.blk.notna()]))
    d["blocked_651"] = [(str(k).replace(" ", "T")[:19], p) in blk for k, p in zip(d.opened_at, d.pair)]
    d["net"] = pd.to_numeric(d.pnl_percentage, errors="coerce")
    d["notional"] = d.entry_price * d.quantity
    d["fee_pct"] = d.total_fee / d.notional * 100
    d["fund_pct"] = d.funding_fee_usd.fillna(0) / d.notional * 100
    d["gross"] = -(d.exit_price / d.entry_price - 1) * 100
    d["T"] = np.array([x.value // 10**6 for x in d.op], dtype="int64") // M15 * M15                   # the 15m close the signal fired on
    d["why"] = np.where(d.close_reason.str.contains("TP"), "TP", np.where(d.close_reason.str.contains("STOP"), "STOP", d.close_reason))
    return d.sort_values("op").reset_index(drop=True)


def stage_run():
    P = []
    pr = lambda *a: (print(*a), P.append(" ".join(str(x) for x in a)))  # noqa: E731
    dd, bull = btc_daily()
    X = load_rows()
    S, frozen = select(X, dd)
    S["bull"] = S.d.map(bull)
    S["era"] = np.where(S.entry_ms < B0, "OLD", "NEW")
    S.to_csv(os.path.join(OUTD, "selected_rows.csv"), index=False,
             columns=["pair", "entry_ms", "ep_on_ms", "is15", "rsi1h", "top_pos_chg4h", "vol24", "atr15_pct", "fund_last", "LIVE_r", "LIVE_k",
                      "LIVE_x", "LIVE_f", "net", "dd30", "bull", "rsi_ok", "crash_blk", "kept", "era"])
    # ① validation vs the 1,493 kept rows
    K0 = pd.read_csv(KEPT)
    old = S[S.kept & (S.entry_ms < B0)]
    a = K0.set_index(["pair", "entry_ms"]).net; b = old.set_index([old.pair.astype(str), "entry_ms"]).net
    both = a.index.intersection(b.index)
    same_net = (np.abs(a.loc[both].values - b.loc[both].values) <= 0.01).sum()
    pr(f"VALIDATION (entry < 11-18): reference kept {len(a)} · rebuilt kept {len(b)} · matched (pair, entry) {len(both)} "
       f"({len(both) / len(a) * 100:.1f} % of ref) · net within 0.01 % {same_net} ({same_net / max(len(both), 1) * 100:.1f} %) · "
       f"ref-only {len(a.index.difference(b.index))} · rebuilt-only {len(b.index.difference(a.index))}")
    pr(f"  ref {line(a)} · rebuilt {line(b)}")
    val = dict(ref=len(a), rebuilt=len(b), matched=len(both), same_net=int(same_net))
    # ② parity
    N = S[(S.entry_ms >= B0) & (S.entry_ms < B1)].copy()
    NK = N[N.kept]
    D = real_fills()
    pr(f"\nNEW 11-18 → 12-11 13:21 backtest (L1 one-pos): all {line(N.net)} · kept today's stack {line(NK.net)} · "
       f"RSI-blocked {int((~N.rsi_ok).sum())} · crash-blocked {int((N.rsi_ok & N.crash_blk).sum())}")
    pr(f"REAL: kept {line(D.net[~D.blocked_651])} · DL 651 blocked {line(D.net[D.blocked_651])}")
    # candidates for the why of unmatched: every VSW15 row of the pair near T
    V = X[X.g_VSW15.values & (X.entry_ms.values >= B0 - DAY)].copy()
    V["frozen"] = V.top_pos_chg4h <= THR
    rows = []
    used = set()
    for r in D.itertuples():
        m = N[(N.pair.astype(str) == r.pair) & (np.abs(N.entry_ms - r.T) <= M15)]
        rec = dict(pair=r.pair, opened_at=str(r.op), blocked_651=r.blocked_651, real_net=r.net, real_why=r.why, real_entry=r.entry_price,
                   decision=r.entry_dist_decision_price, real_gross=r.gross, real_fee=r.fee_pct, real_fund=r.fund_pct,
                   real_rsi1h=r.entry_dist_rsi1h, real_pos4h=r.entry_dist_pos_chg_4h)
        if len(m):
            q = m.iloc[0]; used.add((str(q.pair), int(q.entry_ms)))
            O = X.loc[(X.pair.astype(str) == r.pair) & (X.entry_ms == q.entry_ms)]
            rec.update(bt_entry_ms=int(q.entry_ms), bt_kept=bool(q.kept), bt_rsi1h=float(q.rsi1h), bt_pos4h=float(q.top_pos_chg4h),
                       bt_net=float(q.net), bt_why={0: "TP", 1: "STOP", 2: "TIME", 3: "OPEN"}[int(q.LIVE_k)], bt_gross=float(q.LIVE_r),
                       bt_fund=float(q.LIVE_f), bt_feeslip=float(q.fee_slip), bt_crash=bool(q.crash_blk))
            rec["status"] = "matched" if q.kept == (not r.blocked_651) else "matched (stack differs)"
        else:
            v = V[(V.pair.astype(str) == r.pair) & (np.abs(V.entry_ms - r.T) <= M15)]
            if not (X.pair.astype(str) == r.pair).any():
                why = "pair not in the backtest spike universe (no spike window / blacklist / data)"
            elif not len(X[(X.pair.astype(str) == r.pair) & (np.abs(X.entry_ms - r.T) <= M15)]):
                why = "no backtest row at T: bar outside every 72 h spike window or vol24 < $20 M / ATR"
            elif not len(v):
                why = "backtest row exists but VSW15 did not fire (15m vol mult / red-bar rule on the 5m-built candle)"
            elif not v.frozen.any():
                pv = v.top_pos_chg4h.iloc[0]
                why = f"VSW15 fired but top_pos_chg4h {pv:+.4f} {'unreadable' if not np.isfinite(pv) else '> −0.01097'} (metrics)"
            else:
                why = "L1 fired but one-position-per-pair: the backtest was already in an earlier fill on the pair"
            rec["status"] = "real-only"; rec["why"] = why
        rows.append(rec)
    M = pd.DataFrame(rows)
    BO = NK[[(str(p), int(t)) not in used for p, t in zip(NK.pair, NK.entry_ms)]].copy()
    bo_why = []
    lv = D.groupby("pair").op.apply(list).to_dict()
    for q in BO.itertuples():
        busy = [t for t in lv.get(str(q.pair), []) if abs((t.value // 10**6) - q.entry_ms) <= DAY]
        bo_why.append("live had a DIST position / fill on the pair within 24 h" if busy else
                      "no live fill: live universe (Frenzy spike detection / episode) or live data / filters at T — no live stamp to say which")
    BO["why"] = bo_why
    M.to_csv(os.path.join(OUTD, "parity_real.csv"), index=False)
    BO.to_csv(os.path.join(OUTD, "parity_backtest_only.csv"), index=False)
    N.to_csv(os.path.join(OUTD, "new_rows.csv"), index=False)
    # ③ gap decomposition on matched kept fills (both sides kept)
    G = M[(M.status == "matched") & ~M.blocked_651].copy()
    if len(G):
        bo = []
        for r in G.itertuples():
            k = TB.load(r.pair)
            bo.append(float(k[1][np.searchsorted(k[0], r.bt_entry_ms)]))
        G["bt_open"] = bo
        G["entry_gap_pct"] = (G.real_entry / G.bt_open - 1) * 100            # + = real sold higher (good for a short)
        G["decision_vs_open_pct"] = (G.decision / G.bt_open - 1) * 100
        G["entry_delay_s"] = [(pd.Timestamp(r.opened_at).value // 10**6 - r.bt_entry_ms) / 1000 for r in G.itertuples()]
        G["gap"] = G.real_net - G.bt_net
        G["d_entry"] = G.entry_gap_pct + 0.10                                 # vs the backtest's entry = open − 0.10 slip
        G["bt_fee"] = np.where(G.bt_why == "TP", 0.07, 0.10)                  # 0.05 taker in + 0.02 maker | 0.05 taker out (slip apart)
        G["d_fees"] = G.bt_fee - G.real_fee
        G["d_fund"] = G.real_fund - G.bt_fund
        G["d_exit"] = G.gap - G.d_entry - G.d_fees - G.d_fund
        G["same_exit"] = G.real_why == G.bt_why
        G["flip"] = (G.bt_net > 0) & (G.real_net <= 0)
        G["flip_rev"] = (G.bt_net <= 0) & (G.real_net > 0)
        G.to_csv(os.path.join(OUTD, "parity_matched.csv"), index=False)
    # set breakdown (each side on its own stack: real = live stamps, backtest = the study's fund_last / prior-day dd30)
    D2 = D.merge(M[["pair", "opened_at", "status", "bt_kept", "bt_net", "bt_crash"]].assign(opened_at=lambda z: pd.to_datetime(z.opened_at)),
                 left_on=["pair", "op"], right_on=["pair", "opened_at"], how="left", suffixes=("", "_m"))
    D2["live_crash"] = (D2.entry_btc_off30d_high_pct <= CRASH_DD) & (D2.entry_funding_rate >= CRASH_F / 100 - 1e-12)
    rk, bk = ~D2.blocked_651, D2.bt_kept.fillna(False).astype(bool)
    sets = {"both kept (matched)": (rk & bk), "real kept · backtest crash-blocked": (rk & ~bk), "real blocked (DL 651) · backtest blocked": (~rk & ~bk),
            "real blocked · backtest kept": (~rk & bk)}
    pr("\nSETS (real fill ↔ backtest row at the same 15m close; every real fill has a backtest L1 row)")
    for nm, m in sets.items():
        pr(f"  {nm}: real {line(D2.net[m])} · backtest same fills {line(D2.bt_net[m])}")
    pr(f"  backtest-only kept (no live fill): {line(BO.net)} · live had the pair busy {int(BO.why.str.startswith('live had').sum())}")
    pr(f"  live crash flag from stamps (premiumIndex funding at decision) vs backtest flag (last SETTLED funding): agree "
       f"{int((D2.live_crash == D2.bt_crash).sum())} / {len(D2)}")
    if len(G):
        pr(f"\nMATCHED both-kept N {len(G)}: real Σ {G.real_net.sum():+.2f} avg {G.real_net.mean():+.2f} · backtest Σ {G.bt_net.sum():+.2f} "
           f"avg {G.bt_net.mean():+.2f} · gap avg {G.gap.mean():+.3f} = entry {G.d_entry.mean():+.3f} + exit {G.d_exit.mean():+.3f} + fees "
           f"{G.d_fees.mean():+.3f} + funding {G.d_fund.mean():+.3f} · same exit reason {int(G.same_exit.sum())}/{len(G)} · flips bt TP→live stop "
           f"{int(G.flip.sum())} · reverse {int(G.flip_rev.sum())} · entry delay median {G.entry_delay_s.median():.0f} s · entry vs bar open "
           f"median {G.entry_gap_pct.median():+.2f} % (decision price vs open median {G.decision_vs_open_pct.median():+.2f} %)")
    # ④ regime table on all kept backtest fills incl. the new days
    KK = S[S.kept & (S.entry_ms < B1)].copy()
    KK["crash"] = KK.dd30 <= CRASH_DD
    reg = []
    for (bl, cr), g in KK.groupby([KK.bull.map({True: "BTC bull (EMA50>200)", False: "BTC bear (EMA50<200)"}), KK.crash]):
        lo, hi = dayboot(g.net.values, g.day.values)
        go = g[g.entry_ms < B0]
        lo_o, hi_o = dayboot(go.net.values, go.day.values)
        reg.append(dict(trend=bl, crash=("≤ −20 %" if cr else "> −20 %"), N=len(g), days=g.day.nunique(), WR=(g.net > 0).mean() * 100,
                        avg=g.net.mean(), lo90=lo, hi90=hi, old_N=len(go), old_avg=go.net.mean(), old_lo90=lo_o, old_hi90=hi_o,
                        new_N=int((g.entry_ms >= B0).sum()),
                        new_avg=g.net[g.entry_ms >= B0].mean() if (g.entry_ms >= B0).any() else np.nan))
    RG = pd.DataFrame(reg)
    RG.to_csv(os.path.join(OUTD, "regime_table.csv"), index=False)
    pr("\nREGIME"); pr(RG.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    json.dump(val, open(os.path.join(OUTD, "validation.json"), "w"))
    open(os.path.join(OUTD, "run_log.txt"), "w").write("\n".join(P) + "\n")
    pd.set_option("display.width", 250)
    print(M.to_string())
    print(BO[["pair", "entry_ms", "net", "LIVE_k", "rsi1h", "why"]].to_string())
    if len(G):
        print(G[["pair", "opened_at", "entry_delay_s", "entry_gap_pct", "real_why", "bt_why", "real_net", "bt_net", "d_entry", "d_exit",
                 "d_fees", "d_fund"]].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="run")
    ap.add_argument("--procs", type=int, default=6)
    A = ap.parse_args()
    if A.stage == "data":
        stage_data()
    elif A.stage == "spikes":
        stage_spikes(A.procs)
    elif A.stage == "rows":
        stage_rows(A.procs)
    elif A.stage == "meta":
        stage_meta()
    elif A.stage == "rows2":
        stage_rows(A.procs, only=json.load(open(os.path.join(OUTD, "meta_pairs.json"))))
    else:
        stage_run()
