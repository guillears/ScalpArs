#!/usr/bin/env python3
"""B29 EXHAUSTION_SHORT parity — is the EXH backtest a faithful model of what the live bot does? (operator 12-12). Research only:
no bot / config / test change.  CLAUDE.md GO-LIVE PROTOCOL ③.  Method and report structure copied from B29_DIST_PARITY_2026-12-11.

THE BACKTEST IN USE — reports/BATCH28_REVIEW_2026-12-09_data/exh_crowded_2d.pkl (2,302 rows, 2024-06 → 2026-11-16) — is the chain
  FRENZY episodes (study_frenzy_swing_short_walk.walk = the validated live-engine walk; episode metas D ∪ C ∪ U1)
  → exh_expand_build.work (every 5m bar in each episode window spike → +72 h with vol24 ≥ $20 M ∧ vol_decay ≥ 0.40; RSI14X 15m, ATR15, q5,
    spot-share change from spot 15m klines)
  → REF rule (EXHAUSTION_EXPAND 'REF|*': complete 15m close ∧ RSI 70 → ≤ 70 ∧ vol_decay ≥ 0.6366 ∧ spot share scorable ∧ ssc < −0.0066)
  → one position per pair under the OLD exit B|tp10|S2|24 = BASELINE_TRADES_EXHAUSTION_2026-11-18.csv (3,998 rows; its builder is not in
    git — the rebuild below reproduces it with the TP_GRID 1m engine's REF cell = TP min(20×ATR15, 10 %) / SL min(1.5×ATR15, 6 %) / 24 h)
  → DL 582 EXH_SSC_OIVOL block (ssc > −0.0366 ∧ OI_usd ÷ vol24 > 0.128; OI = metrics sum_open_interest_value, create_time ∈ [T−30, T−5 min])
  → TP_GRID_2026-11-20_EXH_sim cell F7 (1m path: stop first on the HIGH at max(stop, open), maker TP 7 % one tick through, 24 h, real funding;
    net = r + f − s − 0.05 − (s + 0.05 | 0.02), s = max(slip_of(q5), 0.10))  (EXH_SPIKE_AGE.load_bt)
  → BEAR80 (EXH_BREADTH bear % > 80) ∨ EARLY_SPIKE (hours since spike < 0.5) blocked, one position per pair under F7 (RUNNER_EXH_HT)
  → + BTC last settled funding (btc_fund; < 0 = the DL 694 CROWDED_SHORTS block, which the pickle keeps as a column, not a filter).
This script re-uses those modules UNCHANGED (imported, not copied) with data sources APPENDED (5m klines 11-01 → now: the B29_DIST_PARITY
k5m read-only + an own fapi tail; spot 15m for the new candidate pair-months from data.binance.vision monthly / daily + api.binance.com for
today; metrics OI from data.binance.vision daily + fapi openInterestHist for days not yet archived; fapi fundingRate; futures 1m from
data.binance.vision daily + fapi for recent days), re-runs the whole chain and
  ① VALIDATES: the rebuilt chain must reproduce BASELINE_TRADES (pair, entry_ms, exit_ms) and the pickle rows with entry < 2026-11-17
     (pair, entry_ms, net);
  ② EXTENDS through 2026-12-12 and runs SAME-DAY PARITY vs the 65 live EXH fills (export 12-12 18:16) and the live decision journal rows
     (EXHAUSTION, 12-06 → 12-12): matched / live-only / backtest-only with the reason; matched: entry time + price gap, exit reason, P&L gap
     split entry / exit / fees / funding, net flips; filter decisions backtest vs live exh_block on the same signals;
  ③ backtest vs live 11-18 → 12-12 on today's filters, and the 3 h run-up ≤ 7.09 % subset (futures 1m, the batch's pre3h definition);
Network (data / meta stages only): fapi klines / fundingRate / openInterestHist (used-weight header read on every weighted call, pause above
700, stop on 418 / 429, the shared cooldown file honoured), api.binance.com spot klines for today only, data.binance.vision zips (no weight).
Usage: venv/bin/python -I scripts/B29_EXH_PARITY_2026-12-12.py --stage data|walk|rows|spot|rows2|meta|run [--procs 8]"""
import argparse
import glob
import importlib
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
TAG = "B29_EXH_PARITY_2026-12-12"
OUTD = os.path.join(R, "reports", TAG + "_data")
os.makedirs(OUTD, exist_ok=True)
os.environ["EXH_D"] = OUTD                # exh_expand_build writes its rows to OUTD/rows (its own D); every source stays as the module sets it
sys.path.insert(0, os.path.join(R, "scripts"))
sys.path.insert(0, R)
import exh_expand_build as XB             # noqa: E402  (patches frenzy_ta_build K5M_SRC / FUND_SRC exactly like the builder)
TPG = importlib.import_module("TP_GRID_2026-11-20_EXH_sim")   # noqa: E402  (patches nospot_exit_sim: F7 engine + 1m loaders)
import study_frenzy_swing_short_walk as W  # noqa: E402
BR = importlib.import_module("EXH_BREADTH_2026-11-25")      # noqa: E402  (bear % = the bot's breadth statistic)
S, XD, TB = TPG.S, TPG.XD, XB.TB

K5 = os.path.join(OUTD, "k5m")
SPOT = os.path.join(OUTD, "spot")
FUND = os.path.join(OUTD, "funding")
MET = os.path.join(OUTD, "met")
K1 = os.path.join(OUTD, "k1m")
for _d in (K5, SPOT, FUND, MET, K1, os.path.join(OUTD, "rows")):
    os.makedirs(_d, exist_ok=True)
TB.K5M_SRC.append(K5)                     # the only change to the chain: an extra (latest, overriding) 5m source → today
TB.FUND_SRC.append(FUND)                  # + Nov / Dec funding settlements
XB.SPOT_DIRS.append(SPOT)                 # + Nov / Dec spot 15m quote volume for the new candidates
W.SRC = W.SRC + [os.path.join(R, "reports", "FRENZY_FLATBASE_SHORT_2026-10-22_data", "k5m"),
                 os.path.join(R, "reports", "POST_FRENZY_PATHS_2026-11-17_data", "k5m"),
                 os.path.join(R, "reports", "OOS_REAL_FLATBASE_data", "k5m"), K5]     # = oos_real_flatbase_recon's walk sources + the tail
W.T0 = pd.Timestamp("2024-06-01").value // 10**6

DIST_K5 = os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "k5m")     # read-only (another study's cache, 11-01 → 12-11 15:40)
HT_ADD = os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_data", "k5m_add")
ORDERS = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-12_18-16-53.csv")
DECIS = os.path.join(R, "exports_archive", "scalpars_decisions_paper_2026-12-12_18-17-03.csv")
PICKLE = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl")
BASELINE = os.path.join(R, "reports", "BASELINE_TRADES_EXHAUSTION_2026-11-18.csv")
BREADTH = os.path.join(R, "reports", "EXH_BREADTH_2026-11-25_trades.csv")
BTCF = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "btc_funding_2024.pkl")
KEPT_LIVE = os.path.join(R, "reports", "TP45_RECHECK_2026-12-12_fills.csv")           # today's-filter flag of the 65 fills (EXH 52 kept)
META = dict(D=os.path.join(R, "reports", "EXHAUSTION_EXPAND_data", "episodes_meta_D.csv"),
            C=os.path.join(R, "reports", "SPOT_SHARE_DEEP_data", "episodes_meta.csv"),
            U1=os.path.join(R, "reports", "FRENZY_TA_CATALOG_data", "episodes_meta.csv"))
BAR, M15, MIN, HR, DAY = 300_000, 900_000, 60_000, 3_600_000, 86_400_000
TS = lambda s: int(pd.Timestamp(s).value // 10**6)        # noqa: E731
B0 = TS("2026-11-17")                     # validation / extension boundary
BATCH0 = TS("2026-11-18")
CUT_EP = TS("2026-11-10")                 # episode union: catalog (U1) spikes < CUT_EP, the extended walk ≥ CUT_EP
TP7_DEPLOY = TS("2026-11-21 20:59:49")    # DL 609: live exit TP min(20×ATR, 10) → TP 7
VD, SSC, OIV_SSC, OIV = 0.6366, -0.0066, -0.0366, 0.128
BEAR_MAX, H_MIN, RUNUP_CUT = 80.0, 0.5, 7.09
UA = {"User-Agent": "Mozilla/5.0 (research client)"}


# ───────────────────────────── network (budgeted) ─────────────────────────────
class Budget:
    used = 0
    calls = 0


def _get(base, path, weighted=True, tries=4):
    import binance_cooldown as BC
    if BC.active():
        raise SystemExit("shared Binance cooldown active — stopping")
    if Budget.used > 700:
        time.sleep(61 - time.time() % 60)
        Budget.used = 0
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, headers=UA), timeout=30) as r:
                w = r.headers.get("X-MBX-USED-WEIGHT-1M") or r.headers.get("x-mbx-used-weight-1m")
                body = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                raise SystemExit(f"{base} {e.code} — stopped (Retry-After {e.headers.get('Retry-After')})")
            if e.code == 400:
                return None
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))
        except (TimeoutError, urllib.error.URLError, ConnectionError):
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))
    Budget.calls += 1
    if w is None:
        if weighted:
            raise SystemExit("no used-weight header on a weighted endpoint — stopped")
        time.sleep(0.5)                   # /futures/data/* and fundingRate: own per-IP limits, no weight header
        return body
    Budget.used = int(w)
    time.sleep(0.12)
    return body


def fapi(path):
    return _get("https://fapi.binance.com", path, weighted=not path.startswith(("/futures/data/", "/fapi/v1/fundingRate")))


def spot_api(path):
    return _get("https://api.binance.com", path)


def vision(url):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (403, 418, 429):
                raise SystemExit(f"vision {e.code} — stopped")
            time.sleep(3 * (k + 1))
        except Exception:
            time.sleep(3 * (k + 1))
    return None


def zip_rows(z):
    zz = zipfile.ZipFile(io.BytesIO(z))
    lines = zz.open(zz.namelist()[0]).read().decode().strip().split("\n")
    if lines and not lines[0][:1].isdigit():
        lines = lines[1:]
    return [ln.split(",") for ln in lines if ln]


def ms(x):
    x = int(float(x))
    return x // 1000 if x > 10**14 else x                    # vision spot files are in µs since 2025


# ───────────────────────────── stage data: 5m tail → now, BTC funding ─────────────────────────────
def stage_data():
    now = int(time.time() * 1000) // BAR * BAR
    pairs = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(DIST_K5, "*USDT.csv")))
    pairs += ["BTCUSDT", "ETHUSDT"]
    print("pairs", len(pairs), flush=True)
    for k, p in enumerate(pairs):
        f = os.path.join(K5, p + ".csv")
        if os.path.exists(f + ".done"):
            continue
        src = os.path.join(HT_ADD if p in ("BTCUSDT", "ETHUSDT") else DIST_K5, p + ".csv")
        d = pd.read_csv(src)
        d = d[d.open_time >= TS("2026-11-01")]
        if not len(d):
            open(f + ".done", "w").close(); continue
        st, rows = int(d.open_time.max()) + BAR, []
        while st < now - BAR:
            r = fapi(f"/fapi/v1/klines?symbol={p}&interval=5m&startTime={st}&limit=499")
            if not r:
                break
            rows += r
            if len(r) < 499:
                break
            st = int(r[-1][0]) + BAR
        if rows:
            d = pd.concat([d, pd.DataFrame([(int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]), float(x[7])) for x in rows],
                                           columns=["open_time", "o", "h", "l", "c", "vol", "qvol"])])
        d = d.drop_duplicates("open_time", keep="last").sort_values("open_time")
        d = d[d.open_time + BAR <= now]
        d[["open_time", "o", "h", "l", "c", "vol", "qvol"]].to_csv(f, index=False)
        open(f + ".done", "w").close()
        if k % 100 == 0:
            print(time.strftime("%H:%M:%S"), k, len(pairs), p, "calls", Budget.calls, "weight", Budget.used, flush=True)
    F = pd.read_pickle(BTCF)
    out, st = [], int(F.t.max()) + 1
    while True:
        r = fapi(f"/fapi/v1/fundingRate?symbol=BTCUSDT&startTime={st}&limit=1000") or []
        out += [(int(a["fundingTime"]), float(a["fundingRate"])) for a in r]
        if len(r) < 1000:
            break
        st = int(r[-1]["fundingTime"]) + 1
    pd.concat([F, pd.DataFrame(out, columns=["t", "r"])]).drop_duplicates("t").sort_values("t").to_csv(os.path.join(OUTD, "btc_funding.csv"), index=False)
    print("data done · calls", Budget.calls, flush=True)


# ───────────────────────────── stage walk: the FRENZY walk unchanged, all pairs, T0 2024-06-01 ─────────────────────────────
def _walk(args):
    p, skip = args
    try:
        eps = W.walk(p, skip)
    except Exception as e:  # noqa
        print("ERR", p, repr(e), flush=True)
        return []
    out = []
    for e in eps:
        t = e["t"]; on, off = int(e["on_i"]), int(e["off_i"])
        out.append(dict(pair=p, on_ms=int(t[on]), spike_ms=int(e["spike_ts"]),
                        off_ms=int(t[off]) if off < len(t) else int(t[-1]) + BAR, alive=bool(e["alive"])))
    return out


def stage_walk(procs):
    import multiprocessing as mp
    skip = W.blacklist()
    pairs = sorted({os.path.basename(f)[:-4] for d in W.SRC for f in glob.glob(os.path.join(d, "*USDT.csv"))} - {"BTCUSDT", "ETHUSDT"})
    out = []
    t0 = time.time()
    with mp.get_context("fork").Pool(procs) as pool:
        for k, r in enumerate(pool.imap_unordered(_walk, [(p, skip) for p in pairs], chunksize=4)):
            out += r
            if k % 200 == 0:
                print(k, len(pairs), len(out), f"{time.time() - t0:.0f}s", flush=True)
    E = pd.DataFrame(out).sort_values(["pair", "on_ms"])
    E.to_csv(os.path.join(OUTD, "walk_episodes.csv"), index=False)
    U = pd.read_csv(META["U1"])
    a0, a1 = TS("2026-06-01"), U.spike_ms.max() - 3 * DAY       # overlap window (catalog complete there)
    u = set(zip(U.pair[(U.spike_ms >= a0) & (U.spike_ms < a1)], U.spike_ms[(U.spike_ms >= a0) & (U.spike_ms < a1)]))
    w = set(zip(E.pair[(E.spike_ms >= a0) & (E.spike_ms < a1)], E.spike_ms[(E.spike_ms >= a0) & (E.spike_ms < a1)]))
    msg = (f"walk episodes {len(E)} (pairs {E.pair.nunique()}) · overlap 2026-06-01 → {pd.Timestamp(a1, unit='ms')}: catalog {len(u)} · "
           f"walk {len(w)} · both {len(u & w)} · catalog-only {len(u - w)} · walk-only {len(w - u)} · new spikes ≥ {pd.Timestamp(CUT_EP, unit='ms').date()}: "
           f"{int((E.spike_ms >= CUT_EP).sum())}")
    print(msg, flush=True)
    open(os.path.join(OUTD, "walk_check.txt"), "w").write(msg + "\n")
    pd.DataFrame(sorted(u - w), columns=["pair", "spike_ms"]).assign(side="catalog_only").pipe(
        lambda a: pd.concat([a, pd.DataFrame(sorted(w - u), columns=["pair", "spike_ms"]).assign(side="walk_only")])).to_csv(
        os.path.join(OUTD, "walk_overlap_diff.csv"), index=False)


def episodes():
    """D ∪ C ∪ U1 (exh_expand_build.episodes) with U1 cut at CUT_EP and the extended walk's episodes from CUT_EP on."""
    a = pd.read_csv(META["D"]).assign(u="D"); b = pd.read_csv(META["C"]).assign(u="C"); c = pd.read_csv(META["U1"]).assign(u="U1")
    n = pd.read_csv(os.path.join(OUTD, "walk_episodes.csv")).assign(u="N")
    c = c[c.spike_ms < CUT_EP]; n = n[n.spike_ms >= CUT_EP]
    return pd.concat([a, b, c, n[["pair", "on_ms", "spike_ms", "off_ms", "u"]]], ignore_index=True)


# ───────────────────────────── stage rows: exh_expand_build.work unchanged ─────────────────────────────
def _job(a):
    p, eps, skip = a
    fo = os.path.join(OUTD, "rows", p + ".pkl")
    if os.path.exists(fo):
        os.remove(fo)
    try:
        return XB.work((p, eps, skip))
    except Exception as e:  # noqa
        print("ERR", p, repr(e), flush=True)
        return p, 0


def stage_rows(procs, only=None):
    import multiprocessing as mp
    skip = W.blacklist()
    E = episodes()
    pairs = sorted(E.pair.unique()) if only is None else sorted(set(only) & set(E.pair))
    jobs = [(q, E[E.pair == q], skip) for q in pairs]
    jobs.sort(key=lambda j: -len(j[1]))
    t0 = time.time(); tot = 0
    with mp.get_context("fork").Pool(procs) as pool:
        for k, (q, n) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
            tot += max(n, 0)
            if k % 100 == 0:
                print(time.strftime("%H:%M:%S"), k, len(jobs), q, n, tot, f"{time.time() - t0:.0f}s", flush=True)
    print("rows done", tot, flush=True)


def load_rows():
    X = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(os.path.join(OUTD, "rows", "*.pkl")))], ignore_index=True)
    return X[X.entry_ms >= TS("2023-07-01")].reset_index(drop=True)


def ref_mask(X, spot=True):
    m = X.fr.values & X.is15.values & X.RSI15.values & (np.nan_to_num(X.vd.values, nan=-1) >= VD)
    if spot:
        s = X.ssc.values.astype(float)
        m &= np.isfinite(s) & (s < SSC)
    return m


# ───────────────────────────── stage spot: spot 15m quote volume for the new candidate pair-months ─────────────────────────────
def spot_sym(p):                          # frenzy_early_data._spot_sym (the study's mapping)
    if p.startswith("1000000"):
        return p[7:]
    return p[4:] if p.startswith("1000") else p


def stage_spot():
    X = load_rows()
    C = X[ref_mask(X, spot=False) & (X.entry_ms >= TS("2026-11-01"))]
    need = sorted({(str(p), pd.Timestamp(int(t), unit="ms").strftime("%Y-%m")) for p, t in zip(C.pair, C.entry_ms)}
                  | {(str(p), pd.Timestamp(int(t) - 26 * HR, unit="ms").strftime("%Y-%m")) for p, t in zip(C.pair, C.entry_ms)})
    print("spot candidates", len(C), "pair-months", len(need), flush=True)
    now = int(time.time() * 1000) // M15 * M15
    today = pd.Timestamp(now, unit="ms").strftime("%Y-%m-%d")
    def one(pm):
        p, m = pm
        f = os.path.join(SPOT, f"{p}.{m}.csv")
        if os.path.exists(f):
            return
        s = spot_sym(p); rows = []
        z = vision(f"https://data.binance.vision/data/spot/monthly/klines/{s}/15m/{s}-15m-{m}.zip")
        if z:
            rows = [(ms(r[0]), float(r[7])) for r in zip_rows(z)]
        else:
            d0 = pd.Timestamp(m + "-01"); d1 = min(d0 + pd.offsets.MonthBegin(1), pd.Timestamp(today))
            any_day = False
            for d in pd.date_range(d0, d1 - pd.Timedelta(days=1)):
                z = vision(f"https://data.binance.vision/data/spot/daily/klines/{s}/15m/{s}-15m-{d:%Y-%m-%d}.zip")
                if z:
                    any_day = True; rows += [(ms(r[0]), float(r[7])) for r in zip_rows(z)]
            if any_day or m == today[:7]:     # days not archived yet (yesterday / today) → spot API
                st = max([r[0] for r in rows], default=int(pd.Timestamp(m + "-01").value // 10**6) - M15) + M15
                if st < now:
                    r = spot_api(f"/api/v3/klines?symbol={s}&interval=15m&startTime={st}&limit=1000")
                    if r:
                        rows += [(int(x[0]), float(x[7])) for x in r if int(x[0]) + M15 <= now]
        if rows:
            pd.DataFrame(rows, columns=["open_time", "qv"]).drop_duplicates("open_time").sort_values("open_time").to_csv(f, index=False)
        else:
            open(f, "w").write("no spot\n")   # header-less file = tried, no spot market (spot_frame convention)
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(one, need))
    print("spot done · spot API calls", Budget.calls, flush=True)
    json.dump(sorted({p for p, _ in need}), open(os.path.join(OUTD, "spot_pairs.json"), "w"))


# ───────────────────────────── stage meta: OI · funding · 1m · breadth ─────────────────────────────
def oi_day(p, ds):
    """5m sum_open_interest_value for one UTC day: data.binance.vision daily metrics (create_time label), else fapi openInterestHist
    (snapshot timestamp) for days not archived yet. Cached; a fapi day is cached only once complete."""
    f = os.path.join(MET, f"{p}.{ds}.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    z = vision(f"https://data.binance.vision/data/futures/um/daily/metrics/{p}/{p}-metrics-{ds}.zip")
    if z:
        x = pd.read_csv(io.BytesIO(zipfile.ZipFile(io.BytesIO(z)).read(zipfile.ZipFile(io.BytesIO(z)).namelist()[0])))
        o = pd.DataFrame(dict(ct=pd.to_datetime(x.create_time).values.astype("datetime64[ms]").astype("int64"),
                              oi=pd.to_numeric(x.sum_open_interest_value, errors="coerce"), src="vision"))
        o.to_csv(f, index=False)
        return o
    t0 = TS(ds); now = int(time.time() * 1000)
    out, s = [], t0
    while s < min(t0 + DAY, now):
        r = fapi(f"/futures/data/openInterestHist?symbol={p}&period=5m&startTime={s}&endTime={min(t0 + DAY, s + 400 * BAR) - 1}&limit=500")
        if not r:
            s += 400 * BAR; continue
        out += [(int(a["timestamp"]), float(a["sumOpenInterestValue"])) for a in r]
        s = int(r[-1]["timestamp"]) + BAR
    o = pd.DataFrame(out, columns=["ct", "oi"]).assign(src="fapi")
    if t0 + DAY + HR < now and len(o):
        o.to_csv(f, index=False)
    return o


def oi_at(p, T):
    """the latest OI row with T − 30 min ≤ time ≤ T − 5 min (the DL 582 rule; vision create_time after the 11-16 label fix = snapshot)."""
    ds = {pd.Timestamp(T - 30 * MIN, unit="ms").strftime("%Y-%m-%d"), pd.Timestamp(T - 5 * MIN, unit="ms").strftime("%Y-%m-%d")}
    x = pd.concat([oi_day(p, d) for d in sorted(ds)])
    x = x[(x.ct >= T - 30 * MIN) & (x.ct <= T - 5 * MIN) & (x.oi > 0)]
    return float(x.sort_values("ct").oi.iloc[-1]) if len(x) else np.nan


def k1m_day(p, ds):
    """futures 1m for one UTC day (t, o, h, l, c): data.binance.vision daily klines, else fapi; a fapi day is cached only once complete."""
    f = os.path.join(K1, p, ds + ".csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    z = vision(f"https://data.binance.vision/data/futures/um/daily/klines/{p}/1m/{p}-1m-{ds}.zip")
    if z:
        x = pd.DataFrame([(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in zip_rows(z)], columns=["t", "o", "h", "l", "c"])
        x.to_csv(f, index=False)
        return x
    t0 = TS(ds); now = int(time.time() * 1000)
    rows, s = [], t0
    while s < min(t0 + DAY, now - MIN):
        r = fapi(f"/fapi/v1/klines?symbol={p}&interval=1m&startTime={s}&endTime={t0 + DAY - 1}&limit=1000")
        if not r:
            break
        rows += [(int(a[0]), float(a[1]), float(a[2]), float(a[3]), float(a[4])) for a in r if int(a[0]) + MIN <= now]
        s = int(r[-1][0]) + MIN
        if len(r) < 1000:
            break
    x = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c"])
    if t0 + DAY + 10 * MIN < now and len(x) >= 1440:
        x.to_csv(f, index=False)
    return x


def k1m(p, a, b):
    days = pd.date_range(pd.Timestamp(a, unit="ms").normalize(), pd.Timestamp(b - 1, unit="ms").normalize())
    x = pd.concat([k1m_day(p, f"{d:%Y-%m-%d}") for d in days])
    x = x.drop_duplicates("t").sort_values("t")
    return x[(x.t >= a) & (x.t < b)]


def funding(p):
    f = os.path.join(FUND, p + ".csv")
    if os.path.exists(f):
        return
    out, st = [], TS("2026-10-25")
    while True:
        r = fapi(f"/fapi/v1/fundingRate?symbol={p}&startTime={st}&limit=1000") or []
        out += [(int(a["fundingTime"]), float(a["fundingRate"])) for a in r]
        if len(r) < 1000:
            break
        st = int(r[-1]["fundingTime"]) + 1
    pd.DataFrame(out, columns=["t", "rate"]).to_csv(f, index=False)
    time.sleep(0.6)


def live_fills():
    o = pd.read_csv(ORDERS, low_memory=False)
    d = o[(o.entry_strategy == "EXHAUSTION_SHORT") & (o.status == "CLOSED")].copy()
    d["op"] = pd.to_datetime(d.opened_at)
    d["T"] = np.array([x.value // 10**6 for x in d.op], dtype="int64") // M15 * M15
    d["net"] = pd.to_numeric(d.pnl_percentage, errors="coerce")
    d["notional"] = d.entry_price * d.quantity
    d["fee_pct"] = d.total_fee / d.notional * 100
    d["fund_pct"] = d.funding_fee_usd.fillna(0) / d.notional * 100        # + = received (pnl% = gross − fee + this; checked)
    d["gross"] = -(d.exit_price / d.entry_price - 1) * 100
    d["why"] = np.where(d.close_reason.str.contains("TP"), "TP", np.where(d.close_reason.str.contains("STOP"), "STOP",
                        np.where(d.close_reason.str.contains("HOLD|TIME"), "TIME", d.close_reason)))
    k = pd.read_csv(KEPT_LIVE); k = k[k.sleeve == "EXH"]
    keep = dict(zip(zip(k.pair, k.opened_at.astype(str).str[:19]), k.kept))
    d["kept_today"] = [keep.get((p, str(x)[:19])) for p, x in zip(d.pair, d.opened_at)]
    return d.sort_values("op").reset_index(drop=True)


def stage_meta():
    X = load_rows()
    m = ref_mask(X) & (X.entry_ms >= B0 - DAY)
    C = X[m].copy()
    print("new REF candidates", len(C), "pairs", C.pair.nunique(), flush=True)
    L = live_fills()
    oi = []
    for r in C.itertuples():
        oi.append(oi_at(str(r.pair), int(r.entry_ms)))
    C["oi_usd"] = oi
    C[["pair", "entry_ms", "oi_usd"]].to_csv(os.path.join(OUTD, "oi_new.csv"), index=False)
    print("OI read", int(np.isfinite(C.oi_usd).sum()), "of", len(C), "· calls", Budget.calls, flush=True)
    for p in sorted(set(C.pair.astype(str)) | set(L.pair)):
        funding(p)
    print("funding done · calls", Budget.calls, flush=True)
    now = int(time.time() * 1000) // MIN * MIN
    for p, t in list(zip(C.pair.astype(str), C.entry_ms)) + list(zip(L.pair, L["T"])):
        k1m(p, int(t) - 3 * HR - HR, min(int(t) + 25 * HR, now))
    print("1m done · calls", Budget.calls, flush=True)
    # breadth (bear %) at the new candidates' entries — EXH_BREADTH functions unchanged, universe = pairs alive in November
    times, b0 = BR.need_times(C.entry_ms.values)
    pairs = sorted({os.path.basename(f)[:-4] for f in glob.glob(os.path.join(K5, "*USDT.csv"))})
    import multiprocessing as mp
    with mp.get_context("fork").Pool(8) as pool:
        res = list(pool.imap_unordered(BR.pair_reads, [(p, times) for p in pairs], chunksize=4))
    bear, _bull, n = BR.breadth(res, times); ti = {t: k for k, t in enumerate(times)}
    pd.DataFrame(dict(pair=C.pair.astype(str).values, entry_ms=C.entry_ms.values, bear=[bear[ti[t]] for t in b0],
                      n_univ=[n[ti[t]] for t in b0])).to_csv(os.path.join(OUTD, "bear_new.csv"), index=False)
    # live fills too (parity of the breadth rebuild vs the entry_bear_pct stamp)
    times, b0 = BR.need_times(L["T"].values)
    with mp.get_context("fork").Pool(8) as pool:
        res = list(pool.imap_unordered(BR.pair_reads, [(p, times) for p in pairs], chunksize=4))
    bear, _bull, n = BR.breadth(res, times); ti = {t: k for k, t in enumerate(times)}
    pd.DataFrame(dict(pair=L.pair.values, T=L["T"].values, bear=[bear[ti[t]] for t in b0])).to_csv(os.path.join(OUTD, "bear_live.csv"), index=False)
    print("meta done · calls", Budget.calls, flush=True)


# ───────────────────────────── run ─────────────────────────────
def one_pos(pair, T, X, valid):          # = dist_exit_eval.one_pos = exh_expand_eval.one_pos (greedy, pair then time)
    ii = np.nonzero(valid)[0]
    o = np.lexsort((T[ii], pair[ii])); ii = ii[o]
    keep = []; lp = None; busy = -1
    for i in ii:
        if pair[i] != lp:
            lp = pair[i]; busy = -1
        if T[i] < busy:
            continue
        keep.append(i); busy = X[i]
    m = np.zeros(len(pair), bool); m[keep] = True
    return m


def _sim(a):
    """TP_GRID cells REF (old exit, TP min(20×ATR15, 10 %)) + F7 on one pair's rows (engine unchanged). new=True → the 1m path from this
    study's futures 1m cache (one1m); else the study's own 1m caches (exact re-run)."""
    p, rows, new = a
    CL = [c for c in TPG.cells() if c["name"] in ("REF", "F7")]
    assert [c["name"] for c in CL] == ["REF", "F7"]
    one = None
    if new:
        now = int(time.time() * 1000) // MIN * MIN
        x = k1m(p, int(rows.entry_ms.min()) - HR, min(int(rows.entry_ms.max()) + 26 * HR, now))
        if not len(x):
            return p, None
        one = (x.t.values.astype("int64"), x.o.values, x.h.values, x.l.values, x.c.values)
    out, _ = S.run_rows(p, rows, CL, one1m=one)
    return p, out


def sim(Bs, new, procs):
    import multiprocessing as mp
    Bs = Bs.reset_index(drop=True).copy(); Bs["xi"] = np.arange(len(Bs))
    jobs = [(str(p), g[["xi", "entry_ms", "atrp", "slip"]], new) for p, g in Bs.groupby("pair", observed=True)]
    res = {}
    if new:                               # network may be touched (1m tail) → serial: macOS forbids CoreFoundation after fork()
        it = map(_sim, jobs)
    else:
        pool = mp.get_context("fork").Pool(procs); it = pool.imap_unordered(_sim, jobs, chunksize=2)
    for p, out in it:
        if out is not None:
            for i, xi in enumerate(out["xi"]):
                res[int(xi)] = tuple(float(out["r"][i, j]) for j in (0, 1)) + tuple(int(out["k"][i, j]) for j in (0, 1)) + \
                    tuple(int(out["xm"][i, j]) for j in (0, 1)) + tuple(float(out["f"][i, j]) for j in (0, 1)) + (bool(out["ok"][i]), bool(out["src1m"][i]))
    cols = ["r10", "r7", "k10", "k7", "xm10", "xm7", "f10", "f7", "ok7", "src1m"]
    miss = (np.nan, np.nan, -1, -1, -1, -1, np.nan, np.nan, False, False)
    for j, c in enumerate(cols):
        Bs[c] = [res.get(i, miss)[j] for i in Bs.xi]
    s = np.maximum(Bs.slip.values.astype(float), 0.10)
    for e in ("7", "10"):
        tk = Bs["k" + e].values != 0
        Bs["net" if e == "7" else "net10"] = Bs["r" + e] + Bs["f" + e] - s - 0.05 - np.where(tk, s + 0.05, 0.02)
    return Bs


def spike_of(Bs, E):
    """the FRENZY spike owning each row: the pair's latest episode with on_ms ≤ the signal bar (exh_expand_build: the latest on owns the bar)."""
    out = np.full(len(Bs), np.nan)
    for p, g in Bs.groupby("pair", observed=True):
        e = E[E.pair == p].sort_values("on_ms")
        if not len(e):
            continue
        k = np.searchsorted(e.on_ms.values, g.entry_ms.values - BAR, side="right") - 1
        ok = k >= 0
        v = np.full(len(g), np.nan); v[ok] = e.spike_ms.values[k[ok]]
        out[g.index.values] = v
    return out


def say(P, *a):
    s = " ".join(str(x) for x in a); print(s, flush=True); P.append(s)


def line(v):
    v = pd.Series(v, dtype=float).dropna()
    return f"{len(v)} · {(v > 0).mean() * 100:.0f} % · {v.mean():+.2f} · Σ {v.sum():+.1f}" if len(v) else "0"


def pre3h(p, T):
    x = k1m(p, int(T) - 3 * HR, int(T))
    return (x.c.values[-1] / x.o.values[0] - 1) * 100 if len(x) > 150 else np.nan


def stage_run(procs):
    P = []
    X = load_rows()
    E = episodes()
    m = ref_mask(X)
    C = X[m].copy().reset_index(drop=True)
    C["pair"] = C.pair.astype(str)
    say(P, f"REF candidates (rebuilt): {len(C)} · entry < 11-17 {int((C.entry_ms < B0).sum())} · ≥ 11-17 {int((C.entry_ms >= B0).sum())}")
    # ── REF (old exit, 1m) + F7 for every candidate; the baseline's one position runs on REF
    C["slip"] = XD.slip_of(C.q5.values)
    Ch = sim(C[C.entry_ms < B0], False, procs)
    Cn = sim(C[C.entry_ms >= B0 - 3 * DAY], True, procs)
    C = pd.concat([Ch, Cn[Cn.entry_ms >= B0]], ignore_index=True).sort_values(["pair", "entry_ms"]).reset_index(drop=True)
    C["old_x"] = C.xm10
    C["base"] = one_pos(C.pair.values, C.entry_ms.values, C.old_x.values, C.ok7.values & (C.k10.values >= 0))
    Bl = pd.read_csv(BASELINE)
    kb = dict(zip(zip(Bl.pair, Bl.entry_ms), zip(Bl.exit_ms, Bl.dl582_block, Bl.oi_vol)))
    old = C[C.base & (C.entry_ms < B0)]
    ka = set(zip(old.pair, old.entry_ms))
    both = ka & set(kb)
    same_x = sum(1 for p, t, x in zip(old.pair, old.entry_ms, old.old_x) if (p, t) in kb and kb[(p, t)][0] == x)
    rb = C[C.entry_ms < B0]
    rb_all = set(zip(rb.pair, rb.entry_ms))
    say(P, f"① BASELINE (3,998 rows, entry ≤ 11-16): rebuilt REF candidates contain {len(set(kb) & rb_all)} / {len(kb)} · after the old-exit one "
           f"position: rebuilt {len(ka)} · both {len(both)} ({len(both) / len(kb) * 100:.1f} %) · same exit bar {same_x} / {len(both)} · "
           f"baseline-only {len(set(kb) - ka)} · rebuilt-only {len(ka - set(kb))}")
    VAL = dict(baseline=len(kb), baseline_in_cands=len(set(kb) & rb_all), rebuilt_base=len(ka), base_both=len(both), base_same_exit=int(same_x))
    pd.DataFrame(sorted(set(kb) - ka), columns=["pair", "entry_ms"]).assign(side="baseline_only").pipe(
        lambda a: pd.concat([a, pd.DataFrame(sorted(ka - set(kb)), columns=["pair", "entry_ms"]).assign(side="rebuilt_only")])).to_csv(
        os.path.join(OUTD, "val_baseline_diff.csv"), index=False)
    # ── DL 582: history from the baseline column (its OI source), new rows from this study's OI read
    Bs = C[C.base].copy().reset_index(drop=True)
    on = pd.read_csv(os.path.join(OUTD, "oi_new.csv"))
    oin = dict(zip(zip(on.pair, on.entry_ms), on.oi_usd))
    Bs["oi_usd"] = [oin.get((p, int(t)), np.nan) for p, t in zip(Bs.pair, Bs.entry_ms)]
    Bs["oi_vol"] = np.where(Bs.entry_ms >= B0, Bs.oi_usd / Bs.vol24.astype(float),
                            [kb.get((p, int(t)), (0, False, np.nan))[2] for p, t in zip(Bs.pair, Bs.entry_ms)])
    blk582 = (Bs.ssc.astype(float) > OIV_SSC) & (Bs.oi_vol > OIV)            # unread OI → fail-open (as live)
    hist582 = np.array([kb.get((p, int(t)), (0, None, 0))[1] for p, t in zip(Bs.pair, Bs.entry_ms)], dtype=object)
    agree = [(bool(a) == bool(b)) for a, b, t in zip(blk582, hist582, Bs.entry_ms) if t < B0 and b is not None]
    say(P, f"  DL 582 on history: the rule on the baseline's own oi_vol agrees with its dl582_block on {sum(agree)} / {len(agree)}")
    Bs["dl582"] = np.where((Bs.entry_ms < B0) & pd.notna(hist582), hist582.astype(object), blk582).astype(bool)
    # ── F7 sim: history rows with the study's own 1m caches (exact re-run), new rows with futures 1m from this study's cache
    K = Bs[~Bs.dl582 & (Bs.entry_ms >= TS("2024-06-02"))].copy().reset_index(drop=True)
    K["spike"] = spike_of(K, E)
    K["hrs_frenzy"] = (K.entry_ms - K.spike) / HR
    Pk = pd.read_pickle(PICKLE)
    Wl = pd.read_pickle(os.path.join(R, "reports", "ENTRY_WL_2026-11-18_data", "exh.pkl"))   # load_bt's hrs source (UNIFIED pool row)
    hp = dict(zip(zip(Wl.pair.astype(str), Wl.entry_ms), Wl.hrs_since_spike))
    K["hrs_pickle"] = [hp.get((p, int(t)), np.nan) for p, t in zip(K.pair, K.entry_ms)]
    hh = K[K.hrs_pickle.notna()]
    say(P, f"  hours since spike: FRENZY-episode spike vs the pickle's (UNIFIED pool bar-rule spike) on {len(hh)} common rows: |Δ| ≤ 0.01 h "
           f"{int((np.abs(hh.hrs_frenzy - hh.hrs_pickle) <= 0.01).sum())} · EARLY flag (< 0.5 h) agrees {int(((hh.hrs_frenzy < H_MIN) == (hh.hrs_pickle < H_MIN)).sum())}")
    # pickle hrs for history (the chain's own column; rows outside the pool are dropped there), FRENZY spike for the new rows (= live's exh_spike_at)
    K["hrs"] = np.where(K.entry_ms < B0, K.hrs_pickle, K.hrs_frenzy)
    bq = pd.read_csv(BREADTH, usecols=["pair", "entry_ms", "bear"]); bn = pd.read_csv(os.path.join(OUTD, "bear_new.csv"))
    bm = {**dict(zip(zip(bq.pair, bq.entry_ms), bq.bear)), **dict(zip(zip(bn.pair, bn.entry_ms), bn.bear))}
    K["bear"] = [bm.get((p, int(t)), np.nan) for p, t in zip(K.pair, K.entry_ms)]
    F = pd.read_csv(os.path.join(OUTD, "btc_funding.csv")).sort_values("t")
    kf = np.clip(np.searchsorted(F.t.values, K.entry_ms.values, side="right") - 1, 0, None)
    K["btc_fund"] = F.r.values[kf] * 100
    K["blk_bear"] = K.bear > BEAR_MAX; K["blk_early"] = K.hrs < H_MIN; K["crowded"] = K.btc_fund < 0
    ok = K.ok7 & np.isfinite(K.net) & np.isfinite(K.hrs)
    K["kept"] = one_pos(K.pair.values, K.entry_ms.values, K.xm7.values, ok.values & ~(K.blk_bear | K.blk_early).values)
    K["kept_today"] = K.kept & ~K.crowded
    K.to_csv(os.path.join(OUTD, "backtest_rows.csv"), index=False)
    # ── ① validation vs the pickle
    pk = dict(zip(zip(Pk.pair, Pk.entry_ms), Pk.net))
    old = K[K.kept & (K.entry_ms < B0)]
    a = set(zip(old.pair, old.entry_ms)); b = set(pk)
    bothk = a & b
    nd = np.array([abs(pk[k] - v) for k, v in zip(zip(old.pair, old.entry_ms), old.net) if k in pk])
    say(P, f"① PICKLE (2,302 rows, entry < 11-17): rebuilt kept {len(a)} · both (pair, entry) {len(bothk)} ({len(bothk) / len(b) * 100:.1f} %) · "
           f"net |Δ| ≤ 0.01 {int((nd <= 0.01).sum())} / {len(nd)} ({(nd <= 0.01).mean() * 100:.1f} %) · ≤ 0.10 {int((nd <= 0.10).sum())} · "
           f"pickle-only {len(b - a)} · rebuilt-only {len(a - b)}")
    say(P, f"   pickle {line(Pk.net)} · rebuilt {line(old.net)} · pickle on common keys {line([pk[k] for k in bothk])}")
    VAL.update(pickle=len(b), rebuilt_kept=len(a), kept_both=len(bothk), net_same=int((nd <= 0.01).sum()), net_n=len(nd))
    pd.DataFrame(sorted(b - a), columns=["pair", "entry_ms"]).assign(side="pickle_only").pipe(
        lambda q: pd.concat([q, pd.DataFrame(sorted(a - b), columns=["pair", "entry_ms"]).assign(side="rebuilt_only")])).to_csv(
        os.path.join(OUTD, "val_pickle_diff.csv"), index=False)
    json.dump(VAL, open(os.path.join(OUTD, "validation.json"), "w"), indent=1)
    open(os.path.join(OUTD, "run_log.txt"), "w").write("\n".join(P) + "\n")
    print("run stage A done — parity: --stage parity", flush=True)


# ───────────────────────────── parity (② ③) ─────────────────────────────
def md(df, fl=2):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join((f"{v:+.{fl}f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else ("" if isinstance(v, float) else str(v)))
                                     for v in r) + " |")
    return "\n".join(out)


def stage_parity():
    P = []
    EXPORT_T = TS("2026-12-12 18:16")
    K = pd.read_csv(os.path.join(OUTD, "backtest_rows.csv"))
    X = load_rows(); X = X[X.entry_ms >= B0 - DAY].copy(); X["pair"] = X.pair.astype(str)
    E = episodes()
    L = live_fills()
    Dj = pd.read_csv(DECIS, low_memory=False); Dj = Dj[Dj.e == "EXHAUSTION"].copy()
    Dj["T"] = [TS(x) for x in Dj.exh_signal_at.fillna(Dj.t)]
    O = pd.read_csv(ORDERS, low_memory=False)
    O["op_ms"] = [TS(x) for x in O.opened_at]; O["cl_ms"] = [TS(x) if isinstance(x, str) else EXPORT_T for x in O.closed_at]
    # every new REF candidate with its filter flags (also the ones the backtest's one-position drops) — for the decision-row comparison
    C = X[ref_mask(X)].copy()
    oi = pd.read_csv(os.path.join(OUTD, "oi_new.csv")); oim = dict(zip(zip(oi.pair, oi.entry_ms), oi.oi_usd))
    bn = pd.read_csv(os.path.join(OUTD, "bear_new.csv")); bm = dict(zip(zip(bn.pair, bn.entry_ms), bn.bear))
    C["oi_vol"] = [oim.get((p, int(t)), np.nan) for p, t in zip(C.pair, C.entry_ms)] / C.vol24.astype(float)
    C["bear"] = [bm.get((p, int(t)), np.nan) for p, t in zip(C.pair, C.entry_ms)]
    C = C.reset_index(drop=True); C["hrs"] = (C.entry_ms - spike_of(C, E)) / HR
    F = pd.read_csv(os.path.join(OUTD, "btc_funding.csv")).sort_values("t")
    C["btc_fund"] = F.r.values[np.clip(np.searchsorted(F.t.values, C.entry_ms.values, side="right") - 1, 0, None)] * 100
    C["f582"] = (C.ssc.astype(float) > OIV_SSC) & (C.oi_vol > OIV); C["fbear"] = C.bear > BEAR_MAX; C["fearly"] = C.hrs < H_MIN
    C["fcrowd"] = C.btc_fund < 0
    Kk = dict(zip(zip(K.pair, K.entry_ms), K.index))
    Cm = dict(zip(zip(C.pair, C.entry_ms), C.index))
    Xm = dict(zip(zip(X.pair, X.entry_ms), X.index))

    def bt_status(p, T):
        """the backtest's fate of a (pair, 15m close) signal, first failing step of the chain."""
        if (p, T) in Kk:
            r = K.loc[Kk[(p, T)]]
            if r.kept and not r.crowded:
                return "KEPT", r
            if r.kept:
                return "CROWDED_SHORTS", r
            if r.blk_bear:
                return "BEAR80", r
            if r.blk_early:
                return "EARLY_SPIKE", r
            return "one position (F7: backtest held the pair)", r
        if (p, T) in Cm:
            r = C.loc[Cm[(p, T)]]
            if r.f582:
                return "DL582 SSC_OIVOL", r
            return "one position (old exit: backtest held the pair)", r
        if (p, T) in Xm:
            r = X.loc[Xm[(p, T)]]
            if not r.fr:
                return "not in a FRENZY window (vol24 / vol_decay floor)", r
            if not r.RSI15:
                return "no RSI cross on the backtest 15m close", r
            if not (np.nan_to_num(r.vd, nan=-1) >= VD):
                return "VOL_DECAY", r
            if not np.isfinite(r.ssc):
                return "spot share unscorable (no spot / spot data)", r
            return "SPOT_SHARE", r
        e = E[(E.pair == p) & (E.on_ms <= T - BAR) & (E.spike_ms + 72 * HR > T)]
        if not len(e):
            return "no backtest FRENZY episode (walk: spike / verify / shortlist)", None
        return "no backtest row (vol24 < $20 M or vol_decay < 0.40 at the bar)", None

    # ── live fills ↔ backtest
    L = L[L.op >= pd.Timestamp("2026-11-18")].copy()
    st, rr = [], []
    for r in L.itertuples():
        s_, b = bt_status(r.pair, int(r.T))
        st.append(s_); rr.append(b)
    L["bt_status"] = st
    L["universe"] = L.entry_exh_universe.fillna("unstamped")
    L["era"] = np.where(L["T"] < TP7_DEPLOY, "TP10 (pre DL 609)", "TP7")
    for c in ("net", "k7", "r7", "f7", "slip", "xm7", "hrs", "bear", "btc_fund", "oi_vol", "vd", "ssc", "vol24", "atrp", "kept", "crowded"):
        L["bt_" + c] = [(b[c] if (b is not None and c in b.index) else np.nan) for b in rr]
    # bt open at T on futures 1m (the backtest entry) + pre3h for both sides
    L["bt_open"] = [float(k1m(p, int(T), int(T) + MIN).o.iloc[0]) if len(k1m(p, int(T), int(T) + MIN)) else np.nan for p, T in zip(L.pair, L["T"])]
    L["pre3h"] = [pre3h(p, T) for p, T in zip(L.pair, L["T"])]
    L["delay_s"] = [(x.value // 10**6 - T) / 1000 for x, T in zip(L.op, L["T"])]
    L["entry_vs_open"] = (L.entry_price / L.bt_open - 1) * 100
    L["dec_vs_open"] = (L.entry_exh_decision_price / L.bt_open - 1) * 100
    L.to_csv(os.path.join(OUTD, "parity_live.csv"), index=False)
    say(P, f"LIVE EXH closed fills ≥ 11-18: {len(L)} (FRENZY {int((L.universe == 'FRENZY').sum())} · WIDE {int((L.universe == 'WIDE').sum())} · "
           f"unstamped {int((L.universe == 'unstamped').sum())}) · today's-filter kept {int((L.kept_today == True).sum())}")  # noqa: E712
    T1 = L.groupby(["universe", "bt_status"]).agg(N=("net", "size"), live_avg=("net", "mean"), live_WR=("net", lambda v: (v > 0).mean() * 100),
                                                  bt_avg=("bt_net", "mean")).reset_index()
    say(P, "\nLIVE FILL → BACKTEST STATUS\n" + md(T1))
    say(P, "\nlive today's-filter flag × backtest status\n" + pd.crosstab(L.kept_today.fillna("?"), L.bt_status).to_string())
    # stamp parity on fills the backtest also scored (inputs: futures 5m / spot 15m / metrics vs the live stamps)
    bl = pd.read_csv(os.path.join(OUTD, "bear_live.csv")); bmap = dict(zip(zip(bl.pair, bl["T"]), bl.bear))
    L["bear_rebuilt"] = [bmap.get((p, int(T)), np.nan) for p, T in zip(L.pair, L["T"])]
    sp = []
    for nm, a, b, tol in (("vol_decay", "entry_exh_vol_decay", "bt_vd", 0.01), ("spot_share_chg", "entry_exh_spot_share_chg", "bt_ssc", 0.002),
                          ("ATR15 %", "entry_exh_atr_pct", "bt_atrp", 0.05), ("oi_vol", "entry_exh_oi_vol", "bt_oi_vol", 0.01),
                          ("BTC funding % (×100 live)", "entry_exh_btc_funding", "bt_btc_fund", 0.0005),
                          ("bear % (rebuilt vs entry_bear_pct)", "entry_bear_pct", "bear_rebuilt", 2.0)):
        x = pd.to_numeric(L[a], errors="coerce") * (100 if a == "entry_exh_btc_funding" else 1); y = pd.to_numeric(L[b], errors="coerce")
        ok = x.notna() & y.notna()
        if not ok.any():
            continue
        d = (x[ok] - y[ok]).abs()
        sp.append(dict(stamp=nm, N=int(ok.sum()), median_abs_diff=float(d.median()), within_tol=f"{int((d <= tol).sum())}/{int(ok.sum())} (tol {tol:g})",
                       max_abs_diff=float(d.max())))
    if any(r["stamp"].startswith("bear") for r in sp):
        z = L[["entry_bear_pct", "bear_rebuilt"]].dropna()
        sp.append(dict(stamp="bear > 80 flag agrees", N=len(z), median_abs_diff=np.nan,
                       within_tol=f"{int(((z.entry_bear_pct > 80) == (z.bear_rebuilt > 80)).sum())}/{len(z)}", max_abs_diff=np.nan))
    say(P, "\nSTAMP PARITY (live stamp vs backtest input at the same close)\n" + md(pd.DataFrame(sp), 4))
    # ── matched (both opened) decomposition
    G = L[L.bt_status.isin(["KEPT", "CROWDED_SHORTS"]) & L.bt_net.notna()].copy()
    G["bt_why"] = G.bt_k7.map({0: "TP", 1: "STOP", 2: "TIME"})
    G["gap"] = G.net - G.bt_net
    G["d_entry"] = G.entry_vs_open + np.maximum(G.bt_slip, 0.10)
    G["bt_fee"] = np.where(G.bt_k7 == 0, 0.07, 0.10)
    G["d_fees"] = G.bt_fee - G.fee_pct
    G["d_fund"] = G.fund_pct - G.bt_f7
    G["d_exit"] = G.gap - G.d_entry - G.d_fees - G.d_fund
    G["same_exit"] = G.why == G.bt_why
    G["flip"] = (G.bt_net > 0) & (G.net <= 0); G["flip_rev"] = (G.bt_net <= 0) & (G.net > 0)
    G.to_csv(os.path.join(OUTD, "parity_matched.csv"), index=False)
    rows = []
    for nm, g in (("all matched", G), ("TP7 era", G[G.era == "TP7"]), ("TP10 era (pre DL 609)", G[G.era != "TP7"])):
        if not len(g):
            continue
        rows.append(dict(set=nm, N=len(g), live=line(g.net), backtest=line(g.bt_net), gap=g.gap.mean(), entry=g.d_entry.mean(), exit=g.d_exit.mean(),
                         fees=g.d_fees.mean(), funding=g.d_fund.mean(), same_exit=f"{int(g.same_exit.sum())}/{len(g)}",
                         flips_bt_win_live_loss=int(g.flip.sum()), flips_rev=int(g.flip_rev.sum()),
                         delay_med_s=g.delay_s.median(), entry_vs_open_med=g.entry_vs_open.median(), dec_vs_open_med=g.dec_vs_open.median()))
    say(P, "\nMATCHED (both opened) — gap = live − backtest, % of notional per fill\n" + md(pd.DataFrame(rows)))
    xt = pd.crosstab(G.why, G.bt_why); say(P, "\nexit reason live (rows) × backtest (cols), matched\n" + xt.to_string())
    # ── backtest-only (kept in the backtest, no live fill at the same close)
    W_ = K[(K.entry_ms >= BATCH0) & (K.entry_ms < EXPORT_T)].copy()
    W_["censored"] = W_.xm7 > EXPORT_T
    lv = set(zip(L.pair, L["T"]))
    BO = W_[W_.kept & ~W_.crowded & ~W_[["pair", "entry_ms"]].apply(tuple, axis=1).isin(lv)].copy()
    why = []
    for r in BO.itertuples():
        j = Dj[(Dj.pair == r.pair) & (Dj["T"] == r.entry_ms)]
        held = O[(O.pair == r.pair) & (O.op_ms <= r.entry_ms) & (O.cl_ms > r.entry_ms)]
        if len(j):
            why.append("live journal: " + str(j.exh_block.fillna(j.exh_status).iloc[0]))
        elif len(held):
            why.append("live held the pair: " + ",".join(sorted(set(held.entry_strategy.astype(str)))))
        elif r.entry_ms < TS("2026-12-06"):
            why.append("no live fill · journal starts 12-06 (reason unknown)")
        else:
            why.append("no live journal row: live had no tracked episode / no RSI cross at that close")
    BO["why"] = why
    BO.to_csv(os.path.join(OUTD, "parity_backtest_only.csv"), index=False)
    T2 = BO.groupby("why").agg(N=("net", "size"), bt=("net", lambda v: line(v))).reset_index()
    say(P, "\nBACKTEST-ONLY kept (today's filters incl. CROWDED; no live fill at the same close)\n" + md(T2))
    # ── decision rows (12-06 →): live gate × backtest status on the same (pair, close)
    Dj["bt_status"] = [bt_status(p, int(T))[0] for p, T in zip(Dj.pair, Dj["T"])]
    Dj["gate2"] = Dj.exh_block.fillna(Dj.exh_status)
    Dj.to_csv(os.path.join(OUTD, "parity_decisions.csv"), index=False)
    xt2 = pd.crosstab([Dj.exh_universe.fillna("?"), Dj.gate2], Dj.bt_status)
    say(P, "\nLIVE JOURNAL (12-06 → 12-12) gate × backtest status on the same signal\n" + xt2.to_string())
    # signal detection on the cohort both can see: live FRENZY crosses with vol24 ≥ $20 M and vol_decay ≥ 0.40 where stamped
    vv = pd.to_numeric(Dj.exh_vol24_usd, errors="coerce"); vd_ = pd.to_numeric(Dj.exh_vol_decay, errors="coerce")
    Dj["comparable"] = (Dj.exh_universe == "FRENZY") & (Dj.gate2 != "EXH_READ_CAP") & ~(vv < 20e6) & ~(vd_ < 0.40)
    say(P, "\nlive comparable FRENZY crosses (vol24 ≥ $20 M ∧ vd ≥ 0.40 where stamped) × backtest status\n" +
        pd.crosstab(Dj.gate2[Dj.comparable], Dj.bt_status[Dj.comparable]).to_string())
    # signal detection: FRENZY-universe crosses read by live (not READ_CAP) vs backtest crosses in a FRENZY window, 12-06 →
    d0 = TS("2026-12-06")
    lsig = Dj[(Dj["T"] >= d0) & (Dj.gate2 != "EXH_READ_CAP") & (Dj.exh_universe == "FRENZY")]
    lset = set(zip(lsig.pair, lsig["T"]))
    bsig = X[(X.entry_ms >= d0) & (X.entry_ms < EXPORT_T) & X.fr & X.is15 & X.RSI15]
    bset = set(zip(bsig.pair, bsig.entry_ms))
    rc = set(zip(Dj.pair[Dj.gate2 == "EXH_READ_CAP"], Dj["T"][Dj.gate2 == "EXH_READ_CAP"]))
    say(P, f"\nSIGNALS 12-06 → export (FRENZY): live read crosses {len(lset)} · backtest crosses in a FRENZY window (vol24 ≥ $20 M ∧ vd ≥ 0.40) {len(bset)} · "
           f"both {len(lset & bset)} · live-only {len(lset - bset)} · backtest-only {len(bset - lset)} (of which live READ_CAP at that close "
           f"{len((bset - lset) & rc)})")
    # ── ③ batch: backtest vs live, today's filters, and the 3 h run-up split
    W2 = W_[~W_.censored].copy()
    W2["pre3h"] = [pre3h(p, T) for p, T in zip(W2.pair, W2.entry_ms)]
    W2.to_csv(os.path.join(OUTD, "batch_backtest.csv"), index=False)
    lk = L[L.kept_today == True]  # noqa: E712
    rows = []
    for nm, v, pre in (("live all fills (as traded)", L.net, L.pre3h), ("live today's filters (kept 52)", lk.net, lk.pre3h),
                       ("backtest pickle chain (no CROWDED)", W2.net[W2.kept], W2.pre3h[W2.kept]),
                       ("backtest today's filters (+ CROWDED)", W2.net[W2.kept & ~W2.crowded], W2.pre3h[W2.kept & ~W2.crowded])):
        v = pd.Series(v.values, dtype=float); pre = pd.Series(pre.values, dtype=float)
        rows.append(dict(set=nm, all=line(v), runup_le_7_09=line(v[pre <= RUNUP_CUT]), runup_gt_7_09=line(v[pre > RUNUP_CUT]),
                         runup_unread=int(pre.isna().sum())))
    say(P, f"\n③ BATCH 11-18 → 12-12 18:16 (backtest rows whose 24 h window is complete; censored {int(W_.censored.sum())})\n" + md(pd.DataFrame(rows)))
    both = L[(L.kept_today == True) & (L.bt_status == "KEPT")]  # noqa: E712
    say(P, f"\nboth on today's filters (live kept ∧ backtest KEPT): live {line(both.net)} · backtest {line(both.bt_net)} · "
           f"TP7 era live {line(both.net[both.era == 'TP7'])} · backtest {line(both.bt_net[both.era == 'TP7'])}")
    lw = W2[W2.kept & ~W2.crowded]
    for nm, a, b in (("live kept", lk.net, lk.pre3h), ("backtest today", lw.net, lw.pre3h)):
        z = pd.DataFrame(dict(v=a.values, p=b.values)).dropna()
        say(P, f"  {nm}: corr(pre3h, net) {np.corrcoef(z.p, z.v)[0, 1]:+.2f} · pre3h tercile cuts {np.percentile(z.p, [33.3, 66.7]).round(2).tolist()}")
    open(os.path.join(OUTD, "parity_log.md"), "w").write("\n".join(P) + "\n")



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="run")
    ap.add_argument("--procs", type=int, default=8)
    A = ap.parse_args()
    if A.stage == "data":
        stage_data()
    elif A.stage == "walk":
        stage_walk(A.procs)
    elif A.stage == "rows":
        stage_rows(A.procs)
    elif A.stage == "spot":
        stage_spot()
    elif A.stage == "rows2":
        stage_rows(A.procs, only=json.load(open(os.path.join(OUTD, "spot_pairs.json"))))
    elif A.stage == "meta":
        stage_meta()
    elif A.stage == "run":
        stage_run(A.procs)
    elif A.stage == "parity":
        stage_parity()
