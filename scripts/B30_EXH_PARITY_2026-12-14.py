#!/usr/bin/env python3
"""B30 EXHAUSTION_SHORT parity, EXTENDED to 2026-12-14 17:00 UTC (operator 12-14: EXH lost for a week — 17 real fills opened 12-08 → 12-14
≈ 30 % WR, Σ ≈ −38.5 % booked: is it the MARKET (the backtest on the same days with the same rules loses too) or EXECUTION (live worse than
the backtest)?). Research only: no bot / config / test change.  CLAUDE.md GO-LIVE PROTOCOL ③.

This is scripts/B29_EXH_PARITY_2026-12-12.py (DECISION_LOG 740) with its stages UNCHANGED and only:
  · the data tails extended (own k5m files tailed to now from fapi, spot 15m current-month files tailed from api.binance.com, funding re-read,
    OI / 1m caches as B29); the B29 data folder is CLONED to reports/B30_EXH_PARITY_2026-12-14_data (B29's folder is never written);
  · the live side = exports_archive/scalpars_orders_paper_2026-12-14_16-58-15.csv (+ the newest decisions journal, 12-14 11:43 UTC);
  · today's filters gain E2 (DL 747, armed 12-12 20:46 UTC): services.exhaustion.e2_features / e2_block (the engine's own functions, futures
    5m, FRENZY universe; unreadable → fail-open) on EVERY backtest row; the today's-stack one-position pass runs AFTER every gate (a blocked
    signal does not hold the pair, as live) — the B29 order (one position after BEAR80 / EARLY only, CROWDED dropped after) is kept as a check;
  · new tables: (a) backtest-only / live-only / matched in the window 12-08 → 12-14 · (b) matched gap decomposition (B29's) · (c) the 7-day
    window vs every rolling 7-day window of the 2-year backtest on today's stack (percentile of Σ and avg) · (d) the same for 12-01 → 12-14
    (14 d) and the batch 11-18 → 12-14 (27 d).
Filters applied (today's EXH stack, trading_config.json): REF entry (RSI 70 → ≤ 70 on the 15m close, vol_decay ≥ 0.6366, spot share scorable
∧ < −0.0066, vol24 ≥ $20 M, ≤ 72 h after the FRENZY spike) · DL 582 SSC_OIVOL · DL 650 BEAR80 + EARLY_SPIKE · DL 694 CROWDED_SHORTS (BTC
last settled funding < 0) · DL 747 E2 · NO_SPOT (spot share unscorable = no row) · exit F7 = TP min(20×ATR15, 7) maker / SL min(1.5×ATR15, 6) /
24 h, real funding, slip max(slip_of(q5), 0.10).
Usage: venv/bin/python -I scripts/B30_EXH_PARITY_2026-12-14.py --stage data|walk|rows|spot|rows2|meta|run|parity [--procs 8]
B29's own docstring follows (method unchanged).

B29 (DL 740):
B29 EXHAUSTION_SHORT parity — is the EXH backtest a faithful model of what the live bot does? (operator 12-12). Research only:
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
TAG = "B30_EXH_PARITY_2026-12-14"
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
ORDERS = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-14_16-58-15.csv")
DECIS = os.path.join(R, "exports_archive", "scalpars_decisions_paper_2026-12-14_11-43-26.csv")   # newest journal (ends 12-14 11:43 UTC)
EXPORT_T = int(pd.Timestamp("2026-12-14 16:58").value // 10**6)
E2_DEPLOY = int(pd.Timestamp("2026-12-12 20:46").value // 10**6)
WIN = dict(w7=("2026-12-08", 7), w14=("2026-12-01", 14), batch=("2026-11-18", 27))   # (first day, calendar days) ending 12-14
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
        if os.path.exists(f + ".done30"):    # B30: tail the CLONED B29 file (ends ~12-12 19:45) to now
            continue
        src = f if os.path.exists(f) else os.path.join(HT_ADD if p in ("BTCUSDT", "ETHUSDT") else DIST_K5, p + ".csv")
        d = pd.read_csv(src)
        d = d[d.open_time >= TS("2026-11-01")]
        if not len(d):
            open(f + ".done30", "w").close(); continue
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
        open(f + ".done30", "w").close()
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
            if m != today[:7] or os.path.exists(f + ".tail30"):
                return
            x = pd.read_csv(f) if open(f).read(9) == "open_time" else None   # B30: tail the cloned current-month file to now
            if x is not None and len(x):
                st = int(x.open_time.max()) + M15
                r = spot_api(f"/api/v3/klines?symbol={spot_sym(p)}&interval=15m&startTime={st}&limit=1000") if st < now else []
                if r:
                    x = pd.concat([x, pd.DataFrame([(int(a[0]), float(a[7])) for a in r if int(a[0]) + M15 <= now], columns=["open_time", "qv"])])
                    x.drop_duplicates("open_time").sort_values("open_time").to_csv(f, index=False)
            open(f + ".tail30", "w").close()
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
    if os.path.exists(f) and os.path.exists(f + ".b30"):
        return
    out, st = [], TS("2026-10-25")
    while True:
        r = fapi(f"/fapi/v1/fundingRate?symbol={p}&startTime={st}&limit=1000") or []
        out += [(int(a["fundingTime"]), float(a["fundingRate"])) for a in r]
        if len(r) < 1000:
            break
        st = int(r[-1]["fundingTime"]) + 1
    pd.DataFrame(out, columns=["t", "rate"]).to_csv(f, index=False)
    open(f + ".b30", "w").close()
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
    # B30: E2 (DL 747) re-judged here on every FRENZY fill opened before its deploy (12-12 20:46 UTC) with the engine's own functions on
    # futures 5m (e2_rows). NOTE: B30_TODAY_STACK_2026-12-14.e2_judge read trading_config.json's TOP level, where the EXH fields are absent
    # (they live under "thresholds") → e2_enabled False → it could never block; its "E2 blocks 0 batch fills" is not used here.
    # Fills after the 12-12 18:16 TP45 cut: kept (the live engine already ran every armed filter on fills after their deploys).
    d["entry_ms"] = d["T"]
    e2 = e2_rows(d)
    uni = d.entry_exh_universe.fillna("FRENZY").astype(str).str.upper()
    d["e2_runup"] = [e2[i][0] for i in d.index]; d["e2_age"] = [e2[i][1] for i in d.index]
    d["e2_blk_live"] = [bool(e2[i][2]) and u == "FRENZY" and int(t) < E2_DEPLOY for i, u, t in zip(d.index, uni, d["T"])]
    d["kept_today"] = [(True if (k0 is None or (isinstance(k0, float) and np.isnan(k0))) else bool(k0)) and not e
                       for k0, e in zip(d.kept_today, d.e2_blk_live)]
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


def _raw5(p):
    """the pair's raw futures 5m bars from the chain's own k5m sources (TB.K5M_SRC, later sources override), NO gap fill — e2_features
    needs the real bars (it counts them and skips filled ones)."""
    parts = []
    for d in TB.K5M_SRC:
        f = os.path.join(d, p + ".csv")
        if os.path.exists(f):
            try:
                parts.append(pd.read_csv(f, usecols=["open_time", "o", "h", "l", "c"]))
            except Exception:
                pass
    if not parts:
        return None
    x = pd.concat(parts).drop_duplicates("open_time", keep="last").sort_values("open_time")
    return x[x.open_time % BAR == 0].values


def e2_rows(K):
    """{row i: (run-up 3 h %, high age h, blocked, unread)} — services.exhaustion.e2_features / e2_block (engine functions), th =
    trading_config.json (E2 on, 5 % / 1 h), FRENZY universe (every backtest row is a FRENZY episode)."""
    from types import SimpleNamespace
    from services import exhaustion as EX
    th = SimpleNamespace(**json.load(open(os.path.join(R, "trading_config.json")))["thresholds"])   # the EXH fields live under "thresholds"
    assert EX.e2_enabled(th)
    out = {}
    for p, g in K.groupby("pair"):
        a = _raw5(str(p))
        for i, T in zip(g.index, g.entry_ms.values.astype("int64")):
            if a is None:
                out[i] = (np.nan, np.nan, False, True); continue
            lo, hi = np.searchsorted(a[:, 0], T - 24 * HR - BAR), np.searchsorted(a[:, 0], T)
            run, age = EX.e2_features(a[lo:hi].tolist(), int(T))
            code, unread, _ = EX.e2_block(run, age, "FRENZY", th)
            out[i] = (np.nan if run is None else run, np.nan if age is None else age, code is not None, bool(unread))
    return out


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
    # B30: E2 (DL 747) on every row with the engine's own functions on futures 5m (raw bars from the chain's own k5m sources, no gap fill)
    e2 = e2_rows(K)
    K["e2_runup"] = [e2[i][0] for i in range(len(K))]; K["e2_age"] = [e2[i][1] for i in range(len(K))]
    K["e2"] = [e2[i][2] for i in range(len(K))]; K["e2_unread"] = [e2[i][3] for i in range(len(K))]
    K["kept_b29"] = K.kept & ~K.crowded & ~K.e2          # B29's order (one position before CROWDED / E2) — a check only
    K["kept_today"] = one_pos(K.pair.values, K.entry_ms.values, K.xm7.values,
                              ok.values & ~(K.blk_bear | K.blk_early | K.crowded | K.e2).values)   # live: a blocked signal holds nothing
    say(P, f"  E2 on the backtest rows: read {int((~K.e2_unread).sum())} / {len(K)} · zone {int(K.e2.sum())} · today's stack kept "
           f"{int(K.kept_today.sum())} (B29 order {int(K.kept_b29.sum())})")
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
    C["f582"] = (C.ssc.astype(float) > OIV_SSC) & (C.oi_vol > OIV)
    Kk = dict(zip(zip(K.pair, K.entry_ms), K.index))
    Cm = dict(zip(zip(C.pair, C.entry_ms), C.index))
    Xm = dict(zip(zip(X.pair, X.entry_ms), X.index))

    def bt_status(p, T):
        """the backtest's fate of a (pair, 15m close) signal on TODAY's stack, first failing step (engine order: BEAR80 / EARLY →
        CROWDED → E2 → one position)."""
        if (p, T) in Kk:
            r = K.loc[Kk[(p, T)]]
            if r.kept_today:
                return "KEPT", r
            if r.blk_bear:
                return "BEAR80", r
            if r.blk_early:
                return "EARLY_SPIKE", r
            if r.crowded:
                return "CROWDED_SHORTS", r
            if r.e2:
                return "E2", r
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

    # ── live fills ↔ backtest (whole batch 11-18 → export; the windows are cut below)
    L = L[L.op >= pd.Timestamp("2026-11-18")].copy()
    st, rr = [], []
    for r in L.itertuples():
        s_, b = bt_status(r.pair, int(r.T))
        st.append(s_); rr.append(b)
    L["bt_status"] = st
    L["universe"] = L.entry_exh_universe.fillna("unstamped")
    L["era"] = np.where(L["T"] < TP7_DEPLOY, "TP10 (pre DL 609)", "TP7")
    for c in ("net", "k7", "r7", "f7", "slip", "xm7", "hrs", "bear", "btc_fund", "oi_vol", "vd", "ssc", "vol24", "atrp", "kept_today", "crowded",
              "e2", "e2_runup", "e2_age"):
        L["bt_" + c] = [(b[c] if (b is not None and c in b.index) else np.nan) for b in rr]
    L["bt_open"] = [float(k1m(p, int(T), int(T) + MIN).o.iloc[0]) if len(k1m(p, int(T), int(T) + MIN)) else np.nan for p, T in zip(L.pair, L["T"])]
    L["pre3h"] = [pre3h(p, T) for p, T in zip(L.pair, L["T"])]
    L["delay_s"] = [(x.value // 10**6 - T) / 1000 for x, T in zip(L.op, L["T"])]
    L["entry_vs_open"] = (L.entry_price / L.bt_open - 1) * 100
    L["dec_vs_open"] = (L.entry_exh_decision_price / L.bt_open - 1) * 100
    L["day"] = L.op.dt.normalize()
    L.to_csv(os.path.join(OUTD, "parity_live.csv"), index=False)
    open_now = O[(O.entry_strategy == "EXHAUSTION_SHORT") & (O.status != "CLOSED") & (O.op_ms >= TS("2026-12-08"))]
    say(P, f"LIVE EXH closed fills ≥ 11-18: {len(L)} · window 12-08 → 12-14: {int((L.op >= pd.Timestamp('2026-12-08')).sum())} · still open "
           f"(excluded) {len(open_now)} {list(open_now.pair)}")

    # backtest rows of the whole batch on today's stack; censored = 24 h path not complete by the export and not yet exited
    W_ = K[(K.entry_ms >= BATCH0) & (K.entry_ms < EXPORT_T)].copy()
    W_["censored"] = (W_.xm7 > EXPORT_T) | ((W_.k7 == 2) & (W_.entry_ms + 24 * HR > EXPORT_T))
    W_["day"] = pd.to_datetime(W_.entry_ms, unit="ms").dt.normalize()
    lv = set(zip(L.pair, L["T"]))
    W_["live_fill"] = [(p, int(t)) in lv for p, t in zip(W_.pair, W_.entry_ms)]
    why = []
    for r in W_.itertuples():
        j = Dj[(Dj.pair == r.pair) & (Dj["T"] == r.entry_ms)]
        held = O[(O.pair == r.pair) & (O.op_ms <= r.entry_ms) & (O.cl_ms > r.entry_ms)]
        if r.live_fill:
            why.append("live fill")
        elif len(j):
            why.append("live journal: " + str(j.exh_block.fillna(j.exh_status).iloc[0]))
        elif len(held):
            why.append("live held the pair: " + ",".join(sorted(set(held.entry_strategy.astype(str)))))
        elif r.entry_ms < TS("2026-12-06"):
            why.append("no live fill · journal starts 12-06 (reason unknown)")
        elif r.entry_ms >= TS("2026-12-14 11:43"):
            why.append("no live fill · after the newest journal (12-14 11:43)")
        else:
            why.append("no live journal row: live had no tracked episode / no RSI cross at that close")
    W_["live_why"] = why
    W_.to_csv(os.path.join(OUTD, "batch_backtest.csv"), index=False)
    bt_today = W_[W_.kept_today & ~W_.censored]
    say(P, f"backtest rows 11-18 → export {len(W_)} · today's stack kept {int(W_.kept_today.sum())} · censored (path incomplete) "
           f"{int((W_.kept_today & W_.censored).sum())} {list(W_.pair[W_.kept_today & W_.censored])}")

    def cut(df, col, d0):
        t0 = pd.Timestamp(d0)
        return df[df[col] >= t0]

    # ── (a) membership per window: live (today's filters) vs backtest (today's stack)
    for wn, (d0, nd) in WIN.items():
        lw = cut(L, "op", d0); bw = cut(bt_today.assign(op=pd.to_datetime(bt_today.entry_ms, unit="ms")), "op", d0)
        lk = lw[lw.kept_today == True]  # noqa: E712
        bkeys = set(zip(bw.pair, bw.entry_ms)); lkeys = set(zip(lk.pair, lk["T"]))
        m_ = lk[[k in bkeys for k in zip(lk.pair, lk["T"])]]
        lo_ = lk[[k not in bkeys for k in zip(lk.pair, lk["T"])]]
        bo_ = bw[[k not in lkeys for k in zip(bw.pair, bw.entry_ms)]]
        rows = [dict(set="live, all fills as traded", n=line(lw.net)),
                dict(set="live, today's filters", n=line(lk.net)),
                dict(set="backtest, today's stack", n=line(bw.net)),
                dict(set="matched: live booked", n=line(m_.net)),
                dict(set="matched: backtest same signals", n=line(m_.bt_net)),
                dict(set="live-only (today's filters)", n=line(lo_.net)),
                dict(set="backtest-only", n=line(bo_.net))]
        say(P, f"\n(a) {wn} {d0} → 12-14 ({nd} d) — N · WR · avg %/fill · Σ\n" + md(pd.DataFrame(rows)))
        if len(lo_):
            say(P, "  live-only by backtest status: " + "; ".join(f"{k}: {line(g.net)}" for k, g in lo_.groupby("bt_status")))
        if len(bo_):
            say(P, "  backtest-only by live reason: " + "; ".join(f"{k}: {line(g.net)}" for k, g in bo_.groupby("live_why")))
        nl = lw[lw.kept_today != True]  # noqa: E712
        if len(nl):
            say(P, "  live fills OUT of today's filters (traded before the filter was armed): " +
                "; ".join(f"{k}: {line(g.net)}" for k, g in nl.groupby("bt_status")))
        pd.concat([m_.assign(side="matched"), lo_.assign(side="live_only")]).to_csv(os.path.join(OUTD, f"a_{wn}_live.csv"), index=False)
        bo_.to_csv(os.path.join(OUTD, f"a_{wn}_backtest_only.csv"), index=False)

    # ── (b) same-signal gap decomposition (every live fill whose signal the backtest priced, filters ignored → execution only)
    G = L[L.bt_net.notna()].copy()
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
    rng = np.random.default_rng(7)

    def ci(g):
        v = g.gap.values
        if len(v) < 3:
            return ""
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(4000)]
        d = g.day.values; ud = np.unique(d)
        bd = []
        for _ in range(4000):
            pick = rng.choice(ud, len(ud))
            bd.append(np.concatenate([v[d == x] for x in pick]).mean())
        return f"{np.percentile(bs, 5):+.2f} … {np.percentile(bs, 95):+.2f} (day-block {np.percentile(bd, 5):+.2f} … {np.percentile(bd, 95):+.2f}, {len(ud)} d)"
    rows = []
    for nm, g in (("window 12-08 → 12-14", G[G.op >= pd.Timestamp("2026-12-08")]), ("12-01 → 12-14", G[G.op >= pd.Timestamp("2026-12-01")]),
                  ("B29 part 11-21 21:00 → 12-07 (TP 7 era)", G[(G.era == "TP7") & (G.op < pd.Timestamp("2026-12-08"))]),
                  ("batch TP 7 era 11-21 → 12-14", G[G.era == "TP7"])):
        if not len(g):
            continue
        rows.append(dict(set=nm, N=len(g), live=line(g.net), backtest=line(g.bt_net), gap=g.gap.mean(), ci90=ci(g), entry=g.d_entry.mean(),
                         exit=g.d_exit.mean(), fees=g.d_fees.mean(), funding=g.d_fund.mean(), same_exit=f"{int(g.same_exit.sum())}/{len(g)}",
                         flips_bt_win_live_loss=int(g.flip.sum()), flips_rev=int(g.flip_rev.sum()), delay_med_s=g.delay_s.median(),
                         entry_vs_open_med=g.entry_vs_open.median()))
    say(P, "\n(b) SAME SIGNAL, both priced (filters ignored) — gap = live − backtest, % of notional per fill\n" + md(pd.DataFrame(rows)))
    gw = G[G.op >= pd.Timestamp("2026-12-08")]
    say(P, "  window exit reason live (rows) × backtest (cols)\n" + pd.crosstab(gw.why, gw.bt_why).to_string())
    nb = L[(L.op >= pd.Timestamp("2026-12-08")) & L.bt_net.isna()]
    if len(nb):
        say(P, "  window live fills the backtest could not price: " + "; ".join(f"{k}: {line(g.net)}" for k, g in nb.groupby("bt_status")))

    # ── (c) / (d) the window vs every rolling window of the 2-year backtest on today's stack
    A = K[K.kept_today & K.net.notna()].copy()
    A = A[~((A.xm7 > EXPORT_T) | ((A.k7 == 2) & (A.entry_ms + 24 * HR > EXPORT_T)))]
    A["day"] = pd.to_datetime(A.entry_ms, unit="ms").dt.normalize()
    days = pd.date_range(A.day.min(), pd.Timestamp("2026-12-14"))
    dsum = A.groupby("day").net.sum().reindex(days).fillna(0.0); dn = A.groupby("day").net.size().reindex(days).fillna(0)
    dw = A.assign(w=(A.net > 0).astype(int)).groupby("day").w.sum().reindex(days).fillna(0)
    Xs = 0.5 * 0.24375 * 5          # today's EXH size (invest 0.5 × ticket 0.24375 × lev 5×) for the one-size DCR
    say(P, f"\n(c)/(d) 2-year backtest on today's stack: {len(A)} fills · {line(A.net)} · days {len(days)} ({days[0].date()} → {days[-1].date()})")
    rows = []
    for wn, (d0, nd) in WIN.items():
        rs = dsum.rolling(nd).sum(); rn = dn.rolling(nd).sum(); rw = dw.rolling(nd).sum()
        ravg = rs / rn.replace(0, np.nan)
        rdcr = np.exp(np.log1p(dsum * Xs / 100).rolling(nd).sum() / nd) - 1
        hist = pd.DataFrame(dict(s=rs, n=rn, avg=ravg, wr=rw / rn.replace(0, np.nan), dcr=rdcr * 100)).iloc[nd - 1:]
        hist = hist[hist.index < pd.Timestamp(d0) - pd.Timedelta(days=0)]       # windows ENDING before this window starts (no overlap)
        cur_s, cur_n = float(dsum[pd.Timestamp(d0):].sum()), int(dn[pd.Timestamp(d0):].sum())
        cur_avg = cur_s / cur_n if cur_n else np.nan
        cur_wr = float(dw[pd.Timestamp(d0):].sum()) / cur_n if cur_n else np.nan
        cur_dcr = (np.exp(np.log1p(dsum[pd.Timestamp(d0):] * Xs / 100).sum() / nd) - 1) * 100
        h2 = hist[hist.n >= max(3, cur_n // 2)]
        rows.append(dict(window=f"{wn} {d0} → 12-14 ({nd} d)", bt_now=f"{cur_n} · {cur_wr * 100:.0f} % · {cur_avg:+.2f} · Σ {cur_s:+.1f}",
                         dcr_now=cur_dcr, hist_windows=len(hist), pct_sum=(hist.s <= cur_s).mean() * 100, pct_dcr=(hist.dcr <= cur_dcr).mean() * 100,
                         pct_avg=(h2.avg <= cur_avg).mean() * 100 if len(h2) else np.nan, hist_med_sum=hist.s.median(), hist_p5_sum=hist.s.quantile(.05),
                         share_neg=(hist.s < 0).mean() * 100, worst_sum=hist.s.min(), hist_med_n=hist.n.median()))
        hist.to_csv(os.path.join(OUTD, f"rolling_{wn}.csv"))
    say(P, "\n(c)/(d) BACKTEST window vs its own rolling-window history (windows ending before the window starts; pct = % of history ≤ now)\n" +
        md(pd.DataFrame(rows)))
    # per half-year: how often a 7-day window is this bad
    r7 = pd.read_csv(os.path.join(OUTD, "rolling_w7.csv"), index_col=0, parse_dates=True)
    cur7 = float(dsum[pd.Timestamp(WIN["w7"][0]):].sum())
    hh = r7.groupby((r7.index.year.astype(str) + "-H" + ((r7.index.month > 6) + 1).astype(str))).apply(
        lambda g: pd.Series(dict(windows=len(g), share_le_now=(g.s <= cur7).mean() * 100, share_neg=(g.s < 0).mean() * 100, med=g.s.median())))
    say(P, f"\n7-day windows per half-year: share with Σ ≤ the current backtest window ({cur7:+.1f})\n" + md(hh.reset_index(), 1))
    # live vs backtest per window on today's filters, + live-as-traded percentile vs the backtest history
    rows = []
    for wn, (d0, nd) in WIN.items():
        lw = cut(L, "op", d0); lk = lw[lw.kept_today == True]  # noqa: E712
        hist = pd.read_csv(os.path.join(OUTD, f"rolling_{wn}.csv"), index_col=0)
        bw = A[A.day >= pd.Timestamp(d0)]
        rows.append(dict(window=f"{d0} → 12-14", live_as_traded=line(lw.net), live_today=line(lk.net), backtest_today=line(bw.net),
                         live_today_sum_pct_in_bt_hist=(hist.s <= lk.net.sum()).mean() * 100,
                         live_as_traded_sum_pct_in_bt_hist=(hist.s <= lw.net.sum()).mean() * 100))
    say(P, "\n(d) LIVE vs BACKTEST per window (today's filters) + where the live Σ sits in the backtest's rolling history\n" + md(pd.DataFrame(rows), 1))
    # per day in the window
    lw = cut(L, "op", "2026-12-08")
    dd = pd.DataFrame(dict(live_n=lw.groupby("day").net.size(), live_sum=lw.groupby("day").net.sum(),
                           live_today_sum=lw[lw.kept_today == True].groupby("day").net.sum(),  # noqa: E712
                           bt_n=dn[pd.Timestamp("2026-12-08"):], bt_sum=dsum[pd.Timestamp("2026-12-08"):])).fillna(0)
    say(P, "\nper day 12-08 → 12-14 (Σ % per fill; live by open day, backtest by entry day)\n" + md(dd.reset_index().rename(columns={"index": "day"}), 1))
    # ── live journal gates × backtest (12-06 → 12-14 11:43)
    Dj["bt_status"] = [bt_status(p, int(T))[0] for p, T in zip(Dj.pair, Dj["T"])]
    Dj["gate2"] = Dj.exh_block.fillna(Dj.exh_status)
    Dj.to_csv(os.path.join(OUTD, "parity_decisions.csv"), index=False)
    dj = Dj[(Dj["T"] >= TS("2026-12-08")) & (Dj.exh_universe == "FRENZY") & (Dj.gate2 != "EXH_READ_CAP")]
    xt2 = pd.crosstab(dj.gate2, dj.bt_status)
    say(P, "\nLIVE JOURNAL FRENZY rows 12-08 → 12-14 11:43: gate × backtest status on the same signal\n" + xt2.to_string())
    d0 = TS("2026-12-08")
    lset = set(zip(dj.pair, dj["T"]))
    bsig = X[(X.entry_ms >= d0) & (X.entry_ms < TS("2026-12-14 11:43")) & X.fr & X.is15 & X.RSI15]
    bset = set(zip(bsig.pair, bsig.entry_ms))
    say(P, f"\nSIGNALS 12-08 → 12-14 11:43 (FRENZY): live read crosses {len(lset)} · backtest crosses in a FRENZY window {len(bset)} · both "
           f"{len(lset & bset)} · live-only {len(lset - bset)} · backtest-only {len(bset - lset)}")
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
