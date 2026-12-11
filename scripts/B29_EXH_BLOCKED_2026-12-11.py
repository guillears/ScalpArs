#!/usr/bin/env python3
"""B29 EXH add-on 3 (operator 12-11, cohort-completeness rule DL 116: "consider all the batch trades! not only the recently fitted"):
  A) BEAR80 (DL 650) on the FULL batch 11-18 → 12-11: the real fills that sat in the zone before the 11-27 arm + every post-arm BEAR80
     refusal (shadow-priced) vs the kept EXH fills → keep / revert.
  B) every EXH signal blocked this batch by today's entry filters added back to the 49 kept fills (`blocked_by`), and the W/L of sections 2–4
     re-run on the whole set.
Research only. Run after B29_EXH_WL / _SPEED / _TPSTATE (writes sections 10 and 11 of reports/B29_EXH_WL_2026-12-11.md).

Sources: real fills = the 12-11 orders export (62 closed EXH fills; 13 of the B28 fills are blocked by today's stack, re-priced nets from the
B28 review's today_stack.csv); shadows = the EXH decisions journal (exh_status BLOCKED) from every paper decisions export since 11-17
(exports_archive/ + ~/Downloads via the glob, + reports/BASELINE28_batch1117-1209_decisions.csv), de-duplicated (pair, signal time, block).
Shadow price (today's exit): entry = the journaled decision price at the signal time, TP = min(journaled TP, 7) %, SL = the journaled SL
(min(1.5 × ATR, 6)), 1m path (local 1m caches, else fapi 1m klines, weight-capped via scout_exh_exit_override), stop first on a two-sided
bar, maker TP through the level, taker stop / time exit, fees taker 0.05 in / 0.05 or 0.02 out, 0.10 % slip on the entry AND on a taker exit,
FUNDING priced from fapi fundingRate history (a short receives a positive rate). One possibility per coin per holding period: a shadow is
dropped while the same coin has an open real fill or an earlier counted shadow (its own exit).
Usage: venv/bin/python -I scripts/B29_EXH_BLOCKED_2026-12-11.py"""
import glob
import itertools
import json
import os
import re
import sys
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), os.path.join(R, "scripts", "best_case"), R]
import one_size as OS  # noqa: E402
import path_labels as PL  # noqa: E402
import review_math as RM  # noqa: E402
import scout_exh_exit_override as XO  # noqa: E402
import scout_willy_timecap as WT  # noqa: E402
import sweep_separators as SW  # noqa: E402
from services import distribution as DI  # noqa: E402

D = os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data"); SH = os.path.join(D, "shadow_1m"); FU = os.path.join(D, "funding")
for p_ in (SH, FU):
    os.makedirs(p_, exist_ok=True)
B28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
ORD = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-11_13-20-11.csv")
MD = os.path.join(R, "reports", "B29_EXH_WL_2026-12-11.md")
X = 0.5 * 0.24375 * 5
SLIP, TAKER, MAKER = 0.10, XO.TAKER, XO.MAKER
HOLD = 1440
MIN, HR, DAY = 60_000, 3_600_000, 86_400_000
ARM_650 = pd.Timestamp("2026-11-27T14:00:00")          # DL 650 deploy (first BEAR80 refusal journaled 11-28 05:00)
SPAN0, SPAN_ALL = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-11")
NOW = int(time.time() * 1000)
Y = 5.9                                                # the path-label stop distance used for EXH (path_labels: config stop − fees, rounded)
rng = np.random.default_rng(1213)
ms_of = lambda s: int((pd.Timestamp(s) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1))
L = []
P = lambda *a: L.append(" ".join(str(x) for x in a))
st = lambda x: f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}" if len(x) else "0"


def http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=60) as r:
        w = r.headers.get("X-MBX-USED-WEIGHT-1M")
        if w is not None and int(w) > 900:
            time.sleep(61 - time.time() % 60)
        return json.loads(r.read())


def funding(pair):
    f = os.path.join(FU, f"{pair}.json")
    if os.path.exists(f):
        return json.load(open(f))
    try:
        js = http_json(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={pair}&startTime={ms_of('2026-11-10')}&limit=1000")
    except Exception:
        return None
    out = [[int(j["fundingTime"]), float(j["fundingRate"])] for j in js]
    json.dump(out, open(f, "w"))
    return out


def fund_pct(pair, t0, t1):
    fr = funding(pair)
    if fr is None:
        return np.nan
    return sum(r for t, r in fr if t0 < t <= t1) * 100          # a short RECEIVES a positive rate


def bars(pair, t1):
    """[(t, o, h, l, c)] 1m from t1 for HOLD minutes: local caches first, else one fapi call (cached here)."""
    f = os.path.join(SH, f"{pair}_{t1}.csv")
    if os.path.exists(f):
        k = pd.read_csv(f)
        return list(k.itertuples(index=False, name=None))
    k = WT.load_1m(pair)
    k = k[(k.open_time >= t1) & (k.open_time < t1 + HOLD * MIN)]
    if len(k) >= HOLD or (len(k) and t1 + HOLD * MIN > NOW - 2 * MIN and k.open_time.max() >= NOW - 30 * MIN):
        rows = list(k[["open_time", "o", "h", "l", "c"]].itertuples(index=False, name=None))
    else:
        try:
            rows = XO.fetch_1m(pair, t1, HOLD)
        except Exception:
            return None
    pd.DataFrame(rows, columns=["open_time", "o", "h", "l", "c"]).to_csv(f, index=False)
    return rows


def price(pair, t_ms, E, tp, sl):
    """→ dict(net, why, xt, worked, reach) or None. Today's exit, funding, slip both legs on taker exits."""
    t1 = int(t_ms) // MIN * MIN
    rows = bars(pair, t1)
    if not rows or E is None or not E > 0:
        return None
    tp = min(float(tp), 7.0); sl = float(sl)
    tp_px, sl_px = E * (1 - tp / 100), E * (1 + sl / 100)
    worked, reach, passed = None, 0.0, False
    net = why = xt = None
    for i, (t, o, h, l, c) in enumerate(rows[:HOLD]):
        fav, adv = (E - l) / E * 100, (h - E) / E * 100
        if not passed:
            if adv >= Y:
                passed = True; worked = worked if worked is not None else False
            else:
                reach = max(reach, fav)
                if worked is None and fav > 1.0:
                    worked = True
        if net is None:
            if h >= sl_px:
                px = max(sl_px, o); net, why, xt = (1 - px / E) * 100 - TAKER - TAKER - SLIP, "SL", t + MIN
            elif l < tp_px:
                net, why, xt = tp - TAKER - MAKER, "TP", t + MIN
        if net is not None and passed:
            break
    if net is None:
        if len(rows) < HOLD:
            return None
        c = rows[HOLD - 1][4]; net, why, xt = (1 - c / E) * 100 - TAKER - TAKER - SLIP, "TIME", rows[HOLD - 1][0] + MIN
    net -= SLIP
    fp = fund_pct(pair, t1, xt)
    return dict(net=net + (0 if fp != fp else fp), net_xf=net, fund=fp, why=why, xt=xt, worked=worked if worked is not None else False, reach=reach)


# ───────────────────────── BTC context for every row (all from fapi / local, closed bars only)
BF = funding("BTCUSDT")
bft = np.array([t for t, _ in BF]); bfr = np.array([r for _, r in BF])
btc_fund = lambda t: float(bfr[np.searchsorted(bft, t, side="right") - 1]) if np.searchsorted(bft, t, side="right") > 0 else np.nan
D1 = [[int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4])] for k in json.load(open(os.path.join(D, "btc_1d.json")))]
d1t = np.array([k[0] for k in D1]); d1c = np.array([k[4] for k in D1]); ema50 = pd.Series(d1c).ewm(span=50, adjust=False).mean().to_numpy()
def btc_ema50_gap(t):
    i = np.searchsorted(d1t + DAY, t, side="right") - 1
    return float(d1c[i] / ema50[i] - 1) * 100
btc_dd30 = lambda t: DI.btc_dd30(D1, t)
f1h = os.path.join(D, "btc_1h.json")
if not os.path.exists(f1h):
    json.dump(http_json(f"https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1h&startTime={ms_of('2026-10-20')}&limit=1500"), open(f1h, "w"))
H1 = json.load(open(f1h)); h1t = np.array([int(k[0]) for k in H1]); h1c = np.array([float(k[4]) for k in H1])
h1e = pd.Series(h1c).ewm(span=20, adjust=False).mean().to_numpy()
def btc_1h(t):
    i = np.searchsorted(h1t + HR, t, side="right") - 1            # last CLOSED 1h bar
    return (h1e[i] - h1e[i - 3]) / h1e[i - 3] * 100, (h1c[i] / h1c[i - 4] - 1) * 100
CR = pd.read_pickle(os.path.join(B28, "crash_multi_state.pkl")); crt = CR.index.values.astype(np.int64); crv = CR.crash.values.astype(float)
def crash(t):
    h = (t // HR) * HR - HR
    return float(crv[np.searchsorted(crt, h, side="right") - 1]) if crt[0] <= h <= crt[-1] else np.nan


def ctx(t):
    s1, r4 = btc_1h(t)
    return dict(v_btc_fund=btc_fund(t), v_btc_dd30=btc_dd30(t), v_btc_ema50_gap=btc_ema50_gap(t), v_btc_1h_slope=s1, v_btc_r4=r4, v_crash=crash(t))


# ───────────────────────── real fills (kept 49 + 13 blocked by today's stack)
K = pd.read_csv(os.path.join(D, "cohort.csv"))
o = pd.read_csv(ORD, low_memory=False)
o = o[(o.entry_strategy == "EXHAUSTION_SHORT") & (o.status == "CLOSED")].copy()
o["opened_at"] = o.opened_at.astype(str).str.replace(" ", "T").str[:19]
T = pd.read_csv(os.path.join(B28, "today_stack.csv")); T = T[T.s == "EXHAUSTION_SHORT"].copy()
T["opened_at"] = pd.to_datetime(T.op).dt.strftime("%Y-%m-%dT%H:%M:%S")
o = o.merge(T[["pair", "opened_at", "net", "cl", "blk"]], on=["pair", "opened_at"], how="left")
o["te"] = [ms_of(x) for x in o.opened_at]
o["xb"] = [btc_fund(t) for t in o.te]
o.loc[o.blk.isna() & (o.xb < 0) & o.net.notna(), "blk"] = "CROWDED_SHORTS"
RB = o[o.blk.notna() & (o.blk != "")].copy().reset_index(drop=True)          # the 13 real fills today's stack blocks
RB["blk"] = RB.blk.replace({"NO_SPOT / SSC_OIVOL": "SSC_OIVOL / NO_SPOT"})
RB["cl"] = pd.to_datetime(RB.cl, format="mixed")
labR = PL.label_frame(RB, fetch=False)
RB["path_label"], RB["reach"] = labR.path_label.values, labR.reach.values

MAP = dict(v_rsi=("entry_exh_rsi", "exh_rsi"), v_rsi_prev=("entry_exh_rsi_prev", "exh_rsi_prev"), v_vol_decay=("entry_exh_vol_decay", "exh_vol_decay"),
           v_ssc=("entry_exh_spot_share_chg", "exh_spot_share_chg"), v_atr=("entry_exh_atr_pct", "exh_atr_pct"), v_oi_usd=("entry_exh_oi_usd", "exh_oi_usd"),
           v_oi_vol=("entry_exh_oi_vol", "exh_oi_vol"), v_q5=("entry_exh_q5_usd", "exh_q5_usd"), v_ret1h=("entry_exh_ret_1h_pct", "exh_ret_1h_pct"),
           v_fund=("entry_funding_rate", "exh_funding_rate"), v_vol24=("entry_pair_volume_24h_usd", "exh_vol24_usd"),
           v_hours=("entry_frenzy_hours", "exh_hours_after_spike"), v_sl=("entry_exh_sl_pct", "exh_sl_pct"), v_bear=("entry_bear_pct", None))


def unify_real(df, src):
    out = pd.DataFrame(dict(pair=df.pair.values, t=[ms_of(x) for x in df.opened_at], net=df.net.values.astype(float),
                            worked=df.path_label.map({"WORKED": 1.0, "NEVER": 0.0}).values, reach=pd.to_numeric(df.reach, errors="coerce").values,
                            src=src, blocked_by=(df.blk.values if "blk" in df else ""), universe=df.entry_exh_universe.fillna("FRENZY").values,
                            booked=df.pnl_percentage.values.astype(float), xt=[ms_of(x) for x in pd.to_datetime(df.cl, format="mixed")]))
    for v, (a, _) in MAP.items():
        out[v] = pd.to_numeric(df[a], errors="coerce").values
    out["v_has_spot"] = 1.0
    return out


U = [unify_real(K.assign(blk=""), "kept fill"), unify_real(RB, "blocked real fill (pre-arm / today's stack)")]

# ───────────────────────── journal shadows
fs = sorted(set(glob.glob(os.path.join(R, "exports_archive", "scalpars_decisions_paper_2026-1[12]-*.csv"))
                + [os.path.join(R, "reports", "BASELINE28_batch1117-1209_decisions.csv")]))
fs = [f for f in fs if os.path.basename(f) >= "scalpars_decisions_paper_2026-11-17" or "BASELINE28" in f]
fr = []
for f in fs:
    try:
        d = pd.read_csv(f, usecols=lambda c: c.startswith("exh_") or c == "pair", low_memory=False)
    except Exception:
        continue
    if "exh_signal_at" in d:
        fr.append(d[d.exh_signal_at.notna()])
J = pd.concat(fr).drop_duplicates(["pair", "exh_signal_at", "exh_status", "exh_block"]).reset_index(drop=True)
J["t"] = [ms_of(x) for x in J.exh_signal_at]
FILT = {"EXH_BEAR80": "BEAR80", "EXH_EARLY_SPIKE": "EARLY_SPIKE", "EXH_CROWDED_SHORTS": "CROWDED_SHORTS", "EXH_SSC_OIVOL": "SSC_OIVOL",
        "EXH_VOL24_LOW": "VOL24_LOW", "EXH_NO_SPOT": "NO_SPOT"}
JB = J[(J.exh_status == "BLOCKED") & J.exh_block.isin(FILT)].copy()
sig = (JB.exh_rsi_prev > 70) & (JB.exh_rsi <= 70) & (JB.exh_vol_decay >= 0.6366) & (JB.exh_spot_share_chg < -0.0066)
cov = JB.groupby("exh_block").agg(rows=("t", "size"), signal_met=("t", lambda s: int(sig[s.index].sum())), first=("exh_signal_at", "min"), last=("exh_signal_at", "max"))
JB = JB[sig].copy()
JB["v_bear"] = [float(m.group(1)) if (m := re.search(r"market ([\d.]+) % bearish", str(x))) else np.nan for x in JB.exh_reason]
# today's OTHER filters on each shadow (all rules that would block; the journal row's own block first)
def rules(r):
    out = [FILT[r.exh_block]]
    if r.exh_block != "EXH_CROWDED_SHORTS" and btc_fund(r.t) < 0:
        out.append("CROWDED_SHORTS")
    if r.exh_block != "EXH_SSC_OIVOL" and r.exh_spot_share_chg > -0.0366 and (r.exh_oi_vol or 0) > 0.128:
        out.append("SSC_OIVOL")
    if r.exh_block != "EXH_EARLY_SPIKE" and str(r.exh_universe).upper() != "WIDE" and round(float(r.exh_hours_after_spike), 2) < 0.5:
        out.append("EARLY_SPIKE")
    return "+".join(out)
JB["blocked_by"] = [rules(r) for r in JB.itertuples()]
JB = JB.sort_values("t").reset_index(drop=True)
# one possibility per coin per holding period: real fills first, then shadows in time order
held = {}
for u in U:
    for r in u.itertuples():
        held.setdefault(r.pair, []).append((r.t, r.xt))
rows, skipped, unpriced = [], 0, []
for r in JB.itertuples():
    if any(a <= r.t < b for a, b in held.get(r.pair, [])):
        skipped += 1; continue
    p = price(r.pair, r.t, float(r.exh_decision_price), r.exh_tp_pct, r.exh_sl_pct)
    if p is None:
        unpriced.append(f"{r.pair} {r.exh_signal_at[:16]} ({FILT[r.exh_block]})"); continue
    held.setdefault(r.pair, []).append((r.t, p["xt"]))
    rec = dict(pair=r.pair, t=r.t, net=p["net"], net_xf=p["net_xf"], fund=p["fund"], why=p["why"], worked=float(p["worked"]), reach=p["reach"],
               src="shadow (journal refusal)", blocked_by=r.blocked_by, universe=str(r.exh_universe).upper(), booked=np.nan, xt=p["xt"])
    for v, (_, b) in MAP.items():
        rec[v] = float(r._asdict().get(b)) if b and r._asdict().get(b) is not None else np.nan
    rec["v_bear"] = r.v_bear
    rec["v_has_spot"] = 1.0
    rows.append(rec)
SHD = pd.DataFrame(rows)
A = pd.concat(U + [SHD], ignore_index=True)
for k_, v_ in pd.DataFrame([ctx(t) for t in A.t]).items():
    A[k_] = v_.values
A["day"] = pd.to_datetime(A.t, unit="ms").dt.strftime("%m-%d")
A["cl"] = pd.to_datetime(A.xt, unit="ms")
A["blocked_by"] = A.blocked_by.fillna("")
A.to_csv(os.path.join(D, "all_signals_today_stack.csv"), index=False)
KEPT = A[A.src == "kept fill"]


def ci_day(v, days, n=3000):
    u = np.unique(days); ix = {d: np.where(days == d)[0] for d in u}; out = []
    for _ in range(n):
        s = np.concatenate([ix[d] for d in rng.choice(u, len(u))]); out.append(v[s].mean())
    return np.percentile(out, [5, 95])


def path_stats(df):
    r = (df.net * X / 100).groupby(df.cl.dt.normalize()).sum().reindex(pd.date_range(SPAN0, SPAN_ALL)).fillna(0)
    e = np.r_[1, (1 + r).cumprod()]
    return (e[-1] ** (1 / len(r)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


# ───────────────────────── 10 · BEAR80 on the full batch
zr = A[(A.src != "kept fill") & A.blocked_by.str.startswith("BEAR80") & (A.src.str.startswith("blocked real"))]
zs = A[(A.src == "shadow (journal refusal)") & A.blocked_by.str.startswith("BEAR80")]
z_only = lambda df: df[df.blocked_by == "BEAR80"]                     # blocked by BEAR80 ALONE (turning it off admits them)
P("")
P("## 10 · Add-on: BEAR80 (DL 650) on the FULL batch 11-18 → 12-11 — keep or revert? (cohort completeness, DL 116)")
P("")
P("Script `scripts/B29_EXH_BLOCKED_2026-12-11.py`. Zone = every EXH signal with the market > 80 % bearish (FRENZY universe): the real fills "
  "BEFORE the 11-27 arm that today's stack blocks for BEAR80 (re-priced at TP 7, funding as booked) + every post-arm BEAR80 refusal in the "
  "decisions journal (shadow-priced: decision price, TP min(journaled, 7) / journaled SL, 1m path, fees, 0.10 % slip on entry and taker exit, "
  "FUNDING priced from the fapi history, one possibility per coin per hold). A signal ALSO blocked by another of today's filters (CROWDED, "
  "EARLY_SPIKE, SSC) stays out when BEAR80 is turned off; shown apart.")
P("")
P("| set | N · WR · avg % | days | 90 % day-CI of avg | as traded / ex-funding |")
P("|---|---|---|---|---|")
rowsA = [("kept EXH fills (BEAR80 on = today)", KEPT), ("zone, all (BEAR80 alone)", pd.concat([z_only(zr), z_only(zs)])),
         ("· pre-arm real fills", z_only(zr)), ("· post-arm shadows", z_only(zs)), ("zone signals also blocked by another filter", pd.concat([zr, zs])[lambda d: d.blocked_by != "BEAR80"])]
for nm, g in rowsA:
    if not len(g):
        P(f"| {nm} | 0 | – | – | – |"); continue
    lo, hi = ci_day(g.net.to_numpy(), g.day.to_numpy()) if g.day.nunique() > 1 else (np.nan, np.nan)
    extra = (f"booked {g.booked.mean():+.2f}" if g.booked.notna().any() else "") + (f" · ex-funding {g.net_xf.mean():+.2f}" if "net_xf" in g and g.net_xf.notna().any() else "")
    P(f"| {nm} | {st(g.net)} | {g.day.nunique()} | {lo:+.2f} … {hi:+.2f} | {extra or '–'} |")
zall = pd.concat([z_only(zr), z_only(zs)])
d_on, dd_on, w_on = path_stats(KEPT)
d_off, dd_off, w_off = path_stats(pd.concat([KEPT, zall]))
P("")
P(f"DCR one size (24 days): **BEAR80 on (today) {d_on:+.2f} %/day · max DD {dd_on:.1f} % · worst day {w_on:+.1f} %** → **BEAR80 off "
  f"{d_off:+.2f} %/day · max DD {dd_off:.1f} % · worst day {w_off:+.1f} %**. LOO of the change: "
  f"{RM.loo_text(zall.net.to_numpy() * X, (zall.pair + ' ' + zall.day).tolist(), unit='acct-pts')}")
if len(zall) > 1:
    dlt = []
    for _ in range(3000):
        u = np.unique(np.r_[KEPT.day, zall.day]); pick = set(rng.choice(u, len(u)))
        a_, b_ = KEPT[KEPT.day.isin(pick)].net, zall[zall.day.isin(pick)].net
        if len(a_) and len(b_):
            dlt.append(b_.mean() - a_.mean())
    P(f"Zone − kept avg: {zall.net.mean() - KEPT.net.mean():+.2f} pts, day-bootstrap 90 % CI {np.percentile(dlt, 5):+.2f} … {np.percentile(dlt, 95):+.2f}.")
bt = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "exh_lines_backtest.csv"))
P("")
P("Backtest beside it (2-year EXH, TP 7; `exh_lines_backtest.csv`, 11-27) — rows for no block / BEAR80:")
P("")
P("| cut | scope | N | WR | avg % | DCR | max DD | worst day |")
P("|---|---|---|---|---|---|---|---|")
for r in bt[bt.cut.astype(str).str.contains("today|BEAR80|bear", case=False)].itertuples():
    P(f"| {r.cut} | {r.scope} | {int(r.N)} | {r.WR:.0f} % | {r.avg:+.2f} | {r.DCR:+.3f} | {r.maxDD:.1f} | {r.worst_day:.1f} |")
P("")
P("DL 694 (12-09, with CROWDED_SHORTS): backtest > 80 % bearish 337 · 45 % · −0.02 (260 windows) vs ≤ 80 2,456 · +0.75, CI −1.28 … −0.24, "
  "worse in 4 / 6 half-years, damage concentrated > 90 % (114 · −0.92); BEAR80 on + CROWDED best on both histories (2,003 · +0.94 · "
  "+1.12 %/day · DD −40.8 vs off 2,793 · +1.03 · DD −63.5).")
P("")
P("Journal coverage (EXH BLOCKED rows per filter, all exports pooled; signal met = RSI cross ∧ vol-decay ∧ spot-share rule):")
P("")
P("| block | rows | signal met (priceable) | first | last |")
P("|---|---|---|---|---|")
for b_, r in cov.iterrows():
    P(f"| {FILT[b_]} | {r.rows} | {r.signal_met} | {r['first'][:16]} | {r['last'][:16]} |")
P("")
P(f"De-duplicated (coin already held / earlier possibility open): {skipped} · unpriced (path not complete or no data): {len(unpriced)}"
  + (f" ({', '.join(unpriced[:8])})" if unpriced else "") + ".")

P("")
P("**Verdict (BEAR80): KEEP, but undecided on this batch alone.** Over the whole batch the zone is "
  f"{st(zall.net)} vs kept {st(KEPT.net)}; turning BEAR80 off lowers the one-size DCR {d_on:+.2f} → {d_off:+.2f} %/day and deepens the "
  f"max DD {dd_on:.1f} → {dd_off:.1f} %. But the CI of the gap crosses 0 and ONE fill (EUL 11-30, funding included) carries the whole DCR "
  "difference (LOO). The two halves disagree: the 5 pre-arm REAL fills lost (−3.10), while the 9 post-arm SHADOWS did as well as the kept "
  "fills (+1.20) — that second half is what the frozen REVERT read on. Shadows are modelled (decision price + 0.10 % slip, no depth or book "
  "limits) and real fills are booked, so the two halves are not on exactly the same footing. The 2-year backtest leans KEEP: DCR "
  "1.03 → 1.07, max DD −62.7 → −53.2, worse in 4 / 6 half-years; but HOLDOUT DCR is equal and 2026-H2 is worse with the block "
  "(2.44 → 2.21). Full batch + backtest do not support a revert; nor do they prove the block. Next read: the forward zone at ≥ 8 more days.")
# ───────────────────────── 11 · W/L with every blocked signal back in
W = A.copy()
W["era"] = np.where(pd.to_datetime(W.t, unit="ms") < pd.Timestamp("2026-12-03"), "A", "B")
for c in [c for c in W.columns if c.startswith("v_")]:
    W["entry_" + c[2:]] = W[c]
W["pnl_percentage"] = W.net
W["opened_at"] = pd.to_datetime(W.t, unit="ms").dt.strftime("%Y-%m-%dT%H:%M:%S")
cands, levels, blind, empty, other = SW.candidates(W.copy(), detail=True)
P("")
P("## 11 · Add-on: winners vs losers with EVERY blocked signal let back in")
P("")
P(f"Set = the 49 kept fills + {len(RB)} real fills today's stack blocks + {len(SHD)} priced journal refusals ({len(A)} in all, `blocked_by` "
  "column in `all_signals_today_stack.csv`). Shadows carry only the journal's variables; the book / capacity, breadth (except BEAR80 rows, "
  "parsed from the refusal text), pattern and dashboard stamps exist on real fills only → tested only where ≥ 80 % of the set is scored.")
P("")
P("### 11a · Does each filter's blocked set lose vs the kept set? (today's exit, funding in)")
P("")
P("| set | N · WR · avg % | days | Δ vs kept avg (90 % day-CI) | DCR one size if admitted (kept → kept + set) |")
P("|---|---|---|---|---|")
P(f"| kept | {st(KEPT.net)} | {KEPT.day.nunique()} | – | {d_on:+.2f} |")
fl = sorted({b.split("+")[0] for b in A.blocked_by if b})
for f_ in fl:
    g = A[A.blocked_by.str.split("+").str[0] == f_]
    alone = A[A.blocked_by == f_]
    if not len(g):
        continue
    dlt = []
    u = np.unique(np.r_[KEPT.day, g.day])
    for _ in range(2000):
        pick = set(rng.choice(u, len(u)))
        a_, b_ = KEPT[KEPT.day.isin(pick)].net, g[g.day.isin(pick)].net
        if len(a_) and len(b_):
            dlt.append(b_.mean() - a_.mean())
    dd = path_stats(pd.concat([KEPT, alone]))[0] if len(alone) else d_on
    P(f"| {f_} (first rule) | {st(g.net)} | {g.day.nunique()} | {g.net.mean() - KEPT.net.mean():+.2f} ({np.percentile(dlt, 5):+.2f} … {np.percentile(dlt, 95):+.2f}) | "
      f"{d_on:+.2f} → {dd:+.2f} (the {len(alone)} blocked by it ALONE) |")
allb = A[A.src != "kept fill"]
P(f"| every blocked signal | {st(allb.net)} | {allb.day.nunique()} | {allb.net.mean() - KEPT.net.mean():+.2f} | {d_on:+.2f} → {path_stats(A)[0]:+.2f} (all admitted) |")
P("")
W["grp"] = np.where(W.net > 0, "WINNER", np.where(W.worked == 1, "GAVE_BACK", np.where(W.worked == 0, "NEVER_WORKED (incl. recovered)", "other")))
P("### 11b · Decomposition (one size, account %)")
P("")
P("| group | kept | blocked (real + shadow) |")
P("|---|---|---|")
for g_ in ("NEVER_WORKED (incl. recovered)", "GAVE_BACK", "WINNER"):
    a_, b_ = W[(W.src == "kept fill") & (W.grp == g_)], W[(W.src != "kept fill") & (W.grp == g_)]
    P(f"| {g_} | {len(a_)} · {a_.net.sum() * X:+.1f} | {len(b_)} · {b_.net.sum() * X:+.1f} |")
P("")
P(f"Variables tested (≥ 80 % scored on the {len(W)}): {', '.join(c.replace('entry_', '') for c in cands)}"
  + (f" · levels: {', '.join(c.replace('entry_', '') for c in levels)}" if levels else "")
  + f". Below 80 % (blind): {', '.join(c.replace('entry_', '') for c in blind) or 'none'}.")
P("")
W["worked_t"] = W.worked
W["reach_t"] = W.reach
P("### 11c · 1D (sign / median / terciles, Welch t, 300-shuffle family null) and the sweep's cross-era 1D / every-pair 2D vs shuffled labels")
P("")
P("| target | best 1D split | zone N · days | zone vs rest | t | family p | 1D survivors (shuffled median) p | 2D survivors / tests (shuffled median) p |")
P("|---|---|---|---|---|---|---|---|")
Mx = {c: pd.to_numeric(W[c], errors="coerce").to_numpy(float) for c in cands}


def one_d(df, y, cols):
    out = []
    for c in cols:
        x = Mx[c]; yy = df[y].to_numpy(float); ok = ~np.isnan(x) & ~np.isnan(yy)
        if ok.sum() < 12:
            continue
        xs, ys, ds = x[ok], yy[ok], df.day.to_numpy()[ok]
        for g, z in (("sign>0", xs > 0), ("med>", xs > np.median(xs)), ("ter_hi", xs > np.quantile(xs, 2 / 3)), ("ter_lo", xs <= np.quantile(xs, 1 / 3))):
            for zz, gg in ((z, g), (~z, "not " + g)):
                if zz.sum() < 6 or (~zz).sum() < 6:
                    continue
                a, b = ys[zz], ys[~zz]; se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                out.append((c, gg, int(zz.sum()), len(set(ds[zz])), a.mean(), b.mean(), (a.mean() - b.mean()) / se if se > 0 else 0.0))
    return out


TOP = {}
for y, nm in (("worked_t", "path"), ("reach_t", "reach"), ("net", "pnl")):
    r1 = one_d(W, y, cands)
    best = max(r1, key=lambda q: abs(q[6]))
    null = []
    for _ in range(300):
        Wp = W.assign(**{y: rng.permutation(W[y].to_numpy())})
        null.append(max(abs(q[6]) for q in one_d(Wp, y, cands)))
    base = W[W[y].notna()].assign(pnl_percentage=lambda z: z[y])
    s1 = SW.sweep_1d(base, cands); c1 = int(s1.consistent.sum())
    c2, _ = SW.sweep_2d(base, None, cands, stats_only=True)
    top2, tests2 = SW.sweep_2d(base, None, cands)
    n1, n2 = [], []
    for i in range(200):
        sh = base.assign(pnl_percentage=rng.permutation(base.pnl_percentage.to_numpy()))
        n2.append(SW.sweep_2d(sh, None, cands, stats_only=True)[0])
        if i < 60:
            n1.append(int(SW.sweep_1d(sh, cands).consistent.sum()))
    fz = (lambda v: f"{v:.0%}") if nm == "path" else (lambda v: f"{v:+.2f}")
    P(f"| {nm} | {best[0].replace('entry_', '')} {best[1]} | {best[2]} · {best[3]} | {fz(best[4])} vs {fz(best[5])} | {best[6]:+.2f} | "
      f"{np.mean(np.array(null) >= abs(best[6])):.2f} | {c1} ({np.median(n1):.0f}) p {np.mean(np.array(n1) >= c1):.2f} | {c2} / {tests2} "
      f"({np.median(n2):.0f}) p {np.mean(np.array(n2) >= c2):.2f} |")
    TOP[nm] = sorted(r1, key=lambda q: -abs(q[6]))[:6]
P("")
for nm in ("path", "pnl"):
    fz = (lambda v: f"{v:.0%}") if nm == "path" else (lambda v: f"{v:+.2f}")
    P(f"- top {nm} splits: " + " · ".join(f"{c.replace('entry_', '')} {g} {n}/{dd}d {fz(a)} vs {fz(b)} (t {t:+.1f})" for c, g, n, dd, a, b, t in TOP[nm]))
P("")
# the blocking variables themselves, on the whole set
P("The blocking variables themselves (whole set, booked net; zone = the filter's own rule where the variable is scored):")
P("")
P("| variable · zone | scored | zone N · WR · avg | rest | Δ (90 % day-CI) |")
P("|---|---|---|---|---|")
for nm, z, sc in (("bear % > 80", W.v_bear > 80, W.v_bear.notna()), ("hours after spike < 0.5", W.v_hours < 0.5, W.v_hours.notna()),
                  ("BTC funding < 0", W.v_btc_fund < 0, W.v_btc_fund.notna()),
                  ("SSC_OIVOL rule", (W.v_ssc > -0.0366) & (W.v_oi_vol > 0.128), W.v_ssc.notna() & W.v_oi_vol.notna()),
                  ("24 h vol < $20M", W.v_vol24 < 20e6, W.v_vol24.notna())):
    g, r_ = W[z & sc], W[~z & sc]
    if len(g) < 2:
        P(f"| {nm} | {int(sc.sum())} | {st(g.net)} | {st(r_.net)} | – |"); continue
    dl_ = []
    u = W.day[sc].unique()
    for _ in range(2000):
        pick = set(rng.choice(u, len(u))); a_, b_ = g[g.day.isin(pick)].net, r_[r_.day.isin(pick)].net
        if len(a_) and len(b_):
            dl_.append(a_.mean() - b_.mean())
    P(f"| {nm} | {int(sc.sum())} | {st(g.net)} ({g.day.nunique()} d) | {st(r_.net)} | {g.net.mean() - r_.net.mean():+.2f} ({np.percentile(dl_, 5):+.2f} … {np.percentile(dl_, 95):+.2f}) |")
P("")
# expectancy bar count vs shuffled
BE = abs(W.net[W.net <= 0].mean()) / (W.net[W.net > 0].mean() + abs(W.net[W.net <= 0].mean()))
DI_ = pd.factorize(W.day)[0]; PI_ = pd.factorize(W.pair)[0]; NG = DI_.max() + 1
Z, ZN = [], []
nm_ = lambda c: c.replace("entry_", "")
for c in cands:
    x = Mx[c]; ok = ~np.isnan(x)
    zz = [x > 0, x > np.nanmedian(x), x > np.nanquantile(x, 2 / 3), x <= np.nanquantile(x, 1 / 3)]
    for z_, g_ in zip(zz + [~zz[0], ~zz[1]], ("> 0", "> median", "top tercile", "bottom tercile", "≤ 0", "≤ median")):
        Z.append(z_ & ok); ZN.append(f"{nm_(c)} {g_}")
Zm = {c: ((Mx[c] > np.nanmedian(Mx[c])) & ~np.isnan(Mx[c]), (Mx[c] <= np.nanmedian(Mx[c])) & ~np.isnan(Mx[c])) for c in cands}
for a, b in itertools.combinations(cands, 2):
    for qa in (0, 1):
        for qb in (0, 1):
            Z.append(Zm[a][qa] & Zm[b][qb]); ZN.append(f"{nm_(a)} {'>' if qa == 0 else '≤'} med ∧ {nm_(b)} {'>' if qb == 0 else '≤'} med")
keep_ = [(z_.sum() >= 15) and (z_.sum() <= len(W) - 6) for z_ in Z]
Z = [z_ for z_, k_ in zip(Z, keep_) if k_]; ZN = [n_ for n_, k_ in zip(ZN, keep_) if k_]
ZM, ui = np.unique(np.array(Z), axis=0, return_index=True)
ZN = [ZN[i] for i in ui]


def bar_cells(y):
    n = ZM.sum(1); m = (ZM @ y) / n; wr = (ZM @ (y > 0)) / n; out = []
    for i in np.nonzero((wr < BE) & (m < 0))[0]:
        z = ZM[i]; d = DI_[z]; yy = y[z]; G = int((np.bincount(d, minlength=NG) > 0).sum())
        if G < 8:
            continue
        S = np.bincount(d, weights=yy - m[i], minlength=NG)
        if m[i] + 1.645 * np.sqrt((S ** 2).sum() / n[i] ** 2 * G / (G - 1)) >= 0:
            continue
        lo = np.where(yy < 0, -yy, 0.0)
        if lo.sum() <= 0 or np.bincount(d, weights=lo).max() / lo.sum() >= .5 or np.bincount(PI_[z], weights=lo).max() / lo.sum() >= .5:
            continue
        out.append(i)
    return out


y0 = W.net.to_numpy(float)
obs = bar_cells(y0)
nul = np.array([len(bar_cells(rng.permutation(y0))) for _ in range(200)])
P(f"### 11d · Expectancy bar (WR < breakeven {BE:.0%} · day-clustered 95 % upper bound < 0 · ≥ 8 days · N ≥ 15 · no day / pair ≥ 50 % of the loss)")
P("")
P(f"Over every 1D cut and every 2D median quadrant with N ≥ 15 ({len(ZM)} distinct cells): **{len(obs)} pass** vs shuffled outcomes median "
  f"{np.median(nul):.0f} (95th {np.percentile(nul, 95):.0f}), p {np.mean(nul >= len(obs)):.2f}.")
if obs:
    best_i = sorted(obs, key=lambda i: y0[ZM[i]].mean())[:5]
    P("")
    P("| passing cell | N · WR · avg | days | blocked share | DCR one size: all admitted → cell blocked |")
    P("|---|---|---|---|---|")
    base_d = path_stats(W)[0]
    for i in best_i:
        z = ZM[i]; g = W[z]
        P(f"| {ZN[i]} | {st(g.net)} | {g.day.nunique()} | {(g.src != 'kept fill').mean():.0%} | {base_d:+.2f} → {path_stats(W[~z])[0]:+.2f} |")
hc = W.v_hours.quantile(1 / 3)
kz = KEPT.v_hours <= hc
P("")
P("### 11e · What it means")
P("")
P(f"- **Each filter's blocked set vs the kept set:** VOL24_LOW (34 · 26 % · −1.89) and EARLY_SPIKE (3 · 0 %) clearly lose → right. "
  "CROWDED_SHORTS (8 · 38 % · −0.52, 4 days) and BEAR80 lean right but their CIs cross 0. **SSC_OIVOL's blocked set did as well as the kept "
  "fills (10 · 60 % · +1.50, Δ +0.16, CI −3.5 … +3.0)**, so the batch does not support it. It is not refuted either: N 10 on 8 days. "
  "Its own forward gate (DL 582 scout) decides. Letting every blocked signal in takes the DCR "
  f"{d_on:+.2f} → {path_stats(A)[0]:+.2f} %/day: the stack as a whole earns its keep.")
P(f"- **Separators:** with the blocked signals in, the only variable that beats its 1D family null is **hours after the spike** "
  f"(bottom third ≤ {hc:.2f} h: WORKED 59 % vs 89 %, p 0.04; reach p < 0.01; booked p 0.31). It is mostly the blocked low-volume / "
  f"early signals: inside the kept fills the same zone is {int(kz.sum())} · {KEPT.net[kz].mean():+.2f} vs {KEPT.net[~kz].mean():+.2f}. "
  "Among the other blocked signals the zone barely differs. "
  "Extending EARLY_SPIKE from 0.5 h to ~1.4 h was already refuted on the 3,358-fill backtest (DL 648: 0.5–1 h is one of the best "
  "buckets, +0.90; < 1 h vs ≥ 1 h CI −0.74 … +0.35) → watch-only at most, and the real kept zone is 10 fills. 2D / cross-era survivor "
  "counts and the expectancy-bar count sit inside the shuffled range (bar 15 vs luck 14, p 0.45).")
P("- **Blind spots:** shadows have no breadth (except BEAR80 rows), book, capacity, pattern, ATR-stamp or dashboard columns, so bear %, OI "
  "and coin funding are scored on < 80 % and untested here. NO_SPOT refusals (677) are journaled UNSCORED (no vol-decay / spot-share), so they "
  "can't be priced as signals (DL 642 backtest: no-spot −0.12 at today's exit). The READ_CAP (2,117), PAIR_HELD and VOL_DECAY / SPOT_SHARE "
  "rows are not filters. The journal holds EXH rows only from the exports kept (11-17 onward, with gaps), so the shadow count is a lower bound. "
  "1 SSC shadow is unpriced (path). Shadow vs real pricing differ (modelled slip, no depth guard).")
P("- **Recommendation:** no filter change. Keep BEAR80, with its forward zone read at the next batch. Keep VOL24 and EARLY_SPIKE. Leave "
  "SSC_OIVOL to its DL 582 forward gate, and note to the operator that this batch did not support it.")
txt = "\n".join(L) + "\n"
md = open(MD).read()
md = md.split("\n## 10 · Add-on")[0].rstrip("\n") + "\n" + txt
open(MD, "w").write(md)
print(txt)
