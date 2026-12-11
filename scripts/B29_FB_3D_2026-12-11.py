#!/usr/bin/env python3
"""B29 FLATBASE_SHORT — theory-first 2D / 3D winners-vs-losers on the 545-fill backtest, DESIGN → HOLDOUT (research only, no bot change).

Pre-registration: reports/B29_FB_3D_2026-12-11_PREREG.md (written after `--stage quant`, BEFORE `--stage run` read any outcome).
Report: reports/B29_FB_3D_2026-12-11.md · tables: reports/B29_FB_3D_2026-12-11_data/tables.txt.

Backtest = the 545 kept FLATBASE fills used by DL 652 / 671 / 672 / 704 and B29_FB_WL (reports/FLATBASE_NOPROGRESS_STOP_2026-11-27_data/base.csv
src == 'BT'; price TP +5 / stop +10 / 72 h; DL 679: outcome agrees with today's net TP 98.3 %, DL 685: today's exit ≈ +1.15 vs +1.13).
Entry-time features (every one read at or before the entry bar's open):
  reports/OOS_REAL_FLATBASE_data/wl_features.csv (pump / confirm / 5m-1h-4h indicators / BTC / breadth / funding),
  reports/FLATBASE_LONGTREND_2026-11-29_data/feat_bt.pkl (1D / 12h / 4h trends, 30–180 d),
  reports/FLATBASE_THEORY_2026-11-27_data/metrics.csv (14-day base shape), reports/FLATBASE_CRASH_STATE_2026-12-10_data/cohort_bt.csv (BTC dd30, crash R1 / R2),
  BTC 72 h above-EMA20 share rebuilt from BTC 5m (B29_FB_WL parity 0.97), OI / long-short / taker REBUILT here from the local data.binance.vision
  metrics cache with the ALIGNED read (rows with create_time ≤ T − 5 min only; the old wl_features read had up to 5 min look-ahead).
DESIGN = entry < 2026-01-01 (230 fills) · HOLDOUT = 2026 (315). The DL 603 split (2025-07-01) leaves 94 DESIGN fills — too few for a 3D cell at N ≥ 15.
Stages: build (features, no outcomes) · quant (DESIGN feature quantiles, no outcomes) · run (everything). Network (run only, cached in _data):
  ≤ 2 BTC 5m tail requests, one 5m kline per real fill for dist_base, coin 1d / 4h klines missing from the LONGTREND cache (weight-budgeted, stops on 418 / 429).
Usage: venv/bin/python -I scripts/B29_FB_3D_2026-12-11.py --stage build|quant|run"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "reports", "B29_FB_3D_2026-12-11_data")
os.makedirs(OUT, exist_ok=True)
FEAT = os.path.join(OUT, "features.pkl")
HR, DAY, MIN = 3_600_000, 86_400_000, 60_000
X = 0.2 * 0.24375 * 5                       # one size (account % per 1 % of price move)
SPLIT = int(pd.Timestamp("2026-01-01").value // 10**6)   # DESIGN = 2024-H2 … 2025-H2 (230) · HOLDOUT = 2026 (315)
rng = np.random.default_rng(20261211)
P = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    P.append(s)


# ───────────────────────── variables (entry-time only; outcome / post-entry columns never enter)
WL_VARS = ["flat14", "turnover", "off_peak_pct", "peak_age_h", "hours", "vs_vwap", "run_pct", "repeat_30d",
           "rsi_5m", "adx_5m", "emagap_5m", "atr_5m", "rsi_1h", "adx_1h", "emagap_1h", "atr_1h", "rsi_4h", "adx_4h", "emagap_4h", "atr_4h",
           "lower_high_count", "listing_age_d", "confirm_depth", "s4_to_conf_h", "conf_range", "hh_ratio", "dist_base", "range24",
           "breadth_pos24", "btc_rsi_1h", "btc_adx_1h", "btc_rsi_4h", "btc_ret_4h", "btc_ret_24h", "btc_bull_1d", "hour_block", "weekday",
           "funding_rate_pct", "funding_hourly"]
LT_VARS = ["r30", "r60", "r90", "r180", "d1_ema20", "d1_ema50", "d1_ema200", "d1_s50", "d1_stack", "dd90", "dd180", "reg60", "r2_60", "lh",
           "flat30", "vol30", "h12_ema50", "h12_s50", "h4_ema50", "h4_ema200", "h4_s50", "h4_s200", "e_vs_h4_200", "e_vs_h12_50", "pk_run",
           "e_vs_d1_50", "pk_vs_d1_50", "e_vs_d1_200", "pk_vs_d1_200", "e_vs_hi30", "pk_vs_hi30", "e_vs_hi60", "pk_vs_hi60", "e_vs_hi90",
           "pk_vs_hi90", "e_vs_reg60"]
TH_VARS = ["F1_range", "F2_vol", "F3_trend", "F4_quiet", "F5_r2", "F6_pump_vs_noise"]
MK_VARS = ["oi_chg_24h", "oi_chg_4h", "oi_value_usd", "toptrader_ls", "toptrader_acct_ls", "global_acct_ls", "taker_ls", "taker_ls_1h"]
MACRO = ["dd30", "R1", "R2", "a72"]
MARKET = {"breadth_pos24", "btc_rsi_1h", "btc_adx_1h", "btc_rsi_4h", "btc_ret_4h", "btc_ret_24h", "btc_bull_1d", "dd30", "R1", "R2", "a72",
          "hour_block", "weekday"}
VARS = WL_VARS + LT_VARS + TH_VARS + MK_VARS + MACRO


def metrics_aligned(pair, T, mdir):
    """OI / long-short / taker at entry T from the daily metrics cache — only rows whose create_time ≤ T − 5 min (aligned read)."""
    out = dict(oi_chg_24h=np.nan, oi_chg_4h=np.nan, oi_value_usd=np.nan, toptrader_ls=np.nan, toptrader_acct_ls=np.nan,
               global_acct_ls=np.nan, taker_ls=np.nan, taker_ls_1h=np.nan)
    parts = []
    for dd in (1, 0):
        fp = os.path.join(mdir, f"{pair}.{pd.to_datetime(T - dd * DAY, unit='ms').strftime('%Y-%m-%d')}.csv")
        if os.path.exists(fp):
            try:
                x = pd.read_csv(fp)
                if "create_time" in x.columns:
                    parts.append(x)
            except Exception:
                pass
    if not parts:
        return out
    x = pd.concat(parts)
    x["ts"] = pd.to_datetime(x.create_time).astype("datetime64[ms]").astype("int64")
    x = x.sort_values("ts").drop_duplicates("ts")
    x = x[x.ts <= T - 5 * MIN]
    if not len(x) or T - x.iloc[-1].ts > 2 * HR:
        return out
    cur = x.iloc[-1]
    oi = x.set_index("ts").sum_open_interest_value.astype(float)
    out["oi_value_usd"] = float(cur.sum_open_interest_value)
    for hrs, key in ((24, "oi_chg_24h"), (4, "oi_chg_4h")):
        prev = oi[oi.index <= cur.ts - hrs * HR]
        if len(prev) and cur.ts - hrs * HR - prev.index[-1] <= HR and prev.iloc[-1] > 0:
            out[key] = (cur.sum_open_interest_value / prev.iloc[-1] - 1) * 100
    out["toptrader_ls"] = float(cur.get("sum_toptrader_long_short_ratio", np.nan))
    out["toptrader_acct_ls"] = float(cur.get("count_toptrader_long_short_ratio", np.nan))
    out["global_acct_ls"] = float(cur.get("count_long_short_ratio", np.nan))
    out["taker_ls"] = float(cur.get("sum_taker_long_short_vol_ratio", np.nan))
    last = x[x.ts > cur.ts - HR]
    out["taker_ls_1h"] = float(pd.to_numeric(last.sum_taker_long_short_vol_ratio, errors="coerce").mean())
    return out


def btc_a72_fn():
    k5 = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "btc_5m_2024.pkl")).drop_duplicates("open_time").sort_values("open_time")
    kt, kc = k5.open_time.values.astype("int64"), k5.c.values.astype(float)

    def above72(te):       # engine: EMA20 seeded at the first of ≤ 999 closed 5m bars, share of the last 864 closes above it
        j = int(np.searchsorted(kt, (te // 300_000) * 300_000))
        cl = kc[max(j - 999, 0): j]
        if len(cl) < 940:
            return np.nan
        e_, fl = cl[0], []
        for c_ in cl:
            e_ = c_ * (2 / 21) + e_ * (19 / 21)
            fl.append(c_ > e_)
        return 100.0 * sum(fl[-864:]) / 864
    return above72


def build():
    base = pd.read_csv(os.path.join(R, "reports", "FLATBASE_NOPROGRESS_STOP_2026-11-27_data", "base.csv"))
    B = base[base.src == "BT"].rename(columns={"ep": "key"})[["key", "pair", "te", "tx", "why", "net", "hold_h"]].copy()
    w = pd.read_csv(os.path.join(R, "reports", "OOS_REAL_FLATBASE_data", "wl_features.csv"), low_memory=False)
    B = B.merge(w[["key", "cf_entry_t"] + WL_VARS], on="key", how="left")
    assert (B.cf_entry_t == B.te).all(), "wl_features entry != base entry"
    lt = pd.read_pickle(os.path.join(R, "reports", "FLATBASE_LONGTREND_2026-11-29_data", "feat_bt.pkl"))
    lt = lt[lt.src == "KEPT"]
    B = B.merge(lt[["key"] + LT_VARS], on="key", how="left")
    th = pd.read_csv(os.path.join(R, "reports", "FLATBASE_THEORY_2026-11-27_data", "metrics.csv"))
    B = B.merge(th[th.set == "BT"][["pair", "te"] + TH_VARS], on=["pair", "te"], how="left")
    cs = pd.read_csv(os.path.join(R, "reports", "FLATBASE_CRASH_STATE_2026-12-10_data", "cohort_bt.csv"))
    B = B.merge(cs[["pair", "te", "dd30", "R1", "R2"]], on=["pair", "te"], how="left")
    B["R1"], B["R2"] = B.R1.astype(float), B.R2.astype(float)
    mdir = os.path.join(R, "reports", "POST_FRENZY_WL_data", "metrics")
    M = pd.DataFrame([metrics_aligned(p, int(t), mdir) for p, t in zip(B.pair, B.te)])
    B = pd.concat([B.reset_index(drop=True), M], axis=1)
    a72 = btc_a72_fn()
    B["a72"] = [a72(int(t)) for t in B.te]
    assert len(B) == 545 and B.key.is_unique
    B.to_pickle(FEAT)
    cov = B[VARS].notna().mean()
    say(f"built {len(B)} backtest fills · {len(VARS)} entry-time variables · coverage min {cov.min():.0%} ({cov.idxmin()}) · "
        f"variables < 90 %: " + (", ".join(f"{k} {v:.0%}" for k, v in cov[cov < 0.9].items()) or "none"))


def quant():
    B = pd.read_pickle(FEAT)
    D = B[B.te < SPLIT]
    say(f"DESIGN {len(D)} fills ({pd.to_datetime(D.te.min(), unit='ms'):%Y-%m-%d} → {pd.to_datetime(D.te.max(), unit='ms'):%Y-%m-%d}) · "
        f"HOLDOUT {int((B.te >= SPLIT).sum())} fills — FEATURE quantiles on DESIGN only (no outcome read)")
    q = D[VARS].quantile([1 / 3, 0.5, 2 / 3]).T
    q.columns = ["q33", "q50", "q67"]
    say(q.round(4).to_string())

# ───────────────────────── run: hypotheses → exhaustive 2D / 3D vs null → real fills
HYP = {   # pre-registered (reports/B29_FB_3D_2026-12-11_PREREG.md) — theorised LOSER cells, cuts frozen
    "H1 fake break": [("confirm_depth", ">", -1.4531), ("taker_ls_1h", ">", 1.0), ("F3_trend", ">", 0.0)],
    "H2 no room": [("dist_base", "<=", 8.2919), ("off_peak_pct", "<=", -14.3814), ("atr_1h", "<=", 4.2644)],
    "H3 strong coin": [("d1_ema20", ">", 0.0), ("peak_age_h", "<=", 5.9167), ("F2_vol", "<=", 3.732)],
    "H4 trend + new money": [("e_vs_d1_50", ">", 0.0), ("r90", ">", 0.0), ("oi_chg_24h", ">", 104.06)],
    "H5 market lift": [("btc_ret_24h", ">", 0.0), ("breadth_pos24", ">", 50.0), ("btc_rsi_1h", ">", 50.0)],
    "H6 short crowding": [("funding_rate_pct", "<=", -0.0932), ("oi_chg_4h", ">", -4.6455), ("toptrader_ls", "<=", 1.0754)],
    "H7 late entry, BTC weak": [("a72", "<=", 46.6), ("rsi_5m", "<=", 40.0)],
    "H8 pump not done": [("hours", "<=", 7.1111), ("vs_vwap", ">", -1.682), ("run_pct", ">=", 42.147)],
}
# real-fill stamp for a backtest variable (cohort.csv); None = not stamped on real fills
REAL_MAP = {"rsi_5m": ("entry_rsi", 1.0), "a72": ("a72_rebuilt", 1.0), "funding_rate_pct": ("entry_funding_rate", 100.0),
            "hours": ("entry_frenzy_hours", 1.0), "vs_vwap": ("entry_frenzy_vs_vwap_pct", 1.0), "off_peak_pct": ("entry_flatbase_off_peak_pct", 1.0),
            "peak_age_h": ("entry_flatbase_peak_age_h", 1.0), "flat14": ("entry_flatbase_flat14_pct", 0.01), "turnover": ("entry_vol_mcap_ratio", 1.0),
            "listing_age_d": ("entry_pair_age_days", 1.0), "dd30": ("m_btc_dd30", 1.0), "btc_rsi_1h": ("entry_btc_rsi_1h", 1.0),
            "adx_5m": ("entry_adx", 1.0), "R1": ("m_crash_R1", 1.0), "R2": ("m_crash_R2", 1.0)}
# legs rebuilt for the 40 real fills by real_legs() (same formulas as the backtest builders): coin 1D / 12h / 4h trends (FLATBASE_LONGTREND feats),
# coin 4h indicators, BTC 1h / 4h indicators, BTC 1D regime
REBUILT = ["r30", "r60", "r90", "r180", "d1_ema20", "d1_ema50", "d1_ema200", "d1_s50", "d1_stack", "dd90", "dd180", "reg60", "r2_60", "lh", "flat30",
           "vol30", "h12_ema50", "h12_s50", "h4_ema50", "h4_ema200", "h4_s50", "h4_s200", "e_vs_h4_200", "e_vs_h12_50", "pk_run", "e_vs_d1_50",
           "pk_vs_d1_50", "e_vs_d1_200", "pk_vs_d1_200", "e_vs_hi30", "pk_vs_hi30", "e_vs_hi60", "pk_vs_hi60", "e_vs_hi90", "pk_vs_hi90", "e_vs_reg60",
           "rsi_4h", "adx_4h", "emagap_4h", "atr_4h", "dist_base", "btc_rsi_1h", "btc_adx_1h", "btc_rsi_4h", "btc_ret_4h", "btc_ret_24h", "btc_bull_1d"]
REAL_MAP.update({v: (v, 1.0) for v in REBUILT})
OPS = {">": np.greater, "<=": np.less_equal, ">=": np.greater_equal, "<": np.less}


def _ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().values


def _rsi(c, n=14):
    d = np.diff(c, prepend=c[0]); up = np.clip(d, 0, None); dn = np.clip(-d, 0, None)
    au = pd.Series(up).ewm(alpha=1 / n, adjust=False).mean().values; ad = pd.Series(dn).ewm(alpha=1 / n, adjust=False).mean().values
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 - 100 / (1 + au / ad)


def _atr_adx(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    ph, pl = np.r_[h[0], h[:-1]], np.r_[l[0], l[:-1]]
    upm, dnm = h - ph, pl - l
    pdm = np.where((upm > dnm) & (upm > 0), upm, 0.0); mdm = np.where((dnm > upm) & (dnm > 0), dnm, 0.0)
    sm = lambda x: pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().values  # noqa: E731
    atr = sm(tr)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi, mdi = 100 * sm(pdm) / atr, 100 * sm(mdm) / atr
        dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    return atr, sm(np.nan_to_num(dx))


def _tf(t, o, h, l, c, ms):
    """resample 5m → ms bars and return the wl_features indicator set (same formulas as oos_real_flatbase_wl_features.tf_feats)"""
    k = t // ms * ms
    df = pd.DataFrame({"k": k, "h": h, "l": l, "c": c}).groupby("k").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
    kh, kl_, kc = df.h.values, df.l.values, df.c.values
    atr, adx = _atr_adx(kh, kl_, kc)
    return dict(close_t=df.index.values.astype("int64") + ms, c=kc, rsi=_rsi(kc), adx=adx, gap=(_ema(kc, 13) - _ema(kc, 50)) / kc * 100, atr=atr / kc * 100)


def real_legs(C):
    """rebuild the backtest-only legs for the 40 real fills — coin trends via FLATBASE_LONGTREND.feats (its kline cache, fetches if missing,
    weight-budgeted, stops on 418 / 429), coin 4h indicators from the same 4h klines, BTC 1h / 4h from BTC 5m (local + ≤ 2 tail requests)"""
    import importlib
    import json
    import urllib.request
    sys.path[:0] = [os.path.join(R, "scripts")]
    LT = importlib.import_module("FLATBASE_LONGTREND_2026-11-29")
    C = C.copy()
    # spike time (the ON bar close, as LONGTREND's real builder reads it): entry_frenzy_spike_at of the real fill (orders exports + master pool)
    import glob
    sp_ = {}
    srcs = sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv"))) + [os.path.join(R, "reports", "MASTER_POOL_stacked.csv")]
    for fn in srcs:
        try:
            o_ = pd.read_csv(fn, low_memory=False, usecols=lambda c: c in ("pair", "opened_at", "entry_strategy", "entry_frenzy_spike_at"))
        except Exception:
            continue
        if "entry_frenzy_spike_at" not in o_ or "entry_strategy" not in o_:
            continue
        o_ = o_[(o_.entry_strategy == "FLATBASE_SHORT") & o_.entry_frenzy_spike_at.notna()]
        for p_, a_, s_ in zip(o_.pair, o_.opened_at, o_.entry_frenzy_spike_at):
            sp_[(p_, int(pd.Timestamp(str(a_)[:19]).value // 10**6) // 1000)] = int(pd.Timestamp(str(s_)[:19]).value // 10**6)
    Y = pd.read_pickle(os.path.join(R, "reports", "FLATBASE_LONGTREND_2026-11-29_data", "feat_real.pkl"))
    rows, nsp = [], 0
    dfn = os.path.join(OUT, "dist_base_k5.json")
    dist_cache = json.load(open(dfn)) if os.path.exists(dfn) else {}
    for r in C.itertuples():
        sp = sp_.get((r.pair, int(r.real_te) // 1000))
        if sp is not None:
            nsp += 1
            f = LT.feats(r.pair, sp, int(r.te), float(r.E))
        else:      # HH shadows carry no stamps: take the LONGTREND real row of the same setup if there is one
            q = Y[(Y.pair == r.pair) & ((Y.te - r.te).abs() <= DAY)]
            f = q.iloc[0][[c for c in REBUILT if c in Y.columns]].to_dict() if len(q) else {}
        if sp is not None:      # dist_base = entry ÷ the 5m close 6 bars before the ON bar (on_t = spike − 5 min) − 1, as wl_features builds it
            k0 = dist_cache.get(f"{r.pair}|{sp}")
            if k0 is None:
                u_ = f"https://fapi.binance.com/fapi/v1/klines?symbol={r.pair}&interval=5m&startTime={sp - 5 * MIN - 30 * MIN}&limit=1"
                with urllib.request.urlopen(u_, timeout=20) as u:
                    if int(u.headers.get("X-MBX-USED-WEIGHT-1M", "0") or 0) > 1000:
                        raise SystemExit("Binance weight > 1000 — stop")
                    q_ = json.loads(u.read())
                k0 = float(q_[0][4]) if q_ and int(q_[0][0]) == sp - 35 * MIN else float("nan")
                dist_cache[f"{r.pair}|{sp}"] = k0
            f["dist_base"] = (float(r.E) / k0 - 1) * 100 if k0 == k0 else np.nan
        H4 = LT.kl(r.pair, "4h", int(r.te), 499)
        H4 = H4[H4[:, 5] < r.te] if len(H4) else H4
        if len(H4) >= 60:
            atr, adx = _atr_adx(H4[:, 2], H4[:, 3], H4[:, 4])
            c4 = H4[:, 4]
            f.update(rsi_4h=_rsi(c4)[-1], adx_4h=adx[-1], emagap_4h=((_ema(c4, 13) - _ema(c4, 50)) / c4 * 100)[-1], atr_4h=(atr / c4 * 100)[-1])
        rows.append(f)
    json.dump(dist_cache, open(dfn, "w"))
    say(f"real fills with a spike time for the trend legs: {nsp} of {len(C)} (the rest from LONGTREND feat_real if the same setup is there, else unscored)")
    F_ = pd.DataFrame(rows)
    for c in REBUILT:
        C[c] = pd.to_numeric(F_[c], errors="coerce").values if c in F_ else np.nan
    k5 = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "btc_5m_2024.pkl")).drop_duplicates("open_time").sort_values("open_time")
    tail = os.path.join(OUT, "btc_5m_tail.json")
    if not os.path.exists(tail):
        js, t0 = [], int(k5.open_time.max()) + 1
        for _ in range(2):
            with urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=5m&startTime={t0}&limit=1000", timeout=20) as u:
                if int(u.headers.get("X-MBX-USED-WEIGHT-1M", "0") or 0) > 1000:
                    raise SystemExit("Binance weight > 1000 — stop")
                q = json.loads(u.read())
            if not q:
                break
            js += q
            t0 = int(q[-1][0]) + 1
        json.dump(js, open(tail, "w"))
    js = json.load(open(tail))
    tk = pd.DataFrame([[int(z[0]), float(z[1]), float(z[2]), float(z[3]), float(z[4])] for z in js if int(z[6]) < int(pd.Timestamp.now(tz="UTC").value // 10**6)],
                      columns=["open_time", "o", "h", "l", "c"])
    k5 = pd.concat([k5[["open_time", "o", "h", "l", "c"]], tk]).drop_duplicates("open_time").sort_values("open_time")
    t, o, h, l, c = (k5[x].values.astype("int64" if x == "open_time" else float) for x in ("open_time", "o", "h", "l", "c"))
    f1, f4 = _tf(t, o, h, l, c, HR), _tf(t, o, h, l, c, 4 * HR)
    for i, T in zip(C.index, C.te.astype("int64")):
        j1 = np.searchsorted(f1["close_t"], T, side="right") - 1
        j4 = np.searchsorted(f4["close_t"], T, side="right") - 1
        C.loc[i, "btc_rsi_1h"], C.loc[i, "btc_adx_1h"], C.loc[i, "btc_rsi_4h"] = f1["rsi"][j1], f1["adx"][j1], f4["rsi"][j4]
        C.loc[i, "btc_ret_4h"] = (f1["c"][j1] / f1["c"][j1 - 4] - 1) * 100
        C.loc[i, "btc_ret_24h"] = (f4["c"][j4] / f4["c"][j4 - 6] - 1) * 100
    C["btc_bull_1d"] = (~C.m_btc_bear1d.astype(bool)).astype(float)
    return C


def cell_mask(df, legs):
    m = np.ones(len(df), bool)
    for v, op, c in legs:
        x = pd.to_numeric(df[v], errors="coerce").values.astype(float)
        m &= np.isfinite(x) & OPS[op](np.nan_to_num(x, nan=np.nan), c)
    return m


def boot(net, days, nb=10_000):
    """UTC-day-clustered bootstrap of the mean → (95 % upper bound, P(mean ≥ 0))"""
    u = pd.Series(net).groupby(np.asarray(days))
    S_, N_ = u.sum().values, u.size().values
    if len(S_) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(S_), (nb, len(S_)))
    mu = S_[idx].sum(1) / N_[idx].sum(1)
    return np.percentile(mu, 95), (mu >= 0).mean()


def dpath(net, tx, d0, d1):
    Dd = pd.date_range(d0, d1)
    cl = pd.to_datetime(np.asarray(tx).astype("int64"), unit="ms").normalize()
    r = pd.Series(np.asarray(net) * X / 100, index=cl).groupby(level=0).sum().reindex(Dd).fillna(0)
    eq = np.r_[1, (1 + r.values).cumprod()]
    return (eq[-1] ** (1 / len(Dd)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100


def fmt(g):
    return f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f} · Σ {g.net.sum():+.0f}" if len(g) else "0"


def bar(g, BE):
    """locked expectancy bar on a blocked cohort g (net %, day, pair)"""
    if len(g) < 2:
        return dict(ok=False, txt="N < 2")
    hi, pn = boot(g.net.values, g.day.values)
    loss = (-g.net.clip(upper=0))
    tl = loss.sum()
    dmax = loss.groupby(g.day).sum().max() / tl if tl > 0 else 1.0
    pmax = loss.groupby(g.pair).sum().max() / tl if tl > 0 else 1.0
    c1, c2, c3, c4 = (g.net > 0).mean() < BE, hi < 0, g.day.nunique() >= 8 and max(dmax, pmax) < 0.5, len(g) >= 15
    return dict(ok=c1 and c2 and c3 and c4, txt=f"① WR {(g.net > 0).mean():.0%} {'✓' if c1 else '✗'} · ② 95 % hi {hi:+.2f} {'✓' if c2 else '✗'} · "
                f"③ {g.day.nunique()} days, top day {dmax:.0%} / pair {pmax:.0%} {'✓' if c3 else '✗'} · ④ N {len(g)} {'✓' if c4 else '✗'}")


def binarise(B, D):
    """every variable split once at its DESIGN median (≤ 3 distinct values: == DESIGN mode vs ≠); NaN → neither side"""
    cols, names = [], []
    for v in VARS:
        x = pd.to_numeric(B[v], errors="coerce").values.astype(float)
        xd = x[D & np.isfinite(x)]
        if len(xd) < 20:
            continue
        if len(np.unique(xd)) <= 3:
            mode = pd.Series(xd).mode().iloc[0]
            lo, hi = np.isfinite(x) & (x == mode), np.isfinite(x) & (x != mode)
            lab = (f"{v} = {mode:g}", f"{v} ≠ {mode:g}")
        else:
            med = np.median(xd)
            lo, hi = np.isfinite(x) & (x <= med), np.isfinite(x) & (x > med)
            lab = (f"{v} ≤ {med:.4g}", f"{v} > {med:.4g}")
        if min(lo[D].mean(), hi[D].mean()) < 0.05:
            continue
        cols += [lo, hi]
        names += [(v, lab[0]), (v, lab[1])]
    return np.array(cols, dtype=np.float32).T, names


def tstats(cnt, s1, s2, n_all, S_all, Q_all):
    """Welch t of the cell mean vs the rest of the half (vectorised); cnt / s1 / s2 = cell N / Σy / Σy²"""
    with np.errstate(divide="ignore", invalid="ignore"):
        m_c = s1 / cnt
        v_c = s2 / cnt - m_c ** 2
        n_r = n_all - cnt
        m_r = (S_all - s1) / n_r
        v_r = (Q_all - s2) / n_r - m_r ** 2
        t = (m_c - m_r) / np.sqrt(v_c * cnt / np.maximum(cnt - 1, 1) / cnt + v_r * n_r / np.maximum(n_r - 1, 1) / n_r)
    return t, m_c


class Screen:
    """all 2D (pair × 4) and all 3D (triple × 8, k > j > i) cells on one half; recomputes sums for any outcome vector y"""

    def __init__(self, Bm, names):
        self.Bm, self.names = Bm, names
        vi = np.array([i // 2 for i in range(Bm.shape[1])])
        I, J = [], []
        for a in range(Bm.shape[1]):
            for b in range(a + 1, Bm.shape[1]):
                if vi[a] < vi[b]:
                    I.append(a); J.append(b)
        self.I, self.J, self.vi = np.array(I), np.array(J), vi
        self.mask3 = vi[None, :] > vi[self.J][:, None]          # third leg strictly after the second leg's variable

    def stats(self, rows, y):
        Bh = self.Bm[rows]
        y = y.astype(np.float32)
        P2 = Bh[:, self.I] * Bh[:, self.J]                         # n × pairs
        n_all, S_all, Q_all = len(y), float(y.sum()), float((y ** 2).sum())
        c2, s2_, q2 = P2.sum(0), y @ P2, (y ** 2) @ P2
        t2, m2 = tstats(c2, s2_, q2, n_all, S_all, Q_all)
        c3 = P2.T @ Bh
        s3 = (P2 * y[:, None]).T @ Bh
        q3 = (P2 * (y ** 2)[:, None]).T @ Bh
        t3, m3 = tstats(c3, s3, q3, n_all, S_all, Q_all)
        return (c2, t2, m2), (c3, t3, m3)


def run():
    B = pd.read_pickle(FEAT).sort_values("te").reset_index(drop=True)
    B["W"] = B.net > 0
    B["day"] = (B.te // DAY).astype("int64")
    dt = pd.to_datetime(B.te, unit="ms")
    B["half"] = dt.dt.year.astype(str) + "-H" + np.where(dt.dt.month <= 6, "1", "2")
    D, H = (B.te < SPLIT).values, (B.te >= SPLIT).values
    w_, l_ = B.net[B.W].mean(), -B.net[~B.W].mean()
    BE = l_ / (w_ + l_)
    say("## 0 · Backtest")
    say(f"545 kept · {fmt(B)} · DESIGN (< 2026-01-01) {fmt(B[D])} · HOLDOUT (2026) {fmt(B[H])} · breakeven WR {BE:.1%} (avg win {w_:+.2f} / loss {-l_:+.2f})")
    say("per half-year: " + " · ".join(f"{h} {fmt(g)}" for h, g in B.groupby("half")))
    rc = pd.read_csv(os.path.join(R, "reports", "OOS_REAL_FLATBASE_data", "wl_features.csv"), usecols=["key", "cf_reach"]).set_index("key").cf_reach.reindex(B.key).values
    say(f"REACH before the stop (descriptive): winners median {np.nanmedian(rc[B.W.values]):+.1f} % · losers median {np.nanmedian(rc[~B.W.values]):+.1f} %")

    # ── 1 · pre-registered hypotheses
    say("\n## 1 · Pre-registered theory hypotheses (cell = theorised LOSER cohort; pass = HOLDOUT avg < 0 ∧ < rest ∧ P(avg ≥ 0) ≤ 0.00625, DESIGN same side)")
    say("| # | DESIGN cell / rest | HOLDOUT cell / rest | HOLDOUT P(avg ≥ 0) | per half-year cell avg (N) | pass | whole-backtest bar |")
    say("|---|---|---|---|---|---|---|")
    HR_ = {}
    for name, legs in HYP.items():
        m = cell_mask(B, legs)
        scored = np.ones(len(B), bool)
        for v, _, _ in legs:
            scored &= np.isfinite(pd.to_numeric(B[v], errors="coerce").values.astype(float))
        gD, rD, gH, rH = B[m & D], B[~m & D & scored], B[m & H], B[~m & H & scored]
        _, pH = boot(gH.net.values, gH.day.values) if len(gH) > 1 else (np.nan, np.nan)
        ok = len(gH) > 1 and gH.net.mean() < 0 and gH.net.mean() < rH.net.mean() and pH <= 0.05 / 8 and len(gD) and gD.net.mean() < rD.net.mean()
        hh = " · ".join(f"{h[2:]} {g.net[m[g.index]].mean():+.2f} ({int(m[g.index].sum())})" for h, g in B.groupby("half") if m[g.index].sum())
        bb = bar(B[m], BE)
        HR_[name] = dict(m=m, ok=ok, bar=bb)
        mkt = " (market-only → days: D " + str(gD.day.nunique()) + " / H " + str(gH.day.nunique()) + ")" if all(v in MARKET for v, _, _ in legs) else ""
        say(f"| {name}{mkt} | {fmt(gD)} / {rD.net.mean():+.2f} | {fmt(gH)} / {rH.net.mean():+.2f} | {pH:.3f} | {hh} | {'✓' if ok else '✗'} | {bb['txt']} |")
    for name, legs in HYP.items():         # size-down read: positive but ≥ 1 pt below the rest in both halves
        m = HR_[name]["m"]
        gD, gH = B.net[m & D], B.net[m & H]
        rD, rH = B.net[~m & D], B.net[~m & H]
        if len(gD) and len(gH) and gD.mean() > 0 and gH.mean() > 0 and gD.mean() <= rD.mean() - 1 and gH.mean() <= rH.mean() - 1:
            say(f"size-down read: {name} positive but ≥ 1 pt below the rest in both halves ({gD.mean():+.2f} vs {rD.mean():+.2f} · {gH.mean():+.2f} vs {rH.mean():+.2f})")
    # inverse direction (the hypothesis cell being BETTER than the rest) — stated, not a pass
    inv = [n for n in HYP if (B.net[HR_[n]["m"] & D].mean() > B.net[~HR_[n]["m"] & D].mean()) and (B.net[HR_[n]["m"] & H].mean() > B.net[~HR_[n]["m"] & H].mean())]
    say("cells BETTER than the rest in both halves (theory sign wrong): " + (", ".join(inv) or "none"))

    # ── 2 · exhaustive 2D / 3D screen vs a day-block circular-shift null
    Bm, names = binarise(B, D)
    nv = len(set(v for v, _ in names))
    S = Screen(Bm, names)
    rD_, rH_ = np.flatnonzero(D), np.flatnonzero(H)
    yD, yH = B.net.values[rD_], B.net.values[rH_]
    say(f"\n## 2 · Exhaustive screen: {nv} variables (split at the DESIGN median) → {len(S.I):,} 2D cells · {int(S.mask3.sum()):,} 3D cells (all triples × 8)")

    daysD, daysH = B.day.values[rD_], B.day.values[rH_]

    def ndays(rows_days, P2col, k):
        sel = (P2col * (k if k is not None else 1)) > 0
        return len(np.unique(rows_days[sel]))

    def survivors(yd, yh, need_days=True):
        (c2D, t2D, m2D), (c3D, t3D, m3D) = S.stats(rD_, yd)
        (c2H, t2H, m2H), (c3H, t3H, m3H) = S.stats(rH_, yh)
        ok2 = (c2D >= 15) & (c2H >= 15)
        ok3 = (c3D >= 15) & (c3H >= 15) & S.mask3
        L2 = ok2 & (t2D <= -2) & (t2H <= -2) & (m2H < 0)
        W2 = ok2 & (t2D >= 2) & (t2H >= 2)
        L3 = ok3 & (t3D <= -2) & (t3H <= -2) & (m3H < 0)
        W3 = ok3 & (t3D >= 2) & (t3H >= 2)
        cons2 = ok2 & (np.sign(t2D) == np.sign(t2H)) & (np.abs(t2D) >= 2) & (np.abs(t2H) >= 2)
        best_L = np.nanmin(np.where(ok3, np.maximum(t3D, t3H), np.inf))
        best_W = np.nanmax(np.where(ok3, np.minimum(t3D, t3H), -np.inf))
        if need_days:   # ≥ 8 distinct UTC days in each half (checked on the t-survivors only)
            BhD, BhH = S.Bm[rD_], S.Bm[rH_]
            for arr, is3 in ((L2, False), (W2, False), (L3, True), (W3, True)):
                for idx in zip(*np.nonzero(arr)) if is3 else [(i,) for i in np.flatnonzero(arr)]:
                    p = idx[0]
                    cD = BhD[:, S.I[p]] * BhD[:, S.J[p]] * (BhD[:, idx[1]] if is3 else 1)
                    cH = BhH[:, S.I[p]] * BhH[:, S.J[p]] * (BhH[:, idx[1]] if is3 else 1)
                    if len(np.unique(daysD[cD > 0])) < 8 or len(np.unique(daysH[cH > 0])) < 8:
                        arr[idx] = False
        return dict(L2=L2, W2=W2, L3=L3, W3=W3, cons2=cons2, best_L=best_L, best_W=best_W,
                    st=((c2D, t2D, m2D), (c3D, t3D, m3D), (c2H, t2H, m2H), (c3H, t3H, m3H)))

    obs = survivors(yD, yH)
    NN = 200
    nul = {k: [] for k in ("L2", "W2", "L3", "W3", "cons2", "best_L", "best_W")}
    for _ in range(NN):
        sd, sh = rng.integers(len(yD) // 10, 9 * len(yD) // 10), rng.integers(len(yH) // 10, 9 * len(yH) // 10)
        z = survivors(np.roll(yD, sd), np.roll(yH, sh))
        for k in nul:
            nul[k].append(z[k] if k.startswith("best") else int(z[k].sum()))
    say("| family | observed | null mean | null 95 % | P(null ≥ observed) |")
    say("|---|---|---|---|---|")
    for k, lab in (("cons2", "2D cells direction-consistent D → H (|t| ≥ 2 both)"), ("L2", "2D LOSER survivors"), ("W2", "2D WINNER survivors"),
                   ("L3", "3D LOSER survivors"), ("W3", "3D WINNER survivors")):
        o_ = int(obs[k].sum()); a = np.array(nul[k])
        say(f"| {lab} | {o_} | {a.mean():.1f} | {np.percentile(a, 95):.0f} | {(a >= o_).mean():.2f} |")
    a = np.array(nul["best_L"])
    say(f"| max-statistic LOSER (best max(t_D, t_H), 3D, N ≥ 15 both, no day rule) | {obs['best_L']:.2f} | {a.mean():.2f} | {np.percentile(a, 5):.2f} (5 %) | {(a <= obs['best_L']).mean():.2f} |")
    a = np.array(nul["best_W"])
    say(f"| max-statistic WINNER (best min(t_D, t_H)) | {obs['best_W']:.2f} | {a.mean():.2f} | {np.percentile(a, 95):.2f} | {(a >= obs['best_W']).mean():.2f} |")

    # list survivors (3D loser first), cluster by legs
    (c2D, t2D, m2D), (c3D, t3D, m3D), (c2H, t2H, m2H), (c3H, t3H, m3H) = obs["st"]
    rowsL = []
    for p, k in zip(*np.nonzero(obs["L3"])):
        legs = [names[S.I[p]], names[S.J[p]], names[k]]
        rowsL.append(dict(cell=" ∧ ".join(l[1] for l in legs), vars=tuple(l[0] for l in legs), cols=(S.I[p], S.J[p], k),
                          nD=int(c3D[p, k]), mD=m3D[p, k], tD=t3D[p, k], nH=int(c3H[p, k]), mH=m3H[p, k], tH=t3H[p, k]))
    for p in np.flatnonzero(obs["L2"]):
        legs = [names[S.I[p]], names[S.J[p]]]
        rowsL.append(dict(cell=" ∧ ".join(l[1] for l in legs), vars=tuple(l[0] for l in legs), cols=(S.I[p], S.J[p]),
                          nD=int(c2D[p]), mD=m2D[p], tD=t2D[p], nH=int(c2H[p]), mH=m2H[p], tH=t2H[p]))
    rowsW = []
    for p, k in zip(*np.nonzero(obs["W3"])):
        legs = [names[S.I[p]], names[S.J[p]], names[k]]
        rowsW.append(dict(cell=" ∧ ".join(l[1] for l in legs), nD=int(c3D[p, k]), mD=m3D[p, k], tD=t3D[p, k], nH=int(c3H[p, k]), mH=m3H[p, k], tH=t3H[p, k]))
    for p in np.flatnonzero(obs["W2"]):
        legs = [names[S.I[p]], names[S.J[p]]]
        rowsW.append(dict(cell=" ∧ ".join(l[1] for l in legs), nD=int(c2D[p]), mD=m2D[p], tD=t2D[p], nH=int(c2H[p]), mH=m2H[p], tH=t2H[p]))
    SL = pd.DataFrame(rowsL)
    SW = pd.DataFrame(rowsW)
    SL.drop(columns=["cols"], errors="ignore").to_csv(os.path.join(OUT, "survivors_loser.csv"), index=False)
    SW.to_csv(os.path.join(OUT, "survivors_winner.csv"), index=False)
    if len(SL):
        from collections import Counter
        cv = Counter(v for vs in SL.vars for v in vs)
        say(f"\nLOSER survivors: {len(SL)} cells · legs most often used: " + ", ".join(f"{v} {n}" for v, n in cv.most_common(10)))
        SL["score"] = SL[["tD", "tH"]].max(axis=1)
        say("| top LOSER cells (by the weaker of t_D / t_H) | DESIGN N · avg · t | HOLDOUT N · avg · t | whole-backtest bar | market-only |")
        say("|---|---|---|---|---|")
        for r in SL.sort_values("score").head(12).itertuples():
            m = np.ones(len(B), bool)
            for c in r.cols:
                m &= Bm[:, c] > 0
            bb = bar(B[m], BE)
            say(f"| {r.cell} | {r.nD} · {r.mD:+.2f} · {r.tD:.1f} | {r.nH} · {r.mH:+.2f} · {r.tH:.1f} | {bb['txt']} | {'yes' if all(v in MARKET for v in r.vars) else 'no'} |")
        SL.attrs["bm"] = Bm
    if len(SW):
        SW["score"] = SW[["tD", "tH"]].min(axis=1)
        say(f"\nWINNER survivors: {len(SW)} cells (size-up reads only) · top 8:")
        say("| cell | DESIGN N · avg · t | HOLDOUT N · avg · t |")
        say("|---|---|---|")
        for r in SW.sort_values("score", ascending=False).head(8).itertuples():
            say(f"| {r.cell} | {r.nD} · {r.mD:+.2f} · {r.tD:.1f} | {r.nH} · {r.mH:+.2f} · {r.tH:.1f} |")

    # ── 3 · real fills + DCR for the candidates that reached the bar stage (hypotheses that passed + loser survivors that pass the bar)
    say("\n## 3 · Candidates → whole-backtest bar, DCR at one size, real fills")
    C = pd.read_csv(os.path.join(R, "reports", "B29_FB_WL_2026-12-11_data", "cohort.csv"), low_memory=False)
    C["day"] = (C.te // DAY).astype("int64")
    C = real_legs(C)
    C.to_csv(os.path.join(OUT, "real_cohort_legs.csv"), index=False)
    C["txx"] = C.tx.fillna(C.te + 4 * HR)
    cands = [(n, HYP[n]) for n in HYP]                      # every hypothesis gets its real-fill read (agreement only)
    if len(SL):
        for r in SL.sort_values("score").head(12).itertuples():
            legs = []
            for c in r.cols:
                v, lab = names[c]
                x = pd.to_numeric(B[v], errors="coerce").values.astype(float)
                xd = x[D & np.isfinite(x)]
                if " = " in lab or " ≠ " in lab:
                    mode = pd.Series(xd).mode().iloc[0]
                    legs.append((v, "==" if " = " in lab else "!=", mode))
                else:
                    legs.append((v, "<=" if "≤" in lab else ">", float(np.median(xd))))
            cands.append((f"S: {r.cell}", legs))
    OPS.update({"==": np.equal, "!=": np.not_equal})
    span = {"master B24": ("2026-10-24", "2026-10-28"), "master B25": ("2026-10-28", "2026-11-12"), "master B26": ("2026-11-13", "2026-11-16"),
            "master B27": ("2026-11-16", "2026-11-18"), "batch 11-18 → 12-11": ("2026-11-18", "2026-12-11")}
    mall = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False, usecols=["era", "opened_at", "closed_at"])
    for e_ in ("B24", "B25", "B26", "B27"):
        g = mall[mall.era == e_]
        if len(g):
            span[f"master {e_}"] = (str(pd.to_datetime(g.opened_at.astype(str).str[:19]).min().date()), str(pd.to_datetime(g.closed_at.astype(str).str[:19]).max().date()))
    say("| candidate | real legs mapped | master in cell (W/L) | batch in cell (W/L) | agreement | backtest DCR D / H before → after | real DCR per block before → after |")
    say("|---|---|---|---|---|---|---|")
    for name, legs in cands:
        miss = [v for v, _, _ in legs if v not in REAL_MAP]
        mB = cell_mask(B, legs)
        dD = dpath(B.net[D & ~mB], B.tx[D & ~mB], dt[D].min().normalize(), pd.Timestamp("2025-12-31"))
        dD0 = dpath(B.net[D], B.tx[D], dt[D].min().normalize(), pd.Timestamp("2025-12-31"))
        hH0 = dpath(B.net[H], B.tx[H], pd.Timestamp("2026-01-01"), pd.to_datetime(B.tx.max(), unit="ms").normalize())
        hH = dpath(B.net[H & ~mB], B.tx[H & ~mB], pd.Timestamp("2026-01-01"), pd.to_datetime(B.tx.max(), unit="ms").normalize())
        btd = f"D {dD0[0]:+.3f} → {dD[0]:+.3f} · H {hH0[0]:+.3f} → {hH[0]:+.3f}"
        if miss:
            say(f"| {name} | ✗ not stamped: {', '.join(miss)} | – | – | not readable | {btd} | – |")
            continue
        Cm = C.copy()
        for v, _, _ in legs:
            col, k = REAL_MAP[v]
            Cm[v] = pd.to_numeric(Cm[col], errors="coerce") * k
        mR = cell_mask(Cm, legs)
        sc = np.ones(len(Cm), bool)
        for v, _, _ in legs:
            sc &= np.isfinite(Cm[v].values.astype(float))
        gm, gb = Cm[mR & (Cm.src == "master")], Cm[mR & (Cm.src == "batch")]
        rm, rb = Cm[~mR & sc & (Cm.src == "master")], Cm[~mR & sc & (Cm.src == "batch")]
        agr = []
        for lab_, g_, r_ in (("master", gm, rm), ("batch", gb, rb)):
            if len(g_) == 0:
                agr.append(f"{lab_} n/a")
            else:
                agr.append(f"{lab_} {'agrees' if g_.net.mean() < r_.net.mean() else 'DISAGREES'}")
        rd = []
        for blk, (a0, a1) in span.items():
            sel = (Cm.src == "master") & (Cm.era == blk.split()[-1]) if blk.startswith("master") else (Cm.src == "batch")
            b0 = dpath(Cm.net[sel], Cm.txx[sel], pd.Timestamp(a0), pd.Timestamp(a1))
            b1 = dpath(Cm.net[sel & ~mR], Cm.txx[sel & ~mR], pd.Timestamp(a0), pd.Timestamp(a1))
            if abs(b0[0] - b1[0]) > 1e-9:
                rd.append(f"{blk} {b0[0]:+.3f} → {b1[0]:+.3f}")
        say(f"| {name} | {int(sc.sum())} of 40 scored | {len(gm)} ({int((gm.net > 0).sum())}/{int((gm.net <= 0).sum())}) vs rest {rm.net.mean():+.2f} | "
            f"{len(gb)} ({int((gb.net > 0).sum())}/{int((gb.net <= 0).sum())}) vs rest {rb.net.mean():+.2f} | {' · '.join(agr)} | {btd} | {' · '.join(rd) or 'unchanged'} |")
    # parity of the mapped legs: backtest value vs real stamp on fills that are in both (same pair, entry within 1 h)
    par = []
    for r in C.itertuples():
        q = B[(B.pair == r.pair) & ((B.te - r.te).abs() <= HR)]
        if len(q):
            par.append((r.Index, q.index[0]))
    say(f"\nparity (real fills also in the backtest: {len(par)}): " + " · ".join(
        f"{v} med |Δ| {np.nanmedian([abs(float(B.loc[j, v]) - float(pd.to_numeric(C.loc[i, REAL_MAP[v][0]], errors='coerce')) * REAL_MAP[v][1]) for i, j in par]):.2f}"
        for v in ("rsi_5m", "a72", "funding_rate_pct", "hours", "vs_vwap", "off_peak_pct", "peak_age_h", "d1_ema20", "h4_s50", "h12_ema50", "emagap_4h",
                  "btc_adx_1h", "btc_bull_1d", "dd30", "e_vs_d1_200", "dist_base") if par))
    # ── 4 · the top LOSER cell, read deeper (selected on both halves → in-sample; luck-level family)
    if len(SL):
        top = cands[len(HYP)][1]
        say(f"\n## 4 · Top LOSER cell read deeper: {' ∧ '.join(f'{v} {o} {c:g}' for v, o, c in top)}")
        subs = [("cell", top), ("market legs only", [l for l in top if l[0] in MARKET]), ("coin legs only", [l for l in top if l[0] not in MARKET])]
        for lab_, legs in subs:
            if not legs:
                continue
            m = cell_mask(B, legs)
            g, r_ = B[m], B[~m]
            _, pH = boot(B.net[m & H].values, B.day[m & H].values)
            hh = " · ".join(f"{h[2:]} {B.net[m & (B.half == h).values].mean():+.2f} ({int((m & (B.half == h).values).sum())})" for h in B.half.unique() if (m & (B.half == h).values).sum())
            say(f"{lab_}: {fmt(g)} ({g.day.nunique()} days) vs rest {r_.net.mean():+.2f} · HOLDOUT P(avg ≥ 0) {pH:.3f} · {hh} · bar: {bar(g, BE)['txt']}")
    with open(os.path.join(OUT, "tables.txt"), "w") as f:
        f.write("\n".join(P) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="run")
    A = ap.parse_args()
    if A.stage == "build":
        build()
    elif A.stage == "quant":
        quant()
    else:
        run()
