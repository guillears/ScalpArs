#!/usr/bin/env python3
"""FLATBASE_SHORT redesign (2026-12-12) — regime switch · new entry variables · ATR-scaled exits. Research only, no bot / config change.

Pre-registration (written before any outcome): reports/FLATBASE_REDESIGN_2026-12-12_PREREG.md.
Inputs: backtest TODAY stack = reports/B29_FB_PARITY_2026-12-11_data/backtest_extended.csv (mode TODAY, why TP / STOP / TIME) ·
real cohort = reports/B29_FB_WL_2026-12-11_data/cohort.csv (master 20 + batch 20) · futures 5m from the parity chain's sources
(oos_real_flatbase_recon W.SRC + the parity k5m tail) · real funding = the parity fund_table · metrics = data.binance.vision daily metrics
(shared cache reports/POST_FRENZY_WL_data/metrics + this study's own fetches in the data dir; 0 API weight).
Stages:
  build : per fill → 5m window, funding curve, 15m / 1h ATR(14), metrics (aligned ≤ entry − 5 min, + 1 h / 4 h changes, OI ÷ 24 h quote vol),
          breadth (universe share with a positive 24 h return, hourly, from every 5m cache) → data/fills.pkl + data/paths.pkl
  price : the exit grid (ATR cells + fixed grid) with a replica of today's walk (validated vs the booked/modelled net) → data/grid.pkl
  report: every table → reports/FLATBASE_REDESIGN_2026-12-12.md (+ data/tables.txt)
Usage: venv/bin/python -I scripts/FLATBASE_REDESIGN_2026-12-12.py --stage build|price|report"""
import argparse
import glob
import importlib.util
import multiprocessing as mp
import os
import sys
import time
import urllib.error
import urllib.request
import warnings
import zipfile
import io
from urllib.parse import quote

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
TAG = "FLATBASE_REDESIGN_2026-12-12"
OUT = os.path.join(R, "reports", TAG + "_data")
os.makedirs(OUT, exist_ok=True)
BAR, MIN, HR, DAY = 300_000, 60_000, 3_600_000, 86_400_000
X = 0.24375                                  # one size: notional ÷ equity at 0.2 × 5× (B29_FB_WL / 3D)
BATCH0 = int(pd.Timestamp("2026-11-18").value // 10**6)
HOLD0 = int(pd.Timestamp("2026-01-01").value // 10**6)
MET_SHARED = os.path.join(R, "reports", "POST_FRENZY_WL_data", "metrics")
MET_OWN = os.path.join(OUT, "metrics")
UA = {"User-Agent": "Mozilla/5.0 (research client)"}
SLIP, ENTRY, TAKER, MAKER, THROUGH = 0.10, 0.05, 0.05, 0.02, 0.05


def _imp(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(R, "scripts", fn))
    m = importlib.util.module_from_spec(sp)
    argv = list(sys.argv)
    try:
        sp.loader.exec_module(m)
    finally:
        sys.argv[:] = argv
    return m


# ─────────────────────────────────────────── cohort ───────────────────────────────────────────
def cohort():
    b = pd.read_csv(os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "backtest_extended.csv"), low_memory=False)
    b = b[(b["mode"] == "TODAY") & b.why.isin(["TP", "STOP", "TIME"])].copy()
    bt = pd.DataFrame(dict(src="bt", pair=b.pair, key=b.key, te=b.te.astype("int64"), b0=b.te.astype("int64"), E=b.E.astype(float),
                           t_fill=b.te.astype("int64") + 10_000, end_t=b.te.astype("int64") + 72 * HR, ref_net=b.net.astype(float),
                           ref_why=b.why, dist_base=b.dist_base, funding_rate_pct=b.funding_rate_pct, turnover=b.turnover,
                           bull1d=b.bull1d, dd30=b.dd30.astype(float), kind="backtest"))
    c = pd.read_csv(os.path.join(R, "reports", "B29_FB_WL_2026-12-11_data", "cohort.csv"), low_memory=False)
    rows = []
    for r in c.itertuples():
        kind = str(r.kind)
        if r.src == "master" and int(r.te) % BAR == 0:          # modelled confirm entry at the 4 h close
            te = int(r.te); b0 = te; E = float(r.E); tf = te + 10_000; end = te + 72 * HR
        elif r.src == "master":                                  # HH re-admit = the real fill (next 5m bar, booked entry price)
            te = int(r.te); b0 = te // BAR * BAR + BAR; E = float(r.E); tf = te + 10_000; end = te + 72 * HR
        else:
            te = int(r.real_te)
            if kind.startswith("HH"):
                b0 = te // BAR * BAR; E = np.nan; tf = te + 10_000; end = b0 + 72 * HR      # shadow at the 5m open (E from the bar)
            else:
                b0 = te // BAR * BAR + BAR; E = float(r.E); tf = te + 10_000; end = te + 72 * HR
        rows.append(dict(src=r.src, pair=r.pair, key=f"{r.pair}|{te}", te=te, b0=b0, E=E, t_fill=tf, end_t=end, ref_net=float(r.net),
                         ref_why=None, dist_base=np.nan, funding_rate_pct=np.nan, turnover=np.nan, bull1d=np.nan, dd30=float(r.dd30), kind=kind))
    return pd.concat([bt, pd.DataFrame(rows)], ignore_index=True)


# ─────────────────────────────────────────── build ───────────────────────────────────────────
def wilder_atr(h, l, c, n=14):
    tr = np.empty(len(c))
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1])
    tr[1:] = np.maximum(tr[1:], h[1:] - l[1:])
    a = pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy(copy=True)
    a[:n] = np.nan
    return a


def atr_at(t, h, l, c, te, tf_ms, nbars=200):
    """Wilder ATR(14) of the last CLOSED tf bar with close ≤ te, built from 5m bars (aligned to tf), ÷ that bar's close × 100."""
    end = te // tf_ms * tf_ms                      # bars with open < end are closed by te
    start = end - nbars * tf_ms
    m = (t >= start) & (t < end)
    if m.sum() < 30:
        return np.nan
    g = (t[m] // tf_ms)
    df = pd.DataFrame(dict(g=g, h=h[m], l=l[m], c=c[m]))
    a = df.groupby("g").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
    if len(a) < 20:
        return np.nan
    at = wilder_atr(a.h.values, a.l.values, a.c.values)
    return float(at[-1] / a.c.values[-1] * 100)


def metrics_read(pair, T):
    """aligned (rows ≤ T − 5 min) OI / L/S / taker + 1 h / 4 h changes, from the shared cache or this study's fetches."""
    keys = ["oi_value_usd", "oi_chg_4h", "oi_chg_24h", "top_pos_ls", "top_acct_ls", "glob_ls", "taker_ls",
            "glob_ls_d1h", "glob_ls_d4h", "top_pos_ls_d1h", "top_pos_ls_d4h", "top_acct_ls_d1h", "top_acct_ls_d4h"]
    out = {k: np.nan for k in keys}
    parts = []
    for dd in (1, 0):
        d = pd.to_datetime(T - dd * DAY, unit="ms").strftime("%Y-%m-%d")
        for base in (MET_OWN, MET_SHARED):
            fp = os.path.join(base, f"{pair}.{d}.csv")
            if os.path.exists(fp):
                try:
                    x = pd.read_csv(fp)
                    if "create_time" in x.columns and len(x):
                        parts.append(x)
                        break
                except Exception:
                    pass
    if not parts:
        return out
    x = pd.concat(parts)
    x["ts"] = pd.to_datetime(x.create_time).astype("datetime64[ms]").astype("int64")
    x = x.sort_values("ts").drop_duplicates("ts")
    x = x[x.ts <= T - 5 * MIN].set_index("ts")
    if not len(x) or T - x.index[-1] > 2 * HR:
        return out
    cur_t = x.index[-1]
    cur = x.iloc[-1]
    num = lambda s: pd.to_numeric(s, errors="coerce").astype(float)
    oi = num(x.sum_open_interest_value)
    out["oi_value_usd"] = float(oi.iloc[-1])
    for hrs, k in ((24, "oi_chg_24h"), (4, "oi_chg_4h")):
        prev = oi[oi.index <= cur_t - hrs * HR]
        if len(prev) and cur_t - hrs * HR - prev.index[-1] <= HR and prev.iloc[-1] > 0:
            out[k] = (oi.iloc[-1] / prev.iloc[-1] - 1) * 100
    cols = dict(top_pos_ls="sum_toptrader_long_short_ratio", top_acct_ls="count_toptrader_long_short_ratio", glob_ls="count_long_short_ratio",
                taker_ls="sum_taker_long_short_vol_ratio")
    for k, cn in cols.items():
        if cn in x.columns:
            s = num(x[cn])
            out[k] = float(s.iloc[-1])
            if k != "taker_ls":
                for hrs in (1, 4):
                    prev = s[s.index <= cur_t - hrs * HR]
                    if len(prev) and cur_t - hrs * HR - prev.index[-1] <= 15 * MIN and np.isfinite(prev.iloc[-1]):
                        out[f"{k}_d{hrs}h"] = float(s.iloc[-1] - prev.iloc[-1])
    return out


def fetch_metrics(need):
    """data.binance.vision daily metrics zips (static archive, 0 API weight) for (pair, day) not in either cache."""
    os.makedirs(MET_OWN, exist_ok=True)
    todo = [(p, d) for p, d in need if not os.path.exists(os.path.join(MET_SHARED, f"{p}.{d}.csv"))
            and not os.path.exists(os.path.join(MET_OWN, f"{p}.{d}.csv")) and not os.path.exists(os.path.join(MET_OWN, f"{p}.{d}.none"))]
    print("metrics to fetch", len(todo), "of", len(need), flush=True)
    got = 0
    for k, (p, d) in enumerate(todo):
        url = f"https://data.binance.vision/data/futures/um/daily/metrics/{quote(p)}/{quote(p)}-metrics-{d}.zip"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                z = r.read()
            with zipfile.ZipFile(io.BytesIO(z)) as zf:
                nm = zf.namelist()[0]
                df = pd.read_csv(zf.open(nm))
            df.to_csv(os.path.join(MET_OWN, f"{p}.{d}.csv"), index=False)
            got += 1
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                print("archive refused", e.code, "— stop fetching", flush=True)
                break
            open(os.path.join(MET_OWN, f"{p}.{d}.none"), "w").close()
        except Exception as e:  # noqa: BLE001
            print("fetch error", p, d, e, flush=True)
        time.sleep(0.05)
        if k % 200 == 0:
            print("metrics", k, len(todo), got, flush=True)
    print("metrics fetched", got, flush=True)


def _breadth_job(pair):
    import oos_real_flatbase_recon as RC
    srcs = RC.W.SRC + [os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "k5m")]
    parts = []
    for i, d in enumerate(srcs):
        f = os.path.join(d, pair + ".csv")
        if os.path.exists(f):
            try:
                x = pd.read_csv(f, usecols=["open_time", "c"])
            except Exception:
                continue
            if i == 0:
                x = x[x.open_time < pd.Timestamp("2026-01-10").value // 10**6]
            parts.append(x)
    if not parts:
        return pair, None
    d = pd.concat(parts).drop_duplicates("open_time", keep="last").sort_values("open_time")
    d = d[(d.open_time + BAR) % HR == 0]                          # the 5m bar closing on the hour
    s = pd.Series(d.c.values.astype(float), index=(d.open_time.values + BAR).astype("int64"))
    s = s[~s.index.duplicated()]
    full = np.arange(s.index[0], s.index[-1] + 1, HR, dtype="int64")
    s = s.reindex(full)
    r24 = s / s.shift(24) - 1
    return pair, r24.dropna().astype("float32")


def breadth_series():
    fp = os.path.join(OUT, "breadth_hourly.pkl")
    if os.path.exists(fp):
        return pd.read_pickle(fp)
    import oos_real_flatbase_recon as RC
    srcs = RC.W.SRC + [os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "k5m")]
    pairs = sorted({os.path.basename(f)[:-4] for d in srcs for f in glob.glob(os.path.join(d, "*USDT.csv"))} - {"BTCUSDT", "ETHUSDT"})
    print("breadth pairs", len(pairs), flush=True)
    pos, cnt = None, None
    with mp.Pool(8) as pool:
        for k, (p, r24) in enumerate(pool.imap_unordered(_breadth_job, pairs, chunksize=4)):
            if r24 is None or not len(r24):
                continue
            a = (r24 > 0).astype("int16")
            o = pd.Series(1, index=r24.index, dtype="int16")
            pos = a if pos is None else pos.add(a, fill_value=0)
            cnt = o if cnt is None else cnt.add(o, fill_value=0)
            if k % 200 == 0:
                print("breadth", k, len(pairs), flush=True)
    br = (pos / cnt).where(cnt >= 50) * 100
    br = br.sort_index()
    pd.to_pickle(br, fp)
    return br


def stage_build():
    import oos_real_flatbase_recon as RC
    P = _imp("FBPAR", "B29_FB_PARITY_2026-12-11.py")       # sets W.SRC + the parity k5m tail; fund_table
    F = P.fund_table()
    Co = cohort()
    print("cohort", Co.src.value_counts().to_dict(), flush=True)
    # metrics fetch list
    need = sorted({(p, pd.to_datetime(T - dd * DAY, unit="ms").strftime("%Y-%m-%d")) for p, T in zip(Co.pair, Co.te) for dd in (0, 1)})
    fetch_metrics(need)
    BT = _imp("fsb", "FUNDING_STUDY_ALL_2026-11-21_bt.py")
    paths, feats = {}, []
    cache_pair, arr = None, None
    for r in Co.sort_values("pair").itertuples():
        if r.pair != cache_pair:
            cache_pair = r.pair
            x = RC.W.load(r.pair)
            arr = None if x is None else (x[0], x[1], x[2], x[3], x[4])
            qv = (x[0], x[6]) if x is not None else None
        f = dict(key=r.key, src=r.src)
        if arr is None:
            feats.append(f)
            continue
        t, o, h, l, c = arr
        a = P.win(arr, r.b0 - 2 * HR, r.b0 + 74 * HR)
        i0 = int(np.searchsorted(a[0], r.b0))
        if i0 >= len(a[0]) or a[0][i0] != r.b0:
            feats.append(f)
            continue
        E = float(a[1][i0]) if not np.isfinite(r.E) else float(r.E)
        y = F.get(r.pair)
        fs_t = y[0] if y is not None else np.array([], "int64")
        fs_r = y[3] if y is not None else np.array([])
        Fj = BT.C.settle_on_bars(a[0], a[1], E, r.t_fill, fs_t, fs_r, 5, markscale=True)
        last = int(np.searchsorted(a[0], min(int(r.end_t), int(a[0][-1]) + BAR), "left")) - 1
        sl_ = slice(i0, last + 1)
        paths[r.key] = dict(t=a[0][sl_], o=a[1][sl_], h=a[2][sl_], l=a[3][sl_], c=a[4][sl_], F=Fj[sl_], E=E,
                            full=int(a[0][-1]) + BAR >= int(r.end_t))
        f.update(E_used=E, atr15=atr_at(t, h, l, c, r.b0, 15 * MIN), atr1h=atr_at(t, h, l, c, r.b0, HR, nbars=200))
        if qv is not None:
            j1, j0 = np.searchsorted(qv[0], r.b0), np.searchsorted(qv[0], r.b0 - DAY)
            f["qvol24"] = float(qv[1][j0:j1].sum())
        f.update(metrics_read(r.pair, int(r.b0)))
        feats.append(f)
    Fe = pd.DataFrame(feats)
    Co = Co.merge(Fe.drop(columns=["src"]), on="key", how="left")
    Co["oi_to_vol"] = Co.oi_value_usd / Co.qvol24
    br = breadth_series()
    bt_ = br.index.values.astype("int64")
    j = np.searchsorted(bt_, Co.b0.values, side="right") - 1
    Co["breadth"] = np.where(j >= 0, br.values[np.clip(j, 0, None)], np.nan)
    # BTC regime for the real rows (bt rows carry the parity's stamped bull1d / dd30)
    b1 = pd.read_csv(os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "btc1d.csv"))
    b1["d"] = pd.to_datetime(b1.open_time, unit="ms")
    dc = b1.set_index("d").c
    reg = (dc.ewm(span=50, adjust=False).mean() > dc.ewm(span=200, adjust=False).mean())
    ent = pd.to_datetime(Co.te, unit="ms")
    calc = (ent.dt.floor("D") - pd.Timedelta(days=1)).map(reg)
    Co["bull1d_calc"] = calc.values
    Co["bull1d"] = np.where(Co.src == "bt", Co.bull1d, Co.bull1d_calc).astype(float)
    pd.to_pickle(Co, os.path.join(OUT, "fills.pkl"))
    pd.to_pickle(paths, os.path.join(OUT, "paths.pkl"))
    print("built", len(Co), "paths", len(paths), flush=True)


# ─────────────────────────────────────────── pricer ───────────────────────────────────────────
def walk(p, tp, sl, hold_h=72):
    """today's FB walk (FUNDING_STUDY_ALL_bt.walk_all core(net_tp=True, net_sl=False) = NTP_PSL) with per-fill tp / sl % and hold."""
    t, o, h, l, c, Fj, E = p["t"], p["o"], p["h"], p["l"], p["c"], p["F"], p["E"]
    n = int(np.searchsorted(t, t[0] + hold_h * HR, "left")) if hold_h < 72 else len(t)
    n = max(1, min(n, len(t)))
    hh, ll, oo, cc, F_ = h[:n], l[:n], o[:n], c[:n], Fj[:n]
    paid = np.maximum(-F_, 0.0)
    ln = E * (1 + sl / 100.0)
    tpl = E * (1 - (tp + paid) / 100.0)
    a = hh >= ln
    b = ll <= tpl * (1 - THROUGH / 100.0)
    ks = int(np.argmax(a)) if a.any() else n
    kt = int(np.argmax(b)) if b.any() else n
    if ks < n and ks <= kt:
        Xx = max(ln, oo[ks]) * (1 + SLIP / 100); k, why, fe = ks, "STOP", TAKER
    elif kt < n:
        Xx = tpl[kt]; k, why, fe = kt, "TP", MAKER
    else:
        Xx = cc[-1] * (1 + SLIP / 100); k, why, fe = n - 1, "TIME", TAKER
    net = (1 - Xx / E) * 100 - ENTRY - fe * Xx / E + F_[k]
    return net, why, int(t[k]) + BAR


ATR_A = (4, 6, 8, 10)
ATR_B = (3, 4, 6, 8)
FX_TP = (4, 5, 6, 8)
FX_SL = (6, 8, 10, 12)
FX_H = (24, 48, 72)


def cells():
    out = []
    for src in ("atr15", "atr1h"):
        for cap in ("CAP", "NOCAP"):
            for a in ATR_A:
                for b in ATR_B:
                    out.append(dict(cell=f"{src}·{a}/{b}·{cap}", fam="ATR", atr=src, a=a, b=b, cap=cap, hold=72))
    for tp in FX_TP:
        for sl in FX_SL:
            for hd in FX_H:
                out.append(dict(cell=f"fix·{tp}/{sl}·{hd}h", fam="FIX", tp=tp, sl=sl, hold=hd))
    return out


def levels(cl, r):
    if cl["fam"] == "FIX":
        return cl["tp"], cl["sl"]
    A = r[cl["atr"]]
    if not np.isfinite(A) or A <= 0:
        return np.nan, np.nan
    tp, sl = cl["a"] * A, cl["b"] * A
    if cl["cap"] == "CAP":
        tp, sl = min(tp, 5.0), min(sl, 10.0)
    return tp, sl


def stage_price():
    Co = pd.read_pickle(os.path.join(OUT, "fills.pkl"))
    paths = pd.read_pickle(os.path.join(OUT, "paths.pkl"))
    Co = Co[Co.key.isin(paths)].copy()
    rows = []
    for r in Co.to_dict("records"):
        p = paths[r["key"]]
        n0, w0, x0 = walk(p, 5.0, 10.0, 72)
        rec = dict(key=r["key"], net0=n0, why0=w0, tx0=x0)
        for cl in cells():
            tp, sl = levels(cl, r)
            if not np.isfinite(tp):
                rec[cl["cell"]] = np.nan; rec[cl["cell"] + "|why"] = None; rec[cl["cell"] + "|tx"] = np.nan
                continue
            n_, w_, x_ = walk(p, tp, sl, cl["hold"])
            rec[cl["cell"]] = n_; rec[cl["cell"] + "|why"] = w_; rec[cl["cell"] + "|tx"] = x_
        rows.append(rec)
    G = pd.DataFrame(rows)
    pd.to_pickle(G, os.path.join(OUT, "grid.pkl"))
    print("priced", len(G), flush=True)


# ─────────────────────────────────────────── stats helpers ───────────────────────────────────────────
def wilson_lo(k, n, z=1.6449):
    if n == 0:
        return np.nan
    p = k / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def edge(net):
    x = np.asarray(net, float); x = x[np.isfinite(x)]
    if len(x) < 2 or (x > 0).all() or (x <= 0).all():
        return dict(be=np.nan, floor=np.nan, k_obs=np.nan, k_floor=np.nan)
    w, l_ = x[x > 0].mean(), -x[x <= 0].mean()
    be = l_ / (w + l_)
    p = (x > 0).mean(); fl = wilson_lo((x > 0).sum(), len(x))
    b = w / l_
    return dict(be=be, floor=fl, k_obs=p - (1 - p) / b, k_floor=fl - (1 - fl) / b)


def dcr(net, tx, d0, d1):
    """one-size DCR-cal over every calendar day [d0, d1] (day numbers), P&L on the exit day; max DD and worst day of the compounded curve."""
    days = np.arange(d0, d1 + 1)
    r = pd.Series(np.asarray(net, float) * X / 100, index=(np.asarray(tx, "int64") // DAY)).groupby(level=0).sum()
    rd = r.reindex(days).fillna(0.0).values
    eq = np.cumprod(1 + rd)
    dc = eq[-1] ** (1 / len(days)) - 1 if len(days) else np.nan
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    return dc * 100, float(((eq / peak) - 1).min() * 100), float(rd.min() * 100)


def blocks(df):
    """(label, mask, day0, day1) — ALL / DESIGN / HOLDOUT / PRE-BATCH / BATCH DAYS / half-years (backtest calendar)."""
    te = df.te.values
    last_day = int(pd.Timestamp("2026-12-11").value // 10**6 // DAY)
    first_day = int(te.min() // DAY)
    out = [("ALL", np.ones(len(df), bool), first_day, last_day),
           ("DESIGN < 2026", te < HOLD0, first_day, HOLD0 // DAY - 1),
           ("HOLDOUT 2026", te >= HOLD0, HOLD0 // DAY, last_day),
           ("PRE-BATCH < 11-18", te < BATCH0, first_day, BATCH0 // DAY - 1),
           ("BATCH DAYS 11-18 → 12-11", te >= BATCH0, BATCH0 // DAY, last_day)]
    for y in (2024, 2025, 2026):
        for hh in (1, 2):
            a = pd.Timestamp(f"{y}-{'01' if hh == 1 else '07'}-01"); b = pd.Timestamp(f"{y}-07-01") if hh == 1 else pd.Timestamp(f"{y + 1}-01-01")
            a_, b_ = int(a.value // 10**6), int(b.value // 10**6)
            m = (te >= a_) & (te < b_)
            if m.sum():
                out.append((f"{y}-H{hh}", m, max(a_ // DAY, first_day), min(b_ // DAY - 1, last_day)))
    return out


def day_boot_mean(x, day, B=4000, seed=1212):
    s = pd.DataFrame(dict(x=x, d=day)).groupby("d").x.agg(["sum", "size"])
    if len(s) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (B, len(s)))
    m = s["sum"].values[idx].sum(1) / s["size"].values[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def episodes(days_on):
    """merge sorted switch-on day numbers into episodes over gaps ≤ 3 days → dict day → episode id."""
    ds = sorted(set(int(d) for d in days_on))
    ep, cur, last = {}, -1, None
    for d in ds:
        if last is None or d - last > 4:
            cur += 1
        ep[d] = cur
        last = d
    return ep


MD = []


def say(s=""):
    print(s)
    MD.append(s)


def md(df, fl=2):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:+.{fl}f}")
    out = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "---|" * len(df.columns)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.values]
    return "\n".join(out)


def nwa(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (f"{len(x)} · {(x > 0).mean() * 100:.0f} % · {x.mean():+.2f}") if len(x) else "0"


def row_stats(net, tx, d0, d1):
    x = np.asarray(net, float)
    ok = np.isfinite(x)
    x, tx = x[ok], np.asarray(tx)[ok]
    if not len(x):
        return dict(N=0)
    dc, dd, wd = dcr(x, tx, d0, d1)
    e = edge(x)
    return dict(N=len(x), WR=f"{(x > 0).mean() * 100:.0f} %", avg=x.mean(), tot=x.sum(), DCR=dc, maxDD=dd, worst=wd,
                BE=f"{e['be'] * 100:.0f} %" if np.isfinite(e['be']) else "–", floor=f"{e['floor'] * 100:.0f} %" if np.isfinite(e['floor']) else "–",
                Kfloor=e["k_floor"])


# ─────────────────────────────────────────── report ───────────────────────────────────────────
def stage_report():
    Co = pd.read_pickle(os.path.join(OUT, "fills.pkl"))
    G = pd.read_pickle(os.path.join(OUT, "grid.pkl"))
    D = Co.merge(G, on="key", how="inner")
    D["day"] = D.te // DAY
    BT = D[D.src == "bt"].copy().reset_index(drop=True)
    MA = D[D.src == "master"].copy().reset_index(drop=True)
    BA = D[D.src == "batch"].copy().reset_index(drop=True)
    REAL = D[D.src != "bt"].copy().reset_index(drop=True)
    say(f"# FLATBASE_SHORT redesign — regime switch · new entry variables · ATR-scaled exits (2026-12-12)\n")
    say("Research only. No bot, config, filter, exit or size change. Pre-registration: `reports/FLATBASE_REDESIGN_2026-12-12_PREREG.md` "
        "(written before any outcome). Script: `scripts/FLATBASE_REDESIGN_2026-12-12.py`. Data: `reports/FLATBASE_REDESIGN_2026-12-12_data/`.\n")

    # ── 0 validation
    say("## 0 · Validation (before any number is quoted)\n")
    for lab, x in (("backtest", BT), ("master", MA), ("batch", BA)):
        d = (x.net0 - x.ref_net).abs()
        say(f"- {lab}: {len(x)} fills priced · replica at TP 5 / stop 10 / 72 h vs the reference net: |Δ| ≤ 0.02 on {(d <= 0.02).mean():.1%} · "
            f"≤ 0.10 on {(d <= 0.10).mean():.1%} · max {d.max():.3f}" + (f" · same exit reason {(x.why0 == x.ref_why).mean():.1%}" if lab == "backtest" else ""))
    bad = REAL[(REAL.net0 - REAL.ref_net).abs() > 0.10]
    if len(bad):
        say("  real rows off by > 0.10: " + ", ".join(f"{p} {k} ref {a:+.2f} replica {b:+.2f}" for p, k, a, b in zip(bad.pair, bad.kind, bad.ref_net, bad.net0)))
    say(f"- cohorts: backtest {len(BT)} (expected 610) · master {len(MA)} · batch {len(BA)} (B29: master 20 · 95 % · +4.20 / batch 20 · 65 % · −0.69) → "
        f"replica master {nwa(MA.net0)} · batch {nwa(BA.net0)} · backtest {nwa(BT.net0)}")
    say(f"- reference nets: master {nwa(MA.ref_net)} · batch {nwa(BA.ref_net)} · backtest {nwa(BT.ref_net)}")
    say(f"- futures 5m only (parity chain sources). ATR15 coverage {BT.atr15.notna().mean():.0%} bt / {REAL.atr15.notna().mean():.0%} real · "
        f"metrics coverage (oi_value) {BT.oi_value_usd.notna().mean():.0%} bt / {REAL.oi_value_usd.notna().mean():.0%} real · "
        f"breadth {BT.breadth.notna().mean():.0%} bt / {REAL.breadth.notna().mean():.0%} real")
    try:
        f3 = pd.read_pickle(os.path.join(R, "reports", "B29_FB_3D_2026-12-11_data", "features.pkl"))[["key", "breadth_pos24", "atr_1h", "global_acct_ls", "oi_chg_4h"]]
        V = BT.merge(f3, on="key", how="inner")
        say(f"- cross-check vs the B29_FB_3D stamped features on {len(V)} common fills: breadth corr {V.breadth.corr(V.breadth_pos24):.3f} · "
            f"global L/S corr {V.glob_ls.corr(V.global_acct_ls):.3f} · OI 4 h corr {V.oi_chg_4h_x.corr(V.oi_chg_4h_y):.3f} · "
            f"1 h ATR corr {V.atr1h.corr(V.atr_1h):.3f}")
    except Exception as e:  # noqa: BLE001
        say(f"- cross-check vs 3D features failed: {e}")
    BT["net"] = BT.net0; MA["net"] = MA.net0; BA["net"] = BA.ref_net.where(BA.net0.isna(), BA.net0)
    REAL = pd.concat([MA, BA], ignore_index=True)
    say(f"\nToday's exit, one size X = {X} (0.2 × 5×): backtest ALL {nwa(BT.net)}; breakeven / Wilson floor / Kelly at floor below.\n")

    # ── ① regime switch
    say("## ① Regime as an on/off switch (sleeve-kill ②: sign first, then buckets; DAY and EPISODE units)\n")
    BT["S1_bear"] = BT.bull1d == 0
    BT["S2_dd10"] = BT.dd30 <= -10
    BT["S3_dd20"] = BT.dd30 <= -20
    BT["S4_br50"] = BT.breadth < 50
    BT["S5_br70"] = BT.breadth >= 70
    BT["S6_bear_br50"] = BT.S1_bear & BT.S4_br50
    sw = [("S1 BTC 1d bear (EMA50 < EMA200)", "S1_bear"), ("S2 BTC ≤ −10 % off 30 d high", "S2_dd10"), ("S3 BTC ≤ −20 % off 30 d high", "S3_dd20"),
          ("S4 breadth < 50 %", "S4_br50"), ("S5 breadth ≥ 70 %", "S5_br70"), ("S6 bear ∧ breadth < 50 %", "S6_bear_br50")]
    e_all = edge(BT.net)
    say(f"Backtest today's exit: breakeven WR {e_all['be'] * 100:.1f} % · Wilson floor {e_all['floor'] * 100:.1f} % · Kelly at floor {e_all['k_floor']:+.3f} · at observed {e_all['k_obs']:+.3f}\n")
    rows = []
    for lab, col in sw:
        m = BT[col].fillna(False).values.astype(bool)
        on, off = BT[m], BT[~m]
        ep = episodes(on.day)
        on_ep = on.day.map(ep)
        # episode-clustered bootstrap of the ON (blocked) cohort mean
        s = pd.DataFrame(dict(x=on.net.values, e=on_ep.values)).groupby("e").x.agg(["sum", "size"])
        rng = np.random.default_rng(7)
        if len(s) >= 3:
            idx = rng.integers(0, len(s), (4000, len(s)))
            bm = s["sum"].values[idx].sum(1) / s["size"].values[idx].sum(1)
            lo, hi = np.percentile(bm, 2.5), np.percentile(bm, 97.5)
        else:
            lo = hi = np.nan
        eploss = s["sum"].clip(upper=0)
        share = (eploss.min() / eploss.sum()) if eploss.sum() < 0 else 0.0
        d_lo, d_hi = day_boot_mean(on.net.values, on.day.values) if len(on) >= 3 else (np.nan, np.nan)
        des = on[on.te < HOLD0]; hol = on[on.te >= HOLD0]
        pre = on[on.te < BATCH0]
        rows.append({"switch (ON = no entry)": lab, "ON N · WR · avg": nwa(on.net), "OFF N · WR · avg": nwa(off.net),
                     "ON days": on.day.nunique(), "episodes": len(s), "ON 95 % ep-CI": f"{lo:+.2f} … {hi:+.2f}",
                     "ON 95 % day-CI": f"{d_lo:+.2f} … {d_hi:+.2f}", "largest ep. loss share": f"{share * 100:.0f} %",
                     "ON DESIGN": nwa(des.net), "ON HOLDOUT": nwa(hol.net), "ON pre-batch": nwa(pre.net),
                     "bar ① WR<BE": "✓" if len(on) and (on.net > 0).mean() < e_all["be"] else "✗", "bar ② hi<0": "✓" if hi < 0 else "✗",
                     "bar ③ ≥8 ep ∧ <50 %": "✓" if len(s) >= 8 and share < 0.5 else "✗", "bar ④ N≥15": "✓" if len(on) >= 15 else "✗"})
    say(md(pd.DataFrame(rows)))
    say("\nBuckets (backtest, today's exit; day counts in brackets):\n")
    bk = []
    for lab, col, edges_, names in (("BTC dd30", "dd30", [-1e9, -20, -10, 1e9], ["≤ −20", "−20 … −10", "> −10"]),
                                     ("breadth", "breadth", [-1, 30, 50, 70, 101], ["< 30", "30–50", "50–70", "≥ 70"])):
        cut = pd.cut(BT[col], edges_, labels=names, right=(col == "dd30"))
        for nm in names:
            x = BT[cut == nm]
            bk.append({"var": lab, "bucket": nm, "all": nwa(x.net) + f" ({x.day.nunique()} d)", "DESIGN": nwa(x[x.te < HOLD0].net),
                       "HOLDOUT": nwa(x[x.te >= HOLD0].net), "pre-batch": nwa(x[x.te < BATCH0].net), "batch days": nwa(x[x.te >= BATCH0].net)})
    for nm, v in (("bull", 1), ("bear", 0)):
        x = BT[BT.bull1d == v]
        bk.append({"var": "BTC 1d EMA50 vs 200", "bucket": nm, "all": nwa(x.net) + f" ({x.day.nunique()} d)", "DESIGN": nwa(x[x.te < HOLD0].net),
                   "HOLDOUT": nwa(x[x.te >= HOLD0].net), "pre-batch": nwa(x[x.te < BATCH0].net), "batch days": nwa(x[x.te >= BATCH0].net)})
    say(md(pd.DataFrame(bk)))
    # bull vs bear difference test (day bootstrap of the difference)
    rng = np.random.default_rng(11)
    dd_ = BT.groupby("day").agg(s=("net", "sum"), n=("net", "size"), bull=("bull1d", "first"))
    diffs = []
    for _ in range(4000):
        smp = dd_.sample(len(dd_), replace=True, random_state=int(rng.integers(1e9)))
        b_ = smp[smp.bull == 1]; e_ = smp[smp.bull == 0]
        diffs.append(b_.s.sum() / max(b_.n.sum(), 1) - e_.s.sum() / max(e_.n.sum(), 1))
    diffs = np.array(diffs)
    p_reg = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    say(f"\nBull − bear avg difference (day bootstrap): {diffs.mean():+.2f} %/fill, 95 % {np.percentile(diffs, 2.5):+.2f} … {np.percentile(diffs, 97.5):+.2f}, two-sided p {p_reg:.2f}")
    REG_MATTERS = p_reg < 0.05
    # switch before → after (one size DCR) per block
    say("\nSwitch before → after, one size (backtest; P&L on the exit day). 'after' drops the ON fills.\n")
    rws = []
    for lab, col in sw:
        m = BT[col].fillna(False).values.astype(bool)
        for bl, bm_, d0, d1 in blocks(BT):
            if bl.startswith("20") and not (bm_ & m).any():
                continue
            b4 = row_stats(BT.net[bm_], BT.tx0[bm_], d0, d1)
            af = row_stats(BT.net[bm_ & ~m], BT.tx0[bm_ & ~m], d0, d1)
            rws.append({"switch": lab.split(" ")[0], "block": bl, "before N·avg": f"{b4['N']} · {b4.get('avg', np.nan):+.2f}",
                        "before DCR · DD · worst": f"{b4.get('DCR', np.nan):+.3f} · {b4.get('maxDD', np.nan):.1f} · {b4.get('worst', np.nan):.1f}",
                        "after N·avg": f"{af['N']} · {af.get('avg', np.nan):+.2f}" if af["N"] else "0",
                        "after DCR · DD · worst": f"{af.get('DCR', 0):+.3f} · {af.get('maxDD', 0):.1f} · {af.get('worst', 0):.1f}" if af["N"] else "+0.000 · 0 · 0"})
    pd.DataFrame(rws).to_csv(os.path.join(OUT, "switch_before_after.csv"), index=False)
    keep_bl = {"ALL", "DESIGN < 2026", "HOLDOUT 2026", "PRE-BATCH < 11-18", "BATCH DAYS 11-18 → 12-11"}
    say(md(pd.DataFrame([r for r in rws if r["block"] in keep_bl])))
    # half-year wins per switch
    hy = []
    for lab, col in sw:
        m = BT[col].fillna(False).values.astype(bool)
        better = tot = 0
        for bl, bm_, d0, d1 in blocks(BT):
            if not bl.startswith("20") or not (bm_ & m).any():
                continue
            tot += 1
            b4 = row_stats(BT.net[bm_], BT.tx0[bm_], d0, d1)["DCR"]
            af_ = BT[bm_ & ~m]
            af = row_stats(af_.net, af_.tx0, d0, d1)["DCR"] if len(af_) else 0.0
            better += af > b4
        hy.append(f"{lab.split(' ')[0]} {better} / {tot}")
    say("\nHalf-years where the switch blocks ≥ 1 fill and its DCR is better: " + " · ".join(hy))
    # master / batch exposure
    say("\nReal fills by state (master traded only bull / shallow — it cannot judge the bear cells):\n")
    rr = []
    for lab, x in (("master", MA), ("batch", BA)):
        rr.append({"set": lab, "bull": nwa(x[x.bull1d == 1].net), "bear": nwa(x[x.bull1d == 0].net), "dd30 ≤ −10": nwa(x[x.dd30 <= -10].net),
                   "dd30 ≤ −20": nwa(x[x.dd30 <= -20].net), "breadth < 50": nwa(x[x.breadth < 50].net), "breadth ≥ 50": nwa(x[x.breadth >= 50].net)})
    say(md(pd.DataFrame(rr)))

    # ── sleeve-kill ③ uniform degradation
    say("\n## Sleeve-kill ③ — uniform-degradation test (backtest batch days vs pre-batch, by cohort split)\n")
    BT["atr_t"] = pd.qcut(BT.atr15, 3, labels=["low", "mid", "high"])
    ud = []
    for col, nm in (("dist_base", "dist_base"), ("funding_rate_pct", "funding"), ("turnover", "turnover"), ("atr15", "15m ATR")):
        med = BT.loc[BT.te < BATCH0, col].median()
        for side, mk in (("≤ median", BT[col] <= med), ("> median", BT[col] > med)):
            a = BT[mk & (BT.te < BATCH0)]; b = BT[mk & (BT.te >= BATCH0)]
            ud.append({"split": f"{nm} {side} ({med:+.3g})", "pre-batch": nwa(a.net), "batch days": nwa(b.net),
                       "Δ avg": (b.net.mean() - a.net.mean()) if len(b) else np.nan})
    say(md(pd.DataFrame(ud)))

    # ── ② entry variables
    say("\n## ② Entry variables never tested on Flatbase (+ prior-null context), backtest, today's exit\n")
    NEW = [("oi_to_vol", "low"), ("glob_ls_d1h", "neg"), ("glob_ls_d4h", "neg"), ("top_pos_ls_d1h", "pos"), ("top_pos_ls_d4h", "pos"),
           ("top_acct_ls_d1h", "pos"), ("top_acct_ls_d4h", "pos")]
    CTX = [("oi_chg_4h", "high"), ("oi_chg_24h", "high"), ("top_pos_ls", "?"), ("top_acct_ls", "?"), ("glob_ls", "low"), ("taker_ls", "?")]
    cov = {v: BT[v].notna().mean() for v, _ in NEW + CTX}
    say("Coverage (backtest): " + " · ".join(f"{v} {c:.0%}" for v, c in cov.items()))
    tests = []
    for v, pred in NEW + CTX:
        x = BT[v]
        ok = x.notna()
        cuts = []
        if v.endswith(("_d1h", "_d4h")) or v.startswith("oi_chg"):
            cuts.append(("sign ≤ 0", x <= 0))
        med = x[ok].median()
        cuts.append((f"≤ median {med:+.3g}", x <= med))
        q1, q2 = x[ok].quantile([1 / 3, 2 / 3])
        cuts.append((f"low tercile ≤ {q1:+.3g}", x <= q1))
        cuts.append((f"high tercile > {q2:+.3g}", x > q2))
        for nm, mk in cuts:
            mk = mk & ok
            tests.append(dict(var=v, pred=pred, test=nm, mask=mk.values, ok=ok.values, new=(v, pred) in NEW))
    net = BT.net.values

    def stat(mk, ok, y):
        a = y[mk]; b = y[ok & ~mk]
        return (a.mean() - b.mean()) if len(a) >= 10 and len(b) >= 10 else np.nan
    obs = np.array([stat(t["mask"], t["ok"], net) for t in tests])
    rng = np.random.default_rng(1212)
    nullmax = []
    for _ in range(2000):
        y = rng.permutation(net)
        nullmax.append(np.nanmax(np.abs([stat(t["mask"], t["ok"], y) for t in tests])))
    nullmax = np.array(nullmax)
    rows = []
    for t, o_ in zip(tests, obs):
        mk = t["mask"]
        a = BT[mk]
        fam_p = (nullmax >= abs(o_)).mean() if np.isfinite(o_) else np.nan
        rows.append({"var": t["var"] + (" (NEW)" if t["new"] else " (ctx)"), "test": t["test"], "cohort": nwa(a.net), "Δ vs rest": o_,
                     "family p": fam_p, "DESIGN": nwa(a[a.te < HOLD0].net), "HOLDOUT": nwa(a[a.te >= HOLD0].net),
                     "real 40": nwa(REAL[REAL.key.isin([])].net) if False else ""})
    T2 = pd.DataFrame(rows)
    # real 40 cross-check per test
    rl = []
    for t in tests:
        x = REAL[t["var"]]
        # re-apply the same cut on the real fills
        nm = t["test"]
        if nm.startswith("sign"):
            mk = x <= 0
        else:
            thr = float(nm.split()[-1])
            mk = (x > thr) if nm.startswith("high") else (x <= thr)
        rl.append(nwa(REAL.net[mk & x.notna()]))
    T2["real 40 cohort"] = rl
    T2 = T2.drop(columns=["real 40"])
    T2.to_csv(os.path.join(OUT, "entry_tests.csv"), index=False)
    say(f"\n{len(tests)} tests · shuffled-label null 95 % of max |Δ| = {np.percentile(nullmax, 95):.2f} · best |Δ| = {np.nanmax(np.abs(obs)):.2f}\n")
    say(md(T2.sort_values("family p").head(16)))
    ENTRY_PASS = []
    for t, o_, (_, r_) in zip(tests, obs, T2.iterrows()):
        if not np.isfinite(o_) or r_["family p"] >= 0.05 or o_ >= 0:
            continue
        ENTRY_PASS.append(t)
    say(f"\nEntry tests with family p < 0.05 on the loser side: {len(ENTRY_PASS)} → {'none passes; the exit grid below is judged on today’s full kept set' if not ENTRY_PASS else 'see the bar'}")

    # ── ③ exits
    say("\n## ③ Exit redesign — ATR-scaled cells (the test) + fixed grid (context), backtest, paired Δ vs today\n")
    say(f"15m ATR(14) % at entry (backtest): median {BT.atr15.median():.2f} · p10 {BT.atr15.quantile(.1):.2f} · p90 {BT.atr15.quantile(.9):.2f} · "
        f"1 h ATR median {BT.atr1h.median():.2f}. Today's +5 / +10 = {5 / BT.atr15.median():.1f} / {10 / BT.atr15.median():.1f} median 15m ATRs.\n")
    CL = cells()
    days = BT.day.values
    udays, dinv = np.unique(days, return_inverse=True)
    Dm = []
    for cl in CL:
        d = (BT[cl["cell"]] - BT.net0).values
        Dm.append(np.where(np.isfinite(d), d, 0.0))
    Dm = np.array(Dm)                                   # cells × fills
    DS = np.zeros((len(CL), len(udays)))
    for k in range(len(CL)):
        DS[k] = np.bincount(dinv, weights=Dm[k], minlength=len(udays))
    obs_m = Dm.mean(1)
    rng = np.random.default_rng(2024)
    nm_ = []
    for _ in range(4000):
        s = rng.choice([-1.0, 1.0], len(udays))
        nm_.append((DS @ s).max() / Dm.shape[1])
    nm_ = np.array(nm_)
    best_k = int(np.argmax(obs_m))
    fam_p_exit = (nm_ >= obs_m[best_k]).mean()
    say(f"Family: {len(CL)} cells · best paired Δ {obs_m[best_k]:+.3f} %/fill ({CL[best_k]['cell']}) · max-statistic day-block sign-flip null "
        f"95 % = {np.percentile(nm_, 95):+.3f} → family p {fam_p_exit:.3f}\n")
    res = []
    for k, cl in enumerate(CL):
        c = cl["cell"]
        y = BT[c].values
        d = Dm[k]
        lo, hi = day_boot_mean(d, days)
        legs = {}
        for bl, bm_, d0, d1 in blocks(BT):
            legs[bl] = d[bm_].mean() if bm_.any() else np.nan
        hys = [legs[b] for b in legs if b.startswith("20")]
        srt = np.sort(d)
        trim = srt[: int(len(d) * 0.95)].mean()
        st_b = row_stats(BT.net0, BT.tx0, int(BT.day.min()), int(pd.Timestamp("2026-12-11").value // 10**6 // DAY))
        st_a = row_stats(y, BT[c + "|tx"].values, int(BT.day.min()), int(pd.Timestamp("2026-12-11").value // 10**6 // DAY))
        stopped = BT.why0 == "STOP"
        res.append(dict(cell=c, fam=cl["fam"], N=int(np.isfinite(y).sum()), WR=(y > 0).mean() * 100, avg=np.nanmean(y), dlt=d.mean(), lo=lo, hi=hi,
                        des=legs["DESIGN < 2026"], hol=legs["HOLDOUT 2026"], pre=legs["PRE-BATCH < 11-18"], bat=legs["BATCH DAYS 11-18 → 12-11"],
                        hy_pos=sum(1 for v in hys if np.isfinite(v) and v > 0), hy_n=sum(1 for v in hys if np.isfinite(v)), trim=trim,
                        DCR=st_a["DCR"], DCR0=st_b["DCR"], DD=st_a["maxDD"], DD0=st_b["maxDD"], worst=st_a["worst"],
                        stopped_saved=int((stopped & (BT[c + "|why"] != "STOP")).sum()),
                        stopped_deeper=float(d[(stopped & (BT[c + "|why"] == "STOP")).values].sum()),
                        saved_sum=float(d[(stopped & (BT[c + "|why"] != "STOP")).values].sum()),
                        newstop=int((~stopped & (BT[c + "|why"] == "STOP")).sum()), newstop_sum=float(d[(~stopped & (BT[c + "|why"] == "STOP")).values].sum())))
    E = pd.DataFrame(res)
    E["pass"] = (E.lo > 0) & (E.des > 0) & (E.hol > 0) & (E.hy_pos >= 4) & (E.trim > 0) & (E.DCR > E.DCR0) & (E.DD >= E.DD0 - 2) & (fam_p_exit < 0.05)
    E.to_csv(os.path.join(OUT, "exit_cells.csv"), index=False)
    show = E.sort_values("dlt", ascending=False)
    fmt = lambda df: df.assign(**{"N · WR · avg": [f"{n} · {w:.0f} % · {a:+.2f}" for n, w, a in zip(df.N, df.WR, df.avg)],
                                  "Δ/fill [95 % day CI]": [f"{d:+.2f} [{l:+.2f} … {h:+.2f}]" for d, l, h in zip(df.dlt, df.lo, df.hi)],
                                  "Δ DESIGN / HOLDOUT": [f"{a:+.2f} / {b:+.2f}" for a, b in zip(df.des, df.hol)],
                                  "half-yrs +": [f"{a} / {b}" for a, b in zip(df.hy_pos, df.hy_n)],
                                  "Δ w/o best 5 %": df.trim, "Δ batch days": df.bat,
                                  "DCR before → after": [f"{a:+.3f} → {b:+.3f}" for a, b in zip(df.DCR0, df.DCR)],
                                  "max DD before → after": [f"{a:.1f} → {b:.1f}" for a, b in zip(df.DD0, df.DD)],
                                  "stopped: saved (Σ) · deeper Σ": [f"{s} ({ss:+.0f}) · {dd:+.0f}" for s, ss, dd in zip(df.stopped_saved, df.saved_sum, df.stopped_deeper)],
                                  "new stops (Σ)": [f"{a} ({b:+.0f})" for a, b in zip(df.newstop, df.newstop_sum)],
                                  "pass": np.where(df["pass"], "✓", "✗")})[
        ["cell", "N · WR · avg", "Δ/fill [95 % day CI]", "Δ DESIGN / HOLDOUT", "half-yrs +", "Δ w/o best 5 %", "Δ batch days", "DCR before → after",
         "max DD before → after", "stopped: saved (Σ) · deeper Σ", "new stops (Σ)", "pass"]]
    say("**ATR cells, top 12 by Δ/fill** (today = " + nwa(BT.net0) + "):\n")
    say(md(fmt(show[show.fam == "ATR"].head(12))))
    say("\n**ATR cells, the 15m primary set — every cell (Δ/fill · DCR after):**\n")
    piv = []
    for cap in ("CAP", "NOCAP"):
        for a in ATR_A:
            r_ = {"cap": cap, "TP a×ATR": a}
            for b in ATR_B:
                e_ = E[E.cell == f"atr15·{a}/{b}·{cap}"].iloc[0]
                r_[f"stop {b}×"] = f"{e_.dlt:+.2f} · {e_.DCR:+.3f}"
            piv.append(r_)
    say(md(pd.DataFrame(piv)))
    say("\n**Fixed grid (context; DL 603 / 679 covered fixed levels), top 10 by Δ/fill:**\n")
    say(md(fmt(show[show.fam == "FIX"].head(10))))
    t0 = E[E.cell == "fix·5/10·72h"].iloc[0]
    say(f"\nReplica check: fix·5/10·72h Δ = {t0.dlt:+.4f} (must be 0). Wider-stop-only check: fix·5/12·72h on fills today did not stop: "
        f"Σ |Δ| = {np.abs((BT['fix·5/12·72h'] - BT.net0)[BT.why0 != 'STOP']).sum():.4f} (must be 0).")
    say(f"\nCells passing every pre-registered leg: {int(E['pass'].sum())} of {len(E)}.")

    # ④ before → after for the top candidates on master / batch
    top = list(show[show.fam == "ATR"].head(3).cell) + list(show[show.fam == "FIX"].head(2).cell)
    say("\n## ④ Before → after for the top cells (whether or not they pass): backtest blocks, master, batch (one size)\n")
    out = []
    for c in ["TODAY"] + top:
        for lab, x, d0, d1 in [(bl, BT[bm_], d0, d1) for bl, bm_, d0, d1 in blocks(BT) if bl in keep_bl] + \
                [("master (B24–B27)", MA, int(MA.day.min()), int((MA.tx0.max()) // DAY)), ("batch 11-18 → 12-11", BA, BATCH0 // DAY, int(pd.Timestamp("2026-12-11").value // 10**6 // DAY))]:
            if c == "TODAY":
                y = x.net.values if lab.startswith("batch") else x.net0.values
                tx = x.tx0.values
            else:
                y = x[c].values; tx = x[c + "|tx"].values
                if lab.startswith("batch"):
                    y = np.where(np.isfinite(y), y, x.net.values)
                    tx = np.where(np.isfinite(tx), tx, x.tx0.values)
            st = row_stats(y, tx, d0, d1)
            if not st["N"]:
                continue
            out.append({"exit": c, "set": lab, "N": st["N"], "WR": st["WR"], "avg": st["avg"], "total %": st["tot"], "DCR %/d": st["DCR"],
                        "max DD": st["maxDD"], "worst day": st["worst"], "BE WR": st["BE"], "Wilson floor": st["floor"], "Kelly@floor": st["Kfloor"]})
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(OUT, "before_after.csv"), index=False)
    say(md(O, 3))
    # (c) levels by regime
    if REG_MATTERS:
        say("\n## ③(c) Levels by BTC regime\n")
        for v, nm in ((1, "bull"), (0, "bear")):
            x = BT[BT.bull1d == v]
            dd = {c["cell"]: (x[c["cell"]] - x.net0).mean() for c in CL}
            b = max(dd, key=dd.get)
            say(f"- {nm}: best cell {b} Δ {dd[b]:+.3f} on {len(x)} fills")
    else:
        say(f"\n③(c) levels by BTC regime: NOT run — the pre-registered trigger did not fire (bull − bear p {p_reg:.2f} ≥ 0.05, no switch passed).")
    with open(os.path.join(OUT, "tables.txt"), "w") as f:
        f.write("\n".join(MD))
    print("written", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build", "price", "report"])
    A = ap.parse_args()
    {"build": stage_build, "price": stage_price, "report": stage_report}[A.stage]()
