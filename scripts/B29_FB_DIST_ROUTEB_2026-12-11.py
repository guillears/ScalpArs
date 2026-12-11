#!/usr/bin/env python3
"""B29 — FLATBASE_SHORT + DISTRIBUTION_SHORT: Route B order flow at entry (research only, no bot change).

Pre-registration (written before any outcome join): reports/B29_FB_DIST_ROUTEB_2026-12-11_PREREG.md.
Cohorts (re-used, NOT rebuilt): FB 40 = reports/B29_FB_WL_2026-12-11_data/cohort.csv (master 20 + batch 20, today's stack, net TP +5 /
price stop +10, one size) · DIST 17 = reports/B29_DIST_WL_2026-12-11_data/kept_fills_summary.csv (+ stamps from the newest orders export).
Route B: the recorder's per-minute summaries (scripts/route_b_signals/sources.py hour cache, S3 read-only) — taker buy / sell $, book,
liquidations, mark / index / funding, OI + top-trader positioning (from 11-22). Proxies for the pre-recorder FB master: 1m kline taker-buy
volume (data.binance.vision daily zips; the current day from fapi /klines through the shared ≤ 1,000-weight limiter) and REST 5m
openInterestHist (≤ 30 days back, +10 min availability lag as DL 612).
Output: reports/B29_FB_DIST_ROUTEB_2026-12-11_data/{features.csv, tests_*.csv, tables.txt}.
Usage: venv/bin/python -I scripts/B29_FB_DIST_ROUTEB_2026-12-11.py
"""
import glob
import io
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "route_b_signals"))
import sources as S  # noqa: E402
from common import MIN_MS, REC_START  # noqa: E402

OUT = os.path.join(ROOT, "reports", "B29_FB_DIST_ROUTEB_2026-12-11_data")
KL = os.path.join(OUT, "klines_taker")
OIC = os.path.join(OUT, "oi_rest")
for d in (OUT, KL, OIC):
    os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(11)
NPERM = 2000
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


REC_MS = int(REC_START.value // 1_000_000)
NOW = int(time.time() * 1000)


# ───────────────────────── cohorts
def newest_orders():
    fs = sorted(glob.glob(os.path.join(ROOT, "exports_archive", "scalpars_orders_*.csv")), key=lambda f: S.export_stamp(f) or pd.Timestamp(0, tz="UTC"))
    return fs[-1]


def load_cohorts():
    fb = pd.read_csv(os.path.join(ROOT, "reports", "B29_FB_WL_2026-12-11_data", "cohort.csv")).copy()
    fb["sleeve"] = "FB"
    fb["t_ms"] = fb.te.astype("int64")
    fb["block"] = np.where(fb.src == "master", "master", "batch")
    fb["net_pct"] = fb.net
    fb["path"] = fb.label
    ds = pd.read_csv(os.path.join(ROOT, "reports", "B29_DIST_WL_2026-12-11_data", "kept_fills_summary.csv"))
    O = pd.read_csv(newest_orders(), low_memory=False)
    O = O[O.entry_strategy == "DISTRIBUTION_SHORT"].copy()
    O["k"] = O.opened_at.astype(str).str[:19] + "|" + O.pair
    ds["k"] = ds.opened_at.astype(str).str[:19] + "|" + ds.pair
    st = [c for c in O.columns if c.startswith("entry_")]
    ds = ds.merge(O[["k"] + st], on="k", how="left")
    ds["sleeve"] = "DIST"
    ds["t_ms"] = ((pd.to_datetime(ds.opened_at, utc=True, format="mixed") - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms")).astype("int64")
    ds["block"] = "batch"
    ds["net_pct"] = ds.net
    ds["W"] = ds.net > 0
    ds["path"] = ds.path_label
    ds["day"] = ds.t_ms // 86_400_000
    return fb, ds, os.path.basename(newest_orders())


# ───────────────────────── Route B minutes
def hour_keys(t0, t1):
    out = []
    h = t0 - t0 % 3_600_000
    while h <= t1:
        ts = pd.Timestamp(h, unit="ms", tz="UTC")
        out.append(f"features/{ts:%Y-%m-%d}/{ts:%H}.csv.gz")
        h += 3_600_000
    return out


def route_b_features(C):
    keys = sorted({k for t in C.t_ms[C.t_ms >= REC_MS] for k in hour_keys(int(t) - 75 * MIN_MS, int(t))})
    parts = [p for p in (S.compact_hour(k) for k in keys) if p is not None]
    say(f"Route B hours needed {len(keys)} · loaded {len(parts)}")
    cat = lambda nm: pd.concat([p[nm] for p in parts if nm in p and len(p[nm])], ignore_index=True)
    book, mark, liq = cat("book"), cat("mark"), cat("liq")
    fbk, pos = S.merge_fb_pos(cat("fb") if any(len(p.get("fb", [])) for p in parts) else pd.DataFrame(),
                              cat("pos") if any(len(p.get("pos", [])) for p in parts) else pd.DataFrame())
    # a coin-minute split across two hourly files: book from the fuller row, trades summed (as sources.load_minutes)
    book = book.sort_values(["sym", "minute", "n_book"])
    g = book.groupby(["sym", "minute"], sort=False)
    book = pd.concat([g[S.BOOK_COLS].last(), g[["n_trades", "buy_usd", "sell_usd"]].sum(min_count=1)], axis=1).reset_index()
    mark = mark.groupby(["sym", "minute"])[["mark", "index", "funding"]].last().reset_index()
    liq = liq.groupby(["sym", "minute"])[["liq_long_usd", "liq_short_usd"]].sum().reset_index()
    hours_ok = set(S.loaded_hour_starts(keys))
    rows = []
    for r in C.itertuples():
        e0 = int(r.t_ms) - int(r.t_ms) % MIN_MS
        f = dict(uid=r.uid)
        if e0 < REC_MS:
            f["rb_cov"] = "before recorder"
            rows.append(f)
            continue
        need = {h for h in range(e0 - 60 * MIN_MS - (e0 - 60 * MIN_MS) % 3_600_000, e0, 3_600_000)}
        if not need <= hours_ok:
            f["rb_cov"] = "hour missing"
            rows.append(f)
            continue
        f["rb_cov"] = "recorder"
        b = book[(book.sym == r.pair) & (book.minute >= e0 - 60 * MIN_MS) & (book.minute < e0)].set_index("minute")
        if len(b) >= 30:
            for W in (5, 15, 60):
                x = b[b.index >= e0 - W * MIN_MS]
                tot = x.buy_usd.sum() + x.sell_usd.sum()
                f[f"rb_sell_share_{W}"] = x.sell_usd.sum() / tot if tot > 0 else np.nan
                f[f"rb_flow_usd_{W}"] = tot
            f["rb_flow_surge"] = (f["rb_flow_usd_15"] / 15) / (f["rb_flow_usd_60"] / 60) if f["rb_flow_usd_60"] > 0 else np.nan
            last = b[b.index >= e0 - 3 * MIN_MS]
            if len(last):
                L_ = last.iloc[-1]
                f["rb_imb_05"] = L_.imb_05
                f["rb_spread_bps"] = L_.spread_bps
                f["rb_depth_05_usd"] = L_.bid_usd_05 + L_.ask_usd_05
            f["rb_book_minutes"] = len(b)
        m = mark[(mark.sym == r.pair) & (mark.minute >= e0 - 3 * MIN_MS) & (mark.minute < e0)]
        if len(m):
            L_ = m.iloc[-1]
            f["rb_funding"] = L_.funding
            f["rb_basis_pct"] = (L_.mark - L_["index"]) / L_["index"] * 100 if L_["index"] else np.nan
        q = liq[(liq.sym == r.pair) & (liq.minute >= e0 - 60 * MIN_MS) & (liq.minute < e0)]
        f["rb_liq_long_60"] = float(q.liq_long_usd.sum())         # the liquidation stream is all-market → 0 is a real zero
        f["rb_liq_short_60"] = float(q.liq_short_usd.sum())
        if f.get("rb_flow_usd_60"):
            f["rb_liq_long_share_60"] = f["rb_liq_long_60"] / f["rb_flow_usd_60"]
            f["rb_liq_short_share_60"] = f["rb_liq_short_60"] / f["rb_flow_usd_60"]
        if len(pos):
            p = pos[(pos.sym == r.pair) & (pos.minute >= e0 - 70 * MIN_MS) & (pos.minute < e0)].set_index("minute")
            o = p.oi.dropna()
            if len(o) >= 20:
                last = o.iloc[-1]
                for W in (15, 60):
                    a = o[o.index <= o.index[-1] - W * MIN_MS]
                    if len(a):
                        f[f"rb_oi_chg_{W}"] = (last / a.iloc[-1] - 1) * 100
            rr = p.dropna(subset=["top_ls_pos"])
            if len(rr):
                f["rb_top_ls_pos"] = rr.top_ls_pos.iloc[-1]
                f["rb_taker_bs_ratio"] = rr.taker_bs_ratio.iloc[-1]
                f["rb_global_ls_acct"] = rr.global_ls_acct.iloc[-1]
        rows.append(f)
    return pd.DataFrame(rows)


# ───────────────────────── kline taker-buy proxy (all fills incl. the FB master)
VISION = "https://data.binance.vision/data/futures/um/daily/klines/{s}/1m/{s}-1m-{d}.zip"


def kl_day(sym, day):
    p = os.path.join(KL, f"{sym}_{day}.pkl")
    if os.path.exists(p):
        return pd.read_pickle(p)
    d0 = int(pd.Timestamp(day, tz="UTC").value // 1_000_000)
    k = None
    if d0 + 86_400_000 + 3 * 3_600_000 < NOW:
        try:
            r = requests.get(VISION.format(s=sym, d=day), timeout=60)
            if r.status_code == 200:
                z = zipfile.ZipFile(io.BytesIO(r.content))
                raw = pd.read_csv(z.open(z.namelist()[0]), header=None)
                if str(raw.iloc[0, 0]).startswith("open"):
                    raw = raw.iloc[1:]
                k = pd.DataFrame({"t": raw[0].astype("int64"), "qv": raw[7].astype(float), "tbq": raw[10].astype(float),
                                  "c": raw[4].astype(float)})
        except (requests.RequestException, zipfile.BadZipFile, ValueError, KeyError):
            k = None
    if k is None:
        rows, s = [], d0
        end = min(d0 + 86_400_000, NOW - MIN_MS)
        while s < end:
            js = S.limiter().get("/fapi/v1/klines", dict(symbol=sym, interval="1m", startTime=s, endTime=end - 1, limit=1000), 5)
            if not js:
                break
            rows += [(int(x[0]), float(x[7]), float(x[10]), float(x[4])) for x in js]
            if len(js) < 1000:
                break
            s = int(js[-1][0]) + MIN_MS
        k = pd.DataFrame(rows, columns=["t", "qv", "tbq", "c"])
        if d0 + 86_400_000 + 3 * 3_600_000 >= NOW:
            return k                                    # the current day is not cached
    k.to_pickle(p)
    return k


def kline_features(C):
    rows = []
    for r in C.itertuples():
        e0 = int(r.t_ms) - int(r.t_ms) % MIN_MS
        days = sorted({pd.Timestamp(x, unit="ms", tz="UTC").strftime("%Y-%m-%d") for x in (e0 - 61 * MIN_MS, e0)})
        k = pd.concat([kl_day(r.pair, d) for d in days], ignore_index=True)
        k = k[(k.t >= e0 - 60 * MIN_MS) & (k.t < e0)]
        f = dict(uid=r.uid)
        if len(k) >= 55:
            for W in (5, 15, 60):
                x = k[k.t >= e0 - W * MIN_MS]
                f[f"k_sell_share_{W}"] = 1 - x.tbq.sum() / x.qv.sum() if x.qv.sum() > 0 else np.nan
            f["k_flow_surge"] = (k[k.t >= e0 - 15 * MIN_MS].qv.sum() / 15) / (k.qv.sum() / 60) if k.qv.sum() > 0 else np.nan
            f["k_ret_60_pct"] = (k.c.iloc[-1] / k.c.iloc[0] - 1) * 100
        rows.append(f)
    return pd.DataFrame(rows)


def oi_rest(sym, a_ms, b_ms):
    p = os.path.join(OIC, f"{sym}_{a_ms}.pkl")
    if os.path.exists(p):
        return pd.read_pickle(p)
    js = S.limiter().get("/futures/data/openInterestHist", dict(symbol=sym, period="5m", startTime=a_ms, endTime=b_ms, limit=500), 1)
    d = pd.DataFrame([(int(x["timestamp"]), float(x["sumOpenInterest"])) for x in (js or [])], columns=["t", "oi"])
    if js is not None:
        d.to_pickle(p)
    return d


def oi_features(C):
    rows = []
    lim = NOW - 29 * 86_400_000
    for r in C.itertuples():
        e0 = int(r.t_ms) - int(r.t_ms) % MIN_MS
        f = dict(uid=r.uid)
        if e0 - 90 * MIN_MS > lim and not S.limiter().stopped:
            d = oi_rest(r.pair, e0 - 90 * MIN_MS, e0)
            if len(d):
                av = d.t.values + 10 * MIN_MS                     # label T is usable at T + 10 min
                d = d[av <= e0]
                if len(d) >= 2:
                    last_t, last = d.t.iloc[-1], d.oi.iloc[-1]
                    a = d[d.t <= last_t - 60 * MIN_MS]
                    if len(a):
                        f["oi_rest_chg_60"] = (last / a.oi.iloc[-1] - 1) * 100
        rows.append(f)
    return pd.DataFrame(rows)


# ───────────────────────── tests
def prereg_test(df, var, cut, good, tgt, nperm=5000):
    """good side vs bad side (scored fills only); one-sided permutation p in the predicted direction (good > bad)."""
    x = pd.to_numeric(df[var], errors="coerce")
    y = df[tgt].astype(float)
    ok = x.notna() & y.notna()
    x, y = x[ok].values, y[ok].values
    g = (x > cut) if good == ">" else (x <= cut) if good == "<=" else (x >= cut) if good == ">=" else (x == cut)
    if g.sum() < 2 or (~g).sum() < 2:
        return dict(n=int(ok.sum()), n_good=int(g.sum()), delta=np.nan, p=np.nan, p2=np.nan)
    obs = y[g].mean() - y[~g].mean()
    perm = np.array([rng.permutation(y) for _ in range(nperm)])
    nul = (perm[:, g].mean(1) - perm[:, ~g].mean(1))
    return dict(n=int(ok.sum()), n_good=int(g.sum()), delta=obs, p=float((nul >= obs - 1e-12).mean()),
                p2=float((np.abs(nul) >= abs(obs) - 1e-12).mean()))


def holm(ps):
    ps = np.array(ps, float)
    o = np.argsort(np.where(np.isnan(ps), 9, ps))
    out = np.full(len(ps), np.nan)
    run = 0.0
    m = int(np.sum(~np.isnan(ps)))
    for i, j in enumerate(o):
        if np.isnan(ps[j]):
            continue
        run = max(run, min(1.0, ps[j] * (m - i)))
        out[j] = run
    return out


def bins_of(df, cols, okt, minn):
    out = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce").values
        ok = ~np.isnan(x) & okt
        if ok.sum() < 2 * minn or np.nanstd(x[ok]) == 0:
            continue
        md = np.nanmedian(x[ok])
        hi = ok & (x > md)
        if hi.sum() < minn or (ok & ~hi).sum() < minn:
            continue
        out.append((c, ok, hi, md))
    return out


def screen1d(df, cols, tgt, minn=4):
    y = df[tgt].values.astype(float)
    okt = ~np.isnan(y)
    tests = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce").values
        ok = ~np.isnan(x) & okt
        if ok.sum() < 2 * minn:
            continue
        cuts = [("med", np.nanmedian(x[ok]), ">"), ("t1", np.nanpercentile(x[ok], 100 / 3), "<="), ("t3", np.nanpercentile(x[ok], 200 / 3), ">")]
        if np.nanmin(x[ok]) < 0 < np.nanmax(x[ok]):
            cuts.append(("sign", 0.0, ">"))
        for nm, ct, op in cuts:
            mk = ok & ((x > ct) if op == ">" else (x <= ct))
            if mk.sum() >= minn and (ok & ~mk).sum() >= minn:
                tests.append((f"{c} {op} {ct:.4g} ({nm})", mk, ok))
    if not tests:
        return pd.DataFrame(), np.array([0.0])
    M_ = np.array([t[1] for t in tests], float)
    R_ = np.array([t[2] & ~t[1] for t in tests], float)
    yy = np.nan_to_num(y)
    idx = np.flatnonzero(okt)
    st = lambda Y: (M_ @ Y) / M_.sum(1)[:, None] - (R_ @ Y) / R_.sum(1)[:, None]
    obs = st(yy[:, None])[:, 0]
    Yp = np.zeros((len(y), NPERM))
    for k in range(NPERM):
        Yp[idx, k] = yy[rng.permutation(idx)]
    nul = np.abs(st(Yp)).max(0)
    res = pd.DataFrame(dict(test=[t[0] for t in tests], n_in=M_.sum(1).astype(int), n_rest=R_.sum(1).astype(int), delta=obs))
    res["fam_p"] = [(nul >= abs(v) - 1e-12).mean() for v in obs]
    return res.reindex(res.delta.abs().sort_values(ascending=False).index), nul


def screen2d(df, cols_a, cols_b, tgt, minn=4):
    """every pair (a in A, b in A ∪ B, a ≠ b) at the median → 4 quadrants, each vs the rest scored on both."""
    y = df[tgt].values.astype(float)
    okt = ~np.isnan(y)
    BA = bins_of(df, cols_a, okt, minn)
    BB = bins_of(df, cols_b, okt, minn)
    allb = BA + [b for b in BB if b[0] not in {a[0] for a in BA}]
    cells, lab = [], []
    na = len(BA)
    for i in range(na):
        for j in range(i + 1, len(allb)):
            (ci, oki, hii, mi), (cj, okj, hij, mj) = allb[i], allb[j]
            sc = oki & okj
            for si in (True, False):
                for sj in (True, False):
                    a = hii if si else (oki & ~hii)
                    b = hij if sj else (okj & ~hij)
                    mk = a & b & sc
                    if mk.sum() >= minn and (sc & ~mk).sum() >= minn:
                        cells.append((mk, sc))
                        lab.append(f"{ci} {'>' if si else '<='} {mi:.4g} × {cj} {'>' if sj else '<='} {mj:.4g}")
    if not cells:
        return pd.DataFrame(), np.array([0.0]), 0
    M_ = np.array([c[0] for c in cells], np.float32)
    R_ = np.array([c[1] & ~c[0] for c in cells], np.float32)
    yy = np.nan_to_num(y).astype(np.float32)
    ni, nr = M_.sum(1), R_.sum(1)
    obs = (M_ @ yy) / ni - (R_ @ yy) / nr
    idx = np.flatnonzero(okt)
    nul = []
    for k in range(0, NPERM, 200):
        Yp = np.zeros((len(y), 200), np.float32)
        for q in range(200):
            Yp[idx, q] = yy[rng.permutation(idx)]
        nul.append(np.abs((M_ @ Yp) / ni[:, None] - (R_ @ Yp) / nr[:, None]).max(0))
    nul = np.concatenate(nul)
    res = pd.DataFrame(dict(cell=lab, n_in=ni.astype(int), n_rest=nr.astype(int), delta=obs))
    res = res.reindex(res.delta.abs().sort_values(ascending=False).index)
    res["fam_p"] = np.nan
    top = res.head(20).index
    res.loc[top, "fam_p"] = [(nul >= abs(v) - 1e-7).mean() for v in res.loc[top, "delta"]]
    return res, nul, len(cells)


def boot_day_hi(net, day, nb=10_000):
    """95 % upper bound of the mean by a UTC-day (window) bootstrap."""
    s = pd.Series(net).groupby(np.asarray(day))
    S_, N_ = s.sum().values, s.size().values
    if len(S_) < 2:
        return np.nan
    ix = rng.integers(0, len(S_), (nb, len(S_)))
    return float(np.percentile(S_[ix].sum(1) / N_[ix].sum(1), 95))


def stamp_cols(df, min_cov=0.8):
    out = []
    for c in df.columns:
        if not c.startswith("entry_"):
            continue
        x = pd.to_numeric(df[c], errors="coerce")
        if x.notna().mean() >= min_cov and x.nunique() >= 4:
            out.append(c)
    return out



# ───────────────────────── 5 · the OI family (the only Route B family with a two-sided lean) — null restricted to the scored fills
def oi_followup(F, stamps):
    say("\n## 5 · OI follow-up — null permuting labels ONLY among the OI-scored fills (REST 5m OI, +10 min lag; recorder OI where present)")
    for sl in ("FB", "DIST"):
        D = F[(F.sleeve == sl) & F.oi_chg_60_any.notna()].copy()
        st = stamps[sl].loc[D.uid]
        sc = stamp_cols(st)
        D = pd.concat([D, st[sc].apply(pd.to_numeric, errors="coerce").reset_index(drop=True).set_axis(D.index)], axis=1)
        A = ["oi_chg_60_any"]
        say(f"\n### {sl}: {len(D)} OI-scored fills (master {int((D.block == 'master').sum())} / batch {int((D.block == 'batch').sum())}) · "
            f"{len(sc)} stamps")
        for tgt in ("T_REACH", "T_W"):
            r1, n1 = screen1d(D, A + ["k_sell_share_15", "k_flow_surge"], tgt)
            r2, n2, nc = screen2d(D, A, sc + ["k_sell_share_15", "k_flow_surge", "rb_funding"], tgt)
            for nm, rr, nn, ncell in (("1D", r1, n1, len(r1)), ("2D OI × stamps", r2, n2, nc)):
                if not len(rr):
                    continue
                b = rr.iloc[0]
                say(f"- {tgt} {nm}: {ncell:,} tests · null 95 % max |Δ| {np.percentile(nn, 95):.3f} · best |Δ| {abs(b.delta):.3f} "
                    f"({b.iloc[0]} · {b.n_in} vs {b.n_rest}) · family p {b.fam_p:.3f}")
        up = D[D.oi_chg_60_any > 0]
        dn = D[D.oi_chg_60_any <= 0]
        say(f"- OI up (> 0) vs down: N {len(up)} · WR {up.W.mean():.0%} · avg {up.net_pct.mean():+.2f} · reach median {up.reach.median():.1f} "
            f"| N {len(dn)} · WR {dn.W.mean():.0%} · avg {dn.net_pct.mean():+.2f} · reach median {dn.reach.median():.1f}")
        for blk in ("master", "batch"):
            u, d_ = up[up.block == blk], dn[dn.block == blk]
            if len(u) + len(d_):
                say(f"  - {blk}: up {len(u)} · WR {u.W.mean() if len(u) else np.nan:.0%} · avg {u.net_pct.mean() if len(u) else np.nan:+.2f} | "
                    f"down {len(d_)} · WR {d_.W.mean() if len(d_) else np.nan:.0%} · avg {d_.net_pct.mean() if len(d_) else np.nan:+.2f}")
        q = np.percentile(D.oi_chg_60_any, [100 / 3, 200 / 3])
        for lo, hi, nm in ((-np.inf, q[0], "low third"), (q[0], q[1], "mid third"), (q[1], np.inf, "high third")):
            g = D[(D.oi_chg_60_any > lo) & (D.oi_chg_60_any <= hi)]
            say(f"  - OI {nm} ({lo:+.1f} … {hi:+.1f} %): N {len(g)} · WR {g.W.mean():.0%} · avg {g.net_pct.mean():+.2f} · NEVER {int((g.path == 'NEVER').sum())}")
        if sl == "FB":
            bad = up
            wins, losses = F[(F.sleeve == sl) & F.W].net_pct, F[(F.sleeve == sl) & ~F.W].net_pct
            be = abs(losses.mean()) / (wins.mean() + abs(losses.mean()))
            hi = boot_day_hi(bad.net_pct.values, bad.day.values)
            L_ = bad[bad.net_pct < 0]
            dsh = L_.groupby("day").net_pct.sum().min() / L_.net_pct.sum() if len(L_) else np.nan
            psh = L_.groupby("pair").net_pct.sum().min() / L_.net_pct.sum() if len(L_) else np.nan
            loo = [bad.drop(i).net_pct.mean() for i in bad.index]
            say(f"- FB 'OI up 60 min before entry' as a BLOCK candidate (the pre-registered sign REVERSED — exploratory): N {len(bad)} · WR "
                f"{bad.W.mean():.0%} vs breakeven {be:.0%} · mean {bad.net_pct.mean():+.2f} (95 % UTC-day bootstrap upper {hi:+.2f}) · "
                f"{bad.day.nunique()} days · top day {dsh:.0%} / top pair {psh:.0%} of the loss · LOO {min(loo):+.2f} … {max(loo):+.2f} · "
                f"bar: N≥15 {'✓' if len(bad) >= 15 else '✗'} · WR<BE {'✓' if bad.W.mean() < be else '✗'} · mean<0@95 % {'✓' if hi < 0 else '✗'} "
                f"· ≥8 windows {'✓' if bad.day.nunique() >= 8 else '✗'}")


# ───────────────────────── 6 · scout lines on today's stack (the computable part; printed reads are quoted in the report)
X_FB, X_DIST = 0.2 * 0.24375 * 5, 0.5 * 0.24375 * 5


def dcr(net, close_ms, d0, d1, X):
    Dd = pd.date_range(d0, d1)
    cl = pd.to_datetime(pd.Series(close_ms).astype("int64"), unit="ms").dt.normalize()
    r = pd.Series(np.asarray(net) * X / 100, index=cl.values).groupby(level=0).sum().reindex(Dd).fillna(0)
    eq = np.r_[1, (1 + r.values).cumprod()]
    return (eq[-1] ** (1 / len(Dd)) - 1) * 100


def line(g):
    return f"{len(g)} · {g.W.mean():.0%} · {g.net_pct.mean():+.2f}" if len(g) else "0"


def scout_today(F, fb, ds):
    say("\n## 6 · Scout lines re-read on today's stack (FB 40 / DIST 17; one size: FB X = 0.24375, DIST X = 0.609)")
    fbx = fb.set_index("uid")
    F = F.copy()
    F["tx"] = np.nan
    m = F.sleeve == "FB"
    F.loc[m, "tx"] = fbx.loc[F.loc[m, "uid"], "tx"].values
    dsx = ds.set_index("uid")
    md = F.sleeve == "DIST"
    F.loc[md, "tx"] = ((pd.to_datetime(dsx.loc[F.loc[md, "uid"], "closed_at"], utc=True, format="mixed") - pd.Timestamp(0, tz="UTC"))
                       // pd.Timedelta("1ms")).values
    mall = pd.read_csv(os.path.join(ROOT, "reports", "MASTER_POOL_stacked.csv"), low_memory=False, usecols=["era", "opened_at", "closed_at"])
    mall["o"] = pd.to_datetime(mall.opened_at.astype(str).str[:19], errors="coerce")
    mall["c"] = pd.to_datetime(mall.closed_at.astype(str).str[:19], errors="coerce")
    span = mall.groupby("era").agg(d0=("o", "min"), d1=("c", "max"))
    era = fbx.loc[F.loc[m, "uid"], "era"].values
    F.loc[m, "era"] = era
    say("\n### FB sleeve on today's stack, per block (N · WR · avg % · DCR %/day one size)")
    for e_ in sorted(F.loc[m & (F.block == "master"), "era"].unique()):
        g = F[m & (F.block == "master") & (F.era == e_)]
        d0, d1 = span.loc[e_, "d0"].normalize(), span.loc[e_, "d1"].normalize()
        say(f"- master {e_} ({d0:%m-%d} → {d1:%m-%d}): {line(g)} · DCR {dcr(g.net_pct, g.tx, d0, d1, X_FB):+.3f}")
    g = F[m & (F.block == "batch")]
    say(f"- batch 11-18 → 12-11: {line(g)} · DCR {dcr(g.net_pct, g.tx, pd.Timestamp('2026-11-18'), pd.Timestamp('2026-12-11'), X_FB):+.3f}")
    # the confirm revert gate (DL 428): first 8 fills opened ≥ 11-02 13:29 on today's stack
    c0 = int(pd.Timestamp("2026-11-02 13:29", tz="UTC").value // 1_000_000)
    g = F[m & (F.t_ms >= c0)].sort_values("t_ms").head(8)
    say(f"- FB_CONFIRM revert gate (first 8 confirmed fills on today's stack): {line(g)} · stops {int((~g.W).sum())} · "
        f"{', '.join(g.pair.str.replace('USDT', ''))}")
    # BANK-TYPE / M1 (DL 429 / 539): the scout's shallow list mapped onto today's stack
    shallow = {("EDGEUSDT", "11-10"): 4.96, ("BARDUSDT", "11-13"): None, ("DODOXUSDT", "11-13"): None, ("MOVEUSDT", "11-26"): 4.93,
               ("MEUSDT", "11-27"): np.nan, ("PORTALUSDT", "11-28"): 4.93, ("UMAUSDT", "12-11"): np.nan}
    F["md"] = pd.to_datetime(F.t_ms, unit="ms").dt.strftime("%m-%d")
    F["md_real"] = F.md
    F.loc[m, "md_real"] = pd.to_datetime(fbx.loc[F.loc[m, "uid"], "real_te"].fillna(fbx.loc[F.loc[m, "uid"], "te"]).astype("int64"),
                                         unit="ms").dt.strftime("%m-%d").values
    sh = F[m & F.apply(lambda r: (r.pair, r.md_real) in shallow or (r.pair, r.md) in shallow, axis=1)]
    deep = F[m & (F.t_ms >= c0) & ~F.uid.isin(sh.uid)]
    dm1 = 0.0
    for r in sh.itertuples():
        v = shallow.get((r.pair, r.md_real), shallow.get((r.pair, r.md)))
        if v is None:
            dm1 += -r.net_pct
        elif v == v:
            dm1 += v - r.net_pct
    say(f"- BANK-TYPE on today's stack: shallow {line(sh)} ({', '.join(sh.pair.str.replace('USDT', '') + ' ' + sh.md_real)}) · deep {line(deep)} · "
        f"M1 Δ on today's stack {dm1:+.2f} pts")
    # QUIET_BASE (DL 654)
    O = pd.read_csv(newest_orders(), low_memory=False)
    O = O[O.entry_strategy == "FLATBASE_SHORT"]
    bv = dict(zip(O.pair + "|" + pd.to_datetime(O.opened_at, utc=True, format="mixed").dt.strftime("%m-%d %H:%M"),
                  pd.to_numeric(O.get("entry_flatbase_base_vol_pct"), errors="coerce")))
    rt = pd.to_datetime(fbx.loc[F.loc[m, "uid"], "real_te"].fillna(fbx.loc[F.loc[m, "uid"], "te"]).astype("int64"), unit="ms")
    F.loc[m, "bvol"] = [bv.get(f"{p_}|{t_:%m-%d %H:%M}", np.nan) for p_, t_ in zip(F.loc[m, "pair"], rt)]
    q = F[m & (F.bvol <= 3.732)]
    o = F[m & (F.bvol > 3.732)]
    fw = int(pd.Timestamp("2026-12-02 13:33", tz="UTC").value // 1_000_000)
    say(f"- QUIET_BASE (stamp scored on {int(F.loc[m, 'bvol'].notna().sum())} / 40): quiet {line(q)} · other {line(o)} · forward (≥ 12-02 13:33): "
        f"quiet {line(q[q.t_ms >= fw])} · other {line(o[o.t_ms >= fw])}")
    # DIST
    g = F[md]
    say(f"\n### DIST on today's stack: {line(g)} · DCR {dcr(g.net_pct, g.tx, pd.Timestamp('2026-11-18'), pd.Timestamp('2026-12-11'), X_DIST):+.3f}")
    br = pd.to_numeric(dsx.loc[g.uid, "entry_dist_bar_ret_pct"], errors="coerce").values
    rs = pd.to_numeric(dsx.loc[g.uid, "entry_dist_rsi1h"], errors="coerce").values
    g = g.assign(bar=br, rsi=rs)
    f0 = int(pd.Timestamp("2026-11-24 18:00", tz="UTC").value // 1_000_000)
    h = g[g.t_ms >= f0]
    say(f"- DIST_BIG_RED (forward ≥ 11-24 18:00, {len(h)} kept): VERY BIG ≤ −7.1 {line(h[h.bar <= -7.1])} · BIG {line(h[(h.bar > -7.1) & (h.bar <= -3)])} "
        f"· SMALL > −3 {line(h[h.bar > -3])} · unscored {int(h.bar.isna().sum())}")
    say(f"- DIST_RSI95 (all kept): ≥ 95 {line(g[g.rsi >= 95])} · < 95 {line(g[g.rsi < 95])} · unscored {int(np.isnan(rs).sum())}")
    tp = os.path.join(OUT, "scouts_printed", "scout_dist_tp_shadow.txt")
    if os.path.exists(tp):
        import re
        rx = re.compile(r"· (\w+USDT) (\d\d-\d\d) (\d\d:\d\d) booked .*?TP 5 \w+ [-+\d.]+ \(Δ ([-+\d.]+)\) · TP 8 \w+ [-+\d.]+ \(Δ ([-+\d.]+)\)")
        rows = [m_.groups() for m_ in rx.finditer(open(tp).read())]
        T = pd.DataFrame(rows, columns=["pair", "md", "hm", "d5", "d8"]).astype({"d5": float, "d8": float})
        kept = set(zip(g.pair, pd.to_datetime(g.t_ms, unit="ms").dt.strftime("%m-%d %H:%M")))
        T["kept"] = [(r.pair, f"{r.md} {r.hm}") in kept for r in T.itertuples()]
        say(f"- DIST_TP_SHADOW: as printed {len(T)} · Σ Δ TP5 {T.d5.sum():+.2f} / TP8 {T.d8.sum():+.2f} → today's stack {int(T.kept.sum())} · "
            f"Σ Δ TP5 {T[T.kept].d5.sum():+.2f} / TP8 {T[T.kept].d8.sum():+.2f} (dropped: {', '.join(T[~T.kept].pair + ' ' + T[~T.kept].md)})")

# ───────────────────────── main
def main():
    fb, ds, exp = load_cohorts()
    say(f"# data · orders export {exp} · FB {len(fb)} (master {int((fb.block == 'master').sum())} / batch {int((fb.block == 'batch').sum())}) · "
        f"DIST {len(ds)}")
    O = pd.read_csv(newest_orders(), low_memory=False)
    late = O[O.entry_strategy.isin(["FLATBASE_SHORT", "DISTRIBUTION_SHORT"])]
    late = late[pd.to_datetime(late.opened_at, utc=True, format="mixed") > pd.Timestamp("2026-12-11 00:01", tz="UTC")]
    say(f"FB / DIST fills opened after the cohorts (UMA 12-11 00:00 is the last FB, WOO 12-10 18:15 the last DIST): {len(late)} "
        f"{'' if not len(late) else late[['entry_strategy', 'pair', 'opened_at', 'status']].to_string()}")
    fb["uid"] = "FB|" + fb.pair + "|" + fb.t_ms.astype(str)
    ds["uid"] = "DIST|" + ds.pair + "|" + ds.t_ms.astype(str)
    cols = ["uid", "sleeve", "block", "pair", "t_ms", "net_pct", "W", "reach", "path", "day"]
    C = pd.concat([fb[cols], ds[cols]], ignore_index=True)
    RB = route_b_features(C)
    KF = kline_features(C)
    OI = oi_features(C)
    F = C.merge(RB, on="uid", how="left").merge(KF, on="uid", how="left").merge(OI, on="uid", how="left")
    F["W"] = F.W.astype(bool)
    F["T_W"] = F.W.astype(float)
    F["T_REACH"] = F.groupby("sleeve").reach.rank(pct=True)
    F["T_WORKED"] = F.path.map({"WORKED": 1.0, "NEVER": 0.0})
    # the D3 squeeze set: OI up ∧ funding < 0 (recorder OI first, REST OI else)
    oi60 = F.rb_oi_chg_60.fillna(F.oi_rest_chg_60)
    F["oi_chg_60_any"] = oi60
    F["squeeze_set"] = np.where(oi60.notna() & F.rb_funding.notna(), ((oi60 > 0) & (F.rb_funding < 0)).astype(float), np.nan)
    F.to_csv(os.path.join(OUT, "features.csv"), index=False)
    stamps = {"FB": fb.set_index("uid"), "DIST": ds.set_index("uid")}
    say(f"Binance used weight (last read) {S.limiter().used} · stopped={S.limiter().stopped}")

    rbv = ["rb_sell_share_5", "rb_sell_share_15", "rb_sell_share_60", "rb_flow_surge", "rb_flow_usd_60", "rb_imb_05", "rb_spread_bps",
           "rb_depth_05_usd", "rb_funding", "rb_basis_pct", "rb_liq_long_60", "rb_liq_short_60", "rb_liq_long_share_60",
           "rb_liq_short_share_60", "rb_oi_chg_15", "rb_oi_chg_60", "rb_top_ls_pos", "rb_taker_bs_ratio", "rb_global_ls_acct",
           "oi_rest_chg_60", "oi_chg_60_any", "squeeze_set"]
    kv = ["k_sell_share_5", "k_sell_share_15", "k_sell_share_60", "k_flow_surge", "k_ret_60_pct"]

    # ── coverage
    say("\n## 1 · Coverage (fills scored / fills in the block)")
    say("| variable | FB master | FB batch | DIST |")
    say("|---|---|---|---|")
    blk = {"FB master": (F.sleeve == "FB") & (F.block == "master"), "FB batch": (F.sleeve == "FB") & (F.block == "batch"),
           "DIST": F.sleeve == "DIST"}
    say(f"| after the recorder start (11-19 23:23) | " + " | ".join(f"{int((F[m].t_ms >= REC_MS).sum())} / {int(m.sum())}" for m in blk.values()) + " |")
    for v in rbv + kv:
        say(f"| {v} | " + " | ".join(f"{int(F.loc[m, v].notna().sum())} / {int(m.sum())}" for m in blk.values()) + " |")
    pd.DataFrame({v: {k: int(F.loc[m, v].notna().sum()) for k, m in blk.items()} for v in rbv + kv}).T.to_csv(os.path.join(OUT, "coverage.csv"))
    nev = {k: int(((F.path == "NEVER") & m & F.rb_sell_share_15.notna()).sum()) for k, m in blk.items()}
    say(f"\nNEVER fills among the fills with Route B flow: {nev} → the path ENTRY label is NOT screened (< 5 negatives); REACH is the "
        "exit-independent target, booked W second.")

    # ── pre-registered tests
    PRE = {
        "FB": [("F1", "rb_sell_share_15", 0.5, ">"), ("F1·k", "k_sell_share_15", 0.5, ">"), ("F2", "rb_flow_surge", 1.0, ">"),
               ("F2·k", "k_flow_surge", 1.0, ">"), ("F3", "rb_oi_chg_60", 0.0, ">"), ("F3·rest", "oi_rest_chg_60", 0.0, ">"),
               ("F4", "rb_liq_long_60", 0.0, ">"), ("F5", "rb_imb_05", 0.0, "<="), ("F6", "rb_funding", 0.0, ">="),
               ("F7", "rb_top_ls_pos", 1.0, ">"), ("F8", "rb_basis_pct", 0.0, ">")],
        "DIST": [("D1", "rb_sell_share_15", 0.5, ">"), ("D1·k", "k_sell_share_15", 0.5, ">"), ("D2", "rb_oi_chg_60", 0.0, "<="),
                 ("D2·rest", "oi_rest_chg_60", 0.0, "<="), ("D3", "squeeze_set", 0.0, "=="), ("D4", "rb_liq_short_60", 0.0, "=="),
                 ("D5", "rb_liq_long_60", 0.0, ">"), ("D6", "rb_imb_05", 0.0, "<="), ("D7", "rb_funding", 0.0, ">="),
                 ("D8", "rb_flow_surge", 1.0, ">"), ("D8·k", "k_flow_surge", 1.0, ">")],
    }
    allpre = []
    for sl, tests in PRE.items():
        say(f"\n## 2 · {sl} — pre-registered tests (good side − bad side; one-sided permutation p in the predicted direction; Holm over the family)")
        subs = ([("pooled", F.sleeve == "FB"), ("master", (F.sleeve == "FB") & (F.block == "master")),
                 ("batch", (F.sleeve == "FB") & (F.block == "batch"))] if sl == "FB" else [("all", F.sleeve == "DIST")])
        rows = []
        for sname, m in subs:
            for tid, v, cut, good in tests:
                D = F[m]
                if D[v].notna().sum() < 4:
                    continue
                g = D[v] > cut if good == ">" else D[v] <= cut if good == "<=" else D[v] >= cut if good == ">=" else D[v] == cut
                g = g & D[v].notna()
                sc = D[v].notna()
                r1 = prereg_test(D, v, cut, good, "T_REACH")
                r2 = prereg_test(D, v, cut, good, "T_W")
                gw, bw = D.loc[g, "W"].mean(), D.loc[sc & ~g, "W"].mean()
                ga, ba = D.loc[g, "net_pct"].mean(), D.loc[sc & ~g, "net_pct"].mean()
                rows.append(dict(sleeve=sl, block=sname, id=tid, var=v, cut=f"{good} {cut:g}", n=r1["n"], n_good=r1["n_good"],
                                 wr_good=gw, wr_bad=bw, avg_good=ga, avg_bad=ba, d_reach=r1["delta"], p_reach=r1["p"], p2_reach=r1["p2"],
                                 d_w=r2["delta"], p_w=r2["p"], p2_w=r2["p2"]))
        R = pd.DataFrame(rows)
        if not len(R):
            say("(no pre-registered variable scores ≥ 4 fills)")
            continue
        for sname in R.block.unique():
            q = R.block == sname
            R.loc[q, "holm_reach"] = holm(R.loc[q, "p_reach"].values)
            R.loc[q, "holm_w"] = holm(R.loc[q, "p_w"].values)
        allpre.append(R)
        say("| block | test | var | good side | N scored | N good | WR good / bad | avg % good / bad | Δ REACH rank (1-sided p · Holm · 2-sided p) | Δ W (1-sided p · Holm · 2-sided p) |")
        say("|---|---|---|---|---|---|---|---|---|---|")
        for r in R.itertuples():
            say(f"| {r.block} | {r.id} | {r.var} | {r.cut} | {r.n} | {r.n_good} | {r.wr_good:.0%} / {r.wr_bad:.0%} | {r.avg_good:+.2f} / "
                f"{r.avg_bad:+.2f} | {r.d_reach:+.2f} ({r.p_reach:.2f} · {r.holm_reach:.2f} · {r.p2_reach:.2f}) | {r.d_w:+.2f} ({r.p_w:.2f} · {r.holm_w:.2f} · {r.p2_w:.2f}) |")
    pd.concat(allpre).to_csv(os.path.join(OUT, "tests_prereg.csv"), index=False)

    # ── exploratory screens vs null
    scr = []
    for sl, m, label in (("FB", (F.sleeve == "FB") & F.rb_sell_share_15.notna(), "FB batch, recorder-covered"),
                         ("FB", F.sleeve == "FB", "FB pooled 40 (kline / REST proxies + stamps)"),
                         ("DIST", (F.sleeve == "DIST") & F.rb_sell_share_15.notna(), "DIST, recorder-covered")):
        D = F[m].copy()
        st = stamps[sl].loc[D.uid]
        sc = stamp_cols(st)
        D = pd.concat([D, st[sc].apply(pd.to_numeric, errors="coerce").reset_index(drop=True).set_axis(D.index)], axis=1)
        A = [v for v in (rbv + kv if "recorder" in label else kv + ["oi_rest_chg_60"]) if D[v].notna().sum() >= 8]
        say(f"\n## 3 · Exploratory — {label}: N {len(D)} · {len(A)} flow variables · {len(sc)} entry_* stamps (≥ 80 % coverage)")
        for tgt in ("T_REACH", "T_W"):
            r1, n1 = screen1d(D, A, tgt)
            r2, n2, nc = screen2d(D, A, sc, tgt)
            for nm, rr, nn, ncell in (("1D", r1, n1, len(r1)), ("2D", r2, n2, nc)):
                if not len(rr):
                    say(f"- {tgt} {nm}: no testable cell")
                    continue
                b = rr.iloc[0]
                say(f"- {tgt} {nm}: {ncell:,} tests · null 95 % max |Δ| {np.percentile(nn, 95):.3f} · best |Δ| {abs(b.delta):.3f} "
                    f"({b.iloc[0]} · {b.n_in} vs {b.n_rest}) · family p {b.fam_p:.3f}")
                scr.append(dict(cohort=label, target=tgt, dim=nm, tests=ncell, null95=np.percentile(nn, 95), best=abs(b.delta),
                                cell=b.iloc[0], n_in=b.n_in, n_rest=b.n_rest, fam_p=b.fam_p))
                rr.head(30).to_csv(os.path.join(OUT, f"screen_{sl}_{'rec' if 'recorder' in label else 'pool'}_{tgt}_{nm}.csv"), index=False)
    pd.DataFrame(scr).to_csv(os.path.join(OUT, "screens_summary.csv"), index=False)

    # ── per-day concentration + the expectancy bar for the best pre-registered read of each sleeve (shown even if it fails)
    say("\n## 4 · Best pre-registered read per sleeve → the locked bar (shown even when it fails)")
    P = pd.concat(allpre)
    for sl in ("FB", "DIST"):
        q = P[(P.sleeve == sl) & P.p_reach.notna()]
        if not len(q):
            continue
        b = q.sort_values("p_reach").iloc[0]
        m = (F.sleeve == sl) & ((F.block == b.block) if b.block in ("master", "batch") else True)
        D = F[m & F[b["var"]].notna()]
        op, cut = b.cut.split(" ")
        cut = float(cut)
        good = D[b["var"]] > cut if op == ">" else D[b["var"]] <= cut if op == "<=" else D[b["var"]] >= cut if op == ">=" else D[b["var"]] == cut
        bad = D[~good]
        wins, losses = F[(F.sleeve == sl) & F.W].net_pct, F[(F.sleeve == sl) & ~F.W].net_pct
        be = abs(losses.mean()) / (wins.mean() + abs(losses.mean()))
        hi = boot_day_hi(bad.net_pct.values, bad.day.values) if len(bad) >= 2 else np.nan
        loss_by_day = bad[bad.net_pct < 0].groupby("day").net_pct.sum()
        top_share = (loss_by_day.min() / loss_by_day.sum()) if len(loss_by_day) else np.nan
        loo = [bad.drop(i).net_pct.mean() for i in bad.index] if len(bad) > 1 else []
        say(f"- {sl} {b.id} ({b['var']} {b.cut}, {b.block}): blocked side = the BAD side N {len(bad)} · WR {bad.W.mean():.0%} vs breakeven "
            f"{be:.0%} · mean {bad.net_pct.mean():+.2f} % (95 % day-bootstrap upper {hi:+.2f}) · {bad.day.nunique()} days · largest day "
            f"{top_share:.0%} of the loss · LOO mean range {min(loo) if loo else np.nan:+.2f} … {max(loo) if loo else np.nan:+.2f} · "
            f"bar: N ≥ 15 {'✓' if len(bad) >= 15 else '✗'} · WR < BE {'✓' if bad.W.mean() < be else '✗'} · mean < 0 at 95 % "
            f"{'✓' if hi < 0 else '✗'} · ≥ 8 windows {'✓' if bad.day.nunique() >= 8 else '✗'}")

    oi_followup(F, stamps)
    scout_today(F, fb, ds)

    with open(os.path.join(OUT, "tables.txt"), "w") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
