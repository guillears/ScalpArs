#!/usr/bin/env python3
"""B29 follow-up — FLATBASE quick take profit: exit at +X % only if +X is reached within T minutes of entry, else today's exit (net TP +5 /
price stop +10 / 72 h). Research only, no bot change. Operator: "if +1% or +2% in less than a minute then exit".
Cohort = the pooled 40 of scripts/B29_FB_WL_2026-12-11.py (reports/B29_FB_WL_2026-12-11_data/cohort.csv: master 20 + batch 20, today's stack).
Path: Binance aggTrades (ticks) for the first 5 min after each entry (fapi, ≤ 1,200 weight/min, stop on 418 / 429), then 1m bars to 72 h
(data.binance.vision daily 1m via STATE_EXIT_2026-11-21_common, else the path_labels 1m cache). Entry = the cohort's entry price / time
(master = the modelled confirm entry, batch = the real fill, HH shadows = the 5m open). A quick TP is a resting maker limit: cost = taker in
0.05 + maker out 0.02 = 0.07; it fills only on a trade THROUGH the level (strictly below). The +10 % stop first on a tie.
Backtest cross-check: base.csv 545 (price TP era), entry at the 1m bar open × (1 − 0.10 %), 1m only.
Usage: venv/bin/python -I scripts/B29_FB_FASTTP_2026-12-11.py"""
import importlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
C = importlib.import_module("STATE_EXIT_2026-11-21_common")
import review_math as RM  # noqa: E402
import scout_willy_timecap as WT  # noqa: E402

D = os.path.join(R, "reports", "B29_FB_WL_2026-12-11_data")
TD = os.path.join(D, "ticks")
os.makedirs(TD, exist_ok=True)
MIN, HR, DAY = 60_000, 3_600_000, 86_400_000
X_ = 0.2 * 0.24375 * 5
COST = 0.07
XS, TS = (1.0, 1.5, 2.0, 3.0), (1, 2, 5, 15, 60)
P = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    P.append(s)


_last = [0.0]


def agg(sym, t0, t1):
    fn = os.path.join(TD, f"{sym}_{t0}.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    if t0 < time.time() * 1000 - 1.9 * DAY:          # the API serves only the last 2 days (code -4166) → data.binance.vision daily archive
        rows = vision_agg(sym, t0, t1)
        if rows is not None:
            json.dump(rows, open(fn, "w"))
        return rows
    out, s = {}, t0
    while s < t1:
        dt = time.time() - _last[0]
        if dt < 1.1:
            time.sleep(1.1 - dt)
        u = f"https://fapi.binance.com/fapi/v1/aggTrades?symbol={sym}&startTime={s}&endTime={t1}&limit=1000"
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research-client/1.0"}), timeout=20) as r:
                w = int(r.headers.get("X-MBX-USED-WEIGHT-1M", "0") or 0)
                js = json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                raise SystemExit(f"Binance {e.code} — stop")
            return None
        _last[0] = time.time()
        if w > 900:
            time.sleep(30)
        if not js:
            break
        for z in js:
            out[z["a"]] = (int(z["T"]), float(z["p"]))
        if len(js) < 1000:
            break
        s = int(js[-1]["T"])          # same-ms trades re-read, de-duplicated by id
    rows = sorted(out.values())
    json.dump(rows, open(fn, "w"))
    return rows


def vision_agg(sym, t0, t1):
    """aggTrades in [t0, t1) from the public daily archive (≈ 10 MB zip per coin-day, streamed to a temp file, window kept, zip deleted)."""
    import zipfile
    rows = []
    for ds in C.days_of(t0, t1):
        u = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{ds}.zip"
        tmp = os.path.join(TD, f"_{sym}_{ds}.zip")
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research-client/1.0"}), timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            with zipfile.ZipFile(tmp) as z:
                with z.open(z.namelist()[0]) as fh:
                    head = fh.readline().decode()
                hdr = 0 if head[:1].isalpha() else None
                with z.open(z.namelist()[0]) as fh:
                    for ch in pd.read_csv(fh, header=hdr, chunksize=500_000):
                        ch.columns = ["a", "p", "q", "f", "l", "T", "m"][: ch.shape[1]]
                        k = ch[(ch["T"] >= t0) & (ch["T"] < t1)]
                        rows += list(zip(k["T"].astype("int64").tolist(), k["p"].astype(float).tolist()))
        except Exception:
            return None
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return sorted(rows)


def bars(p, t0, t1):
    """1m (t, h, l) with open in [t0, t1): vision daily files first, else the path_labels cache."""
    need = C.days_of(t0, t1)
    for ds in need:
        if pd.Timestamp(ds) < pd.Timestamp.now().normalize() - pd.Timedelta(days=1):
            try:
                C.fetch_kday(p, ds)
            except Exception:
                pass
    C._KC.clear()
    a = C.k1m(p, t0, t1)
    if a is not None and len(a["t"]):
        t, h, l = a["t"].astype("int64"), a["h"].astype(float), a["l"].astype(float)
    else:
        t, h, l = np.array([], "int64"), np.array([]), np.array([])
    k = WT.load_1m(p)                                   # fill gaps (recent days) from the path_labels cache
    if len(k):
        m = (k.open_time.values >= t0) & (k.open_time.values < t1) & ~np.isin(k.open_time.values, t)
        t = np.r_[t, k.open_time.values[m]]; h = np.r_[h, k.h.values[m]]; l = np.r_[l, k.l.values[m]]
        o_ = np.argsort(t); t, h, l = t[o_], h[o_], l[o_]
    return t, h, l


def passage(ticks, bt, bh, bl, te, E, X, horizon=72 * HR, tick_win=5 * MIN):
    """minutes from entry to the first trade THROUGH E(1 − X %) (ticks in the first 5 min, then 1m bars whose open ≥ the end of the tick
    window); None if the +10 % stop (E × 1.10) trades first or never within 72 h. Bar hits are timed at the bar close (conservative)."""
    tgt, stp = E * (1 - X / 100), E * 1.10
    if ticks is not None:
        for t, px in ticks:
            if t < te:
                continue
            if px >= stp:
                return None
            if px < tgt:
                return (t - te) / MIN
        start = te + tick_win
    else:
        start = te
    i = int(np.searchsorted(bt, -(-start // MIN) * MIN if ticks is not None else (te // MIN) * MIN))
    j = int(np.searchsorted(bt, te + horizon))
    for k in range(i, j):
        if bh[k] >= stp:
            return None
        if bl[k] < tgt:
            return (bt[k] + MIN - te) / MIN
    return None


# ───────────────────────── real pooled 40
F = pd.read_csv(os.path.join(D, "cohort.csv"))
F["te"] = F.te.astype("int64")
say("## Quick take profit: exit at +X only if reached within T minutes (FLATBASE, pooled 40, today's stack)")
say("prior: DECISION_LOG grep (flatbase × fast / quick / within N min / time-conditional) → no prior study; DL 603 / 679 refuted plain lower TPs.")
rec, miss = [], []
for r in F.itertuples():
    tk = agg(r.pair, int(r.te), int(r.te) + 5 * MIN)
    bt, bh, bl = bars(r.pair, (int(r.te) // MIN) * MIN, int(r.te) + 72 * HR + MIN)
    if tk is None or not len(tk):
        miss.append(r.pair)
    # entry check: first tick vs the cohort entry price
    d0 = (tk[0][1] / r.E - 1) * 100 if tk else np.nan
    z = dict(i=r.Index, ticks=len(tk) if tk else 0, first_tick_vs_E=d0, bars=len(bt))
    for X in XS + (3.0,):
        z[f"p{X:g}"] = passage(tk if tk else None, bt, bh, bl, int(r.te), r.E, X)
    rec.append(z)
Z = pd.DataFrame(rec).set_index("i")
F = F.join(Z)
say(f"ticks: {int((F.ticks > 0).sum())} / {len(F)} fills read on aggTrades (median {int(F.ticks.median())} trades in 5 min; missing {miss or 'none'}) · "
    f"first trade vs the entry price median {F.first_tick_vs_E.median():+.3f} % (IQR {F.first_tick_vs_E.quantile(.25):+.3f} … "
    f"{F.first_tick_vs_E.quantile(.75):+.3f}; master = modelled entries) · 1m bars to 72 h: min {int(F.bars.min())}")

# 1 · speed profile
F["cls"] = np.where(F.group == "GAVE_BACK", "GAVE_BACK loser", np.where(F.W, "winner", "other loser"))
say("\n### Speed: minutes from entry to the first trade through +1 / +2 / +3 % (median; reached within 1 / 2 / 5 / 15 / 60 min)")
say("| class | N | +1 % median · ≤1/2/5/15/60 min | +2 % median · ≤1/2/5/15/60 | +3 % median · ≤1/2/5/15/60 |")
say("|---|---|---|---|---|")
for cl in ("winner", "GAVE_BACK loser", "other loser"):
    g = F[F.cls == cl]
    cells = []
    for X in (1.0, 2.0, 3.0):
        v = pd.to_numeric(g[f"p{X:g}"], errors="coerce")
        cells.append(f"{v.median():.1f} · " + "/".join(str(int((v <= T).sum())) for T in TS) + f" (never {int(v.isna().sum())})")
    say(f"| {cl} | {len(g)} | " + " | ".join(cells) + " |")

# 2 · rule grid
mall = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False, usecols=["era", "opened_at", "closed_at"])
mall["o"] = pd.to_datetime(mall.opened_at.astype(str).str[:19], errors="coerce")
mall["c"] = pd.to_datetime(mall.closed_at.astype(str).str[:19], errors="coerce")
span = mall.groupby("era").agg(d0=("o", "min"), d1=("c", "max"))
BLK = [(f"master {e}", (F.src == "master") & (F.era == e), span.loc[e, "d0"].normalize(), span.loc[e, "d1"].normalize()) for e in sorted(F[F.src == "master"].era.unique())]
BLK += [("batch 11-18 → 12-11", F.src == "batch", pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-11"))]


def dcr(net, tx, d0, d1):
    Dd = pd.date_range(d0, d1)
    r = pd.Series(np.asarray(net) * X_ / 100, index=pd.to_datetime(np.asarray(tx, "int64"), unit="ms").normalize()).groupby(level=0).sum().reindex(Dd).fillna(0)
    eq = np.r_[1, (1 + r.values).cumprod()]
    return (eq[-1] ** (1 / len(Dd)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100


say("\n### Rule grid — Δ vs today, two-sided (Σ net % pts; saved = a loser exits at +X; cut = a winner exits at +X instead of ≈ +4.93)")
say("| X % | T min | fires (W / L) | losers saved Σ | winners cut Σ | Σ Δ pooled | Σ Δ batch | Σ Δ master | DCR batch before → after | DCR master B25 before → after |")
say("|---|---|---|---|---|---|---|---|---|---|")
best = None
for X in XS:
    for T in TS:
        v = pd.to_numeric(F[f"p{X:g}"], errors="coerce")
        fire = (v <= T).fillna(False).values
        new = np.where(fire, X - COST, F.net.values)
        new_tx = np.where(fire, F.te.values + (np.nan_to_num(v.values) * MIN).astype("int64"), F.tx.values.astype("int64"))
        d = new - F.net.values
        sv, ct = d[fire & ~F.W.values].sum(), d[fire & F.W.values].sum()
        bm, mm = (F.src == "batch").values, (F.src == "master").values
        b0 = dcr(F.net[bm], F.tx[bm].astype("int64"), BLK[-1][2], BLK[-1][3])[0]
        b1 = dcr(new[bm], new_tx[bm], BLK[-1][2], BLK[-1][3])[0]
        m25 = ((F.src == "master") & (F.era == "B25")).values
        e25 = [b for b in BLK if b[0] == "master B25"][0]
        a0 = dcr(F.net[m25], F.tx[m25].astype("int64"), e25[2], e25[3])[0]
        a1 = dcr(new[m25], new_tx[m25], e25[2], e25[3])[0]
        say(f"| {X:g} | {T} | {int(fire.sum())} ({int((fire & F.W.values).sum())} / {int((fire & ~F.W.values).sum())}) | {sv:+.1f} | {ct:+.1f} | {d.sum():+.1f} | "
            f"{d[bm].sum():+.1f} | {d[mm].sum():+.1f} | {b0:+.3f} → {b1:+.3f} | {a0:+.3f} → {a1:+.3f} |")
        if best is None or d.sum() > best[0]:
            best = (d.sum(), X, T, d, fire)
_, bX, bT, bd, bf = best
say(f"\nbest cell by pooled Σ Δ: +{bX:g} within {bT} min · Σ Δ {bd.sum():+.1f} · LOO: "
    + RM.loo_text(list(bd[bf]), [f"{p} {pd.to_datetime(t, unit='ms'):%m-%d}" for p, t in zip(F.pair[bf], F.te[bf])])
    + f" · per block: " + " · ".join(f"{nm} {bd[np.asarray(m)].sum():+.1f}" for nm, m, _, _ in BLK))

# 4 · backtest cross-check (1m only)
B = pd.read_csv(os.path.join(R, "reports", "FLATBASE_NOPROGRESS_STOP_2026-11-27_data", "base.csv"))
B = B[B.src == "BT"].reset_index(drop=True)
rows = []
for r in B.itertuples():
    t0 = int(r.te) // MIN * MIN
    a = C.k1m(r.pair, t0, t0 + 72 * HR + MIN)
    if a is None or not len(a["t"]) or int(a["t"][0]) != t0:
        rows.append({}); continue
    E = float(a["o"][0]) * (1 - 0.001)
    bt_, bh_, bl_ = a["t"].astype("int64"), a["h"].astype(float), a["l"].astype(float)
    rows.append({f"p{X:g}": passage(None, bt_, bh_, bl_, t0, E, X) for X in XS})
Bq = pd.concat([B, pd.DataFrame(rows)], axis=1)
ok = Bq[[f"p{X:g}" for X in XS]].notna().any(axis=1) | pd.Series([bool(z) for z in rows])
Bq = Bq[pd.Series([bool(z) for z in rows])]
Bq["W"] = Bq.net > 0
say(f"\n### Backtest cross-check (base.csv, price-TP era, 1m only; priced {len(Bq)} / {len(B)}; entry = bar open × 0.999 → T = 1 means 'inside the "
    "entry bar', which a live fill ~8–30 s late cannot see; read T ≥ 2)")
say("| X % | T min | fires (W / L) | Σ Δ | Δ per fill | P(Δ/fill < 0), day bootstrap |")
say("|---|---|---|---|---|---|")
rng = np.random.default_rng(1211)
day = (Bq.te // DAY).values
for X in XS:
    for T in TS:
        v = pd.to_numeric(Bq[f"p{X:g}"], errors="coerce")
        fire = (v <= T).fillna(False).values
        d = np.where(fire, X - COST - Bq.net.values, 0.0)
        g = pd.Series(d).groupby(day)
        S_, N_ = g.sum().values, g.size().values
        idx = rng.integers(0, len(S_), (5000, len(S_)))
        mu = S_[idx].sum(1) / N_[idx].sum(1)
        say(f"| {X:g} | {T} | {int(fire.sum())} ({int((fire & Bq.W.values).sum())} / {int((fire & ~Bq.W.values).sum())}) | {d.sum():+.1f} | {d.mean():+.3f} | {(mu < 0).mean():.2f} |")

F.drop(columns=["cls"]).to_csv(os.path.join(D, "fasttp_cohort.csv"), index=False)
with open(os.path.join(D, "fasttp_tables.txt"), "w") as f:
    f.write("\n".join(P) + "\n")
