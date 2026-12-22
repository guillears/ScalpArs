#!/usr/bin/env python3
"""WILLY runner vs the plain WILLY exit on REAL futures ticks (research only, no bot change). PREREG reports/WILLY_RUNNER_TICKS_2026-12-22_PREREG.md.
Usage: venv/bin/python -I scripts/WILLY_RUNNER_TICKS_2026-12-22.py fetch | report"""
import concurrent.futures as cf
import glob
import io
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "reports", "WILLY_RUNNER_TICKS_2026-12-22_data")
TK = os.path.join(OUT, "ticks")
MIN, M5, DAY = 60_000, 300_000, 86_400_000
TAKER, MAKER, LAT, SLIP = .045, .018, 1000, .05
STOP, CAP, LATE_M, LATE, K, FLOOR = 4.0, 90, 30, .25, 2.0, .10
X = .75 * .24375 * 5
UA = {"User-Agent": "research-client/1.0"}
_lock, _w = threading.Lock(), dict(used=0, n=0)


def ms(s):
    return pd.to_datetime(s, format="ISO8601").values.astype("datetime64[ms]").astype("int64")


def fapi(path):
    with _lock:
        if _w["used"] > 900:
            time.sleep(30)
        with urllib.request.urlopen(urllib.request.Request("https://fapi.binance.com" + path, headers=UA), timeout=60) as r:
            _w["used"] = int(r.headers.get("x-mbx-used-weight-1m") or 0); _w["n"] += 1
            return json.loads(r.read())


def cohort():
    b = pd.read_csv(os.path.join(R, "reports", "WILLY_BACKTEST_TODAY_2026-12-10_trades.csv"))
    b = b[b.today_keep & b.runner].assign(block="BT", E=np.nan, atr=np.nan, T=lambda d: d.target, booked=np.nan, file=lambda d: d.net, why=lambda d: d.reason)
    v = pd.read_csv(os.path.join(R, "reports", "WILLY_RUNNER_FLOOR_1113_rows.csv"))
    keys = {(p, o[:16]): (t, a) for p, o, t, a in v[v.block == "MASTER"][["pair", "opened_at", "T", "atr"]].values}
    fr = []
    for k, f in enumerate(sorted(glob.glob(os.path.join(R, "reports", "BASELINE*orders*.csv")) + glob.glob(os.path.join(R, "exports_archive", "**", "*orders*.csv"), recursive=True)
                                 + glob.glob(os.path.expanduser("~/Downloads/scalpars_orders_paper_*.csv")), key=os.path.getmtime)):
        try:
            x = pd.read_csv(f, low_memory=False)
        except Exception:
            continue
        if {"entry_strategy", "opened_at", "status"} <= set(x.columns):
            fr.append(x[(x.entry_strategy == "FRENZY_WILLY") & (x.status == "CLOSED")].reindex(columns=[
                "opened_at", "pair", "entry_price", "pnl_percentage", "peak_pnl", "close_reason", "closed_at", "entry_atr_pct", "frenzy_willy_tp_target_pct",
                "frenzy_willy_runner_k", "entry_pair_1h_ema20_200_gap_pct", "is_probe", "cell_multiplier_source"]).assign(m=k))
    a = pd.concat(fr).astype({"opened_at": str})
    a["k16"] = a.opened_at.str.replace(" ", "T").str[:16]
    a = a[~a.cell_multiplier_source.astype(str).str.endswith("_PROBE")].sort_values("m").drop_duplicates(["k16", "pair"], keep="last")
    ism = [(p, k) in keys for p, k in zip(a.pair, a.k16)]
    a["old"] = ism
    M = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)      # kept master fills after the DL 541 snapshot, before its deploy
    M = M[(M.entry_strategy == "FRENZY_WILLY") & M.stack_keep.astype(str).str.lower().isin(("true", "1", "1.0"))]
    mk = {(p, str(o).replace(" ", "T")[:16]) for p, o in zip(M.pair, M.opened_at)}
    k = pd.to_numeric(a.frenzy_willy_runner_k, errors="coerce") > 0
    a["gapfill"] = ~a.old & ~k & (pd.to_numeric(a.entry_pair_1h_ema20_200_gap_pct, errors="coerce") < 0) & np.array([(p, q) in mk for p, q in zip(a.pair, a.k16)])
    a = a[a.old | k | a.gapfill]
    a["te"] = ms(a.opened_at)
    a["T"] = [keys[(p, k)][0] if o else t for p, k, o, t in zip(a.pair, a.k16, a.old, a.frenzy_willy_tp_target_pct)]
    a["atr"] = [keys[(p, k)][1] if o else t for p, k, o, t in zip(a.pair, a.k16, a.old, a.entry_atr_pct)]
    a = a.assign(block=np.where(a.old | a.gapfill, "MASTER", "LIVE"), E=a.entry_price, booked=a.pnl_percentage, why=a.close_reason, file=np.nan)
    c = ["block", "pair", "te", "E", "T", "atr", "booked", "peak_pnl", "why", "file"]
    return pd.concat([b.reindex(columns=c), a[c].sort_values("te")], ignore_index=True)


def vision(pair, day, t0, t1):
    ds = pd.Timestamp(day * DAY, unit="ms").strftime("%Y-%m-%d")
    try:
        with urllib.request.urlopen(urllib.request.Request(
                f"https://data.binance.vision/data/futures/um/daily/aggTrades/{pair}/{pair}-aggTrades-{ds}.zip", headers=UA), timeout=300) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    out = []
    with z.open(z.namelist()[0]) as fh:
        h = fh.peek(40)[:3] if hasattr(fh, "peek") else b"agg"
        for x in pd.read_csv(fh, header=0 if h == b"agg" else None, usecols=[1, 5], chunksize=1_000_000):
            x.columns = ["p", "T"]
            out.append(x[(x["T"] >= t0) & (x["T"] <= t1)])
    x = pd.concat(out)
    return x["T"].values.astype("int64"), x.p.values.astype(float)


def rest(pair, t0, t1):
    out, js = [], fapi(f"/fapi/v1/aggTrades?symbol={pair}&startTime={t0}&endTime={min(t0 + 3_599_999, t1)}&limit=1000")
    while js and js[-1]["T"] <= t1:
        out += js
        js = fapi(f"/fapi/v1/aggTrades?symbol={pair}&fromId={js[-1]['a'] + 1}&limit=1000")
    out += [q for q in js if q["T"] <= t1]
    return np.array([q["T"] for q in out], "int64"), np.array([q["p"] for q in out], float)


def get(r):
    f = os.path.join(TK, f"{r.pair}_{r.te}.npz")
    if not os.path.exists(f):
        t0, t1 = r.te // M5 * M5, r.te + (CAP + 2) * MIN
        ts = []
        for d in range(t0 // DAY, t1 // DAY + 1):
            v = vision(r.pair, d, t0, t1)
            ts.append(v if v is not None else rest(r.pair, max(t0, d * DAY), min(t1, d * DAY + DAY - 1)))
        T, p = np.concatenate([x[0] for x in ts]), np.concatenate([x[1] for x in ts])
        o = np.argsort(T, kind="stable")
        k = fapi(f"/fapi/v1/klines?symbol={r.pair}&interval=5m&endTime={r.te // M5 * M5 - 1}&limit=300")
        np.savez_compressed(f, T=T[o], p=p[o], k=np.array([[float(v) for v in q[:5]] for q in k]))
    return f


def fetch():
    os.makedirs(TK, exist_ok=True)
    C = cohort(); bad = 0
    with cf.ThreadPoolExecutor(5) as ex:
        fu = {ex.submit(get, r): r for r in C.itertuples()}
        for i, f in enumerate(cf.as_completed(fu), 1):
            try:
                f.result()
            except Exception as e:
                bad += 1; print("FAILED", fu[f].pair, fu[f].te, repr(e)[:120], flush=True)
            if i % 30 == 0:
                print(i, "/", len(C), "weight", _w["used"], flush=True)
    print("done", len(C), "failed", bad, "api calls", _w["n"])


def atr(k, n=14):
    h, l, c = k[1:, 2], k[1:, 3], k[:-1, 4]
    tr = np.maximum(h - l, np.maximum(abs(h - c), abs(l - c)))
    if len(tr) < n + 5:
        return np.nan
    a = tr[:n].mean()
    for x in tr[n:]:
        a = (a * (n - 1) + x) / n
    return a / k[-1, 4] * 100


def walk(T, p, te, E, tgt, a=None, k=K, floor=FLOOR):
    """net % and reason; a None = PLAIN (resting limits at T / +0.25), else the engine's runner. Levels = the live config of 2026-12-22 (constants above)."""
    r = p / E
    net = (r - 1) * 100 - TAKER - TAKER * r
    mk = (r - 1) * 100 - TAKER - MAKER * r
    n = int(np.searchsorted(T, te + CAP * MIN, side="right"))
    if not n or T[-1] < te + CAP * MIN - 5 * MIN:
        return np.nan, "UNRES", np.nan
    late = int(np.searchsorted(T, te + LATE_M * MIN))
    big = 1 << 60

    def first(m, s=0):
        i = np.flatnonzero(m[s:n]); return int(i[0]) + s if len(i) else big

    def mkt(i, why):
        j = min(int(np.searchsorted(T, T[i] + LAT)), len(T) - 1)
        return net[j] - SLIP, why, (T[i] - te) / MIN
    st = first(net <= -STOP)
    lateon = LATE < tgt
    if a is None:
        tp, lt = first(mk > tgt + 1e-9), first(mk > LATE + 1e-9, late) if lateon else big
        i = min(st, tp, lt)
        if i == big:
            return mkt(n - 1, "CAP")
        if i == st:
            return mkt(i, "STOP")
        if i == lt and lt == late:                     # already through +0.25 when the late limit is due → the engine sells at market
            return mkt(i, "LATE")
        return (tgt, "TP", (T[i] - te) / MIN) if i == tp else (LATE, "LATE", (T[i] - te) / MIN)
    arm, lt = first(net >= tgt - (TAKER - MAKER)), first(net >= LATE, late) if lateon else big
    i = min(st, arm, lt)
    if i == big:
        return mkt(n - 1, "CAP")
    if i == arm:
        pk = np.maximum(np.maximum.accumulate(net[i:n]), tgt)
        line = np.maximum(pk - k * a, -STOP if floor is None else floor)
        h = np.flatnonzero(net[i:n] <= line)
        return mkt(i + int(h[0]), "TRAIL") if len(h) else mkt(n - 1, "CAP_RUN")
    return mkt(i, "STOP" if i == st else "LATE")


V = (("RUN", K, FLOOR), ("k1.5", 1.5, FLOOR), ("nofloor", K, None))


def price():
    C = cohort(); out = []
    for r in C.to_dict("records"):
        f = os.path.join(TK, f"{r['pair']}_{r['te']}.npz")
        if not os.path.exists(f):
            out.append(dict(r, PLAIN=np.nan)); continue
        z = np.load(f); T, p = z["T"], z["p"]
        k5 = z["k"]; am = atr(k5[k5[:, 0] < r["te"] // M5 * M5])
        a = r["atr"] if r["atr"] == r["atr"] else am
        i = int(np.searchsorted(T, r["te"], side="left" if r["block"] == "BT" else "right"))
        T, p = T[i:], p[i:]
        E = r["E"] if r["E"] == r["E"] else p[0] * 1.001
        q = dict(r, E=E, a=a, am=am)
        q["PLAIN"], q["PLAIN_why"], q["PLAIN_m"] = walk(T, p, r["te"], E, r["T"])
        for nm, k, fl in V:
            q[nm], q[nm + "_why"], q[nm + "_m"] = walk(T, p, r["te"], E, r["T"], a, k, fl)
        out.append(q)
    return pd.DataFrame(out)


def dcr(d):
    e = np.cumprod(1 + d); return f"{(e[-1] ** (1 / len(e)) - 1) * 100:+.3f}", f"{((e / np.maximum.accumulate(np.r_[1, e])[1:]) - 1).min() * 100:.0f}", f"{d.min() * 100:.1f}"


def report():
    P = price(); P.to_csv(os.path.join(OUT, "rows.csv"), index=False)
    ok = P[P.PLAIN.notna() & P.RUN.notna()].copy()
    print("cohort", P.groupby("block").size().to_dict(), "priced", ok.groupby("block").size().to_dict())
    s = ok[ok.block != "BT"]
    print("ATR rebuilt vs stamp: median |gap|", round((s.am - s.atr).abs().median(), 3), "max", round((s.am - s.atr).abs().max(), 3))
    l = ok[ok.block == "LIVE"]
    print("parity LIVE booked vs RUN on ticks: median |gap|", round((l.booked - l.RUN).abs().median(), 3), "mean gap", round((l.booked - l.RUN).mean(), 3))
    print(l[["pair", "T", "a", "booked", "why", "RUN", "RUN_why", "PLAIN", "PLAIN_why"]].round(2).to_string(index=False))
    m = ok[ok.block == "MASTER"]; print(m[["pair", "T", "a", "booked", "why", "RUN", "RUN_why", "PLAIN", "PLAIN_why"]].round(2).to_string(index=False))
    rng = np.random.default_rng(7)
    print("\n| block | fills | armed | armed that end < +0.25 | PLAIN avg % | RUNNER avg % | Δ Σ pts | Δ avg | Δ Σ without best 3 | days boot P(Δ > 0) | k 1.5 Δ Σ | no floor Δ Σ |\n" + "|---" * 12 + "|")
    for b, g in list(ok.groupby("block")) + [("REAL (MASTER + LIVE)", ok[ok.block != "BT"])]:
        d = g.RUN - g.PLAIN; ar = g.RUN_why.isin(["TRAIL", "CAP_RUN"])
        dd = d.groupby(g.te // DAY).sum().values
        bs = np.array([dd[rng.integers(0, len(dd), len(dd))].sum() for _ in range(10000)])
        print(f"| {b} | {len(g)} | {ar.sum()} | {(ar & (g.RUN < .25)).sum()} | {g.PLAIN.mean():+.2f} | {g.RUN.mean():+.2f} | {d.sum():+.1f} | {d.mean():+.2f} | {d.sort_values().iloc[:-3].sum():+.1f} | {(bs > 0).mean():.2f} "
              f"| {(g['k1.5'] - g.PLAIN).sum():+.1f} | {(g.nofloor - g.PLAIN).sum():+.1f} |")
    b = ok[ok.block == "BT"].copy(); b["d"] = b.RUN - b.PLAIN
    dt = pd.to_datetime(b.te, unit="ms"); hy = dt.dt.year.astype(str) + "-H" + np.where(dt.dt.month <= 6, "1", "2")
    print("\nBT Δ Σ by half-year:", " · ".join(f"{k} {v.sum():+.1f} ({len(v)})" for k, v in b.d.groupby(hy)))
    print("BT best 5 Δ:", [(p, str(t)[:10], round(x, 1)) for p, t, x in b.assign(t=dt).nlargest(5, "d")[["pair", "t", "d"]].values], "worst 3", b.d.nsmallest(3).round(1).tolist())
    print("REAL best Δ removed:", round((s.RUN - s.PLAIN).sort_values().iloc[:-1].sum(), 1))
    ov = np.array([((s.pair == p) & ((s.te - t).abs() <= 15 * MIN)).any() for p, t in zip(b.pair, b.te)]); pre = (b.te < 1791417600000).values
    ex3 = lambda x: round(x.sort_values().iloc[:-3].sum(), 1)
    ar = b.RUN_why.isin(["TRAIL", "CAP_RUN"])
    print(f"post-hoc: BT without the {ov.sum()} fills that are also real: Σ {b.d[~ov].sum():+.1f}, without best 3 {ex3(b.d[~ov]):+.1f} | before 2026-10-08: {pre.sum()} fills Σ {b.d[pre].sum():+.1f}, without best 3 {ex3(b.d[pre]):+.1f}")
    print(f"armed BT: {(b.d[ar] > 0).sum()} gain avg {b.d[ar & (b.d > 0)].mean():+.1f}, {(b.d[ar] < 0).sum()} give back avg {b.d[ar & (b.d < 0)].mean():+.1f}")
    lv = l[l.RUN_why.isin(["TRAIL", "CAP_RUN"])]; print(f"LIVE runner fills on ticks {len(lv)}: booked − plain Σ {(lv.booked - lv.PLAIN).sum():+.2f}")
    print("1m file vs ticks (BT RUNNER): file avg", round(b.file.mean(), 2), "ticks avg", round(b.RUN.mean(), 2), "| gap", round((b.file - b.RUN).mean(), 2), "| trailed rows file", round(b[b.why == "WILLY_RUNNER_TRAIL"].file.mean(), 2),
          "ticks", round(b[b.why == "WILLY_RUNNER_TRAIL"].RUN.mean(), 2))
    tm = ok[ok.RUN_why == "TRAIL"].groupby("block").apply(lambda g: (g.RUN_m < g.PLAIN_m + 1).mean()); print("trail exits within 1 min of arming:", tm.round(2).to_dict())
    # the whole sleeve: non-runner rows as in the file
    f = pd.read_csv(os.path.join(R, "reports", "WILLY_BACKTEST_TODAY_2026-12-10_trades.csv")); f = f[f.today_keep]
    j = f.merge(b[["pair", "te", "PLAIN", "RUN"]], on=["pair", "te"], how="left")
    days = pd.date_range("2025-01-13", "2026-11-17"); o = pd.to_datetime(j.xt, unit="ms").dt.floor("D")
    print("\n| WILLY sleeve, backtest 0.75 × 5× | fills | WR | avg % | %/day | max DD | worst day |\n" + "|---" * 7 + "|")
    for nm, v in (("runner, 1m file (as reported 12-10)", j.net), ("PLAIN exit, ticks on runner coins", j.PLAIN.where(j.runner & j.PLAIN.notna(), j.net)), ("RUNNER, ticks", j.RUN.where(j.runner & j.RUN.notna(), j.net))):
        r = (v * X / 100).groupby(o).sum().reindex(days, fill_value=0.).values
        print(f"| {nm} | {len(v)} | {(v > 0).mean():.0%} | {v.mean():+.2f} | " + " | ".join(dcr(r)) + " |")


if __name__ == "__main__":
    dict(fetch=fetch, report=report)[sys.argv[1]]()
