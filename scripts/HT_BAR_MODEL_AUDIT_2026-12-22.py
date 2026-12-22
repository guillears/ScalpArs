#!/usr/bin/env python3
"""HT backtest: does the 1m bar model mis-order the exit? (research only) reports/HT_BAR_MODEL_AUDIT_2026-12-22_PREREG.md.
Usage: venv/bin/python -I scripts/HT_BAR_MODEL_AUDIT_2026-12-22.py bars | fetch | report"""
import concurrent.futures as cf
import glob
import importlib
import os
import struct
import sys
import urllib.error
import urllib.request
import zlib

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts")]
D = importlib.import_module("HT_DELAY_2026-12-21")
W = importlib.import_module("HT_WILLY_EXIT_2026-12-21")
MIN, DAY = 60_000, 86_400_000
T6 = int(pd.Timestamp("2026-11-22").value // 1_000_000)      # HT take profit +6 since DECISION_LOG 608 (2026-11-21)
OUT = os.path.join(R, "reports", "HT_BAR_MODEL_AUDIT_2026-12-22_data")
UP = (1 + (W.HT_TP + W.F_IN + W.F_MK) / 100)
DN = (1 + (-W.STOP + W.F_IN + W.F_TK) / 100)


def cohort():
    b = pd.read_csv(os.path.join(R, "reports", "HT_PREMIUM_2026-12-21_data", "bt_fills.csv"))[["set", "pair", "t"]].assign(E=np.nan, booked=np.nan)
    r = pd.read_csv(os.path.join(R, "reports", "HT_PREMIUM_2026-12-21_data", "fills.csv"))[["block", "pair", "t", "booked"]].rename(columns={"block": "set"})
    fr = []
    for g in sorted(glob.glob(os.path.join(R, "exports_archive", "**", "*orders*.csv"), recursive=True) + glob.glob(os.path.join(R, "reports", "BASELINE*orders*.csv"))
                    + glob.glob(os.path.expanduser("~/Downloads/scalpars_orders_paper_*.csv")), key=os.path.getmtime):
        try:
            x = pd.read_csv(g, usecols=["opened_at", "pair", "entry_price", "entry_strategy", "status", "exit_price", "close_reason", "closed_at", "pnl_percentage"])
        except Exception:
            continue
        fr.append(x[(x.entry_strategy == "FRENZY_WILLY_HT") & (x.status == "CLOSED")])
    a = pd.concat(fr); a["s"] = pd.to_datetime(a.opened_at, format="ISO8601").values.astype("datetime64[s]").astype("int64")
    a = a.drop_duplicates(["pair", "s"], keep="last").set_index(["pair", "s"])
    for c in ("entry_price", "exit_price", "close_reason", "pnl_percentage"):
        r[c] = [a[c].get((p, int(t) // 1000), np.nan) for p, t in zip(r.pair, r.t)]
    r["booked"] = r.pnl_percentage            # as really traded (the source file holds re-priced nets for older fills)
    return pd.concat([b, r.rename(columns={"entry_price": "E"})], ignore_index=True)


def walk(k, e, order="stop", start=0):
    """→ (net, kind, bar index, bar holds both levels)."""
    n = min(len(k), W.HT_HOLD)
    for j in range(start, n):
        s, t = k[j, 3] <= e * DN, k[j, 2] > e * UP
        if s and (order == "stop" or not t):
            return -W.STOP - W.SLIP, "STOP", j, bool(t)
        if t:
            return W.HT_TP, "TP", j, bool(s)
    return (k[n - 1, 4] / e - 1) * 100 - W.F_IN - W.F_TK, "TIME", n - 1, False


def table():
    rows = []
    for r in cohort().to_dict("records"):
        m0 = int(r["t"]) // MIN * MIN
        k = D.fetch(r["pair"], m0)
        e = r["E"] if r["E"] == r["E"] else k[0, 1]
        w, b = walk(k, e), walk(k, e, "tp")
        rows.append(dict(r, e=e, m0=m0, base=w[0], kind=w[1], j=w[2], both=w[3], best=b[0], bestk=b[1], lv0=bool(k[0, 3] <= e * DN or k[0, 2] > e * UP),
                         touch=bool(w[1] == "STOP" and (k[:w[2], 2] >= e * UP).any()), xt=int(k[w[2], 0]), rng0=(k[0, 2] / k[0, 3] - 1) * 100,
                         **{f"E{s}": walk(k, e * (1 + s / 100))[0] for s in (.1, .2, .3, .5)}))
    return pd.DataFrame(rows)


def read(d, c):
    z = D.dcr(d.t, d[c]); return f"{d[c].mean():+.3f} % · WR {(d[c] > 0).mean():.0%} · {z[0]:+.3f} %/day · DD {z[1]:.0f}"


def bars():
    os.makedirs(OUT, exist_ok=True)
    d = table(); d.to_csv(os.path.join(OUT, "bars.csv"), index=False)
    d["grp"] = np.where(d.set.str.startswith("BT"), "BACKTEST", "REAL")
    for g, x in d.groupby("grp"):
        print(f"\n{g} {len(x)} | one minute holds both +6 and −4: {x.both.sum()} | a level reached in the entry minute: {x.lv0.sum()} | touched +6 exactly, not through: {x.touch.sum()}")
        print("  as modelled (stop first):", read(x, "base")); print("  best case (TP first)    :", read(x, "best"))
        if g == "BACKTEST":
            for s in (.1, .2, .3, .5):
                print(f"  entry {s} % worse:", read(x, f"E{s}"))
        else:
            print("  as really traded, older exits included:", read(x, "booked"))
            q = x[x.t >= T6]; same = (q.kind == q.close_reason.map({"FRENZY_TP": "TP", "STOP_LOSS": "STOP"})).sum()
            print(f"  parity, {len(q)} fills opened on today's +6 / −4 exit: booked {q.booked.mean():+.2f} vs model {q.base.mean():+.2f} · same exit {same} of {len(q)}")
            o = np.array([D.fetch(p, m)[0, 1] for p, m in zip(x.pair, x.m0)]); sl = (x.e / o - 1) * 100
            wo = pd.Series([walk(D.fetch(p, m), e)[0] for p, m, e in zip(x.pair, x.m0, o)], index=x.index)
            print(f"  real entry vs its minute's open: avg {sl.mean():+.2f} % median {sl.median():+.2f} · {((x.t - x.m0) / 1000).mean():.1f} s into the minute · priced from the open {wo.mean():+.3f}, flips {(np.sign(wo) != np.sign(x.base)).sum()}")
            s = x[x.close_reason == "STOP_LOSS"]; print("  booked stops:", len(s), "avg", round(s.booked.mean(), 2), "worst", round(s.booked.min(), 2), "price-only", round(((s.exit_price / s.E - 1) * 100 - .09).mean(), 2))


def stream(pair, t0, spans):
    """futures aggTrades of the UTC day of t0, read only up to the last needed ms → {span: (T, p)}."""
    ds = pd.Timestamp(t0 // DAY * DAY, unit="ms").strftime("%Y-%m-%d")
    req = urllib.request.Request(f"https://data.binance.vision/data/futures/um/daily/aggTrades/{pair}/{pair}-aggTrades-{ds}.zip", headers={"User-Agent": "research-client/1.0"})
    end = max(b for _, b in spans); lo = min(a for a, _ in spans)
    Ts, Ps, buf = [], [], b""
    with urllib.request.urlopen(req, timeout=120) as r:
        h = r.read(30); n, m = struct.unpack("<HH", h[26:30]); r.read(n + m)
        z, stop = zlib.decompressobj(-15), False
        while not stop:
            c = r.read(1 << 20)
            if not c:
                break
            buf += z.decompress(c); i = buf.rfind(b"\n")
            if i < 0:
                continue
            blk, buf = buf[:i], buf[i + 1:]
            last = int(blk[blk.rfind(b"\n") + 1:].split(b",")[5])
            if last < lo:
                continue
            for q in blk.split(b"\n"):
                f = q.split(b",")
                if f[0][:3] == b"agg":
                    continue
                t = int(f[5])
                if t >= lo:
                    Ts.append(t); Ps.append(float(f[1]))
            stop = last > end
    T, p = np.array(Ts, "int64"), np.array(Ps)
    return {s: (T[(T >= s[0]) & (T <= s[1])], p[(T >= s[0]) & (T <= s[1])]) for s in spans}


def job(a):
    pair, m0, f = a
    if os.path.exists(f):
        return "cached"
    try:
        v = stream(pair, m0, [(m0, m0 + 5 * MIN)])
        T, p = v[(m0, m0 + 5 * MIN)]
        assert len(T) and T[-1] >= m0 + 4 * MIN, "short read"
        np.savez_compressed(f, T=T, p=p); return "ok"
    except Exception as e:
        return f"FAILED {pair} {m0} {e!r}"[:150]


def fetch():
    os.makedirs(os.path.join(OUT, "tk"), exist_ok=True)
    d = pd.read_csv(os.path.join(OUT, "bars.csv"))
    b = d[d.set.str.startswith("BT")]
    J = {(r.pair, r.m0) for r in b.itertuples()} | {(r.pair, r.xt) for r in d[d.both].itertuples()} | {(r.pair, r.m0) for r in d[d.lv0].itertuples()}
    J = [(p, m, os.path.join(OUT, "tk", f"{p}_{m}.npz")) for p, m in sorted(J)]
    with cf.ProcessPoolExecutor(4) as ex:
        for i, s in enumerate(ex.map(job, J), 1):
            if s.startswith("FAIL"):
                print(s, flush=True)
            if i % 50 == 0:
                print(i, "/", len(J), flush=True)
    print("done", len(J))


def report():
    d = pd.read_csv(os.path.join(OUT, "bars.csv")); b = d[d.set.str.startswith("BT")].copy()
    for lat, sp in ((0, 0), (8, 0), (8, .05), (20, 0)):
        o, sl = [], []
        for r in b.itertuples():
            f = os.path.join(OUT, "tk", f"{r.pair}_{r.m0}.npz")
            z = np.load(f) if os.path.exists(f) else None
            i = int(np.searchsorted(z["T"], r.m0 + lat * 1000)) if z is not None else 0
            if z is None or i >= len(z["T"]):
                o.append(np.nan); sl.append(np.nan); continue
            T, p = z["T"], z["p"]; e = p[i] * (1 + sp / 100); sl.append((e / r.e - 1) * 100)
            q = p[i:int(np.searchsorted(T, r.m0 + MIN))]
            st, tp = np.flatnonzero(q <= e * DN), np.flatnonzero(q > e * UP)
            if len(st) or len(tp):
                o.append(-W.STOP - W.SLIP if len(st) and (not len(tp) or st[0] < tp[0]) else W.HT_TP)
            else:
                o.append(walk(D.fetch(r.pair, r.m0), e, start=1)[0])
        b[f"L{lat}_{sp}"] = o; x = b[b[f"L{lat}_{sp}"].notna()]
        print(f"fill {lat} s after the signal, +{sp} % spread: priced {len(x)} · entry vs the open avg {np.nanmean(sl):+.3f} % median {np.nanmedian(sl):+.3f} · {read(x, f'L{lat}_{sp}')} | same rows as modelled: {read(x, 'base')} | results flipped {int((np.sign(x[f'L{lat}_{sp}']) != np.sign(x.base)).sum())} (win → loss {int(((x[f'L{lat}_{sp}'] < 0) & (x.base > 0)).sum())})")
        dl = x[f"L{lat}_{sp}"] - x.base; g = dl.groupby(x.t // DAY); a, n = g.sum().values, g.size().values
        i = np.random.default_rng(7).integers(0, len(a), (5000, len(a))); ci = np.percentile(a[i].sum(1) / n[i].sum(1), [5, 95])
        yr = dl.groupby(x.set).mean().round(2).to_dict()
        print(f"   Δ avg {dl.mean():+.3f} · day-bootstrap 90 % CI {ci[0]:+.2f} … {ci[1]:+.2f} · {yr}")
    b.to_csv(os.path.join(OUT, "entry.csv"), index=False)
    for r in d[~d.set.str.startswith("BT") & d.lv0].itertuples():
        z = np.load(os.path.join(OUT, "tk", f"{r.pair}_{r.m0}.npz")); w = (z["T"] > r.t) & (z["T"] < r.m0 + MIN)
        print(f"real fill with a level in its entry minute: {r.pair} filled at second {(r.t - r.m0) / 1000:.0f}, stop level traded after it: {bool((z['p'][w] <= r.e * DN).any())}, +6 after it: {bool((z['p'][w] > r.e * UP).any())}, modelled {r.kind}")


if __name__ == "__main__":
    dict(bars=bars, fetch=fetch, report=report)[sys.argv[1]]()
