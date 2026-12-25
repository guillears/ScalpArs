#!/usr/bin/env python3
"""DIST / EXH shorts: close one minute before a large adverse funding settlement, reopen Y minutes after (research only, no bot change).
Pre-registered: reports/SETTLE_SKIP_2026-12-24_PREREG.md. Local 1m candles + real funding history.
Usage: venv/bin/python scripts/SETTLE_SKIP_2026-12-24.py build | real | report   (real = the only mode that calls Binance)"""
import importlib
import importlib.util
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "SETTLE_SKIP_2026-12-24_data")
os.makedirs(OUT, exist_ok=True)
MIN, H1, DAY = 60_000, 3_600_000, 86_400_000
XS, YS, COST, X_INV = (.25, .5, 1.0), (1, 5, 15), .30, .609375


def _mod(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(R, "scripts", f))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def fund_map(pair):
    """{settlement minute ms: rate} from both local histories."""
    C = importlib.import_module("STATE_EXIT_2026-11-21_common")
    ft, cum = importlib.import_module("nospot_exit_sim").TB.funding_for(pair)[:2]      # cum = running total with a leading 0
    assert len(cum) == len(ft) + 1 or not len(ft)
    d = {}
    for t, r in (C.funding(pair), (ft, np.diff(cum) if len(ft) else [])):
        for a, b in zip(np.asarray(t, "int64"), np.asarray(r, float)):
            d.setdefault(int(round(a / MIN)) * MIN, float(b))
    assert all(abs(v) <= .0405 for v in d.values()), pair
    return d


def events(t, o, E, te, xo, Pexit, fm, base):
    """every settlement the short held through: gap P&L for each Y. xo = open ms of the exit bar, Pexit = exit price."""
    out = []
    at = lambda ms: (lambda i: float(o[i]) if i < len(t) and t[i] == ms else np.nan)(int(np.searchsorted(t, ms)))
    for s, f in fm.items():
        if not (te < s <= xo):
            continue
        r = dict(base, s=s, rate=f * 100, pc=at(s - MIN) if s - MIN >= te else np.nan, ps=at(s), left=(xo - s) / MIN)
        for y in YS:
            r[f"p{y}"] = Pexit if xo < s + y * MIN else at(s + y * MIN)
        for y in (-60, -15, -5, 30, 60):
            r[f"q{y}"] = at(s + y * MIN) if (s + y * MIN >= te) else np.nan
        r["E"] = E
        out.append(r)
    return out


def dist_job(a):
    pair, sub = a
    RD, DS, NS = _mod("RD", "DIST_EXIT_REDO_2026-12-22.py"), importlib.import_module("dist_exit_sim"), importlib.import_module("nospot_exit_sim")
    one = DS.load1m(pair, sorted({int(T) // DAY + k for T in sub.te for k in range(-1, 3)}))[0]
    fm = fund_map(pair)
    fills, ev, busy = [], [], -1
    if one is None:
        return fills, ev
    t, o, h, l, c = one
    tick = NS.tick_of(o, h, l, c)
    for r in sub.sort_values("te").itertuples():
        if r.te <= busy:
            continue
        a_, b_ = np.searchsorted(t, [r.te, r.te + 25 * H1])
        if a_ >= len(t) or t[a_] != r.te:
            continue
        E = float(o[a_])
        p0 = np.searchsorted(t, r.te - DAY)
        room = (1 - l[p0:a_].min() * 1.05 / E) * 100 if a_ - p0 > 1300 else np.inf
        if room < 2:
            continue
        nx = [s for s in fm if r.te < s <= r.te + 15 * MIN and fm[s] <= -.0005]
        if nx:                                                     # the live funding guard refuses these entries
            continue
        tp = min(10.0, room)
        net, x = RD.walk(t[a_:b_], o[a_:b_], h[a_:b_], l[a_:b_], E, r.te, r.atr15_pct, r.atr, .30, .17, tick, 0.0, tp=tp)
        if x is None or net != net:
            continue
        busy = x
        win = abs(net - (min(20 * r.atr15_pct, tp) - .17)) < 1e-9
        px = E * (1 - (net + (.17 if win else .30)) / 100)
        F = sum(v * 100 for s, v in fm.items() if r.te < s <= x)
        b = dict(sl="DIST", pair=pair, te=int(r.te))
        fills.append(dict(b, net=net, x=int(x), fund=F, cov=any(r.te - 9 * H1 <= s <= r.te for s in fm)))
        ev += events(t, o, E, int(r.te), int(x), px, fm, b)
    return fills, ev


def exh_job(a):
    pair, sub = a
    C = importlib.import_module("STATE_EXIT_2026-11-21_common")
    fm = fund_map(pair)
    fills, ev = [], []
    for r in sub.itertuples():
        T, x = int(r.te), int(r.x6) - MIN
        if any(T < s <= T + 15 * MIN and fm[s] <= -.0005 for s in fm):
            continue
        k = C.k1m(pair, T, T + DAY)
        t, o = np.asarray(k["t"], "int64"), k["o"]
        E = float(o[0])
        px = E * (1 - (r.tp6 + (.17 if r.tp6 > 0 and str(r.k6).upper().startswith("TP") else .30)) / 100)
        F = sum(v * 100 for s, v in fm.items() if T < s <= x)
        b = dict(sl="EXH", pair=pair, te=T)
        fills.append(dict(b, net=r.tp6, x=x, fund=F, cov=any(T - 9 * H1 <= s <= T for s in fm)))
        ev += events(t, o, E, T, x, px, fm, b)
    return fills, ev


def build():
    RE = _mod("RE", "DIST_REENTRY_2026-12-22.py")
    D = pd.read_pickle(os.path.join(RE.DATA, "bt.pkl"))[["pair", "te", "atr"]].merge(
        RE.signals().rename(columns={"entry_ms": "te"})[["pair", "te", "atr15_pct"]], on=["pair", "te"]).dropna()
    X = pd.read_pickle(os.path.join(R, "reports", "EXH_TP6_2026-12-19_data", "bt.pkl")).dropna(subset=["x6"])
    g = pd.read_csv(os.path.join(R, "reports", "EXH_E2_GRID_2026-12-12_bt.csv"))[["pair", "entry_ms", "h_hi"]].rename(columns={"entry_ms": "te"}).drop_duplicates(["pair", "te"])
    X = X.merge(g, on=["pair", "te"], how="left")
    X = X[~(X.h_hi > .75)]                                         # 🏔 DL 832
    print("signals DIST", len(D), "EXH", len(X), "k6", X.k6.value_counts().to_dict())
    fl, ev = [], []
    with ProcessPoolExecutor(6) as ex:
        for f, e in list(ex.map(dist_job, list(D.groupby("pair")), chunksize=4)) + list(ex.map(exh_job, list(X.groupby("pair")), chunksize=4)):
            fl += f
            ev += e
    F, V = pd.DataFrame(fl), pd.DataFrame(ev)
    F.to_pickle(os.path.join(OUT, "fills.pkl"))
    V.to_pickle(os.path.join(OUT, "events.pkl"))
    print(F.groupby("sl").agg(n=("net", "size"), net=("net", "mean"), fund=("fund", "mean"), cov=("cov", "mean")))
    print("settlements held", len(V), "· paying ≥ 0.25 / 0.5 / 1.0 %:", [int((V.rate <= -x).sum()) for x in XS])


def gain(V, y, cost=COST, k=1.0):
    """% of notional: charge saved − fall missed − cost."""
    return -V.rate * V.ps / V.E - (V.pc - V[f"p{y}"]) / V.E * 100 - cost


def lower(v, day, n=4000, seed=24):
    """day-block bootstrap means."""
    g = pd.DataFrame(dict(v=v, d=day)).groupby("d").v.agg(["sum", "size"]).values
    ix = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return g[ix, 0].sum(1) / g[ix, 1].sum(1)


def path(net, x, d0, d1):
    r = (pd.Series(np.asarray(net)) * X_INV / 100).groupby(np.asarray(x, "int64") // DAY).sum().reindex(range(d0, d1 + 1), fill_value=0.0).values
    q = np.r_[1.0, np.cumprod(1 + r)]
    return f"{(q[-1] ** (1 / len(r)) - 1) * 100:+.3f} %/day · DD {(q / np.maximum.accumulate(q) - 1).min() * 100:.1f} · worst {r.min() * 100:.1f}"


def report():
    F, V = pd.read_pickle(os.path.join(OUT, "fills.pkl")), pd.read_pickle(os.path.join(OUT, "events.pkl"))
    V = V.dropna(subset=["pc", "ps"]).copy()
    V["day"], V["y26"] = V.s // DAY, V.s >= pd.Timestamp("2026-01-01").value // 10**6
    fm = lambda v: f"{len(v)} · {(v > 0).mean():.0%} · {v.mean():+.3f}" if len(v) else "0"
    print("fills", F.groupby("sl").agg(n=("net", "size"), net=("net", "mean"), fund=("fund", "mean")).round(3).to_dict("index"))
    print("\nMECHANISM: price fall (% , + = falls) and the charge")
    for lab, m in (("receives / ~0 (rate > −0.05)", V.rate > -.05), ("−0.05 … −0.25", (V.rate <= -.05) & (V.rate > -.25)), ("−0.25 … −0.5", (V.rate <= -.25) & (V.rate > -.5)),
                   ("−0.5 … −1", (V.rate <= -.5) & (V.rate > -1)), ("≤ −1", V.rate <= -1), ("all ≤ −0.25", V.rate <= -.25)):
        g = V[m]
        f = lambda a, b: (g[a] - g[b]) / g.E * 100
        print(f"  {lab:30s} n {len(g):4d} days {g.day.nunique():3d} charge {-g.rate.mean():.2f} | before: −60→−1 {f('q-60', 'pc').mean():+.2f}, −15→−1 {f('q-15', 'pc').mean():+.2f}, −5→−1 {f('q-5', 'pc').mean():+.2f} | "
              f"across −1→+1 {f('pc', 'p1').mean():+.2f} (median {f('pc', 'p1').median():+.2f}), +5 {f('pc', 'p5').mean():+.2f}, +15 {f('pc', 'p15').mean():+.2f}, +60 {f('pc', 'q60').mean():+.2f}")
    print("\nCELLS  gain per event at 0.30 % cost")
    cells, bs = [], []
    for x in XS:
        for y in YS:
            g = V[V.rate <= -x]
            v = gain(g, y)
            b = lower(v.values, g.day.values)
            cells.append((x, y, v, g, b))
            bs.append((b - v.mean()) / b.std())
    for (x, y, v, g, b) in cells:
        z = v.mean() / b.std()
        pmax = np.mean(np.max(np.array([a[: len(b)] for a in bs]), 0) >= z)
        print(f"  ≥ {x:.2f} % +{y:2d} min | {fm(v)} · median {v.median():+.2f} · days {g.day.nunique()} · 95 % low {np.quantile(b, .05):+.3f} · p9 {pmax:.3f} | <2026 {fm(v[~g.y26])} | 2026 {fm(v[g.y26])} | "
              f"EXH {fm(v[g.sl == 'EXH'])} | DIST {fm(v[g.sl == 'DIST'])} | cost .15 {v.mean() + .15:+.3f} · .50 {v.mean() - .2:+.3f} | w/o best 3 {v.sort_values()[:-3].mean():+.3f}")
    d0, d1 = int(F.te.min() // DAY), int(F.x.max() // DAY)
    print("\n%/day at 0.5 × 5×")
    for sl, G in list(F.groupby("sl")) + [("BOTH", F)]:
        n0 = G.net + G.fund
        print(f"  {sl} today: {path(n0, G.x, d0, d1)}")
        for x, y in ((.25, 1), (.5, 1), (1.0, 1), (.5, 5), (.5, 15)):
            g = V[(V.rate <= -x)]
            a = gain(g, y).groupby([g.sl, g.pair, g.te]).sum()
            add = np.array([a.get((r.sl, r.pair, r.te), 0.0) for r in G.itertuples()])
            print(f"     ≥ {x} +{y}: {path(n0 + add, G.x, d0, d1)} · changed {int((add != 0).sum())}")


def real():
    """closed EXH / DIST fills (paper + live exports) that paid funding, from booked entry to booked exit; + the open BABY short of 12-24."""
    import glob
    import json
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    def get(u):
        time.sleep(.25)
        with urllib.request.urlopen("https://fapi.binance.com" + u, timeout=20) as r:
            assert int(r.headers.get("X-MBX-USED-WEIGHT-1M") or 0) < 800, "weight"
            return json.loads(r.read())
    a = []
    for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*2026-1[12]-*.csv"))):
        d = pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("pair", "opened_at", "closed_at", "status", "entry_strategy", "entry_price", "exit_price", "funding_fee_usd", "notional_value"))
        if {"exit_price", "funding_fee_usd", "notional_value"} <= set(d):
            a.append(d[d.entry_strategy.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT"]) & (d.status == "CLOSED")])
    d = pd.concat(a).drop_duplicates(["opened_at", "pair"], keep="last")
    d["te"], d["xo"] = [pd.to_datetime(d[c].str[:19]).values.astype("datetime64[ms]").astype("int64") for c in ("opened_at", "closed_at")]
    paid = d[(d.xo // H1 > d.te // H1) & ~(pd.to_numeric(d.funding_fee_usd, errors="coerce") / d.notional_value * 100 > -.05)]
    paid = pd.concat([paid, pd.DataFrame([dict(pair="BABYUSDT", entry_strategy="DISTRIBUTION_SHORT", entry_price=.0052364, exit_price=np.nan, te=1798123511000, xo=1798131600000)])])
    print("closed fills", len(d), "· paid funding", len(paid), flush=True)

    def one(r):
        ev = []
        for j in get(f"/fapi/v1/fundingRate?symbol={r.pair}&startTime={r.te}&endTime={r.xo}&limit=100"):
            s, rate = int(round(j["fundingTime"] / MIN)) * MIN, float(j["fundingRate"]) * 100
            if rate > -.25 or s - MIN < r.te:
                continue
            k = {int(q[0]): float(q[1]) for q in get(f"/fapi/v1/klines?symbol={r.pair}&interval=1m&startTime={s - 5 * MIN}&limit=25")}
            e = dict(sl="EXH" if r.entry_strategy[0] == "E" else "DIST", pair=r.pair, te=r.te, s=s, rate=rate, E=r.entry_price, pc=k.get(s - MIN), ps=k.get(s))
            e.update({f"p{y}": (k.get(s + y * MIN) if s + y * MIN <= r.xo else r.exit_price) for y in YS})
            ev.append(e)
        return ev
    with ThreadPoolExecutor(3) as ex:
        V = pd.DataFrame([e for v in ex.map(one, list(paid.itertuples())) for e in v]).dropna(subset=["pc", "ps"])
    V.to_pickle(os.path.join(OUT, "real_events.pkl"))
    print("events", len(V), "from", V[["pair", "te"]].drop_duplicates().shape[0], "fills,", (V.s // DAY).nunique(), "days", V.sl.value_counts().to_dict())
    print(f"charge {-V.rate.mean():.2f} · fall −1→+1 {((V.pc - V.p1) / V.E * 100).mean():+.2f} · +5 {((V.pc - V.p5) / V.E * 100).mean():+.2f} · +15 {((V.pc - V.p15) / V.E * 100).mean():+.2f}")
    for x in XS:
        g = V[V.rate <= -x]
        print(x, [f"+{y}: {len(g)} · {(gain(g, y) > 0).mean():.0%} · {gain(g, y).mean():+.3f}" for y in YS])
    b = V[V.te == 1798123511000]
    print("BABY", b.drop(columns=["sl", "pair", "te"]).round(6).to_dict("records"), [round(float(gain(b, y).iloc[0]), 2) for y in YS])


if __name__ == "__main__":
    dict(real=real, build=build, report=report)[sys.argv[1]]()
