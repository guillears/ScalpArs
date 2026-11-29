#!/usr/bin/env python3
"""EXH_MOONSHOT_2026-11-29 — see reports/EXH_MOONSHOT_2026-11-29_PREREG.md (research only). Only TP hits differ from today; every other fill keeps its booked result. argv: out.pkl"""
import importlib, itertools, json, os, sys, time, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; OUT = sys.argv[1]; sys.argv = sys.argv[:1]
C = importlib.import_module("STATE_EXIT_2026-11-21_common"); MIN, HR, DAY = 60_000, 3_600_000, 86_400_000; NOW = int(time.time() * 1000); BD = os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data")
TR = {"none": ("none",), "gb30@10": ("gb", .3, 10), "gb50@10": ("gb", .5, 10), "gb30@20": ("gb", .3, 20), "gb50@20": ("gb", .5, 20), "4atr": ("atr", 4), "8atr": ("atr", 8), "12atr": ("atr", 12)}
CELLS = {}
for h in (24, 48):
    for x in (8, 10, 12, 15, 20, 30): CELLS[f"TP{x} {h}h"] = ("tp", x, h)
    for r, b, t in itertools.product((.25, .5, 1.), ("own", .2, 3., 5.), TR): CELLS[f"run{int(r*100)} stop{b if b == 'own' else format(b, '+g')} {t} {h}h"] = ("run", r, b, t, h)
for x, r, b in itertools.product((10, 15, 20, 30), (.25, .5), ("own", .2)): CELLS[f"split{int(r*100)} TP{x} stop{b if b == 'own' else format(b, '+g')} 24h"] = ("tp2", r, x, b)
for x in (7, 15): CELLS[f"reshort TP{x} SL6"] = ("re", x)


def api(u):
    for i in range(5):
        try: return json.load(urllib.request.urlopen("https://fapi.binance.com" + u, timeout=20))
        except Exception: time.sleep(2 * (i + 1))
    raise RuntimeError(u)


def fl(E, x): return E * (100 - x - .05) / 100.05                       # price at which a taker cover nets +x


def evalu(g, E, tp, own, j, te, n0, atr, cost_in):
    """g: 1m arrays from the entry minute; j = touch index; n0 = today's booked net. Δ is measured against the maker TP: net(px) = (1 − px / E) × 100 − 0.05 − fee; today's TP part = n_tp."""
    D = lambda q: int(g["t"][q] // DAY); ntp = (1 - tp / E) * 100 - .07; out = {}; base_f = g["fund"][j]
    def mkt(px, q): return (1 - px * 1.001 / E) * 100 - .10 + (g["fund"][q] - base_f) - ntp        # Δ vs TP, taker + 0.10 slip, extra funding
    def lim(px, q): return (1 - px / E) * 100 - .07 + (g["fund"][q] - base_f) - ntp
    S = E * (1 + own / 100)
    def end(h): return min(len(g["t"]), int(np.searchsorted(g["t"], te + h * HR)))
    def walk(stop_arr, n, tpx=None):
        i0 = j + 1
        if i0 >= n: return "time", min(j, n - 1), g["c"][min(j, n - 1)]
        hs = np.nonzero(g["h"][i0:n] >= stop_arr)[0]; a = hs[0] if len(hs) else 10 ** 9; b = 10 ** 9
        if tpx is not None: ht = np.nonzero(g["l"][i0:n] <= tpx * .9995)[0]; b = ht[0] if len(ht) else b
        if a == b == 10 ** 9: return ("time" if n >= len(g["t"]) - 1 or True else ""), n - 1, g["c"][n - 1]
        if a <= b: q = a + i0; return "stop", q, max(stop_arr[a], g["o"][q])
        return "TP", b + i0, tpx
    for nm, s in CELLS.items():
        if s[0] == "tp":
            n = end(s[2]); w, q, px = walk(np.full(max(n - j - 1, 0), S), n, E * (1 - s[1] / 100)); d = lim(px, q) if w == "TP" else mkt(px, q); out[nm] = (n0 + d, [(D(q), n0 + d)], w); continue
        if s[0] == "run":
            n = end(s[4]); i = np.arange(j + 1, n); b = S if s[2] == "own" else min(fl(E, s[2]), S)
            if not len(i): out[nm] = (n0, [(D(j), n0)], "late"); continue
            tr = np.minimum.accumulate(np.r_[tp, g["l"][j + 1:n]])[:-1]; st = np.full(len(i), b); t = TR[s[3]]
            if t[0] == "gb": gain = (1 - tr / E) * 100; st = np.where(gain >= t[2], np.minimum(st, E * (1 - gain / 100 * (1 - t[1]))), st)
            elif t[0] == "atr": st = np.minimum(st, tr * (1 + t[1] * atr / 100))
            w, q, px = walk(st, n); d = mkt(px, q); r = s[1]; out[nm] = (n0 + r * d, [(D(j), (1 - r) * n0), (D(q), r * (n0 + d))], w); continue
        if s[0] == "tp2":
            n = end(24); b = S if s[3] == "own" else min(fl(E, s[3]), S); w, q, px = walk(np.full(max(n - j - 1, 0), b), n, E * (1 - s[2] / 100)); d = lim(px, q) if w == "TP" else mkt(px, q); r = s[1]; out[nm] = (n0 + r * d, [(D(j), (1 - r) * n0), (D(q), r * (n0 + d))], w); continue
        # re-short
        hit = None; t5 = g["t"] // (5 * MIN); lo = np.minimum.accumulate(g["l"])
        for q in range(j + 5, min(len(g["t"]), j + 1440) - 1):
            if t5[q + 1] != t5[q] and g["c"][q] < lo[max(0, q - 5)]: hit = q + 1; break
        if hit is None: out[nm] = (n0, [(D(j), n0)], "-"); continue
        E2 = g["o"][hit] * .999; n = min(len(g["t"]), hit + 1440); hs = np.nonzero(g["h"][hit:n] >= E2 * 1.06)[0]; ht = np.nonzero(g["l"][hit:n] <= E2 * (1 - s[1] / 100) * .9995)[0]; a = hs[0] if len(hs) else 10 ** 9; b = ht[0] if len(ht) else 10 ** 9
        if a == b == 10 ** 9: q = n - 1; v = (1 - g["c"][q] * 1.001 / E2) * 100 - .10
        elif a <= b: q = a + hit; v = (1 - max(E2 * 1.06, g["o"][q]) * 1.001 / E2) * 100 - .10
        else: q = b + hit; v = s[1] - .07
        v += g["fund"][q] - g["fund"][hit]; out[nm] = (n0 + v, [(D(j), n0), (D(q), v)], "re")
    hs = np.nonzero(g["h"][:2880] >= S)[0]; e = max(hs[0] if len(hs) else min(len(g["t"]), 2880), 1); out["MFE"] = (1 - g["l"][:e].min() / E) * 100; hs = np.nonzero(g["h"][j + 1:j + 61] >= S)[0]
    out["bounce60"] = (g["h"][j + 1:j + 61].max() / E - 1) * 100 if j + 1 < len(g["t"]) else np.nan
    n = end(24); out["peak_drop24"] = (1 - g["l"][:n].min() / E) * 100; return out


def main():
    rows = []
    K = pd.read_csv(os.path.join(BD, "runner_exh_1129.csv"))
    for r in K.to_dict("records"):
        te = int(pd.Timestamp(r["op"]).value // 10**6); o = dict(src="REAL", pair=r["pair"], te=te, xm=r["xm"], n0=r["net"], hit=bool(r["hit"])); base = {c: (r["net"], [(int(r["xm"] // DAY), r["net"])], "x") for c in CELLS}
        if not r["hit"]: rows.append({**o, **base, "MFE": np.nan, "bounce60": np.nan}); continue
        a, s = [], te - 6 * HR
        while s < min(te + 2 * DAY, NOW):
            x = api(f"/fapi/v1/klines?symbol={r['pair']}&interval=1m&startTime={s}&endTime={min(te + 2 * DAY, NOW) - 1}&limit=1000")
            if not x: break
            a += [[float(v) for v in q[:5]] for q in x]; s = int(x[-1][0]) + MIN; time.sleep(.25)
        a = np.array(a); a = {k: a[:, i] for k, i in zip("tohlc", range(5))}; a["t"] = a["t"].astype("int64"); f = api(f"/fapi/v1/fundingRate?symbol={r['pair']}&startTime={te}&endTime={te + 2 * DAY}&limit=1000"); ft = np.array([int(q["fundingTime"]) for q in f], "int64"); fr = np.array([float(q["fundingRate"]) for q in f])
        m = a["t"] >= te; g = {k: a[k][m] for k in "tohlc"}; g["fund"] = C.fund_cum(g["t"], g["o"], r["E"], -1, ft, fr, te); j = int(np.searchsorted(g["t"], int(r["tt"]) // MIN * MIN)); pre = {k: np.r_[a[k][~m], g[k][:j]] for k in "thlc"}; mm = pre["t"] >= g["t"][j] - 5 * HR
        d = pd.DataFrame(dict(b=pre["t"][mm] // (15 * MIN), h=pre["h"][mm], l=pre["l"][mm], c=pre["c"][mm])).groupby("b").agg(h=("h", "max"), l=("l", "min"), c=("c", "last")); pc = d.c.shift(1); tr = np.maximum(d.h - d.l, np.maximum((d.h - pc).abs(), (d.l - pc).abs())).dropna(); atr = float(tr.iloc[-14:].mean() / d.c.iloc[-1] * 100)
        rows.append({**o, **evalu(g, r["E"], r["tp"], r["sl"], j, te, r["net"], atr, 0)})
    B = pd.read_pickle(os.path.join(BD, "runner_bt_exh_1129.pkl")); hitB = B[B.hit]
    need = {(p, ds) for p, te in zip(hitB.pair, hitB.entry_ms) for ds in C.days_of(int(te), int(te) + 2 * DAY)}; miss = [q for q in need if not os.path.exists(os.path.join(C.K1, q[0], q[1] + ".npz"))]; print("fetch", len(miss), flush=True)
    with ThreadPoolExecutor(12) as ex: list(ex.map(lambda q: C.fetch_kday(*q), miss))
    C._KC.clear(); bad = 0
    for r in B.to_dict("records"):
        te = int(r["entry_ms"]); base = {c: (r["net"], [(int(r["xm"] // DAY), r["net"])], "x") for c in CELLS}; o = dict(src="BT", pair=r["pair"], te=te, xm=r["xm"], n0=r["net"], hit=bool(r["hit"]), blk=r["blk"], half0=r["half"])
        if not r["hit"]: rows.append({**o, **base, "MFE": np.nan, "bounce60": np.nan}); continue
        a = C.k1m(r["pair"], te, te + 2 * DAY)
        if a is None or not np.isfinite(r["atr"]): bad += 1; rows.append({**o, **base, "MFE": np.nan, "bounce60": np.nan}); continue
        gg = C.grid(a, te, min(te + 2 * DAY, int(a["t"][-1]) + MIN)); ft, fr = C.funding(r["pair"]); g = {k: gg[k] for k in "tohlc"}; g["fund"] = C.fund_cum(g["t"], g["o"], r["E"], -1, ft, fr, te); j = int(np.searchsorted(g["t"], int(r["xm"]) // MIN * MIN))
        rows.append({**o, **evalu(g, r["E"], r["tp"], r["sl"], j, te, r["net"], r["atr"], 0)})
    Z = pd.DataFrame(rows); Z["half"] = [f"{q.year}-H{1 if q.month <= 6 else 2}" for q in pd.to_datetime(Z.te, unit="ms")]; Z.to_pickle(OUT); print("rows", len(Z), "bad", bad, "hits", Z.hit.sum())


main()
