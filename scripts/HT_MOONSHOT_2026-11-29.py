#!/usr/bin/env python3
"""HT_MOONSHOT_2026-11-29 — see reports/HT_MOONSHOT_2026-11-29_PREREG.md (research only). argv: ht65.pkl"""
import importlib, itertools, json, os, pickle, sys, time, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; sys.dont_write_bytecode = True
HT65 = sys.argv[1]; sys.argv = sys.argv[:1]
C = importlib.import_module("STATE_EXIT_2026-11-21_common"); MIN, HR, DAY = 60_000, 3_600_000, 86_400_000; SZ = 0.61; NOW = int(time.time() * 1000)
CACHE = os.path.join(os.path.dirname(HT65), "htmoon_paths.pkl")


def api(u):
    for i in range(5):
        try: return json.load(urllib.request.urlopen("https://fapi.binance.com" + u, timeout=20))
        except Exception: time.sleep(2 * (i + 1))
    raise RuntimeError(u)


def live_path(p, te):
    out, s = [], te - 6 * HR; e = te + 2 * DAY
    while s < min(e, NOW):
        x = api(f"/fapi/v1/klines?symbol={p}&interval=1m&startTime={s}&endTime={min(e, NOW) - 1}&limit=1000")
        if not x: break
        out += [[float(v) for v in q[:8]] for q in x]; s = int(x[-1][0]) + MIN; time.sleep(0.25)
    a = np.array(out); a = a[a[:, 0] + MIN <= NOW]; a = {k: a[:, i] for k, i in zip(("t", "o", "h", "l", "c", "v", "x", "qv"), range(8))}; a["t"] = a["t"].astype("int64")
    f = api(f"/fapi/v1/fundingRate?symbol={p}&startTime={te}&endTime={te + 2 * DAY}&limit=1000")
    return a, np.array([int(q["fundingTime"]) for q in f], "int64"), np.array([float(q["fundingRate"]) for q in f])


def arr(a, te, ft, fr, E):
    m = a["t"] >= te; g = {k: a[k][m] for k in "tohlc"}; pre = {k: a[k][~m] for k in "thlc"}
    g["fund"] = C.fund_cum(g["t"], g["o"], E, 1, ft, fr, te); g["pre"] = pre; return g


def atr15(g, j):
    t = np.r_[g["pre"]["t"], g["t"][:j]]; H, L, K = (np.r_[g["pre"][k], g[k][:j]] for k in "hlc"); m = t >= (g["t"][j] - 5 * HR); t, H, L, K = t[m], H[m], L[m], K[m]
    if len(t) < 225: return np.nan
    d = pd.DataFrame(dict(b=t // (15 * MIN), h=H, l=L, c=K)).groupby("b").agg(h=("h", "max"), l=("l", "min"), c=("c", "last")); pc = d.c.shift(1)
    tr = np.maximum(d.h - d.l, np.maximum((d.h - pc).abs(), (d.l - pc).abs())).dropna(); return float(tr.iloc[-14:].mean() / d.c.iloc[-1] * 100) if len(tr) >= 14 else np.nan


TK, MK = C.TAKER, C.MAKER
npx = lambda E, x: E * (100 + x + TK) / (100 - TK)                     # price at which a taker exit nets x %
tpx = lambda E, x: E * (100 + x + TK) / (100 - MK)
net = lambda E, px, fee: (px / E - 1) * 100 - TK - fee * px / E


def base(g, E, hold, tp, sl=4.0, j0=0):
    n = min(len(g["t"]), int(np.searchsorted(g["t"], g["t"][0] + hold * HR))); s = npx(E, -sl); T = tpx(E, tp)
    hs = np.nonzero(g["l"][j0:n] <= s)[0]; ht = np.nonzero(g["h"][j0:n] >= T * 1.0005)[0]; a = hs[0] + j0 if len(hs) else 10 ** 9; b = ht[0] + j0 if len(ht) else 10 ** 9
    if a == b == 10 ** 9: j = n - 1; full = n >= hold * 60 - 2; return ("TIME" if full else "OPEN"), j, net(E, g["c"][j] * 0.999, TK) + g["fund"][j]
    if a <= b: return "STOP", a, net(E, min(s, g["o"][a]) * 0.999, TK) + g["fund"][a]
    return "TP", b, net(E, T, MK) + g["fund"][b]


def runner(g, E, j, hold, bs, tr, atr):
    n = min(len(g["t"]), int(np.searchsorted(g["t"], g["t"][0] + hold * HR))); i = np.arange(j + 1, n)
    if not len(i): return "OPEN", j, net(E, g["c"][j] * 0.999, TK) + g["fund"][j]
    pk = np.maximum.accumulate(np.r_[tpx(E, 6), g["h"][j + 1:n]])[:-1]; st = np.full(len(i), npx(E, bs))
    if tr[0] == "gb": gain = pk / E - 1; st = np.where(gain * 100 >= tr[2], np.maximum(st, E * (1 + gain * (1 - tr[1]))), st)
    elif tr[0] == "atr": st = np.maximum(st, pk * (1 - tr[1] * atr / 100))
    k = np.nonzero(g["l"][j + 1:n] <= st)[0]
    if len(k): q = k[0] + j + 1; px = min(st[k[0]], g["o"][q]); return ("floor" if px <= npx(E, bs) * 1.0001 and st[k[0]] <= npx(E, bs) * 1.0001 else "trail"), q, net(E, px * 0.999, TK) + g["fund"][q]
    q = n - 1; return ("time" if n >= hold * 60 - 2 else "OPEN"), q, net(E, g["c"][q] * 0.999, TK) + g["fund"][q]


TR = {"none": ("none",), "gb30@15": ("gb", .3, 15), "gb50@15": ("gb", .5, 15), "gb30@30": ("gb", .3, 30), "gb50@30": ("gb", .5, 30), "4atr": ("atr", 4), "8atr": ("atr", 8), "12atr": ("atr", 12)}
CELLS = {"TODAY": None}
for h in (24, 48):
    for x in (8, 10, 15, 20, 30, 50, 100): CELLS[f"TP{x} {h}h"] = ("tp", x, h)
    for r, bs, tr in itertools.product((.25, .5, 1.), (-4., .2, 3., 5.), TR): CELLS[f"run{int(r*100)} stop{bs:+g} {tr} {h}h"] = ("run", r, bs, tr, h)
for x, r, bs in itertools.product((15, 20, 30, 50), (.25, .5), (-4., .2)): CELLS[f"split{int(r*100)} TP{x} stop{bs:+g} 24h"] = ("tp2", r, x, bs)
for tp, sl in itertools.product((6, 10, 20, 50), (4., 8.)): CELLS[f"reentry5m TP{tp} SL{sl:g}"] = ("re", tp, sl)


def evalu(g, E):
    """→ {cell: (net, [(day, part net)], label)}; net in % of full notional (a re-entry uses another full-size trade)"""
    w, j, n0 = base(g, E, 24, 6.0); D = lambda q: int(g["t"][q] // DAY); out = {"TODAY": (n0, [(D(j), n0)], w)}; atr = atr15(g, j) if w == "TP" else np.nan
    for nm, s in CELLS.items():
        if s is None: continue
        if s[0] == "tp": a, q, n = base(g, E, s[2], s[1]); out[nm] = (n, [(D(q), n)], a); continue
        if w != "TP": out[nm] = out["TODAY"]; continue
        if s[0] == "run":
            if s[3].endswith("atr") and not np.isfinite(atr): out[nm] = out["TODAY"]; continue
            a, q, n = runner(g, E, j, s[4], s[2], TR[s[3]], atr); r = s[1]; v = (1 - r) * n0 + r * n; out[nm] = (v, [(D(j), (1 - r) * n0), (D(q), r * n)], a); continue
        if s[0] == "tp2":
            T = tpx(E, s[2]); n_ = min(len(g["t"]), 1440); st = npx(E, s[3]); hs = np.nonzero(g["l"][j + 1:n_] <= st)[0]; ht = np.nonzero(g["h"][j + 1:n_] >= T * 1.0005)[0]; a = hs[0] if len(hs) else 10 ** 9; b = ht[0] if len(ht) else 10 ** 9
            if a == b == 10 ** 9: q = n_ - 1; n, lab = net(E, g["c"][q] * 0.999, TK) + g["fund"][q], "time"
            elif a <= b: q = a + j + 1; n, lab = net(E, min(st, g["o"][q]) * 0.999, TK) + g["fund"][q], "floor"
            else: q = b + j + 1; n, lab = net(E, T, MK) + g["fund"][q], "TP2"
            v = (1 - s[1]) * n0 + s[1] * n; out[nm] = (v, [(D(j), (1 - s[1]) * n0), (D(q), s[1] * n)], lab); continue
        # re-entry: first 5m close above the running peak since entry (after the touch), within 24 h
        t5 = g["t"] // (5 * MIN); pk = np.maximum.accumulate(g["h"]); hit = None
        for q in range(j + 1, min(len(g["t"]), j + 1440) - 1):
            if t5[q + 1] != t5[q] and g["c"][q] > pk[max(0, q - 5)] and q - j >= 5: hit = q + 1; break
        if hit is None: out[nm] = out["TODAY"]; continue
        E2 = g["o"][hit] * 1.001; g2 = {k: (g[k][hit:] - (g[k][hit - 1] if k == "fund" else 0)) for k in ("t", "o", "h", "l", "c", "fund")}; a, q, n = base(g2, E2, 24, s[1], s[2]); out[nm] = (n0 + n, [(D(j), n0), (int(g2["t"][q] // DAY), n)], a)
    s4 = npx(E, -4); hs = np.nonzero(g["l"][:2880] <= s4)[0]; e = hs[0] if len(hs) else min(len(g["t"]), 2880); out["MFE"] = (g["h"][:max(e, 1)].max() / E - 1) * 100; hs = np.nonzero(g["l"][:1440] <= s4)[0]; e = hs[0] if len(hs) else min(len(g["t"]), 1440); out["MFE24"] = (g["h"][:max(e, 1)].max() / E - 1) * 100
    if w == "TP": out["dip_after"] = (g["l"][j + 1:j + 61].min() / E - 1) * 100 if j + 1 < len(g["t"]) else np.nan
    return out


def main():
    t = pd.read_pickle(HT65); o2 = pd.concat([pd.read_csv(os.path.join(R, "exports_archive", f), low_memory=False, usecols=lambda c: c in ("opened_at", "pair", "entry_strategy", "entry_price", "status")) for f in sorted(os.listdir(os.path.join(R, "exports_archive"))) if f.startswith("scalpars_orders_")])
    o2 = o2[(o2.entry_strategy == "FRENZY_WILLY_HT") & (o2.status == "CLOSED")]; o2["op"] = o2.opened_at.astype(str).str[:16]; px = {(a, b): c for a, b, c in zip(o2.op, o2.pair, o2.entry_price)}
    if os.path.exists(CACHE): PATH = pickle.load(open(CACHE, "rb"))
    else:
        PATH = {}
        for r in t.to_dict("records"): PATH[(r["pair"], r["te"])] = live_path(r["pair"], int(r["te"]))
        pickle.dump(PATH, open(CACHE, "wb"))
    rows = []
    for r in t.to_dict("records"):
        a, ft, fr = PATH[(r["pair"], r["te"])]; E = float(px[(r["opened"], r["pair"])]); g = arr(a, int(r["te"]), ft, fr, E)
        rows.append(dict(src="B28" if r["era"] == "B28" else "master", kept=not (r["FS"] or r["NH"] or r["BU"]), pair=r["pair"], te=r["te"], ref=r["net"], **evalu(g, E)))
    D = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_bt_ht_1129.pkl"))
    need = {(p, ds) for p, te in zip(D.pair, D.te) for ds in C.days_of(te - 6 * HR, te + 2 * DAY)}; miss = [q for q in need if not os.path.exists(os.path.join(C.K1, q[0], q[1] + ".npz"))]; print("fetch", len(miss), flush=True)
    with ThreadPoolExecutor(12) as ex: list(ex.map(lambda q: C.fetch_kday(*q), miss))
    C._KC.clear()
    for r in D.to_dict("records"):
        te = int(r["te"]); a = C.k1m(r["pair"], te - 6 * HR, te + 2 * DAY); gg = C.grid(a, te - 6 * HR, min(te + 2 * DAY, int(a["t"][-1]) + MIN)); ft, fr = C.funding(r["pair"])
        g = arr({k: gg[k] for k in "tohlc"}, te, ft, fr, float(r["E"])); rows.append(dict(src="BT", kept=True, pair=r["pair"], te=te, ref=r["net"], **evalu(g, float(r["E"]))))
    Z = pd.DataFrame(rows); Z["half"] = [f"{q.year}-H{1 if q.month <= 6 else 2}" for q in pd.to_datetime(Z.te, unit="ms")]; Z["day"] = Z.te // DAY
    Z.to_pickle(os.path.join(os.path.dirname(HT65), "htmoon.pkl"))
    print("parity today vs reference |Δ| > 0.15:", {s: (int((abs(g.TODAY.str[0] - g.ref) > .15).sum()), len(g)) for s, g in Z.groupby("src")}, "bt diff rows mean", (Z[Z.src == "BT"].TODAY.str[0] - Z[Z.src == "BT"].ref).mean())


if __name__ == "__main__": main()
