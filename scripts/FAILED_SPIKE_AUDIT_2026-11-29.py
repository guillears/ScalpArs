#!/usr/bin/env python3
"""FAILED_SPIKE_AUDIT_2026-11-29 — is WILLY_HT's FAILED_SPIKE (vs_vwap <= 0) the right filter, or a proxy? Winners vs losers inside the
refusals and inside the kept, on live refusals (A), master fills (B), current-batch fills (C) and the 2-year rebuild (D). Research only;
pre-registration: reports/FAILED_SPIKE_AUDIT_2026-11-29_PREREG.md. Data: 1m klines of scripts/STATE_EXIT_2026-11-21_common (read-only cache);
missing recent days are read from Binance into memory only. stage 'build' writes the feature table (scratch), stage 'read' the report."""
import glob, importlib, os, sys, time, json, urllib.request, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
sys.dont_write_bytecode = True
C = importlib.import_module("STATE_EXIT_2026-11-21_common"); AU = importlib.import_module("HT_BLOCKERS_AUDIT_2026-11-27")
MIN, HR, DAY, M5 = 60_000, 3_600_000, 86_400_000, 300_000
SCR = os.environ.get("FS_SCRATCH", "/tmp"); FEAT = os.path.join(SCR, "fs_feat.pkl")
OUT = os.path.join(R, "reports", "FAILED_SPIKE_AUDIT_2026-11-29")
_mem = {}


def api(u):
    with urllib.request.urlopen(u, timeout=20) as r:
        w = int(r.headers.get("X-MBX-USED-WEIGHT-1M", 0) or 0); d = json.load(r)
    time.sleep(0.25 if w < 600 else 30)
    return d


_kd = C.kday
def kday(p, ds):
    """repo cache, completed from Binance (memory only) when the cached day is missing or was saved before it closed."""
    a = _kd(p, ds); t0 = int(pd.Timestamp(ds).value // 10**6); now = int(time.time() * 1000)
    end = min(t0 + DAY, now // MIN * MIN)
    if (a is not None and a["t"][-1] >= min(end, t0 + DAY) - 3 * MIN) or t0 < now - 12 * DAY and a is not None:
        return a
    if t0 < now - 12 * DAY:
        return a
    if (p, ds) in _mem: return _mem[(p, ds)]
    rows, t = [], t0
    while t < end:
        x = api(f"{C.FAPI}/fapi/v1/klines?symbol={p}&interval=1m&startTime={t}&endTime={t0 + DAY - 1}&limit=1000")
        if not x: break
        rows += x; t = int(x[-1][0]) + MIN
        if len(x) < 1000: break
    rows = [r for r in rows if int(r[0]) + MIN <= now]
    _mem[(p, ds)] = None if not rows else dict(zip(("t", "o", "h", "l", "c", "v", "qv", "tbq"), [np.array([float(r[k]) for r in rows]).astype("int64" if k == 0 else float) for k in (0, 1, 2, 3, 4, 5, 7, 10)]))
    return _mem[(p, ds)]
C.kday = kday
_ff = C.funding
def funding(p):
    t, r = _ff(p)
    if len(t) and t[-1] > time.time() * 1000 - 20 * 3600 * 1000: return t, r
    if ("f", p) not in _mem:
        x = api(f"{C.FAPI}/fapi/v1/fundingRate?symbol={p}&startTime={int(time.time()*1000) - 16 * DAY}&limit=1000")
        a = {int(k): float(v) for k, v in zip(t, r)}; a.update({int(z['fundingTime']) // 1000 * 1000: float(z['fundingRate']) for z in x if int(z['fundingTime']) // 1000 * 1000 not in a})
        ks = sorted(a); _mem[("f", p)] = (np.array(ks, "int64"), np.array([a[k] for k in ks]))
    return _mem[("f", p)]
C.funding = funding


def feats(p, te, vs, btc):
    """pre-entry features from closed 5m bars aggregated from 1m (6 h). Pure past (bars closing <= te)."""
    a = C.k1m(p, te - 6 * HR, te)
    if a is None or len(a["t"]) < 200: return {}
    b = pd.DataFrame(a); b["k"] = b.t // M5 * M5
    g = b.groupby("k").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"), tb=("tbq", "sum"), q=("qv", "sum"), n=("t", "size"))
    g = g[(g.index + M5 <= te) & (g.n >= 4)]
    if len(g) < 40: return {}
    o, h, l, c, v = (g[x].values.astype(float) for x in "ohlcv"); tp = (h + l + c) / 3; w = v * tp; n = len(c)
    # recover the engine's anchor: the bar whose VWAP reproduces the stamped vs_vwap
    anc, best = None, 9e9
    cw, cp = np.cumsum((tp * w)[::-1])[::-1], np.cumsum(w[::-1])[::-1]
    for i in range(n - 1, 6, -1):
        if cp[i] <= 0: continue
        x = (c[-1] / (cw[i] / cp[i]) - 1) * 100
        if abs(x - vs) < best and (c[i] / c[i - 6] - 1) * 100 >= 4.5:
            best, anc = abs(x - vs), i
    ok = anc is not None and best <= 0.01
    tr = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1]); atr = tr[-14:].mean() / c[-1] * 100
    vw = lambda i: (c[-1] / (cw[max(i, 0)] / cp[max(i, 0)]) - 1) * 100
    d = np.diff(c); up = np.where(d > 0, d, 0)[-14:].mean(); dn = -np.where(d < 0, d, 0)[-14:].mean()
    bb = btc.get("c"); bt = btc.get("t"); j = int(np.searchsorted(bt, te - HR)) - 0
    f = dict(red_body=(c[-1] / o[-1] - 1) * 100, cloc5=(c[-1] - l[-1]) / (h[-1] - l[-1]) if h[-1] > l[-1] else np.nan, atr5=atr,
             off_hi6=(1 - c[-1] / h.max()) * 100, ret15=(c[-1] / c[-4] - 1) * 100, ret30=(c[-1] / c[-7] - 1) * 100, ret60=(c[-1] / c[-13] - 1) * 100,
             ret240=(c[-1] / c[max(-49, -n)] - 1) * 100, vol_last=v[-1] / max(v[-13:-1].mean(), 1e-12), vol_fade=w[-3:].sum() / max(w[-15:-3].sum() / 4, 1e-12),
             tb_red=g.tb.values[-1] / g.q.values[-1] if g.q.values[-1] else np.nan, tb60=g.tb.values[-12:].sum() / max(g.q.values[-12:].sum(), 1e-12),
             rsi5=100 - 100 / (1 + up / dn) if dn > 0 else 100., vs_60=vw(n - 12), vs_240=vw(n - 48), vs_6h=vw(0), depth_atr=vs / atr if atr else np.nan,
             anchor_ok=bool(ok), red_atr=(c[-1] / o[-1] - 1) * 100 / atr if atr else np.nan, hour=pd.Timestamp(te, unit="ms").hour)
    if ok:
        f.update(age=n - 1 - anc, vs_run=vw(anc - 6), runup=(c[anc] / c[anc - 6] - 1) * 100, peak_gain=(h[anc:].max() / c[anc] - 1) * 100,
                 above_share=float(np.mean([c[k] >= (np.sum(tp[anc:k + 1] * w[anc:k + 1]) / np.sum(w[anc:k + 1])) for k in range(anc, n)])))
    for nm, k in (("btc60", 1), ("btc240", 4), ("btc24h", 24)):
        f[nm] = (bb[j] / bb[j - k] - 1) * 100 if 24 < j < len(bb) else np.nan
    f["btc_d"] = btc["d"].get(pd.Timestamp(te, unit="ms").strftime("%Y-%m-%d"))
    return f


def outcome(r):
    p, te = r["pair"], int(r["te"]) // MIN * MIN
    o = AU.one(dict(r, te=te))
    if o is None: return {}
    a = C.k1m(p, te, te + DAY + MIN); g = C.grid(a, te, te + DAY + MIN); E = float(g["o"][0]) * 1.001
    h, l, c = g["h"][:1440], g["l"][:1440], g["c"][:1440]
    stop = E * (100 - 4 + C.TAKER) / (100 - C.TAKER); dn = np.nonzero(l <= stop)[0]; js = dn[0] if len(dn) else len(l)
    up = np.nonzero(h >= E * 1.01)[0]
    o.update(worked=bool(len(up) and up[0] < js), reach=float((h[:max(js, 1)].max() / E - 1) * 100), r60=float((c[min(60, len(c) - 1)] / E - 1) * 100))
    return o


def build():
    bd = []; t = int(pd.Timestamp("2024-12-01").value // 10**6); now = int(time.time() * 1000)
    while t < now:
        x = api(f"{C.FAPI}/fapi/v1/klines?symbol=BTCUSDT&interval=1h&startTime={t}&limit=1500"); bd += x; t = int(x[-1][0]) + HR
        if len(x) < 1500: break
    d1 = api(f"{C.FAPI}/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=1200"); s = pd.Series([float(r[4]) for r in d1], index=pd.to_datetime([r[0] for r in d1], unit="ms"))
    gp = (s.ewm(span=50, adjust=False).mean() - s.ewm(span=200, adjust=False).mean()).shift(1).dropna()
    btc = dict(t=np.array([int(r[0]) for r in bd]), c=np.array([float(r[4]) for r in bd]), d={k.strftime("%Y-%m-%d"): float(np.sign(v)) for k, v in gp.items()})
    import scout_blocked_filters as SB
    rows = []
    B = SB.load_blocked(); B = B[(B.sleeve == "FRENZY_WILLY_HT") & B.lines.str.contains("FAILED_SPIKE")]
    for r in B.itertuples():
        rows.append(dict(blk="A", pair=r.pair, te=int(r.t_ms), vs=float(r.snap["entry_frenzy_vs_vwap_pct"]), H=np.nan, lines=r.lines, **{k: v for k, v in r.snap.items() if k.startswith("entry_")}))
    rows.append(dict(blk="X", pair="MMTUSDT", te=int(pd.Timestamp("2026-11-28 18:55:07").value // 10**6), vs=-0.033, H=np.nan, lines="CLOUDWATCH_EXTRA"))
    fs = sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv")) + glob.glob(os.path.expanduser("~/Downloads/scalpars_orders_*.csv")))
    d = pd.concat([pd.read_csv(x, low_memory=False) for x in fs], ignore_index=True)
    d = d[(d.entry_strategy.isin(["FRENZY_WILLY_HT"])) & (d.status == "CLOSED")].drop_duplicates(["opened_at", "pair", "direction"], keep="last")
    m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); m = m[m.entry_strategy == "FRENZY_WILLY_HT"]
    mk = {(str(a)[:19], b): (e, bool(k)) for a, b, e, k in zip(m.opened_at, m.pair, m.era, m.stack_keep)}
    for r in d.to_dict("records"):
        q = mk.get((str(r["opened_at"])[:19], r["pair"])); ms = int(pd.Timestamp(r["opened_at"]).value // 10**6)
        rows.append(dict(blk="B" if q else "C", era=q[0] if q else "B28", stack_keep=q[1] if q else None, pair=r["pair"], te=ms, vs=float(r["entry_frenzy_vs_vwap_pct"]), H=pd.to_numeric(r.get("entry_frenzy_willy_spike_high"), errors="coerce"),
                         booked=float(r["pnl_percentage"]), close_reason=r["close_reason"], **{k: v for k, v in r.items() if k.startswith("entry_") and k not in ("entry_strategy",)}))
    D = pd.read_csv(os.path.join(R, "reports", "HT_BLOCKERS_AUDIT_2026-11-27.csv"))
    for r in D.to_dict("records"):
        rows.append(dict(blk="D", pair=r["pair"], te=int(r["te"]), vs=r["vs_vwap"], H=r["H"], net0=r["net"], NH0=bool(r["NH"]), BU0=bool(r["BU"]), half=r["half"], split=r["blk"]))
    out = []
    for i, r in enumerate(rows):
        try: x = {**r, **feats(r["pair"], int(r["te"]), r["vs"], btc), **outcome(r)}
        except Exception as e: x = {**r, "err": str(e)[:80]}
        out.append(x)
        if i % 200 == 0: print(i, len(rows), flush=True)
    F = pd.DataFrame(out); F["FS"] = F.vs.round(3) <= 0; F["day"] = pd.to_datetime(F.te, unit="ms").dt.strftime("%Y-%m-%d")
    F.to_pickle(FEAT); print(F.groupby("blk").agg(n=("pair", "size"), priced=("net", "count"), cover=("cover", "min"), anc=("anchor_ok", "mean")))
    print(F[F.get("err", pd.Series(index=F.index)).notna()][["blk", "pair", "err"]].head() if "err" in F else "no errors")


if __name__ == "__main__":
    build() if sys.argv[1:] == ["build"] else importlib.import_module("FAILED_SPIKE_AUDIT_2026-11-29_read")
