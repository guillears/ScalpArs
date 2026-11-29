#!/usr/bin/env python3
"""RUNNER_EXH_HT_2026-11-29 — "don't sell at the TP, trail" vs today's exit, EXH + HT, on TODAY's filters (research only).
PRIOR (not repeated): TP_RUNNER 11-24 (DL 636), surge split (638), EXH floors (647), Route B (637). NEW: the fills since + the filters armed since
(EXH no-spot / SSC / BEAR80 / EARLY_SPIKE; HT NEAR_HIGH / BURST / FAILED_SPIKE / funding exemption off), whole-sleeve DCR / max DD.
RULE: a fill that reaches its TP takes no TP; from the next 1m bar the stop = the tighter of k × 15m ATR14 % (at the touch) from the best price so far
and the floor (EXH floor none → its own stop); gap books the open; 24 h from the touch; taker + 0.10 slip + funding. Fills that never touch the TP
are identical. Slots / one position per coin after a longer hold are not re-simulated. argv: orders export, ht65.pkl"""
import importlib, os, sys, glob, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; sys.dont_write_bytecode = True
EXPORT, HT65 = sys.argv[1], sys.argv[2]; sys.argv = sys.argv[:1] + [EXPORT]
DV = importlib.import_module("TP_RUNNER_DIVE_2026-11-24"); SA = importlib.import_module("EXH_SPIKE_AGE_2026-11-26")
T, C, DP = DV.T, DV.C, DV.DP; MIN, HR, DAY = 60_000, 3_600_000, 86_400_000; SZ = 0.61
SP = {"E": {"4x none": (4, None), "5x none": (5, None), "4x F5": (4, 5.), "4x F6": (4, 6.)},
      "H": {"4x F5": (4, 5.), "4x F4": (4, 4.), "4x none": (4, -4.), "3x F5": (3, 5.)}}
NOW = int(pd.Timestamp.utcnow().value // 10**6)


def live(pair, t0, t1):
    """fapi 1m for recent paths (the day cache may hold partial days) — cached per call only."""
    import json, time, urllib.request
    out = []; t = t0
    while t < min(t1, NOW):
        x = json.load(urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol={pair}&interval=1m&startTime={t}&endTime={min(t1, NOW) - 1}&limit=1000", timeout=20))
        if not x: break
        out += [[int(q[0])] + [float(v) for v in q[1:5]] for q in x]; t = int(x[-1][0]) + MIN; time.sleep(0.3)
    return out


def runner(sl, pair, tt, E, tp, atr, own_sl, real):
    d = -1 if sl == "E" else 1; o = {}; m0 = tt // MIN * MIN
    if real:
        b = [q for q in live(pair, m0 - 5 * HR, m0 + DAY + 2 * MIN)]
        import scout_tp_runner_636 as S
        atr = S.atr15_pct(b, tt); a = np.array([q for q in b if q[0] >= m0 + MIN and q[0] < m0 + MIN + DAY])
        if not len(a) or atr is None: return None
        p = dict(zip("ohlc", a[:, 1:5].T)); full = a[-1, 0] >= m0 + DAY
        fs = __import__("json").load(__import__("urllib.request").request.urlopen(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={pair}&startTime={tt}&endTime={m0 + DAY + MIN}&limit=1000", timeout=20))
        ft = np.array([int(x["fundingTime"]) for x in fs], "int64"); fr = np.array([float(x["fundingRate"]) for x in fs])
    else:
        p = DP.path(pair, tt); full = True
        if p is None or not np.isfinite(atr): return None
        ft, fr = C.funding(pair)
    for nm, (k, f) in SP[sl].items():
        if sl == "E":
            lv = E * (1 + own_sl / 100) if f is None else min(E * (100 - f - .05) / 100.05, E * (1 + own_sl / 100))
            if f is not None and lv <= tp: o[nm], o[nm + "_x"], o[nm + "_w"] = 0., tt, "tp<floor"; continue
        else: lv = E * (100 + f + .05) / 99.95
        px, i, why = DV.trail_ix(p, tp, d, k * atr, lv)
        if why == "time" and not full: why = "open"
        px2 = px * (1 - d * .10 / 100); x = tt + (i + 1) * MIN; m = (ft > tt) & (ft <= x); fu = float((-d * fr[m] * 100 * px2 / E).sum()) if len(ft) else 0.
        o[nm] = d * (px2 - tp) / E * 100 - 0.03 + fu; o[nm + "_x"] = x; o[nm + "_w"] = why; o[nm + "_f"] = fu
    return o


def perf(net, xt, d0, d1):
    ds = np.arange(d0, d1 + 1); r = pd.Series(np.asarray(net) * SZ / 100).groupby(np.asarray(xt, "int64") // DAY).sum().reindex(ds, fill_value=0.); e = np.r_[1, (1 + r).cumprod()]
    return (e[-1] ** (1 / len(ds)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100


def table(sl, F, lbl, span=None, rng=np.random.default_rng(1129)):
    d0, d1 = span or (int(min(F.xm.min(), F.xm.max()) // DAY), int(F.xm.max() // DAY) + 1)
    hit = F.hit.values; print(f"\n### {lbl}: {len(F)} fills · TP hits {hit.sum()} · priced {F['priced'].sum()}")
    def line(nm, n, xt):
        a, b, w = perf(n, xt, d0, d1); return f"{nm:9s} {len(n)} · {(n > 0).mean():.0%} · avg {n.mean():+.2f} · sum {n.sum():+.1f} · DCR {a:+.2f} · DD {b:.1f} · worst day {w:.1f}"
    print("  ", line("TODAY", F.net.values, F.xm.values))
    for nm in SP[sl]:
        dl = F[nm].fillna(0).values; n = F.net.values + dl; xt = np.where(F[nm].notna(), F[nm + "_x"], F.xm).astype("int64"); h = F.loc[F["priced"], nm].values
        if not len(h): continue
        day = (F.loc[F["priced"], "xm"] // DAY).values; g = pd.Series(h).groupby(day).sum(); bs = [g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))).sum() for _ in range(2000)]
        s = np.sort(h)[::-1]; w = F.loc[F["priced"], nm + "_w"].value_counts().to_dict()
        print("  ", line(nm, n, xt), f"| per hit {h.mean():+.2f} med {np.median(h):+.2f} better {(h > 0).mean():.0%} P>0 {np.mean(np.array(bs) > 0):.2f} w/o best3 {s[3:].mean() if len(s) > 3 else np.nan:+.2f} best {s[0]:+.1f} {w}",
              "halves+ %d/%d" % ((F[F["priced"]].groupby("half")[nm].mean() > 0).sum(), F[F["priced"]].half.nunique()), F[F["priced"]].groupby("half")[nm].mean().round(2).to_dict() if lbl.startswith("BT") else "")


def half(ms): t = pd.to_datetime(ms, unit="ms"); return f"{t.year}-H{1 if t.month <= 6 else 2}"


def price(sl, F, real):
    rows = F.to_dict("records")
    def go(r):
        if not r["hit"]: return None
        try: return runner(sl, r["pair"], int(r["tt"]), r["E"], r["tp"], r.get("atr", np.nan), r.get("sl", np.nan), real)
        except Exception as e: print("ERR", r["pair"], repr(e)[:100]); return None
    res = [go(r) for r in rows]
    for nm in SP[sl]:
        for s in ("", "_x", "_w", "_f"): F[nm + s] = [(q or {}).get(nm + s, None) for q in res]
        F[nm] = pd.to_numeric(F[nm]); F[nm + "_f"] = pd.to_numeric(F[nm + "_f"])
    F["priced"] = [q is not None for q in res]; F["half"] = F.xm.map(half); return F


def main():
    # ── real fills
    o = pd.read_csv(EXPORT, low_memory=False); o["op"] = o.opened_at.astype(str).str[:16]
    P = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "before_after_1129.csv")); P = P[P.blk.isna()]
    K = P[P.s == "EXHAUSTION_SHORT"].merge(o[["pair", "op", "entry_price", "exit_price", "close_reason", "entry_exh_atr_pct", "entry_exh_sl_pct", "entry_exh_tp_pct"]], on=["pair", "op"])
    assert len(K) == 22, len(K)
    K["xm"] = pd.to_datetime(K.cl, format="mixed").astype("datetime64[ns]").astype("int64") // 10**6; K["E"] = K.entry_price
    old = K.op < "2026-11-21T21:09"; Kr = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "exh_batch_repriced.csv")); Kr["op"] = pd.to_datetime(Kr["T"], unit="ms").dt.strftime("%Y-%m-%dT%H:%M"); kk = dict(zip(Kr.pair + Kr.op, Kr.kind))
    print("entry_exh_tp/sl/atr stamps", K[["pair", "entry_exh_tp_pct", "entry_exh_sl_pct", "entry_exh_atr_pct"]].round(2).to_string())
    K["hit"] = [(kk[p + a] == "TP") if ol else str(c).startswith(("FRENZY_TP", "TP")) for p, a, ol, c in zip(K.pair, K.op, old, K.close_reason)]
    K["sl"] = np.minimum(1.5 * K.entry_exh_atr_pct, 6); K["tp"] = np.where(old, K.E * (1 - np.minimum(20 * K.entry_exh_atr_pct, 7) / 100), K.exit_price); K["tt"] = np.where(old, K.xm - MIN, K.xm)
    K = price("E", K, True); sp = (int(pd.Timestamp("2026-11-18").value // 10**6 // DAY), int(pd.Timestamp("2026-11-29").value // 10**6 // DAY))
    table("E", K, "EXH real = current batch 11-18 → 11-29 (no older master)", sp)
    K.to_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_exh_1129.csv"), index=False)
    t = pd.read_pickle(HT65); H = t[~t.FS & ~t.NH & ~t.BU].copy(); assert len(H) == 25, len(H)
    o2 = pd.concat([pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("opened_at", "pair", "entry_strategy", "entry_price", "exit_price", "closed_at", "status", "pnl_percentage", "close_reason")) for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv"))) + [EXPORT]])
    o2 = o2[(o2.entry_strategy == "FRENZY_WILLY_HT") & (o2.status == "CLOSED")]; o2["op"] = o2.opened_at.astype(str).str[:16]; o2 = o2.drop_duplicates(["op", "pair"], keep="last")
    H = H.merge(o2[["op", "pair", "entry_price", "exit_price", "closed_at", "pnl_percentage"]], left_on=["opened", "pair"], right_on=["op", "pair"]); assert len(H) == 25
    H["E"] = H.entry_price; tk, mk = C.TAKER, C.MAKER; cur = H.opened >= "2026-11-21T21:09"
    cm = pd.to_datetime(H.closed_at, format="mixed").astype("datetime64[ns]").astype("int64") // 10**6
    H["xm"] = np.where(cur, cm, H.xt); H["tt"] = np.where(cur, cm, H.xt); H["hit"] = H.why == "TP"; H["net"] = np.where(cur, H.pnl_percentage, H.net)
    H["tp"] = np.where(cur, H.exit_price, H.E * (106 + tk) / (100 - mk)); H = price("H", H, True)
    B = H[H.era == "B28"].copy(); M = H[H.era != "B28"].copy()
    table("H", M, "HT master (B25 + B26) 10-23 → 11-18", (int(pd.Timestamp("2026-10-23").value // 10**6 // DAY), sp[0] - 1)); table("H", B, "HT current batch 11-18 → 11-29", sp); table("H", H.copy(), "HT real all", (int(pd.Timestamp("2026-10-23").value // 10**6 // DAY), sp[1]))
    H.to_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_ht_1129.csv"), index=False)
    # ── backtest
    D = pd.read_csv(os.path.join(R, "reports", "HT_BLOCKERS_AUDIT_2026-11-27.csv")); D = D[D.net.notna() & (D.vs_vwap > 0) & ~D.NH.astype(bool) & ~D.BU.astype(bool)].sort_values("te"); last, keep = {}, []
    for i, p, te, xt in zip(D.index, D.pair, D.te, D.xt):
        if not (p in last and te < last[p]): last[p] = xt; keep.append(i)
    D = D.loc[keep].copy(); D["xm"] = D.xt; D["tt"] = D.xt; D["hit"] = D.why == "TP"; D["tp"] = D.E * (106 + tk) / (100 - mk)
    Db, _ = SA.load_bt(); X = pd.read_pickle(os.path.join(R, "reports", "TP_GRID_2026-11-20_EXH_data", "rows_FRENZY.pkl"))[["pair", "entry_ms", "atrp"]]; Db = Db.merge(X.drop_duplicates(["pair", "entry_ms"]), on=["pair", "entry_ms"])
    Bq = pd.read_csv(os.path.join(R, "reports", "EXH_BREADTH_2026-11-25_trades.csv"), usecols=["pair", "entry_ms", "bear"]); Db = Db.merge(Bq, on=["pair", "entry_ms"], how="left"); Db = Db[Db.entry_ms >= Bq.entry_ms.min()].reset_index(drop=True)
    blk = ((Db.bear > 80) | (Db.hrs < 0.5)).to_numpy(); E = Db[SA.EV.one_pos(Db.pair.values, Db.entry_ms.values, Db.xm.values, ~blk)].reset_index(drop=True)
    E["hit"] = E.k == 0; E["tt"] = E.xm; print("EXH k counts", E.k.value_counts().to_dict(), "net by k", E.groupby("k").net.mean().round(2).to_dict())
    need = set()
    for F, ent in ((D, "te"), (E, "entry_ms")):
        for r in F[F.hit].to_dict("records"):
            for ds in C.days_of(int(r["tt"]) - 5 * HR, int(r["tt"]) + DAY + MIN): need.add((r["pair"], ds))
            for ds in C.days_of(int(r[ent]), int(r[ent]) + MIN): need.add((r["pair"], ds))
    miss = [q for q in need if not os.path.exists(os.path.join(C.K1, q[0], q[1] + ".npz"))]; print("days needed", len(need), "to fetch", len(miss), flush=True)
    with ThreadPoolExecutor(12) as ex: list(ex.map(lambda q: C.fetch_kday(*q), miss))
    fm = {}
    for F in (D, E):
        for r in F[F.hit].to_dict("records"):
            for q in (0, DAY): fm.setdefault(r["pair"], set()).add(pd.Timestamp(int(r["tt"]) + q, unit="ms").strftime("%Y-%m"))
    def ff(q):
        try: C.fetch_funding(q[0], sorted(q[1]))
        except SystemExit: pass
    with ThreadPoolExecutor(6) as ex: list(ex.map(ff, fm.items()))
    C._FC.clear(); C._KC.clear(); bad = 0; Es, atr = [], []
    for r in E.to_dict("records"):
        if not r["hit"]: Es.append(np.nan); atr.append(np.nan); continue
        a = C.k1m(r["pair"], int(r["entry_ms"]), int(r["entry_ms"]) + MIN); e = float(a["o"][0]) if a is not None and len(a["t"]) else np.nan
        Es.append(e); atr.append(T.atr15_pct(r["pair"], int(r["tt"]) // MIN * MIN))
    E["E"] = Es; E["atr"] = atr; E["sl"] = np.minimum(1.5 * E.atrp, 6); E["tp"] = E.E * (1 - np.minimum(20 * E.atrp, 7) / 100)
    # touch parity: the xm bar or a neighbour must trade through tp
    ok = []
    for r in E.to_dict("records"):
        if not r["hit"] or not np.isfinite(r["E"]): ok.append(np.nan); continue
        a = C.k1m(r["pair"], int(r["tt"]) // MIN * MIN - 2 * MIN, int(r["tt"]) // MIN * MIN + 2 * MIN); hit = a is not None and len(a["t"]) and a["l"].min() <= r["tp"] * 1.0005
        ok.append(bool(hit))
    print("EXH touch parity", pd.Series(ok).value_counts(dropna=False).to_dict())
    # align touch to the first bar through tp within ±2 min
    D["atr"] = [T.atr15_pct(p, int(x) // MIN * MIN) if h else np.nan for p, x, h in zip(D.pair, D.tt, D.hit)]
    E.loc[pd.Series(ok).eq(False).values, "atr"] = np.nan
    E = price("E", E, False); table("E", E, "BT EXH 2-year, today's filters"); D = price("H", D, False); table("H", D, "BT HT 2-year, today's filters")
    for lbl, F, sl in (("EXH", E, "E"), ("HT", D, "H")):
        for nm, c in (("DESIGN", F.xm < int(pd.Timestamp("2025-07-01").value // 10**6)), ("HOLDOUT", F.xm >= int(pd.Timestamp("2025-07-01").value // 10**6))): table(sl, F[c].copy(), f"{lbl} {nm}")
    E.to_pickle(sys.argv[2] if False else os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_bt_exh_1129.pkl")); D.to_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_bt_ht_1129.pkl"))


main()
