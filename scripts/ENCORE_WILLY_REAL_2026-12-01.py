#!/usr/bin/env python3
"""ENCORE_WILLY_REAL 2026-12-01 — every real FRENZY_WILLY fill walked on the ENCORE rule (Addendum 3; public fapi klines). argv: scratch folder"""
import glob, importlib, os, pickle, sys, time
import numpy as np, pandas as pd
W = sys.argv[1]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; sys.argv = [sys.argv[0], W, "x"]; EX = importlib.import_module("ENCORE_EXIT_2026-12-01"); GC = importlib.import_module("HT_GOOD_COIN_2026-12-01"); HM, C, TE = GC.HM, GC.C, GC.TE; MIN, HR, DAY = 60_000, 3_600_000, 86_400_000; now = int(time.time() * 1000)
use = lambda c: c in ("opened_at", "pair", "entry_strategy", "entry_price", "status", "is_probe", "pnl_percentage", "close_reason")
fr = [pd.read_csv(f, low_memory=False, usecols=use) for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv"))) + sorted(glob.glob(os.path.join(R, "reports", "BASELINE*orders*.csv")))]
D = pd.concat(fr); D = D[(D.entry_strategy == "FRENZY_WILLY") & (D.status == "CLOSED")].copy(); D["o"] = pd.to_datetime(D.opened_at.astype(str).str[:19]); D = D.drop_duplicates(["o", "pair"])
P = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); P = P[P.entry_strategy == "FRENZY_WILLY"]; P["o"] = pd.to_datetime(P.opened_at.astype(str).str[:19]); K = {(a, b): c for a, b, c in zip(P.o, P.pair, P.stack_keep)}; E0 = {(a, b): c for a, b, c in zip(P.o, P.pair, P.entry_price)}
miss = [k for k in K if k not in set(zip(D.o, D.pair))]; D = pd.concat([D, pd.DataFrame([dict(o=o, pair=p, entry_price=E0[(o, p)], pnl_percentage=np.nan, close_reason="") for o, p in miss])]); D["keep"] = [K.get((a, b)) for a, b in zip(D.o, D.pair)]; print("real WILLY fills", len(D), "kept", (D.keep == True).sum(), "not in master (later)", D.keep.isna().sum(), flush=True)
cf = os.path.join(W, "encw_real_paths.pkl"); PC = pickle.load(open(cf, "rb")) if os.path.exists(cf) else {}


def kl(p, s, e):
    o = []
    while s < e:
        x = HM.api(f"/fapi/v1/klines?symbol={p}&interval=1m&startTime={s}&endTime={e - 1}&limit=1000")
        if not x: break
        o += [[float(z) for z in k[:11]] for k in x if int(k[6]) < now]; s = int(x[-1][0]) + MIN; time.sleep(.35)
    return np.array(o)


k = HM.api(f"/fapi/v1/klines?symbol=BTCUSDT&interval=1h&startTime={int(D.o.min().value // 10**6) - 3 * DAY}&limit=1500"); btc = (np.array([int(x[0]) + HR for x in k]), np.array([float(x[4]) for x in k])); rows = []
for r in D.sort_values("o").itertuples():
    te = int(r.o.value // 10**6); m0 = te // MIN * MIN
    if (r.pair, te) not in PC:
        try: PC[(r.pair, te)] = kl(r.pair, m0, min(m0 + DAY, now))
        except RuntimeError: PC[(r.pair, te)] = np.empty((0, 11))
    a = PC[(r.pair, te)]
    if len(a) < 30: rows.append(dict(pair=r.pair, te=te, keep=r.keep, st="no path")); continue
    E = float(r.entry_price); g = {x: a[:, i] for x, i in zip("ohlc", (1, 2, 3, 4))}; g["t"] = a[:, 0].astype("int64"); g["fund"] = np.zeros(len(a)); w, j, _ = HM.base(g, E, 24, 6.0); base = dict(pair=r.pair, te=te, keep=r.keep, st=w)
    if w != "TP": rows.append(base); continue
    T = int(g["t"][j]); key = (r.pair, te, "x")
    if key not in PC: PC[key] = kl(r.pair, m0 - 9 * DAY, min(T + 6 * DAY + HR, now))
    a = PC[key]; G = dict(t=a[:, 0].astype("int64"), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], qv=a[:, 7], tb=a[:, 10]); J = int(np.searchsorted(G["t"], T)); q = None
    for b in range(J + 5, min(J + 1440, len(G["t"]) - 2)):
        if (G["t"][b] + MIN) % (5 * MIN) == 0 and G["c"][b] >= E * 1.1: q = b + 1; break
    if q is None: rows.append(dict(base, st="TP no +10")); continue
    u = G["qv"][q - 1440:q].sum(); i0 = int(np.searchsorted(G["t"], m0)); ent = int(G["t"][q]); f = HM.api(f"/fapi/v1/fundingRate?symbol={r.pair}&startTime={te - 2 * DAY}&limit=1000"); ft, fr_ = np.array([int(z["fundingTime"]) for z in f], "int64"), np.array([float(z["fundingRate"]) for z in f])
    for d in C.days_of(ent - 2 * DAY, min(ent + 5 * DAY, now)):
        try: GC.met_day(r.pair, d)
        except Exception: pass
    fe = GC.feats(G, G["tb"], q, te, i0, E, None, ft, fr_, btc, np.nan); z = EX.run(G, q, ft, fr_, GC.met(r.pair, ent - 2 * DAY, ent + 5 * DAY)); rows.append(dict(base, st="REBUY", ent_t=ent, usd24=u, taker24h=fe["taker24h"], vol24_7d=fe["vol24_7d"], zone=fe["taker24h"] <= .503 and fe["vol24_7d"] > 1.613, open=G["t"][-1] < ent + 5 * DAY - HR, peak=z["peak"], T20=z["T20"][0], A5=z["A5"][0], OI=z["oi4h_drop@100"][0]))
    pickle.dump(PC, open(cf, "wb"))
F = pd.DataFrame(rows); F.to_pickle(os.path.join(W, "encw_real.pkl")); print(F.st.value_counts().to_dict()); F["t"] = pd.to_datetime(F.te, unit="ms").astype(str).str[:16]
print(F[F.st == "REBUY"][["t", "pair", "keep", "usd24", "taker24h", "vol24_7d", "zone", "peak", "T20", "A5", "OI", "open"]].round(3).to_string())
