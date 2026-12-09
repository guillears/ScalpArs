#!/usr/bin/env python3
"""ENCORE_CRASH 2026-12-09 — step 3: walk every ≥ $130M UP10 re-buy of enc_{DEV,OOS}_B.pkl on its 1m path with the ORIGINAL exit code
(scripts/ENCORE_EXIT_2026-12-01.py run(): A5 = 5 × ATR(1h) trail, cvd_div@30 = A5 + the buyers-fade exit from +30 = today's ENCORE exit,
DL 689), the CHURN features of scripts/HT_GOOD_COIN_2026-12-01.py feats() (taker24h, vol24_7d on the 9-day grid of ENCORE_WL feat), and
the MARKET_CRASH state at the entry minute from services/market_crash.state (the live rule; rows as the engine reads them: 1,000 BTC 1h,
60 ETH 1h, 400 BTC 1d incl. the forming bar, dropped by the rule). → enc_walk.pkl. Research only.
Usage: venv/bin/python -I -B scripts/ENCORE_CRASH_2026-12-09_walk.py"""
import importlib, os, pickle, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data")
sys.path[:0] = [os.path.join(R, "scripts"), R]
sys.argv = [sys.argv[0], "DEV,OOS"]; BLD = importlib.import_module("ENCORE_CRASH_2026-12-09_build"); C = BLD.C   # the cache overlay (read-only shared cache)
sys.argv = [sys.argv[0], W, "none"]; EX = importlib.import_module("ENCORE_EXIT_2026-12-01")
import numpy as np, pandas as pd
from services import market_crash as MC
MIN, HR, DAY, CUT = 60_000, 3_600_000, 86_400_000, 130e6
TH = type("TH", (), {MC.FIELDS[k]: v for k, v in MC.DEFAULTS.items()})()


def crash_state(M, now):
    b, e, d = M["b"], M["e"], M["d"]
    ib, ie, idd = (int(np.searchsorted(x[:, 0], now, "right")) for x in (b, e, d))   # rows whose open ≤ now (the forming bar too, as the engine)
    on, rd, why = MC.state(b[max(ib - 1000, 0):ib].tolist(), e[max(ie - 60, 0):ie].tolist(), d[max(idd - 400, 0):idd].tolist(), now, TH)
    return on, rd


def main():
    mp = pickle.load(open(os.path.join(W, "macro.pkl"), "rb")); M = {k[0]: np.array(mp[v], float) for k, v in (("b", "btc_1h"), ("e", "eth_1h"), ("d", "btc_1d"))}
    rows = []
    for nm in ("DEV", "OOS"):
        U = pd.read_pickle(os.path.join(W, f"enc_{nm}_B.pkl")); U = U[(U.trg == "UP10") & (U.usd24 >= CUT)]
        for r in U.to_dict("records"):
            p, te = r["pair"], int(r["te"]); a = C.k1m(p, te - 2 * DAY, te + 10 * DAY); a = C.grid(a, max(te - 2 * DAY, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN))
            G = dict(t=a["t"], o=a["o"], h=a["h"], l=a["l"], c=a["c"], qv=a["qv"], tb=a["tbq"]); q = int(np.searchsorted(G["t"], r["ent_t"])); ft, fr = C.funding(p)
            if q < 1500: continue
            x = EX.run(G, q, ft, fr, None)
            # CHURN features exactly as ENCORE_WL feat → HT_GOOD_COIN feats (grid from te − 9 d, bars before the entry bar)
            b9 = C.k1m(p, te - 9 * DAY, te + 10 * DAY); g9 = C.grid(b9, max(te - 9 * DAY, int(b9["t"][0])), min(te + 10 * DAY, int(b9["t"][-1]) + MIN)); q9 = int(np.searchsorted(g9["t"], r["ent_t"]))
            v, tb = g9["qv"], g9["tbq"]; S = lambda arr, n: arr[max(q9 - n, 0):q9].sum()
            tk = S(tb, 1440) / max(S(v, 1440), 1e-9) if q9 >= 2900 else np.nan; v7 = S(v, 1440) / max(S(v, 10080) / 7, 1e-9) if q9 >= 2900 else np.nan
            on, rd = crash_state(M, int(r["ent_t"]))
            rows.append(dict(nm=nm, pair=p, te=te, ent_t=int(r["ent_t"]), R=r["R"], a5_study=r["5xATR1h"][0], peak=x["peak"], taker24h=tk, vol24_7d=v7,
                             A5=x["A5"][0], A5_h=(x["A5"][1] - q) / 60, FADE=x["cvd_div@30"][0], FADE_h=(x["cvd_div@30"][1] - q) / 60,
                             crash=on, **{"mc_" + k: rd.get(k) for k in ("btc_off24_pct", "eth_off24_pct", "vol_ratio", "c_speed", "c_pressure", "c_bear", "c_panic", "c_broad")}))
        print(nm, "walked", sum(1 for z in rows if z["nm"] == nm), flush=True)
    F = pd.DataFrame(rows); F.to_pickle(os.path.join(W, "enc_walk.pkl"))
    print("parity A5 vs builder's 5xATR1h max |Δ|", round((F.A5 - F.a5_study).abs().max(), 3), "· crash unread", int(F.crash.isna().sum()), "· crash ON", int((F.crash == True).sum()))


if __name__ == "__main__": main()
