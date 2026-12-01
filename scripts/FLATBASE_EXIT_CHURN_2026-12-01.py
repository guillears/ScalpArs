#!/usr/bin/env python3
"""FLATBASE_EXIT_CHURN 2026-12-01 — see reports/FLATBASE_EXIT_CHURN_2026-12-01_PREREG.md (research only; public Binance data). argv: orders export, output pickle"""
import importlib, os, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; C = importlib.import_module("STATE_EXIT_2026-11-21_common"); MIN, HR, DAY = C.MIN, C.HR, C.DAY; TK, MK, SL_ = .05, .02, .10     # + 10 s on the funding floor: a settlement AT the 4 h entry is never paid live (the fill is 8–35 s later)
now = int(time.time() * 1000)


def walk(a, i0, n, E, F, tp, sl):
    """short from bar i0: stop first; TP (resting, 0.05 % through) and stop both count the funding PAID (DL 607 / 653); time at 72 h"""
    h, l, o, c = a["h"][i0:n], a["l"][i0:n], a["o"][i0:n], a["c"][i0:n]; paid = np.maximum(-F[i0:n], 0.); st = E * (1 + (sl - paid) / 100); tpx = E * (1 - (tp + paid) / 100); hs, ht = h >= st, l <= tpx * .9995; ks = np.argmax(hs) if hs.any() else 10 ** 9; kt = np.argmax(ht) if ht.any() else 10 ** 9
    if ks <= kt and ks < 10 ** 9: k, X, fee, w = ks, max(st[ks], o[ks]) * (1 + SL_ / 100), TK, "STOP"
    elif kt < 10 ** 9: k, X, fee, w = kt, tpx[kt], MK, "TP"
    else: k, X, fee, w = len(h) - 1, c[-1] * (1 + SL_ / 100), TK, "TIME"
    return (1 - X / E) * 100 - TK - fee * X / E + F[i0 + k], w


def row(p, te, E=None):
    a = C.k1m(p, te - 8 * DAY, min(te + 72 * HR + MIN, now))
    if a is None or not len(a["t"]): return None
    g = C.grid(a, max(te - 8 * DAY, int(a["t"][0])), min(te + 72 * HR + MIN, int(a["t"][-1]) + MIN)); m0 = te // MIN * MIN + (MIN if E else 0); i = int(np.searchsorted(g["t"], m0))
    if i >= len(g["t"]) or i < 1440: return None
    E = E or float(g["o"][i]) * (1 - SL_ / 100); ft, fr = C.funding(p); F = C.fund_cum(g["t"], g["o"], E, -1, ft, fr, te + 10_000); q = int(np.searchsorted(g["t"], te // MIN * MIN)); v, tb = g["qv"], g["tbq"]; d = v[q - 1440:q].sum(); w7 = v[max(q - 10080, 0):q].sum(); z = dict(pair=p, te=te, taker=tb[q - 1440:q].sum() / max(d, 1), vr=d / max(w7 / 7, 1), full=len(g["t"]) - i >= 4300)
    for k, (t, s) in dict(X5=(5, 10), X8=(8, 15), X8_12=(8, 12), X6=(6, 10)).items(): z[k], z[k + "w"] = walk(g, i, len(g["t"]), E, F, t, s)
    return z if z["full"] or "TIME" not in (z["X5w"], z["X8w"], z["X8_12w"], z["X6w"]) else None      # a path under 72 h is booked only when every cell has exited


def main():
    B = pd.read_csv(os.path.join(R, "reports", "FLATBASE_NOPROGRESS_STOP_2026-11-27_data", "base.csv")); print(B.src.value_counts().to_dict()); B = B[B.src == "BT"]
    O = pd.read_csv(sys.argv[1], low_memory=False); M = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); O = pd.concat([M, O])[["opened_at", "pair", "entry_strategy", "entry_price", "pnl_percentage", "status"]]; O = O[(O.entry_strategy == "FLATBASE_SHORT") & (O.status.astype(str) == "CLOSED")]; O["k"] = O.opened_at.astype(str).str[:19].str.replace(" ", "T"); K = set(zip(*[pd.read_csv(os.path.join(R, "reports", "KEPT_LIST_FLATBASE_2026-11-21.csv"))[c] for c in ("pair", "k")])); O = O.drop_duplicates(["pair", "k"]); O = O[[((p, k) in K and k >= "2026-11-02T13:29") or k >= "2026-11-26" for p, k in zip(O.pair, O.k)]]
    J = [(p, int(t), None) for p, t in zip(B.pair, B.te)] + [(p, int(pd.Timestamp(k).value // 10 ** 6), float(e)) for p, k, e in zip(O.pair, O.k, O.entry_price)]
    need = {(p, d) for p, t, _ in J for d in C.days_of(t - 8 * DAY, min(t + 72 * HR + MIN, now))}; need = [q for q in need if not os.path.exists(os.path.join(C.K1, *q) + ".npz")]; print("fetch", len(need), flush=True)
    with ThreadPoolExecutor(16) as e: list(e.map(lambda q: C.fetch_kday(*q), need))
    C._KC.clear(); fm = {}
    for p, t, _ in J: fm.setdefault(p, set()).update(pd.Timestamp(x, unit="ms").strftime("%Y-%m") for x in (t, t + 72 * HR))
    with ThreadPoolExecutor(6) as e: list(e.map(lambda q: C.fetch_funding(*q), fm.items()))
    C._FC.clear(); X = [(r, e) for (p, t, e) in J if (r := row(p, t, e))]; D = pd.DataFrame([dict(r, real=e is not None) for r, e in X]); D = D.merge(pd.concat([B[["pair", "te", "net"]], pd.DataFrame(dict(pair=O.pair, te=[int(pd.Timestamp(k).value // 10 ** 6) for k in O.k], net=O.pnl_percentage))]), on=["pair", "te"]); D.to_pickle(sys.argv[2]); print("priced", D.groupby("real").size().to_dict(), "parity median", (D.X5 - D.net).abs().groupby(D.real).median().round(3).to_dict(), "outcome agree", ((D.X5 > 0) == (D.net > 0)).groupby(D.real).mean().round(3).to_dict())


if __name__ == "__main__": main()
