#!/usr/bin/env python3
"""ENCORE_OOS 2026-12-01 — see reports/ENCORE_OOS_2026-12-01_PREREG.md (research only). argv: scratch folder (writes enc_*.pkl)"""
import importlib, json, os, pickle, sys, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; W = sys.argv[1]; WHICH = sys.argv[2].split(",") if len(sys.argv) > 2 else ("DEV", "OOS"); sys.argv = [sys.argv[0], os.path.join(W, "htmoon.pkl")]
TE = importlib.import_module("HT_TREND_EXIT_2026-11-30"); HM, C = TE.HM, TE.C; MIN, HR, DAY = TE.MIN, TE.HR, TE.DAY
from services.frenzy import pre_vol15_vs60, cloc15
from services.watch_filters import ht_burst_state
TE.T = {k: TE.T[k] for k in ("trail20%", "5xATR1h", "3xATR1h", "trail30%")}; TE.TRG = ["UP10"]; BAR, PRE = 300_000, 2 * DAY
SRC = {"DEV": ["POST_FRENZY_SHORT_V2_data/episodes.pkl"], "OOS": ["LONG_LEADS_DEEP_data/episodes22.pkl", "UNIFIED_LONG_data/episodesNR.pkl", "EXHAUSTION_EXPAND_data/episodesD.pkl", "SPOT_SHARE_DEEP_data/episodesC.pkl", "LEAD1_VWAP_SHORT_data/episodes2024.pkl"]}


def supply():
    s = {}
    for f in ("cache_vol_mcap/bapi_supply.json", "FRENZY_FLATBASE_SHORT_2026-10-22_data/winloss_supply.json"):
        for p, v in json.load(open(os.path.join(R, "reports", f))).items():
            if isinstance(v, dict) and v.get("cs") and p not in s: s[p] = float(v["cs"]) * float(v.get("mult") or 1)
    return s


SUP = supply()


def sig(e):
    """entry A of oos_real_willy_recon.walk_pair on one rebuilt episode"""
    on, n = int(e["on_i"]), len(e["t"]); t, o, h, c, vw, v24, fl = e["t"], e["o"], e["h"], e["c"], e["vwap"], e["vol24"].astype(float), e["flag"]; ok = np.nonzero(fl & e["seen"])[0]; ok = ok[ok >= on]
    if not len(ok): return None
    s0 = int(ok[0]); late = s0 - on; nm = late > 3
    if nm and (np.any(c[on:s0] < o[on:s0]) or s0 > on + 12): return None
    jm, j = (on if nm else s0) + 12, None
    for q in range(s0, min(n - 1, jm) + 1):
        if not fl[q]: return None
        if c[q] < o[q]: j = q; break
    if j is None or (nm and not v24[j] >= 20e6) or j + 1 >= n or not np.isfinite(o[j + 1]) or abs(o[j + 1] / c[j] - 1) > .01: return None
    cs = SUP.get(e["pair"]); return dict(pair=e["pair"], te=int(t[j]) + BAR, H=float(np.nanmax(h[on:j + 1])), vs_vwap=(c[j] / vw[j] - 1) * 100 if vw[j] > 0 else np.nan, R=v24[j] / (cs * c[j]) if cs else np.nan)


def days(p, a, b): return [q for q in ((p, d) for d in C.days_of(a, b)) if not os.path.exists(os.path.join(C.K1, *q) + ".npz")]


def fetch(S, a, b):
    need = {q for r in S.itertuples() for q in days(r.pair, r.te + a, r.te + b)}; print("fetch", len(need), flush=True)
    with ThreadPoolExecutor(16) as x: list(x.map(lambda q: C.fetch_kday(*q), need))
    C._KC.clear()


def main(which=("DEV", "OOS")):
    for nm, fs in ((k, SRC["DEV" if k == "DEVW" else k]) for k in which):
        S = pd.DataFrame([x for f in fs for x in map(sig, pickle.load(open(os.path.join(R, "reports", f), "rb"))) if x]).drop_duplicates(["pair", "te"]).sort_values("te").reset_index(drop=True)
        if nm == "DEVW": S = S[S.R < 1]                                            # Addendum 3: WILLY coins
        if nm == "DEV": S = S[~(S.R < 1) | (S.R.isna())]                          # reference column: P1 / P2 only
        print(nm, "signals", len(S), flush=True); fetch(S, -6 * HR, 25 * HR); ok = []
        for r in S.itertuples():                                                   # +6 touch before −4 and the +10 trigger first; paths of the others are never read
            a = C.k1m(r.pair, r.te - 6 * HR, r.te + 25 * HR)
            if a is None or not len(a["t"]): ok.append((0, np.nan, None, None)); continue
            g = C.grid(a, r.te - 6 * HR, r.te + 25 * HR); i = int(np.searchsorted(g["t"], r.te))
            if i >= len(g["t"]) or not g["present"][i]: ok.append((0, np.nan, None, None)); continue
            E = float(g["o"][i]) * 1.001; z = {k: g[k][i:] for k in "tohlc"}; z["fund"] = np.zeros(len(z["t"])); w, j, _ = HM.base(z, E, 24, 6.0)
            rows = [[int(t), o, h, l, c, v] for t, o, h, l, c, v in zip(a["t"], a["o"], a["h"], a["l"], a["c"], a["v"]) if r.te - 80 * MIN <= t < r.te]
            ok.append((1, E, w, ht_burst_state(pre_vol15_vs60(rows, r.te), cloc15(rows, r.te)) == "zone"))
        S["cov"], S["E"], S["w"], S["BU"] = zip(*ok); S["NH"] = (1 - S.E / 1.001 / S.H) * 100 < 1.4; S["kept"] = (S.vs_vwap > 0) & ~S.NH & ~S.BU.fillna(False).astype(bool); S.to_pickle(os.path.join(W, f"enc_{nm}_S.pkl"))
        print(nm, "covered", S["cov"].mean().round(3), S.w.value_counts().to_dict(), flush=True); Z = S[S.w == "TP"]; fetch(Z, -PRE, 10 * DAY); fm = {}
        for r in Z.itertuples(): fm.setdefault(r.pair, set()).update(pd.Timestamp(x, unit="ms").strftime("%Y-%m") for x in (r.te, r.te + 7 * DAY))
        with ThreadPoolExecutor(8) as x: list(x.map(lambda q: C.fetch_funding(*q), fm.items()))
        C._FC.clear(); C._KC.clear(); RB = []
        for r in Z.to_dict("records"):
            p, te, E = r["pair"], int(r["te"]), r["E"]; a = C.k1m(p, te - PRE, te + 10 * DAY); gg = C.grid(a, max(te - PRE, int(a["t"][0])), min(te + 10 * DAY, int(a["t"][-1]) + MIN)); ft, fr = C.funding(p)
            x, b = TE.one(dict(src=nm, pair=p, te=te, ref=np.nan, era="", kept=r["kept"], R=r["R"], E=E), {k: gg[k] for k in ("t", "o", "h", "l", "c", "qv")}, ft, fr, te, E)
            cq = np.r_[0, np.cumsum(gg["qv"].astype(float))]
            for q in b: i = int(np.searchsorted(gg["t"], q["ent_t"])); q["usd24"] = float(cq[i] - cq[max(i - 1440, 0)]); q["fund_ok"] = bool(len(ft) and ((ft >= te) & (ft < te + 2 * DAY)).any())
            RB += [q for q in b if q["trg"] in ("UP10", "RANDOM")]
        B = pd.DataFrame(RB); B.to_pickle(os.path.join(W, f"enc_{nm}_B.pkl")); print(nm, "re-buys", (B.trg == "UP10").sum(), flush=True)


if __name__ == "__main__": main(WHICH)
