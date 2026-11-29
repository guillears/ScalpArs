#!/usr/bin/env python3
"""HT_TRAIL6_2026-11-29 — trailing exit ARMED AT the +6 touch (operator: "why none of the options has a trailing exit triggered at 6 %?"): no TP order; from the touch the stop trails the best price by a
fixed distance (% of price), a share of the profit, or k × ATR15; the −4 stop stays underneath; 24 h from entry. Prior: fixed 2–15 and 0.5–8 × ATR in TP_RUNNER_DEEP 11-24 (backtest + real 11-18 → 23), re-run on today's filters, full-sleeve. argv: htmoon.pkl"""
import importlib, os, pickle, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; PK = sys.argv[1]; W = os.path.dirname(PK); sys.argv = [sys.argv[0], os.path.join(W, "ht65.pkl")]
HM = importlib.import_module("HT_MOONSHOT_2026-11-29"); C, MIN, HR, DAY = HM.C, HM.MIN, HM.HR, HM.DAY; SZ = .61
SP = {f"fix {x}": ("fix", x) for x in (0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15)}; SP |= {f"give-back {int(x*100)}%": ("gb", x) for x in (.15, .25, .35, .5, .65)}; SP |= {f"{k}xATR": ("atr", k) for k in (.5, 1, 2, 3, 4)}


def run(g, E):
    w, j, n0 = HM.base(g, E, 24, 6.0); D = lambda q: int(g["t"][q] // DAY); o = {"TODAY": (n0, D(j))}
    if w != "TP": return {**o, **{k: o["TODAY"] for k in SP}}
    n = min(len(g["t"]), 1440); atr = HM.atr15(g, j); tp = HM.tpx(E, 6); i = np.arange(j + 1, n)
    for nm, s in SP.items():
        if not len(i) or (s[0] == "atr" and not np.isfinite(atr)): o[nm] = o["TODAY"]; continue
        pk = np.maximum.accumulate(np.r_[tp, g["h"][j + 1:n]])[:-1]
        st = pk * (1 - s[1] / 100) if s[0] == "fix" else E * (1 + (pk / E - 1) * (1 - s[1])) if s[0] == "gb" else pk * (1 - s[1] * atr / 100)
        st = np.maximum(st, HM.npx(E, -4)); k = np.nonzero(g["l"][j + 1:n] <= st)[0]
        if len(k): q = k[0] + j + 1; px = min(st[k[0]], g["o"][q])
        else: q = n - 1; px = g["c"][q]
        o[nm] = (HM.net(E, px * .999, HM.TK) + g["fund"][q], D(q))
    return o


Z = pd.read_pickle(PK); rows = []; D = pd.read_pickle(os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data", "runner_bt_ht_1129.pkl"))
for r in D.to_dict("records"):
    te = int(r["te"]); a = C.k1m(r["pair"], te - 6 * HR, te + DAY + HR); gg = C.grid(a, te - 6 * HR, min(te + DAY + HR, int(a["t"][-1]) + MIN)); ft, fr = C.funding(r["pair"]); rows.append(dict(src="BT", te=te, pair=r["pair"], **run(HM.arr({k: gg[k] for k in "tohlc"}, te, ft, fr, float(r["E"])), float(r["E"]))))
PATH = pickle.load(open(os.path.join(W, "htmoon_paths.pkl"), "rb")); t = pd.read_pickle(os.path.join(W, "ht65.pkl")); t = t[~t.FS & ~t.NH & ~t.BU]
oo = pd.concat([pd.read_csv(os.path.join(R, "exports_archive", f), low_memory=False, usecols=lambda c: c in ("opened_at", "pair", "entry_strategy", "entry_price", "status")) for f in sorted(os.listdir(os.path.join(R, "exports_archive"))) if f.startswith("scalpars_orders_")]); oo = oo[(oo.entry_strategy == "FRENZY_WILLY_HT") & (oo.status == "CLOSED")]; px = {(a, b): c for a, b, c in zip(oo.opened_at.astype(str).str[:16], oo.pair, oo.entry_price)}
for r in t.to_dict("records"): a, ft, fr = PATH[(r["pair"], r["te"])]; E = float(px[(r["opened"], r["pair"])]); rows.append(dict(src="MASTER" if r["era"] != "B28" else "BATCH", te=int(r["te"]), pair=r["pair"], **run(HM.arr(a, int(r["te"]), ft, fr, E), E)))
X = pd.DataFrame(rows); X["half"] = [f"{q.year}-H{1 if q.month <= 6 else 2}" for q in pd.to_datetime(X.te, unit="ms")]; ev = (X.pair == "EVAAUSDT") & (pd.to_datetime(X.te, unit="ms") >= "2026-11-29"); d = lambda s: int(pd.Timestamp(s).value // 10**6 // DAY); rng = np.random.default_rng(2)
SEG = {"MASTER": (X.src == "MASTER", "2026-10-23", "2026-11-17"), "BATCH": (X.src == "BATCH", "2026-11-18", "2026-11-29"), "BATCH exEVAA": ((X.src == "BATCH") & ~ev, "2026-11-18", "2026-11-29"), "BT": (X.src == "BT", "2025-02-13", "2026-11-18")}
print(X.groupby("src").size().to_dict())
for nm in ["TODAY"] + list(SP):
    o = []
    for s, (m, a, b) in SEG.items():
        v = X.loc[m, nm].str[0].astype(float); dd = X.loc[m, nm].str[1]; r = (v * SZ / 100).groupby(dd.values).sum().reindex(np.arange(d(a), d(b) + 1), fill_value=0.); q = np.r_[1, (1 + r).cumprod()]; o.append(f"{s} {(v > 0).mean():.0%} {v.mean():+.2f} {(q[-1] ** (1 / len(r)) - 1) * 100:+.2f} DD {(q / np.maximum.accumulate(q) - 1).min() * 100:.1f}")
    b = X.src == "BT"; dl = (X.loc[b, nm].str[0].astype(float) - X.loc[b, "TODAY"].str[0].astype(float)); g = dl.groupby((X.te[b] // DAY)).sum().values; bs = [rng.choice(g, len(g)).sum() for _ in range(1500)]
    print(f"{nm:14s} | " + " | ".join(o) + f" | btΔ {dl.mean():+.2f} P {np.mean(np.array(bs) > 0):.2f} h+ {int((dl.groupby(X.half[b]).mean() > 0).sum())}/4 wo3 {np.sort(dl)[::-1][3:].sum() / len(dl):+.2f} | EVAA {X.loc[ev, nm].str[0].iloc[0]:+.1f}")
