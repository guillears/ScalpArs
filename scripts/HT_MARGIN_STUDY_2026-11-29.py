#!/usr/bin/env python3
"""HT_MARGIN_STUDY_2026-11-29 — operator: TAG got in 0.02 % above the spike VWAP (FAILED_SPIKE refuses <= 0) and after a 0.98 % worse price
(cap 1.0 %). Add a safety margin? Before -> after on master (per batch) + current batch + 2-year rebuild. Research only.
Outcome = today's HT exit (+6 net / -4 / 24 h) re-walked on 1m from each fill's OWN booked entry price (drift is in it); the rebuild has no drift.
Today's filters = FAILED_SPIKE by stamp · NEAR_HIGH by stamp (else spike-high stamp and the DECISION price
= entry_price / (1 + entry_slippage_pct) — the engine judges that, not the fill: KGEN 11-11 is kept) · BURST rebuilt. The cap is read at both engine stages:
order (best ask vs decision = the drift stamp) and scan (decision vs the 5m close) — the worse of the two."""
import glob, importlib, importlib.util, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R]; sys.dont_write_bytecode = True
FA = importlib.import_module("FAILED_SPIKE_AUDIT_2026-11-29"); C, AU, MIN, HR, DAY = FA.C, FA.AU, FA.MIN, FA.HR, FA.DAY
rng = np.random.default_rng(1129); SZ = 0.61
o = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv")))], ignore_index=True)
o = o[(o.entry_strategy == "FRENZY_WILLY_HT") & (o.status == "CLOSED")]
G = o.groupby(["opened_at", "pair"], as_index=False).last()
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); m = m[m.entry_strategy == "FRENZY_WILLY_HT"]
mk = {(str(a)[:19], p): (e, bool(k)) for a, p, e, k in zip(m.opened_at, m.pair, m.era, m.stack_keep)}
def scan_move(r, dp):
    v = pd.to_numeric(r.get("entry_frenzy_vwap"), errors="coerce"); return (dp / (v * (1 + float(r["entry_frenzy_vs_vwap_pct"]) / 100)) - 1) * 100 if v == v else np.nan
rows = []
for r in G.to_dict("records"):
    te = int(pd.Timestamp(r["opened_at"]).value // 10**6) // MIN * MIN; p = r["pair"]; E = float(r["entry_price"])
    q = mk.get((str(r["opened_at"])[:19], p)); H = pd.to_numeric(r.get("entry_frenzy_willy_spike_high"), errors="coerce")
    b = AU.one(dict(pair=p, te=te, H=H)) or {}
    a = C.k1m(p, te - 6 * HR, te + DAY + MIN); g = C.grid(a, te - 6 * HR, te + DAY + MIN); i0 = int(np.searchsorted(g["t"], te)); end = min(i0 + 1440, len(g["t"]))
    ft, fr = C.funding(p); F = C.fund_cum(g["t"], g["o"], E, 1, ft, fr, te); tp, sl = AU.ht_px(E, 6.0, 4.0)
    w = C.walk(g, i0, end, E, 1, tp, sl, F, 0.10, C.TAKER, "price", 4.0)
    d = pd.to_numeric(r.get("entry_frenzy_willy_dip_pct"), errors="coerce"); sp = pd.to_numeric(r.get("entry_slippage_pct"), errors="coerce"); DP = E / (1 + sp / 100) if sp == sp else E
    d = d if d == d else ((H - DP) / H * 100 if H == H else b.get("dip"))
    rows.append(dict(opened=r["opened_at"][:16], pair=p, te=te, era=q[0] if q else "B28", sk=q[1] if q else None, vs=float(r["entry_frenzy_vs_vwap_pct"]), drift=np.nanmax([pd.to_numeric(r.get("entry_book_drift_pct"), errors="coerce"), scan_move(r, DP)]), dec_vs=(DP / float(r["entry_frenzy_vwap"]) - 1) * 100 if pd.notna(r.get("entry_frenzy_vwap")) else np.nan,
                     dip=d, burst=b.get("burst"), net=w["net"], why=w["why"], xt=int(g["t"][w["j"]]), booked=r["pnl_percentage"], net_open=b.get("net")))
F = pd.DataFrame(rows).sort_values("te").reset_index(drop=True); F["day"] = pd.to_datetime(F.te, unit="ms").dt.strftime("%Y-%m-%d")
F["FS"] = F.vs <= 0; F["NH"] = F.dip < 1.4; F["BU"] = F.burst == "zone"
T = F[~F.FS & ~F.NH & ~F.BU].copy()
D = pd.read_csv(os.path.join(R, "reports", "HT_BLOCKERS_AUDIT_2026-11-27.csv")); D = D[D.net.notna()].rename(columns={"vs_vwap": "vs"}); D["day"] = pd.to_datetime(D.te, unit="ms").dt.strftime("%Y-%m-%d")
DT = D[(D.vs > 0) & ~D.NH.astype(bool) & ~D.BU.astype(bool)].sort_values("te")
L = []
def P(*x): s_ = " ".join(map(str, x)); print(s_); L.append(s_)
def s(g): return f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f} · Σ {g.net.sum():+.1f}" if len(g) else "0"
def opc(d):
    last, k = {}, []
    for i, p, te, xt in zip(d.index, d.pair, d.te, d.xt):
        if not (p in last and te < last[p]): last[p] = xt; k.append(i)
    return d.loc[k]
SPAN = {"B25": ("2026-10-23", "2026-11-11"), "B26": ("2026-11-11", "2026-11-14"), "B27": ("2026-11-15", "2026-11-18"), "B28": ("2026-11-18", "2026-11-29"), "master": ("2026-10-23", "2026-11-18"), "real": ("2026-10-23", "2026-11-29")}
def dcr(g, sp):
    ds = pd.date_range(*sp); r = (g.net * SZ / 100).groupby(pd.to_datetime(g.xt, unit="ms").dt.floor("D")).sum().reindex(ds, fill_value=0.0); eq = (1 + r).cumprod(); eq0 = np.r_[1, eq.values]
    return (eq.iloc[-1] ** (1 / len(ds)) - 1) * 100, float((eq0 / np.maximum.accumulate(eq0) - 1).min() * 100)
def row(g, sp): a, b = dcr(g, sp); return f"{s(g)} · DCR {a:+.2f} · DD {b:+.1f}"
P("HT fills", len(F), "| FS pass", (~F.FS).sum(), "| all three pass", s(T), T.era.value_counts().to_dict(), "| coverage vs", F.vs.notna().sum(), "drift", F.drift.notna().sum(), "burst", F.burst.value_counts(dropna=False).to_dict())
P("walk vs booked (the 3 fills on today's exit, opened 11-29):", T[T.opened >= "2026-11-29"][["pair", "net", "booked", "net_open", "why"]].to_string())
P(T[["opened", "pair", "era", "vs", "drift", "dip", "net", "why", "booked", "net_open"]].to_string())
P("stack_keep fills (DL 527 state, before NH / BURST):", s(F[F.sk == True]), "| fills in FS zone", s(F[F.FS]))
for name, col, cuts, sgn in (("FAILED_SPIKE margin", "vs", [0, .02, .021, .03, .04, .05, .1, .2, .3, .5, 1.0], 1), ("price cap", "drift", [1.0, .98, .95, .9, .8, .7, .6, .5, .4, .3], -1)):
    P(f"\n## {name}")
    for c in cuts:
        def cut(d): return d[d[col] > c] if sgn > 0 else d[~(d[col] > c)]
        K = cut(T); X = T.drop(K.index); P(f"cut {c}: killed {s(X)} | by batch " + " ; ".join(f"{e} {s(X[X.era == e])}" for e in SPAN if e in set(X.era)))
        M, Cc = T[T.era != "B28"], T[T.era == "B28"]
        P("    master", row(M, SPAN["master"]), "->", row(cut(M), SPAN["master"]), "| B28", row(Cc, SPAN["B28"]), "->", row(cut(Cc), SPAN["B28"]), "| real", row(T, SPAN["real"]), "->", row(K, SPAN["real"]))
        for e in ("B25", "B26", "B27"):
            if e in set(X.era): P("      ", e, row(T[T.era == e], SPAN[e]), "->", row(K[K.era == e], SPAN[e]))
        if len(K): P("    LOO after", f"{min((K.net.sum() - z) / (len(K) - 1) for z in K.net):+.2f}..{max((K.net.sum() - z) / (len(K) - 1) for z in K.net):+.2f}", "before", f"{min((T.net.sum() - z) / (len(T) - 1) for z in T.net):+.2f}..{max((T.net.sum() - z) / (len(T) - 1) for z in T.net):+.2f}", "| all HT fills any filter killed", s(F[~F.FS].drop(cut(F[~F.FS]).index)))
        if col == "vs":
            y = opc(cut(DT)); z = DT[(DT.vs <= c)]; sp = (pd.to_datetime(DT.te.min(), unit="ms").floor("D"), pd.to_datetime(DT.xt.max(), unit="ms").floor("D")); P("    rebuild killed", s(z), f"days {z.day.nunique()} |", row(opc(DT), sp), "->", row(y, sp))
P("\n## dose (kept by all three): vs bands, real then rebuild; drift bands")
for a, b in ((0, .05), (.05, .25), (.25, .5), (.5, 1), (1, 2), (2, 5), (5, 99)): P(f"vs {a}..{b}", "real", s(T[(T.vs > a) & (T.vs <= b)]), "| FS pass only", s(F[(F.vs > a) & (F.vs <= b)]), "| rebuild", s(DT[(DT.vs > a) & (DT.vs <= b)]))
for a, b in ((-9, 0), (0, .15), (.15, .3), (.3, .5), (.5, .7), (.7, 1.01)): P(f"drift {a}..{b}", "three-pass", s(T[(T.drift > a) & (T.drift <= b)]), "| all 65", s(F[(F.drift > a) & (F.drift <= b)]), "| FS pass", s(F[~F.FS & (F.drift > a) & (F.drift <= b)]))
P("drift corr with net (all / FS pass / three):", *[round(x.drift.rank().corr(x.net.rank()), 3) for x in (F, F[~F.FS], T)])
for lab, sub in (("three-pass", T), ("FS pass", F[~F.FS]), ("all", F)):
    for c in (.5, .6, .7):
        f = (sub.drift > c).values; v = sub.net.values
        if f.sum() >= 2: P(f"luck (shuffle, one-sided) {lab} drift > {c}: {s(sub[f])} vs {s(sub[~f])} p", round((1 + sum(v[rng.permutation(len(v))[:f.sum()]].mean() <= v[f].mean() for _ in range(10000))) / 10001, 3))
ab = pd.read_csv(os.path.join(R, "reports", "DISLOC_DIRECTION_STUDY_2026-11-28.csv")); ab = ab[(ab.direction == "DEARER") & ab.pct.notna()]; P("refused above the 1 % cap (prior study):", ab[["t", "pair", "sleeve", "move_pct", "pct"]].to_string())
P("decision price at or below the spike VWAP although the 5m close was above it:", T[T.dec_vs <= 0][["pair", "era", "vs", "dec_vs", "net"]].to_string())
open(os.path.join(R, "reports", "HT_MARGIN_STUDY_2026-11-29_tables.txt"), "w").write("\n".join(L) + "\n")
