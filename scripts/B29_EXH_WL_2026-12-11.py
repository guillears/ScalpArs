#!/usr/bin/env python3
"""B29 EXH winners vs losers (operator 12-11: "in exh we keep having losses … there must be something"). Research only, no bot change.

Cohort = every closed EXHAUSTION_SHORT fill 11-18 → 12-11 (EXH has no fill before B28: the master WITH B28 holds the same 58 B28 fills, the
pre-B28 MASTER_POOL_stacked has none), on TODAY's stack:
  · the 58 B28 fills: re-priced / blocked exactly as reports/BATCH28_REVIEW_2026-12-09_data/today_stack.csv (TP 7 re-price, no-spot / SSC,
    BEAR80, EARLY_SPIKE) + DL 694 CROWDED_SHORTS (BTC last settled funding < 0 at entry, btc_funding_2024.pkl — BATCH28_PORTFOLIO semantics)
    → must reproduce the B28 review's 45 · 60 % · +1.44;
  · the 4 fills opened after the 12-09 export (all after the DL 694 deploy; they passed the live gates → kept, booked % = today's exit).
Steps: ① path labels (scripts/path_labels.py; labels read the TRADED close, DL 406 review 2) + decomposition at one size X = 0.5 × 0.24375 × 5
② coverage table (sweep_separators.candidates) ③ 1D sign / median / tercile on the full cohort (WORKED label, reach, booked) with a
shuffled-label family null, + the sweep's cross-era 1D / every-pair 2D screens with a shuffled-label null of the survivor count
④ the strongest "bad zone" cells judged on the locked Pattern-C expectancy bar (day-clustered bootstrap, windows = UTC entry days),
per era, LOO, DCR at one size before → after (B28 span and the whole span).
Output: reports/B29_EXH_WL_2026-12-11.md + reports/B29_EXH_WL_2026-12-11_data/*.csv.
Section 8 (speed test) is written by scripts/B29_EXH_SPEED_2026-12-11.py — re-run it after this script (this one rewrites the report).
Usage: venv/bin/python -I scripts/B29_EXH_WL_2026-12-11.py [--fetch]"""
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), os.path.join(R, "scripts", "best_case"), R]
import path_labels as PL  # noqa: E402
import review_math as RM  # noqa: E402
import sweep_separators as SW  # noqa: E402
import one_size as OS  # noqa: E402

FETCH = "--fetch" in sys.argv
ORD = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-11_13-20-11.csv")
B28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
OUT = os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data"); os.makedirs(OUT, exist_ok=True)
MD = os.path.join(R, "reports", "B29_EXH_WL_2026-12-11.md")
X = 0.5 * 0.24375 * 5
B28_END = "2026-12-09T12:29:00"
SPAN0, SPAN_B28, SPAN_ALL = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-09"), pd.Timestamp("2026-12-11")
ERA_SPLIT = "2026-12-03T00:00:00"          # B28 phases: slide + range (11-18 → 12-02) vs crash + rebound + the new fills (12-03 →)
rng = np.random.default_rng(1211)
L = []                                      # markdown lines
P = lambda *a: L.append(" ".join(str(x) for x in a))

# ───────────────────────── ① cohort
o = pd.read_csv(ORD, low_memory=False)
o = o[(o.entry_strategy == "EXHAUSTION_SHORT") & (o.status == "CLOSED")].copy()
o["opened_at"] = o.opened_at.astype(str).str.replace(" ", "T").str[:19]
o["key"] = o.pair + "|" + o.opened_at
T = pd.read_csv(os.path.join(B28, "today_stack.csv")); T = T[T.s == "EXHAUSTION_SHORT"].copy()
T["key"] = T.pair + "|" + pd.to_datetime(T.op).dt.strftime("%Y-%m-%dT%H:%M:%S")
T = T.set_index("key")
F = pd.read_pickle(os.path.join(B28, "btc_funding_2024.pkl")).sort_values("t")
te = (pd.to_datetime(o.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)   # pandas-unit-proof epoch ms
o["xb_btc_fund"] = np.where(te.values <= F.t.max() + 8 * 3_600_000,
                            F.r.values[np.clip(np.searchsorted(F.t.values, te.values, side="right") - 1, 0, len(F) - 1)], np.nan)
o["xb_btc_fund"] = o.xb_btc_fund.fillna(pd.to_numeric(o.entry_exh_btc_funding, errors="coerce"))
o["new"] = o.opened_at >= B28_END
o["net"] = np.nan; o["blk"] = ""; o["cl"] = pd.to_datetime(o.closed_at.astype(str).str[:19])
for i, r in o.iterrows():
    if r["new"]:
        o.at[i, "net"] = float(r.pnl_percentage)
        continue
    t = T.loc[r.key]
    o.at[i, "net"] = float(t.net); o.at[i, "cl"] = pd.Timestamp(t.cl)
    o.at[i, "blk"] = "" if pd.isna(t.blk) else str(t.blk)
crowd = (o.xb_btc_fund < 0) & (o.blk == "") & ~o["new"]
o.loc[crowd, "blk"] = "CROWDED_SHORTS"
n_missing = int(o.net.isna().sum())
K = o[o.blk == ""].copy().reset_index(drop=True)
kb = K[~K["new"]]
st = lambda x: f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}"
valid = (len(kb) == 45 and abs(kb.net.mean() - 1.44) < 0.01 and round((kb.net > 0).mean() * 100) == 60)
newchk = o[o["new"]][["pair", "entry_exh_universe", "entry_bear_pct", "entry_frenzy_hours", "entry_exh_btc_funding", "net"]]
new_ok = bool(((newchk.entry_exh_btc_funding >= 0) & ((newchk.entry_exh_universe != "FRENZY") | ((newchk.entry_bear_pct <= 80) & (newchk.entry_frenzy_hours >= 0.5)))).all())

# ───────────────────────── ② path labels (TRADED close / % — DL 406 review 2) + decomposition with today's %
notes = []
lab = PL.label_frame(K, fetch=FETCH, notes=notes)
K = pd.concat([K, lab[list(PL.PATH_COLS)].reset_index(drop=True)], axis=1)
def grp(r):
    best = r.best - PL.FEE_RT if r.best is not None and r.best == r.best else None
    if r.net > 0:
        return "PENDING" if best is None else PL.group("WORKED", r.net, best, False)
    return PL.group(r.path_label, r.net, None, bool(r.recovered) if r.recovered == r.recovered else False)
K["grp"] = [grp(r) for r in K.itertuples()]
K["acct"] = K.net * X                                 # account % at one size
K["day"] = pd.to_datetime(K.opened_at).dt.strftime("%m-%d")
K["era"] = np.where(K.opened_at < ERA_SPLIT, "A", "B")
K["worked"] = K.path_label.map({"WORKED": 1.0, "NEVER": 0.0})
K["reach_v"] = pd.to_numeric(K.reach, errors="coerce").where(~K.path_label.isin(("AMBIG", "PENDING")))
K.to_csv(os.path.join(OUT, "cohort.csv"), index=False)

win, los = K.net[K.net > 0], K.net[K.net <= 0]
BE = abs(los.mean()) / (win.mean() + abs(los.mean()))

# ───────────────────────── ③ variables: coverage, 1D, 2D, null
for c in ("xb_btc_fund",):
    K["entry_" + c] = K[c]                               # BTC last settled funding, every fill (the DL 694 variable, kept side only > 0)
d0 = K.copy()
cands, levels, blind, empty, other = SW.candidates(d0, detail=True)
DROP = {"entry_price", "entry_exh_decision_price", "entry_btc_price", "entry_fee", "entry_desired_notional", "entry_liquidity_cap_notional",
        "entry_bracket_cap_notional", "entry_cap_planned_usd", "entry_cap_final_usd", "entry_order_lag_s"}   # level / size bookkeeping, not a market state
cands = [c for c in cands if c not in DROP]
MKT = lambda c: any(s in c for s in ("btc", "bear_pct", "bull_pct", "mkt_", "global_volume", "eth_", "macro"))


def one_d(df, ycol, cols):
    out = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce"); ok = x.notna() & df[ycol].notna()
        xs, ys = x[ok], df[ycol][ok]
        if len(xs) < 12:
            continue
        cuts = []
        if (xs > 0).any() and (xs <= 0).any():
            cuts.append(("sign>0", xs > 0))
        cuts += [("med>", xs > xs.median()), ("ter_hi", xs > xs.quantile(2 / 3)), ("ter_lo", xs <= xs.quantile(1 / 3))]
        for g, z in cuts:
            if z.sum() < 6 or (~z).sum() < 6:
                continue
            for zz, gg in ((z, g), (~z, "not " + g)) if g in ("sign>0", "med>") else ((z, g),):
                if zz.sum() < 6 or (~zz).sum() < 6:
                    continue
                a, b = ys[zz], ys[~zz]
                se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                out.append(dict(col=c, zone=gg, n=int(zz.sum()), days=int(df.day[ok][zz].nunique()), zone_mean=a.mean(), rest_mean=b.mean(),
                                d=a.mean() - b.mean(), t=(a.mean() - b.mean()) / se if se > 0 else 0.0, mkt=MKT(c)))
    return pd.DataFrame(out)


def max_abs_t(df, ycol, cols, M=None):
    """fast family statistic for the null: the largest |t| over every column × cut on a shuffled target."""
    y = df[ycol].to_numpy(float); best = 0.0
    for c in cols:
        x = M[c]; ok = ~np.isnan(x) & ~np.isnan(y)
        if ok.sum() < 12:
            continue
        xs, ys = x[ok], y[ok]
        for z in (xs > 0, xs > np.median(xs), xs > np.quantile(xs, 2 / 3), xs <= np.quantile(xs, 1 / 3)):
            n1 = z.sum(); n0 = len(z) - n1
            if n1 < 6 or n0 < 6:
                continue
            a, b = ys[z], ys[~z]
            se = np.sqrt(a.var(ddof=1) / n1 + b.var(ddof=1) / n0)
            if se > 0:
                best = max(best, abs(a.mean() - b.mean()) / se)
    return best


Mx = {c: pd.to_numeric(d0[c], errors="coerce").to_numpy(float) for c in cands}
RES1, NULL1 = {}, {}
for yc, nm in (("worked", "path"), ("reach_v", "reach"), ("net", "pnl")):
    r1 = one_d(d0, yc, cands)
    r1.to_csv(os.path.join(OUT, f"oneD_{nm}.csv"), index=False)
    obs = r1.t.abs().max() if len(r1) else 0
    null = []
    for _ in range(300):
        dd = d0.assign(**{yc: rng.permutation(d0[yc].to_numpy())})
        null.append(max_abs_t(dd, yc, cands, Mx))
    RES1[nm] = r1; NULL1[nm] = (obs, np.array(null))


def cnt_null(df, ycol, n=300, two=True):
    """the sweep's cross-era screens (era A = 11-18 → 12-02, B = 12-03 →): survivor counts, observed vs shuffled labels."""
    base = df[df[ycol].notna()].assign(pnl_percentage=lambda z: z[ycol])
    r1 = SW.sweep_1d(base, cands, [c for c in levels if c in base])
    c1 = int(r1.consistent.sum()) if len(r1) else 0
    c2, b2 = SW.sweep_2d(base, None, cands, stats_only=True)
    n1, n2 = [], []
    for _ in range(n):
        sh = base.assign(pnl_percentage=rng.permutation(base.pnl_percentage.to_numpy()))
        n2.append(SW.sweep_2d(sh, None, cands, stats_only=True)[0])
        if len(n1) < 60:
            q = SW.sweep_1d(sh, cands)
            n1.append(int(q.consistent.sum()) if len(q) else 0)
    top2, tests2 = SW.sweep_2d(base, None, cands)
    return dict(c1=c1, n1=np.array(n1), c2=c2, n2=np.array(n2), top2=top2, tests2=tests2, r1=r1)


SWP = {nm: cnt_null(d0, yc) for yc, nm in (("worked", "path"), ("reach_v", "reach"), ("net", "pnl"))}
for nm, s in SWP.items():
    s["top2"].to_csv(os.path.join(OUT, f"twoD_{nm}.csv"), index=False)

# ───────────────────────── ④ the bar on the strongest bad-zone cells
def zone_of(col, zone, df):
    x = pd.to_numeric(df[col], errors="coerce"); ref = pd.to_numeric(d0[col], errors="coerce").dropna()
    neg = zone.startswith("not ")
    g = zone[4:] if neg else zone
    z = {"sign>0": x > 0, "med>": x > ref.median(), "ter_hi": x > ref.quantile(2 / 3), "ter_lo": x <= ref.quantile(1 / 3)}[g]
    z = z & x.notna()
    return (~z & x.notna()) if neg else z


def boot_upper(df, z, n=4000):
    days = df.day.unique(); idx = {d: np.where(df.day.values == d)[0] for d in days}; v = df.net.to_numpy(); out = []
    for _ in range(n):
        s = np.concatenate([idx[d] for d in rng.choice(days, len(days))]); m = z[s]
        if m.any():
            out.append(v[s][m].mean())
    return np.percentile(out, 95)


def dcr(df, keep, t1):
    m = (pd.to_datetime(df.opened_at) < t1 + pd.Timedelta(days=1)) & keep
    return OS.dcr(df.cl, OS.frac(df.net, X), m.to_numpy(), SPAN0, t1)


def judge(name, z):
    z = np.asarray(z, bool); g = K[z]
    lossz = g.net[g.net < 0]
    wl = (-lossz).groupby(g.day[g.net < 0]).sum(); pl = (-lossz).groupby(g.pair[g.net < 0]).sum()
    ub = boot_upper(K, z)
    eras = " · ".join(f"{e} {st(g.net[g.era == e]) if (g.era == e).any() else '–'}" for e in ("A", "B"))
    bar = dict(wr=(g.net > 0).mean() < BE, conf=ub < 0, win=g.day.nunique() >= 8, n=len(g) >= 15,
               conc=(wl.max() / wl.sum() < .5 if len(wl) else True) and (pl.max() / pl.sum() < .5 if len(pl) else True))
    keep = ~z
    loo = RM.loo_text(-K.net[z].to_numpy() * X, (K.pair[z] + " " + K.day[z]).tolist(), unit="acct-pts")
    return dict(cell=name, N=len(g), WR=f"{(g.net > 0).mean():.0%}", avg=round(g.net.mean(), 2), worked=f"{g.worked.mean():.0%}" if g.worked.notna().any() else "–",
                days=g.day.nunique(), ub95=round(ub, 2), maxday=f"{(wl.max() / wl.sum()) if len(wl) else 0:.0%}", maxpair=f"{(pl.max() / pl.sum()) if len(pl) else 0:.0%}",
                eras=eras, passes=" ".join(k for k, v in bar.items() if v) or "none", fails=" ".join(k for k, v in bar.items() if not v) or "none",
                PASS=all(bar.values()),
                dcr_b28=f"{dcr(K, pd.Series(True, index=K.index), SPAN_B28):+.2f} → {dcr(K, pd.Series(keep, index=K.index), SPAN_B28):+.2f}",
                dcr_all=f"{dcr(K, pd.Series(True, index=K.index), SPAN_ALL):+.2f} → {dcr(K, pd.Series(keep, index=K.index), SPAN_ALL):+.2f}",
                loo=loo)


CANDS = []
r1p = RES1["path"]
for _, r in r1p[r1p.d < 0].sort_values("t").head(6).iterrows():
    CANDS.append((f"1D path {r.col.replace('entry_', '')} {r.zone}", zone_of(r.col, r.zone, K).to_numpy()))
r1n = RES1["pnl"]
for _, r in r1n[r1n.d < 0].sort_values("t").head(4).iterrows():
    nm = f"1D pnl {r.col.replace('entry_', '')} {r.zone}"
    if nm.replace("pnl", "path") not in [c[0] for c in CANDS]:
        CANDS.append((nm, zone_of(r.col, r.zone, K).to_numpy()))
for nm in ("path", "pnl"):
    t2 = SWP[nm]["top2"]
    t2 = t2[t2.dA < 0].head(3)
    for _, r in t2.iterrows():
        (a, b) = r.pair.split(" x ")
        z = np.ones(len(K), bool)
        for part in (a, b):
            hi = ">med" in part; col = {c.replace("entry_", ""): c for c in cands}[part.replace(">med", "").replace("<=med", "")]   # the sweep strips every "entry_"
            x = pd.to_numeric(K[col], errors="coerce"); ref = x[K.era == "A"].median()
            z &= ((x > ref) if hi else (x <= ref)).fillna(False).to_numpy()
        CANDS.append((f"2D {nm} {r.pair}", z))
J = pd.DataFrame([judge(n, z) for n, z in CANDS]).drop_duplicates("cell")
J.to_csv(os.path.join(OUT, "candidates_bar.csv"), index=False)

# ───────────────────────── ④b how many cells pass the WHOLE bar vs how many pass on shuffled outcomes (selection-aware null)
DI = pd.factorize(K.day)[0]; PI = pd.factorize(K.pair)[0]; NG = DI.max() + 1
Z = []
for c in cands:
    x = pd.to_numeric(K[c], errors="coerce").to_numpy(float); ok = ~np.isnan(x)
    zz = [x > 0, x > np.nanmedian(x), x > np.nanquantile(x, 2 / 3), x <= np.nanquantile(x, 1 / 3)]
    zz += [~zz[0], ~zz[1]]
    Z += [(c, z & ok) for z in zz]
Zm = {}
for c in cands:
    x = pd.to_numeric(K[c], errors="coerce").to_numpy(float); med = np.nanmedian(x)
    Zm[c] = ((x > med) & ~np.isnan(x), (x <= med) & ~np.isnan(x))
for a, b in itertools.combinations(cands, 2):
    for qa in (0, 1):
        for qb in (0, 1):
            Z.append((f"{a}|{b}|{qa}{qb}", Zm[a][qa] & Zm[b][qb]))
ZM = np.array([z for _, z in Z])
ZM = ZM[(ZM.sum(1) >= 15) & (ZM.sum(1) <= len(K) - 6)]
ZM = np.unique(ZM, axis=0)


def bar_count(y):
    n = ZM.sum(1); s_ = ZM @ y; m = s_ / n
    wr = (ZM @ (y > 0)) / n
    ok = (wr < BE) & (m < 0)
    cnt = 0
    for i in np.nonzero(ok)[0]:
        z = ZM[i]; d = DI[z]; yy = y[z]
        g = np.bincount(d, minlength=NG); G = int((g > 0).sum())
        if G < 8:
            continue
        S = np.bincount(d, weights=yy - m[i], minlength=NG)
        se = np.sqrt((S ** 2).sum() / n[i] ** 2 * G / (G - 1))
        if m[i] + 1.645 * se >= 0:
            continue
        lo = np.where(yy < 0, -yy, 0.0)
        if lo.sum() <= 0 or np.bincount(d, weights=lo).max() / lo.sum() >= .5 or np.bincount(PI[z], weights=lo).max() / lo.sum() >= .5:
            continue
        cnt += 1
    return cnt


y0 = K.net.to_numpy(float)
BAR_OBS = bar_count(y0)
BAR_NULL = np.array([bar_count(rng.permutation(y0)) for _ in range(200)])

# ───────────────────────── report
P("# B29 — EXHAUSTION_SHORT winners vs losers, 11-18 → 12-11 on today's stack (2026-12-11)")
P("")
P("Research only, no bot change. Script: `scripts/B29_EXH_WL_2026-12-11.py` (inputs: the 12-11 13:20 orders export in `exports_archive/`, "
  "the B28 review's `today_stack.csv` + `btc_funding_2024.pkl`). Tables: `reports/B29_EXH_WL_2026-12-11_data/`. "
  f"One size X = 0.5 × 0.24375 × 5 = {X:.4f} of the account per fill. Summaries only.")
P("")
P("## Prior-study check (CLAUDE.md, DL 623) — what was already tested, what is new here")
P("")
P("| study | date · exit era | tested | verdict |")
P("|---|---|---|---|")
P("| EXH_EXIT2 + ENTRY_WL (memory: short exits refuted) | 11-18 · TP 10 | 39–54 exits (BE / lock / trail / small TP / time) on the backtest; runner vs give-back at entry | nothing beats the wide maker TP; give-back not separable at entry (best AUC 0.54) |")
P("| STATE_EXIT (+ audit) | 11-21 · TP 10/7 | in-trade 'time to sell' state signals, ~6,000 tests | null held |")
P("| DL 609 | 11-21 | TP 10 → 7 | statistical tie; a risk / hold-time choice |")
P("| DL 630 / 642 | 11-23 / 11-25 · TP 7 | no-spot coins at today's exit | no edge, block stands |")
P("| DL 636 / 647 | 11-24 / 11-26 · TP 7 | TP runner, runner with +6 floor | observe lines only; real runner hits negative |")
P("| DL 643 / 644 | 11-25 · TP 7 | breadth (bearish %) split; exhaustive 2D over 101 stamps on 14 fills | no separator; BEAR80 observe → armed in DL 650 |")
P("| DL 648 / 649 / 650 | 11-26 / 27 · TP 7 | spike age; W/L inside 0–0.5 h (472 tests, 0 survivors) | EARLY_SPIKE + BEAR80 armed (declared override) |")
P("| DL 674 | 11-30 · TP 7 | coin funding × OI / vol squeeze cells | two observe lines (SQUEEZE_RISING, 4of5) |")
P("| DL 694 | 12-09 · TP 7 | BTC funding < 0 (armed) · rebound state · re-short after a loss · exhaustive 2D on 26 backtest variables (760 cells, p 0.67) · BTC 5m RSI ≥ 60 (backtest zone better) · hours since spike < 6 · thin exit-side book < $11k | CROWDED_SHORTS armed; everything else refuted |")
P("| DL 713 | 12-10 | HT breadth / HT 2D / DIST crash-funding | not EXH (no EXH conclusion) |")
P("| DL 716 | 12-10 · TP 7 | Route B order-flow exit on kept fills; sizing | exit retired (TP 7 +1.41 vs burst exit +0.85); EXH edge ≈ 0 at the Kelly floor on 45 fills |")
P("")
P("**New in this study:** ① the 4 fills after the 12-09 export, pooled with the 45 B28 kept fills (49) · ② the path decomposition of the "
  "whole kept batch on today's stack · ③ EVERY stamped variable on REAL fills (earlier real-fill screens ran on 14 or 17 fills; the 26-variable "
  "2D ran on the backtest) on the WORKED label, reach and booked %, 1D + every-pair 2D, with a selection-aware null of how many cells pass the whole bar "
  "· ④ a backtest cross-check of the BTC-heat leaning (BTC 1h slope, not tested before; the 5m RSI was) · ⑤ a break-even lock re-read on the real "
  "kept fills at TP 7 (the 11-18 null was the backtest at TP 10) — a refute check only, no new mechanism. No prior re-open trigger fired; "
  "DL 694's thin-exit-book idea comes back here as a 2D cell (section 4).")
P("")
P("## 0 · Sample and validation")
P("")
P(f"- EXH has **no real fill before B28** (MASTER_POOL_stacked: 0 EXH rows; the master-with-B28 holds the same 58 B28 fills) → 'master on today's "
  f"stack' and 'B28' are the same fills here; the extension is the 4 fills after the 12-09 export. Closed fills in the 12-11 export: {len(o)} "
  f"(58 B28 + {int(o['new'].sum())} new), probes 0, unpriced {n_missing}.")
P(f"- Today's stack on the 58 B28 fills: blocked {int((o.blk != '').sum())} ({', '.join(f'{k} {v}' for k, v in o[o.blk != ''].blk.value_counts().items())}) "
  f"→ kept **{st(kb.net)}** — the B28 review's 45 · 60 % · +1.44: **{'RECONCILED' if valid else 'MISMATCH'}**.")
P(f"- The 4 new fills pass every live gate on their stamps (BTC funding ≥ 0, BEAR80 / EARLY_SPIKE on FRENZY): {'yes' if new_ok else 'NO — check'} → kept: "
  f"{st(K[K['new']].net)}.")
P(f"- **Kept cohort: {st(K.net)}** · {K.day.nunique()} entry days · {K.pair.nunique()} pairs · sleeve breakeven WR = |avg loss| ÷ (avg win + |avg loss|) "
  f"= {abs(los.mean()):.2f} ÷ ({win.mean():.2f} + {abs(los.mean()):.2f}) = **{BE:.0%}** · era A (11-18 → 12-02) {st(K.net[K.era == 'A'])} · era B "
  f"(12-03 → 12-11) {st(K.net[K.era == 'B'])}.")
P(f"- DCR at one size (24 calendar days, 0 on no-fill days): B28 span {dcr(K, pd.Series(True, index=K.index), SPAN_B28):+.2f} %/day · whole span "
  f"{dcr(K, pd.Series(True, index=K.index), SPAN_ALL):+.2f} %/day.")
P("")
P("## 1 · Theory first — why an EXH short loses, and what measures it")
P("")
P("EXH shorts a FRENZY coin 0.5–72 h after its volume spike, when 15m RSI rolls back under 70 with decaying volume and falling spot share — "
  "betting the pump has run out of buyers. TP 7 / SL min(1.5 × ATR, 6) / 24 h. A loser is a coin that keeps being bid:")
P("")
P("| # | mechanism | what it predicts at entry | stamped on real fills | not stamped (blind) |")
P("|---|---|---|---|---|")
P("| M1 | squeeze continuation (coin crowded short) | negative coin funding, low OI / vol, high OI | entry_funding_rate · entry_exh_oi_usd · entry_exh_oi_vol | top-trader L/S, OI change, liquidations |")
P("| M2 | buyers not exhausted (second leg) | volume still high, small 1 h drop, RSI barely under 70, strong ADX / +DI | entry_exh_vol_decay · entry_exh_ret_1h_pct · entry_exh_rsi(_prev) · entry_adx · entry_pos_di / neg_di · entry_frenzy_vol_trend | taker buy ratio, spike run %, distance off the peak |")
P("| M3 | market up-drift lifts every alt | BTC RSI / slope up, low bearish breadth, many alts up 4 h | entry_btc_* · entry_bear_pct · entry_bull_pct · entry_mkt_up4h_pct · entry_global_volume_ratio | — |")
P("| M4 | market crowded short (recovery squeeze) | BTC funding < 0 | xb_btc_fund (now BLOCKED, DL 694) | — |")
P("| M5 | noise stop (stop inside the coin's normal swing) | high ATR %, thin book, early after spike | entry_atr_pct · entry_exh_atr_pct · entry_exh_sl_pct · entry_book_* · entry_frenzy_hours | intrabar wick path |")
P("")
P("## 2 · Decomposition from the price path (one size)")
P("")
gs = K.groupby("grp").agg(n=("net", "size"), avg=("net", "mean"), acct=("acct", "sum"))
P(f"ENTRY label (exit-independent): WORKED (+1 % before −{K.path_y.iloc[0]:g} gross) {int((K.path_label == 'WORKED').sum())} · NEVER "
  f"{int((K.path_label == 'NEVER').sum())} · other {int((~K.path_label.isin(['WORKED', 'NEVER'])).sum())}. Reach median winners "
  f"{K.reach_v[K.net > 0].median():+.2f} / losers {K.reach_v[K.net <= 0].median():+.2f}.")
P("")
P("| group | fills | avg % | account % at one size |")
P("|---|---|---|---|")
for g_ in PL.GROUPS:
    if g_ in gs.index:
        P(f"| {g_} | {int(gs.loc[g_, 'n'])} | {gs.loc[g_, 'avg']:+.2f} | {gs.loc[g_, 'acct']:+.1f} |")
ent = K.acct[K.grp.isin(["NEVER_WORKED", "STOPPED_RECOVERED"])].sum(); ext = K.acct[K.grp == "GAVE_BACK"].sum()
P("")
P(f"Entry-side loss {ent:+.1f} account % vs exit-side (GAVE_BACK) {ext:+.1f} → **{PL.next_study(ent, ext)}**. Losers by close: "
  f"{', '.join(f'{k} {v}' for k, v in K[K.net <= 0].close_reason.value_counts().items())}.")
for e in ("A", "B"):
    g = K[K.era == e]
    P(f"- era {e}: " + " · ".join(f"{k} {int((g.grp == k).sum())}" for k in PL.GROUPS if (g.grp == k).any()))
if notes:
    P("- notes: " + " · ".join(notes))
P("")
P("## 3 · Winners vs losers on every variable")
P("")
P(f"Coverage (kept fills, ≥ 80 % scored): **{len(cands)} numeric + {len(levels)} level columns tested** (incl. every dashboard W/L stamp that EXH "
  f"carries — RSI, ADX, gaps, stretch, EMA20 slope, BTC slope / RSI / ADX, range position, breadth, ATR %, global volume, alt corr / beta, up-4 h — "
  f"and BTC last settled funding added). Bookkeeping columns not tested: {', '.join(sorted(c.replace('entry_', '') for c in DROP))}.")
P(f"- Blind (stamped on < 80 %): {', '.join(c.replace('entry_', '') for c in blind) or 'none'}. Never stamped on EXH: {len(empty)} columns "
  f"(other sleeves' stamps). Text with many levels: {', '.join(c.replace('entry_', '') for c in other) or 'none'}.")
P("- Not measured at all on real fills (theory blind spots): top-trader L/S, taker buy ratio, OI change, liquidations, order flow (Route B), "
  "spike run % and distance off the spike peak — these were tested only on the 2024–26 backtest (DL 694 exhaustive 2D over 26 variables, p 0.67).")
P("")
P("### 3a · 1D on the full kept cohort (sign / median / terciles; Welch t; family null = 300 label shuffles of the max |t|)")
P("")
P("| target | best split | zone N · days | zone vs rest | t | null max-|t| 95th pct | family p |")
P("|---|---|---|---|---|---|---|")
for nm in ("path", "reach", "pnl"):
    r1 = RES1[nm]; obs, null = NULL1[nm]
    b = r1.iloc[r1.t.abs().argmax()]
    unit = {"path": "WORKED rate", "reach": "reach pts", "pnl": "avg %"}[nm]
    fz = (lambda v: f"{v:.0%}") if nm == "path" else (lambda v: f"{v:+.2f}")
    P(f"| {nm} ({unit}) | {b.col.replace('entry_', '')} {b.zone}{' (market-wide)' if b.mkt else ''} | {b.n} · {b.days} | {fz(b.zone_mean)} vs {fz(b.rest_mean)} | "
      f"{b.t:+.2f} | {np.percentile(null, 95):.2f} | {np.mean(null >= obs):.2f} |")
P("")
P("Top 8 splits per target (by |t|; shown for transparency, NOT a ship list):")
P("")
for nm in ("path", "pnl"):
    r1 = RES1[nm].reindex(RES1[nm].t.abs().sort_values(ascending=False).index).head(8)
    fz = (lambda v: f"{v:.0%}") if nm == "path" else (lambda v: f"{v:+.2f}")
    P(f"- **{nm}:** " + " · ".join(f"{r.col.replace('entry_', '')} {r.zone} {r.n}/{r.days}d {fz(r.zone_mean)} vs {fz(r.rest_mean)} (t {r.t:+.1f})" for r in r1.itertuples()))
P("")
P("### 3b · The sweep's cross-era screens (era A 11-18 → 12-02 vs B 12-03 → 12-11; survivors = same sign in both eras) vs shuffled labels")
P("")
P("| target | 1D consistent survivors | shuffled median (95th) | p | 2D every-pair survivors (tests) | shuffled median (95th) | p |")
P("|---|---|---|---|---|---|---|")
for nm, s in SWP.items():
    P(f"| {nm} | {s['c1']} | {np.median(s['n1']):.0f} ({np.percentile(s['n1'], 95):.0f}) | {np.mean(s['n1'] >= s['c1']):.2f} | {s['c2']} ({s['tests2']}) | "
      f"{np.median(s['n2']):.0f} ({np.percentile(s['n2'], 95):.0f}) | {np.mean(s['n2'] >= s['c2']):.2f} |")
P("")
P("Strongest 2D survivors (path label, Δ WORKED rate per era): " + " · ".join(
    f"{r.pair} ({r.dA:+.2f} / {r.dB:+.2f})" for r in SWP["path"]["top2"].head(5).itertuples()))
P("")
P("## 4 · The bad-zone cells on the locked expectancy bar")
P("")
P(f"Bar (CLAUDE.md, Pattern C → FILTER): WR < breakeven {BE:.0%} · avg < 0 at 95 % (day-clustered bootstrap, upper bound < 0) · ≥ 8 windows (UTC "
  "entry days) · N ≥ 15 · no day / pair ≥ 50 % of the zone's loss. Cells = the 6 strongest bad 1D splits on the WORKED label, 4 on booked, the 3 "
  "strongest bad 2D cells on WORKED and on booked — picked by the data. DCR one size before → after (%/day).")
P("")
P("| cell | N | WR | avg % | WORKED | days | UB95 avg | max day / pair loss | era A · era B | bar passes | fails | DCR B28 | DCR all |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in J.itertuples():
    P(f"| {r.cell} | {r.N} | {r.WR} | {r.avg:+.2f} | {r.worked} | {r.days} | {r.ub95:+.2f} | {r.maxday} / {r.maxpair} | {r.eras} | {r.passes} | "
      f"**{r.fails}** | {r.dcr_b28} | {r.dcr_all} |")
P("")
P(f"**Selection-aware null:** over EVERY 1D cut (sign / median / terciles, both sides) and EVERY 2D median quadrant with N ≥ 15 ({len(ZM)} distinct cells), "
  f"{BAR_OBS} pass the whole bar (cluster-robust day SE in place of the bootstrap); with the outcomes shuffled across fills 200 times: median "
  f"{np.median(BAR_NULL):.0f}, 95th pct {np.percentile(BAR_NULL, 95):.0f}, p {np.mean(BAR_NULL >= BAR_OBS):.2f}.")
P("")
P(f"Cells in the table passing the whole bar: **{int(J.PASS.sum())}**. In-sample: every cell was found on these same fills — a 30–50 % haircut applies to any Δ.")
P("")
P("LOO (the zone's blocked $ at one size, account pts): ")
for r in J.head(6).itertuples():
    P(f"- {r.cell}: {r.loo}")

# ───────────────────────── ⑤ backtest cross-check of the bar-passing / strongest booked cell: BTC 1h EMA20 slope (engine definition)
def btc_slope_at(ms_arr, H):
    """engine: EMA20 of BTC 1h closes, (ema − ema 3 bars back) ÷ ema 3 back × 100. Here on CLOSED 1h bars before the entry (the engine's
    last bar is the forming one) — a lagged proxy, parity shown on the real fills."""
    c = H.c.to_numpy(float); t = H.t.to_numpy(np.int64)
    ema = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()
    i = np.searchsorted(t, (np.asarray(ms_arr, np.int64) // 3_600_000) * 3_600_000, side="left") - 1   # last bar CLOSED before the entry hour
    ok = i >= 3
    out = np.full(len(i), np.nan)
    out[ok] = (ema[i[ok]] - ema[i[ok] - 3]) / ema[i[ok] - 3] * 100
    return out


H = pd.read_pickle(os.path.join(B28, "btc_1h_2024hl.pkl")).sort_values("t").reset_index(drop=True)
kms = ((pd.to_datetime(K.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)).to_numpy()
K["slope_proxy"] = btc_slope_at(kms, H)
okp = K.slope_proxy.notna()
par = np.corrcoef(K.slope_proxy[okp], K.entry_btc_1h_slope[okp])[0, 1]
CUT = float(pd.to_numeric(K.entry_btc_1h_slope, errors="coerce").quantile(2 / 3))
agree = ((K.slope_proxy[okp] > CUT) == (K.entry_btc_1h_slope[okp] > CUT)).mean()
E = pd.read_pickle(os.path.join(B28, "exh_crowded_2d.pkl")).reset_index(drop=True)
E = E[~(E.btc_fund < 0)].reset_index(drop=True)                         # today's stack incl. CROWDED_SHORTS (DL 694)
E["slope"] = btc_slope_at(E.entry_ms.to_numpy(), H)
E = E[E.slope.notna()].reset_index(drop=True)
zE = (E.slope > CUT).to_numpy()
dixE = {d: np.where(E.day.values == d)[0] for d in np.unique(E.day)}
def ciE(z, n=1500):
    days = np.array(list(dixE)); out = []
    for _ in range(n):
        s_ = np.concatenate([dixE[x] for x in rng.choice(days, len(days))])
        if z[s_].any() and (~z[s_]).any():
            out.append(E.net.values[s_][z[s_]].mean() - E.net.values[s_][~z[s_]].mean())
    return np.percentile(out, [5, 95])
loE, hiE = ciE(zE)
DAYS = np.arange(E.day.min(), E.xday.max() + 1)
def dcrE(g):
    r_ = (g.net * X / 100).groupby(g.xday).sum().reindex(DAYS).fillna(0); e_ = np.r_[1, (1 + r_).cumprod()]
    return (e_[-1] ** (1 / len(DAYS)) - 1) * 100, (e_ / np.maximum.accumulate(e_) - 1).min() * 100
halfrows = []
for h_ in sorted(E.hl.unique()):
    m_ = (E.hl == h_).to_numpy()
    if (zE & m_).sum() >= 3:
        halfrows.append(f"{h_} {int((zE & m_).sum())} · {E.net[zE & m_].mean():+.2f} vs {E.net[~zE & m_].mean():+.2f}")
dq = pd.qcut(E.slope, 5, labels=False, duplicates="drop")
dose = " · ".join(f"Q{int(q) + 1} ({E.slope[dq == q].min():+.2f}…{E.slope[dq == q].max():+.2f}) {E.net[dq == q].mean():+.2f}" for q in sorted(dq.dropna().unique()))
d_b, dd_b = dcrE(E); d_a, dd_a = dcrE(E[~zE])

P("")
P("## 5 · Backtest cross-check of the BTC-heat leaning (booked P&L top splits: BTC RSI / EMA20 slope high) — BTC 1h EMA20 slope top tercile")
P("")
P(f"Real cut frozen at the kept cohort's top tercile: entry_btc_1h_slope > {CUT:+.3f} %. Backtest = the B28 review's EXH 2024–26 rows "
  f"(exh_crowded_2d.pkl: today's exit + filters) minus CROWDED_SHORTS = {len(E)} fills, slope rebuilt from the local BTC 1h closes "
  f"(closed bars only — the engine uses the forming bar; parity on the real fills: corr {par:.2f}, zone agreement {agree:.0%}).")
P("")
P(f"- zone {st(E.net[zE])} vs rest {st(E.net[~zE])} · Δ {E.net[zE].mean() - E.net[~zE].mean():+.2f} · day-clustered 90 % CI {loE:+.2f} … {hiE:+.2f} · "
  f"{len(np.unique(E.day[zE]))} days in the zone")
P(f"- per half-year (zone vs rest): {' · '.join(halfrows)}")
P(f"- dose (quintiles of the slope, avg %): {dose}")
P(f"- DCR one size before → after a block: {d_b:+.3f} → {d_a:+.3f} %/day · max DD {dd_b:.1f} → {dd_a:.1f} %")
pd.DataFrame(dict(slope=E.slope, net=E.net, hl=E.hl, day=E.day)).to_csv(os.path.join(OUT, "bt_btc1h_slope.csv"), index=False)

# ───────────────────────── ⑥ exit side: break-even lock two-sided re-read on the REAL kept fills at TP 7 (refute check only; DL 406 ③)
import scout_willy_timecap as WT  # noqa: E402
SLIP, FEE = 0.10, PL.FEE_RT
def walk(r, lock=None):
    k = WT.load_1m(r.pair); te_ = int((pd.Timestamp(r.opened_at) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1))
    k = k[(k.open_time > te_ // 60_000 * 60_000) & (k.open_time <= te_ + 24 * 3_600_000)]
    if len(k) < 30:
        return None
    E_ = float(r.entry_price); sl = float(r.entry_exh_sl_pct); tp = min(float(r.entry_exh_tp_pct), 7.0)
    armed = False
    for h_, l_ in zip(k.h.to_numpy(float), k.l.to_numpy(float)):
        adv, fav = (h_ - E_) / E_ * 100, (E_ - l_) / E_ * 100
        if adv >= sl:
            return -sl - FEE - SLIP
        if armed and adv >= -0.10:
            return 0.10 - FEE - SLIP
        if fav >= tp + 0.05:
            return tp - 0.02                                  # resting maker TP (≈ maker fee only)
        if lock is not None and fav >= lock:
            armed = True
    c_ = float(k.c.iloc[-1]); return (E_ - c_) / E_ * 100 - FEE - SLIP
rows = []
for r in K.itertuples():
    b0 = walk(r)
    if b0 is None:
        continue
    rows.append(dict(i=r.Index, pair=r.pair, day=r.day, net=r.net, base=b0, stopped=r.net < 0, **{f"L{x}": walk(r, x) for x in (2.0, 3.0, 4.0)}))
W = pd.DataFrame(rows)
par_w = ((W.base > 0) == (W.net > 0)).mean(); gap_w = (W.base - W.net).mean()
P("")
P("## 6 · Exit side — break-even lock after +R, two-sided, on the real kept fills (a refute check of the 11-18 EXH_EXIT2 null)")
P("")
P(f"1m walker from the fill (stop first on a two-sided bar, stop slip {SLIP}, fees {FEE}, TP = min(stamped TP, 7) as a maker, stop = stamped SL, "
  f"24 h, no funding); parity with today's %: sign {par_w:.0%} of {len(W)} fills, mean gap walker − today {gap_w:+.2f} pts (the base column is the walker's, so Δ is like-for-like). Lock: once the gross move reaches +R, exit at entry − 0.10 %.")
P("")
P("| lock at | live-stopped fills saved (Σ pts) | winners cut (Σ pts) | net Σ Δ pts | Δ avg / fill | DCR one size (all span) base → lock |")
P("|---|---|---|---|---|---|")
for x in (2.0, 3.0, 4.0):
    d_ = W[f"L{x}"] - W.base
    sv = d_[W.stopped & (d_ > 0)]; ct = d_[~W.stopped & (d_ < 0)]
    Kx = K.assign(base=W.set_index("i").base.reindex(K.index), lk=W.set_index("i")[f"L{x}"].reindex(K.index))
    nb = OS.dcr(Kx.cl, OS.frac(Kx.base.fillna(Kx.net), X), np.ones(len(Kx), bool), SPAN0, SPAN_ALL)
    nl = OS.dcr(Kx.cl, OS.frac(Kx.lk.fillna(Kx.net), X), np.ones(len(Kx), bool), SPAN0, SPAN_ALL)
    P(f"| +{x:g} % | {len(sv)} ({sv.sum():+.1f}) | {len(ct)} ({ct.sum():+.1f}) | {d_.sum():+.1f} | {d_.mean():+.2f} | {nb:+.2f} → {nl:+.2f} |")
W.to_csv(os.path.join(OUT, "exit_lock_cf.csv"), index=False)

eA, eB = K[K.era == "A"], K[K.era == "B"]
P("")
P("## 7 · What it means, verdict, blind spots")
P("")
P(f"- **Where the losses come from.** The entry usually works: {int((K.path_label == 'WORKED').sum())} of {len(K)} kept fills went +1 % our way "
  f"before the stop (era A {(eA.path_label == 'WORKED').mean():.0%}, era B {(eB.path_label == 'WORKED').mean():.0%}). What changed is how FAR they go: "
  f"median reach era A {eA.reach_v.median():+.1f} vs era B {eB.reach_v.median():+.1f} pts, so era B (12-03 → 12-11: crash, rebound, the new fills) "
  f"is {st(eB.net)} vs era A {st(eA.net)}. The give-back losers turned at a median {K.reach_v[K.grp == 'GAVE_BACK'].median():+.1f} pts. "
  "Every strong 1D zone is worse in era B than in era A by a similar amount — the CLAUDE.md uniform-degradation signature: a market-regime "
  "effect (follow-through after the pump), not a bad-entry signature.")
P("- **No separator beats luck.** 1D family p ≥ 0.89 on all three targets; the sweep's cross-era 1D / 2D survivor counts sit inside the "
  f"shuffled range (path / reach below the median, booked p 0.13; p 0.13–0.79); {BAR_OBS} of {len(ZM)} cells pass the whole expectancy bar vs {np.median(BAR_NULL):.0f} by luck (p {np.mean(BAR_NULL >= BAR_OBS):.2f}).")
P("- **The one table cell that passes the bar** — wide book spread (> 0.0445 %) ∧ thin exit-side capacity (≤ $13.7k), 15 fills · 27 % · −2.53, "
  "11 days, both eras negative, DCR +1.58 → +2.55 %/day in-sample (≈ +2.0 … +2.1 after the 30–50 % haircut) — is one of the 2–4 cells luck "
  "produces on these fills; it has no backtest (no historical book), and its 1D parent (thin exit book) was refuted in DL 694. Theory fits M5 "
  "(stop inside a thin coin's noise) but 6 of its 11 losers WORKED first. Verdict: **below the bar once selection is counted → at most an observe "
  "line with frozen thresholds (operator call); not registered here.**")
P("- **BTC heat (booked P&L top splits: BTC RSI / EMA20 slope high)** — era A positive, era B 0 % WR: an era split, not a rule; the backtest "
  "refutes it (section 5: zone ≈ rest, no dose, blocking lowers DCR). DL 694 already refuted the 5m RSI version. Refuted.")
P("- **Exit side** (the larger realised loss: GAVE_BACK) — a break-even lock at +2 / +3 / +4 % saves 4–8 live-stopped fills but cuts 10–16 winners; "
  "net negative at every level (section 6). Confirms the 11-18 null on real fills. Refuted again; no new mechanism.")
P("- **Blind spots:** top-trader L/S, taker buy ratio, OI change, liquidations and Route B order flow are not stamped on EXH fills (backtest-only "
  "reads in DL 694 / 716); spike run % and distance off the spike peak are not stamped; the 6 crash stamps and the BTC-funding stamp cover only "
  "the post-12-09 fills (BTC funding was rebuilt from the funding history for all fills); 49 fills in 21 days is thin for 2D — a real 2D effect of "
  "< 30 points of WR would not be seen; the live watch-line scouts (EXH_AFTER_DROP, SQUEEZE lines, BEAR80 / EARLY_SPIKE / CROWDED revert gates) "
  "were not re-read here — they report at the batch review.")
P("- **Recommendation:** no EXH filter, exit or size change from this study. The losses are the sleeve's normal give-back cost, concentrated in "
  "the post-crash regime that DL 694 already trims; the planning number stays the B28 one (edge ≈ 0 at the Kelly floor on real fills, +0.07 on "
  "the backtest — DL 716). Next real evidence: the CROWDED_SHORTS forward count and the next batch's era-B-like days.")
open(MD, "w").write("\n".join(L) + "\n")
print("\n".join(L))
