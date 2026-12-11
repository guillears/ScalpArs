#!/usr/bin/env python3
"""B29 — quick (time-conditional) take profit on WILLY_HT and WILLY (operator 2026-12-11: "What about fast TP for HT and Willy?").
Rule: exit at +X % only if a trade prints THROUGH E × (1 + X / 100) within T minutes of the entry (before any print at the stop and before
the fill's own close), else today's exit. Same SPEED test as scripts/B29_FB_FASTTP / B29_DIST_QUICKTP / B29_EXH_SPEED (2026-12-11).
Research only — no bot / config change.

Cohorts (today's stack, ONE size X = 0.75 × 0.24375 × 5 per sleeve; HT runs 8× since DL 717 — % per fill unchanged):
  WILLY_HT — master = reports/BATCH28_REVIEW_2026-12-09_data/ht_cohort.csv eras B25–B27 kept (TP 6 re-walk + today's filters) · B28 = the
             review's today_stack.csv kept (3 ADMITTED rows: modelled entry = the first futures trade at the refusal time; net +6 upper
             bound) · B29 = the new fills of the 12-11 export · MARKET_CRASH (DL 693) applied to every block (crash_multi_state.pkl).
  WILLY    — master = reports/MASTER_POOL_stacked.csv FRENZY_WILLY stack_keep / stack_pct · B28 = today_stack.csv kept · B29 = 12-11 export ·
             MARKET_CRASH applied.
Path: futures aggTrades for the first 5 min (scripts/quick_tp_ticks.window: fapi < 1.9 days, else the data.binance.vision daily archive —
cut window cached, zip deleted; ≤ 1,200 weight/min, the used-weight header read, stop on 418 / 429), then 1m bars (data.binance.vision daily
1m / the path_labels cache), bar hits timed at the bar close, the stop first on a two-sided bar. Stop = price ≤ E × (1 − 4 %).
Quick TP = resting maker: X − 0.07 (taker in 0.05 + maker out 0.02).
Eligibility: HT — X ≤ 5 < its TP (≥ 6) → always an exit-only change. WILLY — (A, the brief) X ABOVE the fill's own V2b target: only a RUNNER row
(DL 541) is still open above its target, so A fires only on runner rows before their booked close; (B) X BELOW the target: a speed-conditional
lower take (the operator's "+1 % within 1 min" lives here: every WILLY target is ≥ +1.25).
Backtest: HT 2025–26 (ht_bt_btc.csv, MARKET_CRASH applied) and WILLY 2025–26 (WILLY_BACKTEST_TODAY_2026-12-10 today_keep rows) on local 1m
bars (T = 1 unreadable on bars — the entry minute; T ≥ 2 counts bars that END inside the window).
Usage: venv/bin/python -I scripts/B29_HT_WILLY_QUICKTP_2026-12-11.py [--fetch]"""
import importlib
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), os.path.join(R, "scripts", "best_case"), R]
C = importlib.import_module("STATE_EXIT_2026-11-21_common")
import one_size as OS  # noqa: E402
import path_labels as PL  # noqa: E402
import quick_tp_ticks as QT  # noqa: E402
import review_math as RM  # noqa: E402
import scout_willy_timecap as WT  # noqa: E402

FETCH = "--fetch" in sys.argv
MIN, HR, DAY = 60_000, 3_600_000, 86_400_000
B28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
OUT = os.path.join(R, "reports", "B29_HT_WILLY_QUICKTP_2026-12-11_data"); os.makedirs(OUT, exist_ok=True)
MD = os.path.join(R, "reports", "B29_HT_WILLY_QUICKTP_2026-12-11.md")
EXPORT = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-11_14-12-49.csv")
B28_END = "2026-12-09T12:29:00"
XSZ = 0.75 * 0.24375 * 5
COST = 0.07
STOP = 4.0
HT_X, HT_T = (1.0, 2.0, 3.0, 4.0, 5.0), (1, 2, 5, 15, 60)
W_X, W_T = (1.0, 1.5, 2.0, 3.0, 5.0), (1, 2, 5, 15)
ALLX = sorted(set(HT_X + W_X))
L = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


k19 = lambda s: str(s).replace(" ", "T")[:19]
ms = lambda s: int(pd.Timestamp(k19(s)).value // 1_000_000)
st = lambda v: f"{len(v)} · {(np.asarray(v) > 0).mean():.0%} · {np.mean(v):+.2f}" if len(v) else "0"

# ───────────────────────── crash state (DL 693, closed hours)
CR = pd.read_pickle(os.path.join(B28, "crash_multi_state.pkl"))
crt = np.asarray(CR.index.values, "int64"); crv = CR.crash.values.astype(bool)


def crash(t):
    h = (int(t) // HR) * HR - HR
    if h > crt[-1] or h < crt[0]:
        return False
    return bool(crv[np.searchsorted(crt, h, side="right") - 1])


# ───────────────────────── orders (every column of the real fills: master + B28 + the 12-11 export)
mp = pd.read_csv(os.path.join(B28, "MASTER_POOL_stacked_with_B28.csv"), low_memory=False)
ex = pd.read_csv(EXPORT, low_memory=False)
ORD = pd.concat([mp, ex], ignore_index=True)
ORD = ORD[ORD.entry_strategy.isin(["FRENZY_WILLY", "FRENZY_WILLY_HT"])].copy()
ORD["k"] = ORD.pair + "|" + ORD.opened_at.map(k19)
ORD = ORD.drop_duplicates("k", keep="last").set_index("k")
m_all = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
span = m_all.assign(o=pd.to_datetime(m_all.opened_at.map(k19)), c=pd.to_datetime(m_all.closed_at.astype(str).str[:19], errors="coerce")) \
    .groupby("era").agg(d0=("o", "min"), d1=("c", "max"))
SPAN = {e: (span.loc[e, "d0"].normalize(), span.loc[e, "d1"].normalize()) for e in span.index}
SPAN["B28"] = (pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-09"))
SPAN["B29"] = (pd.Timestamp("2026-12-09"), pd.Timestamp("2026-12-11"))

rows = []
# HT master
H = pd.read_csv(os.path.join(B28, "ht_cohort.csv"), low_memory=False)
for r in H[H.blk.isna() & (H.era != "B28")].itertuples():
    rows.append(dict(s="FRENZY_WILLY_HT", blk=r.era, pair=r.pair, op=k19(r.op), E=float(r.entry_price), net=float(r.net), cl=k19(r.cl), src="fill"))
# B28 (both sleeves) from the review's today_stack
TS_ = pd.read_csv(os.path.join(B28, "today_stack.csv"))
for r in TS_[TS_.s.isin(["FRENZY_WILLY_HT", "FRENZY_WILLY"]) & TS_.blk.isna()].itertuples():
    k = r.pair + "|" + k19(r.op)
    E = float(ORD.loc[k, "entry_price"]) if k in ORD.index else np.nan
    rows.append(dict(s=r.s, blk="B28", pair=r.pair, op=k19(r.op), E=E, net=float(r.net), cl=k19(r.cl), src=r.src, te_ms=ms(r.op) if r.src == "admitted" else None))
# WILLY master
for r in m_all[(m_all.entry_strategy == "FRENZY_WILLY") & m_all.stack_keep.astype(bool)].itertuples():
    rows.append(dict(s="FRENZY_WILLY", blk=r.era, pair=r.pair, op=k19(r.opened_at), E=float(r.entry_price), net=float(r.stack_pct),
                     cl=str(r.closed_at)[:19], src="fill"))
# B29 (12-11 export, opened after the B28 export)
for r in ex[ex.entry_strategy.isin(["FRENZY_WILLY_HT", "FRENZY_WILLY"]) & (ex.status == "CLOSED") & (ex.opened_at >= B28_END)].itertuples():
    rows.append(dict(s=r.entry_strategy, blk="B29", pair=r.pair, op=k19(r.opened_at), E=float(r.entry_price), net=float(r.pnl_percentage),
                     cl=str(r.closed_at)[:19], src="fill"))
K = pd.DataFrame(rows)
K["te"] = [int(t) if t == t and t is not None else ms(o) for t, o in zip(K.get("te_ms", pd.Series([None] * len(K))), K.op)]
K["k"] = K.pair + "|" + K.op
K["crash"] = [crash(t) for t in K.te]
n_crash = K[K.crash].groupby(["s", "blk"]).size().to_dict()
K = K[~K.crash].reset_index(drop=True)
K = K.drop_duplicates(["s", "k"]).reset_index(drop=True)
oc = lambda k, c: ORD.loc[k, c] if k in ORD.index and c in ORD.columns else np.nan
K["booked"] = [float(oc(k, "pnl_percentage")) for k in K.k]
K["closed_ms"] = [ms(oc(k, "closed_at")) if isinstance(oc(k, "closed_at"), str) else None for k in K.k]
K["target"] = [float(oc(k, "frenzy_willy_tp_target_pct")) for k in K.k]
K["runner"] = [oc(k, "frenzy_willy_runner_k") == oc(k, "frenzy_willy_runner_k") for k in K.k]
K["runner"] = K.runner & (K.s == "FRENZY_WILLY")
# today's close known only when the row was booked on today's exit (net = booked); re-walked master rows → bounded by the stop only
K["bound"] = [int(c) if (c is not None and c == c and b == b and abs(n - b) < 0.02) else None for c, b, n in zip(K.closed_ms, K.booked, K.net)]
# WILLY rows without a stamped target (pre-DL 356 fills): V2b target rebuilt from the spike high (net at H × 0.99, clamp 1.25 … 8)
for i, r in K[(K.s == "FRENZY_WILLY") & K.target.isna()].iterrows():
    hgh = oc(r.k, "entry_frenzy_willy_spike_high")
    K.at[i, "target"] = max(1.25, min(8.0, (float(hgh) * 0.99 / r.E - 1) * 100 - 0.09)) if hgh == hgh and hgh else 1.25
K["cl_ts"] = pd.to_datetime(K.cl.astype(str).str[:19], errors="coerce")
K.loc[K.cl_ts.isna(), "cl_ts"] = pd.to_datetime(K.te[K.cl_ts.isna()], unit="ms")

# ───────────────────────── ticks (5 min) + 1m bars
def bars(p, t0, t1):
    for ds in C.days_of(t0, t1):
        if pd.Timestamp(ds) < pd.Timestamp.now().normalize() - pd.Timedelta(days=1) and FETCH:
            try:
                C.fetch_kday(p, ds)
            except SystemExit:
                raise
            except Exception:
                pass
    C._KC.clear()
    a = C.k1m(p, t0, t1)
    if a is not None and len(a["t"]):
        t, h, lo = a["t"].astype("int64"), a["h"].astype(float), a["l"].astype(float)
    else:
        t, h, lo = np.array([], "int64"), np.array([]), np.array([])
    k = WT.load_1m(p)
    if len(k):
        m = (k.open_time.values >= t0) & (k.open_time.values < t1) & ~np.isin(k.open_time.values, t)
        t = np.r_[t, k.open_time.values[m]]; h = np.r_[h, k.h.values[m]]; lo = np.r_[lo, k.l.values[m]]
        o_ = np.argsort(t); t, h, lo = t[o_], h[o_], lo[o_]
    return t, h, lo


def passage(tk, bt, bh, bl, te, E, X, horizon):
    """ms of the first trade THROUGH E(1 + X %) (long) before a print at/below E(1 − STOP %); None if stopped first / never. Ticks for the
    first 5 min, then 1m bars opening at/after the tick window end (hit timed at the bar close; stop first on a two-sided bar)."""
    tgt, stp = E * (1 + X / 100), E * (1 - STOP / 100)
    start = te
    if tk is not None:
        for t, px in tk:
            if t < te:
                continue
            if px <= stp:
                return None
            if px > tgt:
                return int(t)
        start = te + QT.WIN_MS
    i = int(np.searchsorted(bt, -(-start // MIN) * MIN)); j = int(np.searchsorted(bt, te + horizon))
    for q in range(i, j):
        if bl[q] <= stp:
            return None
        if bh[q] > tgt:
            return int(bt[q] + MIN)
    return None


unpriced = []
hits = {x: [] for x in ALLX + [1.0, 2.0, 3.0]}
nt = []
for r in K.itertuples():
    stt, tk = QT.window(r.pair, int(r.te), win=QT.WIN_MS, fetch=FETCH)
    if stt != "OK" or not tk:
        unpriced.append(f"{r.s[-2:] if r.s.endswith('HT') else 'W'} {r.pair} {r.op[5:16]} ({stt}: {tk if stt != 'OK' else 'no trades'})")
        tk = None
    E = r.E
    if r.src == "admitted" and tk:
        E = float(tk[0][1]); K.at[r.Index, "E"] = E
    hz = 24 * HR if r.s.endswith("HT") else 90 * MIN
    bt, bh, bl = bars(r.pair, (int(r.te) // MIN) * MIN, int(r.te) + hz + MIN)
    nt.append(len(tk) if tk else 0)
    for x in hits:
        hits[x].append(passage(tk, bt, bh, bl, int(r.te), E, x, hz) if tk is not None and E == E else None)
K["n_ticks"] = nt
for x, v in hits.items():
    K[f"h{x:g}"] = v
K["priced"] = K.n_ticks > 0
for x in (1.0, 2.0, 3.0):
    K[f"t{x:g}"] = [(h - te) / MIN if h is not None and h == h else np.nan for h, te in zip(K[f"h{x:g}"], K.te)]

# ───────────────────────── path labels (traded close / %, DL 406) → decomposition group on today's %
lab_in = []
for r in K.itertuples():
    if r.k in ORD.index and r.src == "fill":
        o = ORD.loc[r.k]
        lab_in.append(dict(entry_strategy=r.s, opened_at=o.opened_at, closed_at=o.closed_at, entry_price=o.entry_price, direction="LONG",
                           pnl_percentage=o.pnl_percentage, close_reason=o.close_reason, peak_pnl=o.get("peak_pnl"), trough_pnl=o.get("trough_pnl"),
                           pair=r.pair, status="CLOSED"))
    else:
        lab_in.append(dict(entry_strategy=r.s, opened_at=r.op, closed_at=r.op, entry_price=r.E, direction="LONG", pnl_percentage=np.nan,
                           close_reason="", peak_pnl=np.nan, trough_pnl=np.nan, pair=r.pair, status="CLOSED"))
notes = []
lab = PL.label_frame(pd.DataFrame(lab_in), fetch=FETCH, notes=notes)


def grp(r, lb):
    if r.src != "fill":
        return "ADMITTED (no fill)"
    best = lb.best - PL.FEE_RT if lb.best is not None and lb.best == lb.best else None
    if r.net > 0:
        return "PENDING" if best is None else PL.group("WORKED", r.net, best, False)
    return PL.group(lb.path_label, r.net, None, bool(lb.recovered) if lb.recovered == lb.recovered else False)


K["grp"] = [grp(r, lb) for r, lb in zip(K.itertuples(), lab.itertuples())]
K["path_label"] = lab.path_label.values
K.to_csv(os.path.join(OUT, "cohort.csv"), index=False)


# ───────────────────────── rule
def rule(df, X, T, variant="HT"):
    """→ (fire mask, Δ array, shadow close ts). variant HT · WA (X above target, runner rows) · WB (X below target)."""
    h = df[f"h{X:g}"].to_numpy(object)
    te = df.te.to_numpy("int64")
    fire = np.zeros(len(df), bool)
    for i in range(len(df)):
        if h[i] is None or h[i] != h[i] or not df.priced.iat[i]:
            continue
        ok = (int(h[i]) - te[i]) <= T * MIN + 1e-9 and (df.bound.iat[i] is None or df.bound.iat[i] != df.bound.iat[i] or int(h[i]) <= int(df.bound.iat[i]))
        if variant == "WA":
            ok = ok and bool(df.runner.iat[i]) and X > df.target.iat[i]
        elif variant == "WB":
            ok = ok and X < df.target.iat[i]
        fire[i] = ok
    new = np.where(fire, X - COST, df.net.to_numpy(float))
    cts = [pd.Timestamp(int(h[i]), unit="ms") if fire[i] else df.cl_ts.iat[i] for i in range(len(df))]
    return fire, new - df.net.to_numpy(float), cts


def two(df, fire, d):
    w = df.net.to_numpy(float) > 0
    sv, ct = fire & ~w, fire & w
    return int(fire.sum()), d[sv].sum(), int(sv.sum()), d[ct].sum(), int(ct.sum()), d.sum()


def dcr(df, vals, cts, blk):
    if blk == "pooled":
        t0, t1 = min(SPAN[b][0] for b in df.blk.unique()), max(SPAN[b][1] for b in df.blk.unique())
    else:
        t0, t1 = SPAN[blk]
    return OS.dcr(pd.Series(cts), OS.frac(vals, XSZ), np.ones(len(df), bool), t0, t1)


def boot(d, days, n=2000, seed=7):
    g = pd.DataFrame(dict(d=d, day=days)).groupby("day").d.agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(g), (n, len(g)))
    s, c = g["sum"].to_numpy()[ix].sum(1), g["size"].to_numpy()[ix].sum(1)
    v = s / c
    return np.percentile(v, 5), np.percentile(v, 95)


# ───────────────────────── backtests (1m)
def bt_hits(df, Ecol, xs, tmax):
    out = {x: [] for x in xs}
    for r in df.itertuples():
        a = C.k1m(r.pair, int(r.te), int(r.te) + (tmax + 1) * MIN)
        if a is None or not len(a["t"]) or int(a["t"][0]) != int(r.te):
            for x in xs:
                out[x].append(np.nan)
            continue
        E = float(getattr(r, Ecol)) if Ecol else float(a["o"][0])
        end = a["t"] + MIN
        stp = np.nonzero(a["l"] <= E * (1 - STOP / 100))[0]; s_end = stp[0] if len(stp) else len(end)
        for x in xs:
            h = np.nonzero(a["h"][:s_end] > E * (1 + x / 100))[0]
            out[x].append((end[h[0]] - r.te) / MIN if len(h) and end[h[0]] <= r.xt + MIN else np.nan)
    for x in xs:
        df[f"q{x:g}"] = out[x]
    return df


HB = pd.read_csv(os.path.join(B28, "ht_bt_btc.csv"))
HB["crash"] = [crash(t) for t in HB.te]
HB = HB[~HB.crash].reset_index(drop=True)
HB = bt_hits(HB, "E", HT_X, 60)
WB = pd.read_csv(os.path.join(R, "reports", "WILLY_BACKTEST_TODAY_2026-12-10_trades.csv"))
WB = WB[WB.today_keep.astype(bool)].reset_index(drop=True)
WB = bt_hits(WB, None, W_X, 15)
for B_ in (HB, WB):
    B_["day"] = pd.to_datetime(B_.te, unit="ms").dt.date


def bt_rule(df, X, T, variant):
    q = df[f"q{X:g}"].to_numpy(float)
    fire = np.nan_to_num(q, nan=1e9) <= T
    if variant == "WA":
        fire &= df.runner.astype(bool).to_numpy() & (X > df.target.to_numpy(float))
    elif variant == "WB":
        fire &= X < df.target.to_numpy(float)
    return fire, np.where(fire, X - COST, df.net.to_numpy(float)) - df.net.to_numpy(float)


# ═════════════════════════ report
P("# B29 — quick take profit (\"exit at +X if it trades within T min\") on WILLY_HT and WILLY — 2026-12-11")
P("")
P("Operator 12-11: *\"What about fast TP for HT and Willy?\"* — the same speed test as FLATBASE / DIST / EXH today. Research only, no bot change. "
  "Script `scripts/B29_HT_WILLY_QUICKTP_2026-12-11.py`; per-fill table `reports/B29_HT_WILLY_QUICKTP_2026-12-11_data/cohort.csv`.")
P("")
P("## 0 · Prior-study check (DECISION_LOG + reports grep: quick / fast / within N min / speed × WILLY / HT)")
P("")
P("| exit tested | where | verdict | conditional on speed? |")
P("|---|---|---|---|")
P("| WILLY TP 1.0 → 1.25, cap 120 → 90 min | DL 281 | shipped | no |")
P("| WILLY V2b target max(+1.25, min(+8, net at spike high × 0.99)) + late TP +0.25 from 30 min | DL 356 / 358 | shipped (today) | no |")
P("| WILLY TP +0.3 / close at 30 min / TP +0.25 after 30 | reports/WILLY_TP03_CAP30_MASTER.txt (10-13) | late TP kept, TP +0.3 lost | no (time only) |")
P("| WILLY TP +2 | DL 304 (10-16) | not registered | no |")
P("| WILLY RUNNER past the target (2 × ATR, +0.10 floor) | DL 541 | shipped in paper (today) | no |")
P("| HT / WILLY stop width, WILLY +8 TP cap | DL 546 | HT wider-stop watch; cap kept | no |")
P("| HT exit grid (40 TP × stop × hold cells) + timing rules R1–R3 | DL 600 | KEEP — 0 cells positive on both halves | no (entry timing only) |")
P("| HT TP 5 → 6 | DL 608 | shipped (today) | no |")
P("| HT runner / runner-surge (don't sell at TP) | DL 636 / 638 | observe | no |")
P("| HT stall / fixed TP 3 / 4 / 4.5 / NEWHIGH | reports/HT_THEORY_EXIT_2026-11-21 | refuted | no (stall after +X, not speed to +X) |")
P("| WILLY_TIMECAP | DL 696 | retired | no |")
P("| Route B order-flow exit (HT) | DL 716 | retired | no |")
P("| FB / DIST / EXH quick TP (this test) | DL 721 · B29 FB §9 · DIST addendum · EXH §8 | FB / DIST observe lines; EXH refuted | yes — other sleeves |")
P("")
P("**New in this ask:** a take profit CONDITIONAL on how fast +X prints was never tested on HT or WILLY (confirmed). Everything else is re-used machinery.")
P("")
P("## 1 · Cohorts (today's stack, one size 0.914 = 0.75 × 0.24375 × 5)")
P("")
P("| sleeve | block | N · WR · avg % (today) | ticks read |")
P("|---|---|---|---|")
for s in ("FRENZY_WILLY_HT", "FRENZY_WILLY"):
    for b in sorted(K[K.s == s].blk.unique()) + ["pooled"]:
        g = K[(K.s == s) & ((K.blk == b) if b != "pooled" else True)]
        P(f"| {s.replace('FRENZY_', '')} | {b} | {st(g.net.values)} | {int(g.priced.sum())} / {len(g)} |")
P("")
P(f"MARKET_CRASH (DL 693) removed: {', '.join(f'{s[7:]} {b} {n}' for (s, b), n in n_crash.items()) or 'none'}. "
  f"B28 HT after = {st(K[(K.s == 'FRENZY_WILLY_HT') & (K.blk == 'B28')].net.values)} (review: 19 · 74 % · +3.32); "
  f"B28 WILLY after = {st(K[(K.s == 'FRENZY_WILLY') & (K.blk == 'B28')].net.values)} (review: 4 · 100 % · +5.85).")
P(f"Unpriced (no futures ticks; never counted, Δ = 0): {' · '.join(unpriced) if unpriced else 'none'}. "
  f"Median {int(np.median([n for n in nt if n]))} trades in the first 5 min. 3 HT B28 rows are ADMITTED refusals (DL 678 0.7 cut): entry modelled at the first "
  "futures trade at the refusal time; their +6 is the review's upper bound.")
if notes:
    P("Path-label notes: " + " · ".join(notes[:5]))
P("")

RES = {}
for s, XS_, TS_g, variants in (("FRENZY_WILLY_HT", HT_X, HT_T, ("HT",)), ("FRENZY_WILLY", W_X, W_T, ("WA", "WB"))):
    G = K[K.s == s].reset_index(drop=True)
    nm = s.replace("FRENZY_", "")
    P(f"## {nm}")
    P("")
    P("### a · Path decomposition (path_labels on the traded path; group on today's %) and speed — minutes to the first trade through +1 / +2 / +3 % (before the stop)")
    P("")
    P("| group | N | Σ today % | acct % (one size) | +1 % reached (median min) | +2 % | +3 % | +1 ≤ 1 min | +1 ≤ 2 min | +2 ≤ 2 min | +1 ≤ 5 min |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    md_ = lambda v: f"{v.median():.1f}" if v.notna().any() else "–"
    for gname in ("CAPTURED", "LEFT_ON_TABLE", "GAVE_BACK", "NEVER_WORKED", "STOPPED_RECOVERED", "DRIFT_LOSS", "AMBIG", "PENDING", "ADMITTED (no fill)"):
        g = G[G.grp == gname]
        if not len(g):
            continue
        P(f"| {gname} | {len(g)} | {g.net.sum():+.1f} | {(g.net * XSZ).sum():+.1f} | " + " | ".join(f"{int(g[f't{x:g}'].notna().sum())} ({md_(g[f't{x:g}'])})" for x in (1.0, 2.0, 3.0))
          + f" | {int((g.t1 <= 1).sum())} | {int((g.t1 <= 2).sum())} | {int((g.t2 <= 2).sum())} | {int((g.t1 <= 5).sum())} |")
    ent = (G.net * XSZ)[G.grp.isin(["NEVER_WORKED", "STOPPED_RECOVERED"])].sum(); ext = (G.net * XSZ)[G.grp == "GAVE_BACK"].sum()
    wn, ls = G[G.net > 0], G[G.net <= 0]
    P("")
    P(f"Entry-side loss {ent:+.1f} acct % vs exit-side (GAVE_BACK) {ext:+.1f} → **{PL.next_study(ent, ext)}**. Median minutes to +1 %: winners {md_(wn.t1)} "
      f"({int(wn.t1.notna().sum())} / {len(wn)} reach it) vs losers {md_(ls.t1)} ({int(ls.t1.notna().sum())} / {len(ls)}); +1 % within 1 min: winners "
      f"{int((wn.t1 <= 1).sum())} / {len(wn)} · losers {int((ls.t1 <= 1).sum())} / {len(ls)}.")
    P("")
    for v in variants:
        vlab = {"HT": "exit at +X if reached within T min (X < TP 6 always)", "WA": "variant A (brief) — X ABOVE the fill's own target: fires only on RUNNER rows still open",
                "WB": "variant B — X BELOW the fill's own target: a speed-conditional lower take"}[v]
        P(f"### b · Rule grid on the real kept fills — {vlab} (pooled; cell = fires · losers saved Σ (n) · winners cut Σ (n) · **Σ Δ pts**)")
        P("")
        P("| X \\ T | " + " | ".join(f"{T} min" for T in TS_g) + " |")
        P("|---|" + "---|" * len(TS_g))
        cells = {}
        for x in XS_:
            out = []
            for T in TS_g:
                f, d, cts = rule(G, x, T, v)
                n, sv, nsv, ct, nct, tot = two(G, f, d)
                cells[(x, T)] = (f, d, cts)
                out.append(f"{n} · {sv:+.1f} ({nsv}) · {ct:+.1f} ({nct}) · **{tot:+.1f}**" if n else "0")
            P(f"| +{x:g} | " + " | ".join(out) + " |")
        best = max(cells, key=lambda k: cells[k][1].sum())
        op = (1.0, 1)
        P("")
        P(f"Best cell (picked in-sample): +{best[0]:g} within {best[1]} min, Σ Δ {cells[best][1].sum():+.2f} pts → after a 30–50 % in-sample haircut "
          f"{cells[best][1].sum() * 0.5:+.2f} … {cells[best][1].sum() * 0.7:+.2f}. Operator cell +1 within 1 min: Σ Δ {cells[op][1].sum():+.2f}" if op in cells else "")
        P("")
        P("| block | N | today avg | rule avg | Σ Δ pts | fires (saved / cut) | DCR one size today → rule (%/day) |")
        P("|---|---|---|---|---|---|---|")
        for key, kl in ((best, "best"), (op, "+1 / 1 min")):
            if key not in cells:
                continue
            f, d, cts = cells[key]
            for b in sorted(G.blk.unique()) + ["pooled"]:
                m = (G.blk == b).to_numpy() if b != "pooled" else np.ones(len(G), bool)
                sub = G[m]
                w = sub.net.to_numpy() > 0
                a0 = dcr(sub, sub.net.values, list(sub.cl_ts), b)
                a1 = dcr(sub, (sub.net + d[m]).values, [c for c, mm in zip(cts, m) if mm], b)
                P(f"| {kl} (+{key[0]:g} / {key[1]}) · {b} | {len(sub)} | {sub.net.mean():+.2f} | {(sub.net + d[m]).mean():+.2f} | {d[m].sum():+.2f} | "
                  f"{int(f[m].sum())} ({int((f[m] & ~w).sum())} / {int((f[m] & w).sum())}) | {a0:+.2f} → {a1:+.2f} |")
        lbl = (G.pair + " " + G.op.str[5:10]).tolist()
        P("")
        P(f"LOO best: {RM.loo_text(cells[best][1], lbl)}" + (f" · LOO +1 / 1 min: {RM.loo_text(cells[op][1], lbl)}" if op in cells else ""))
        P("")
        RES[(nm, v)] = dict(best=best, sbest=cells[best][1].sum(), sop=cells[op][1].sum() if op in cells else np.nan,
                            fop=int(cells[op][0].sum()) if op in cells else 0, loo=RM.loo(cells[best][1], lbl), G=G, cells=cells)
        # backtest
        BB = HB if v == "HT" else WB
        nm_bt = "HT 2025–26 (ht_bt_btc, MARKET_CRASH applied)" if v == "HT" else "WILLY 2025–26 (today_keep)"
        P(f"### c · Backtest cross-check — {nm_bt}, {len(BB)} fills, today avg {BB.net.mean():+.2f}; avg Δ per fill over EVERY fill (fires)")
        P("")
        Tb = [T for T in TS_g if T >= 2]
        P("| X \\ T | " + " | ".join(f"{T} min" for T in Tb) + " |")
        P("|---|" + "---|" * len(Tb))
        bc = {}
        for x in XS_:
            out = []
            for T in Tb:
                f, d = bt_rule(BB, x, T, v)
                bc[(x, T)] = (f, d)
                out.append(f"{d.mean():+.3f} ({int(f.sum())})")
            P(f"| +{x:g} | " + " | ".join(out) + " |")
        P("")
        for key, kl in ((best, "best real cell"), ((1.0, 2), "operator cell read at T = 2 (bars)")):
            kk = (key[0], max(key[1], 2))
            if kk not in bc:
                continue
            f, d = bc[kk]
            lo, hi = boot(d, BB.day.values)
            hh = " · ".join(f"{h} {d[(BB.half == h).to_numpy()].mean():+.3f} ({int(f[(BB.half == h).to_numpy()].sum())})" for h in sorted(BB.half.unique()))
            P(f"- {kl} +{kk[0]:g} / {kk[1]} min: avg Δ {d.mean():+.3f} / fill, day-bootstrap 90 % CI [{lo:+.3f}, {hi:+.3f}] · per half-year {hh}")
            RES[(nm, v)].setdefault("bt", {})[kl] = (kk, d.mean(), lo, hi, hh)
        bestbt = max(bc, key=lambda k: bc[k][1].mean())
        lo, hi = boot(bc[bestbt][1], BB.day.values)
        P(f"- best backtest cell +{bestbt[0]:g} / {bestbt[1]} min: avg Δ {bc[bestbt][1].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        RES[(nm, v)]["bestbt"] = (bestbt, bc[bestbt][1].mean(), lo, hi)
        P("")

# ───────────────────────── verdict (numbers from the tables above; wording fixed after the 12-11 run)
h, wa, wb = RES[("WILLY_HT", "HT")], RES[("WILLY", "WA")], RES[("WILLY", "WB")]
GH = h["G"]
P("## Verdict (two-sided rule: a quick take must save more losers than it cuts winners, survive leave-one-out and the in-sample haircut, and "
  "not be refuted by the backtest)")
P("")
P(f"- **WILLY_HT — refuted, no observe line.** Speed points the WRONG way for a quick take: winners hit +1 % fast (median "
  f"{GH[GH.net > 0].t1.median():.1f} min) and the GAVE_BACK losers slowly (median {GH[GH.grp == 'GAVE_BACK'].t1.median():.1f} min) — the fast "
  f"movers are the +6 TP winners. Operator cell +1 within 1 min: Σ Δ {h['sop']:+.1f} pts ({h['fop']} fires, 1 loser saved vs the rest winners cut). "
  f"Every one of the 25 cells is ≤ 0; the 'best' (+5 / 1 min, {h['sbest']:+.2f}) is a single cut winner. HT's loss sits on the exit side "
  "(GAVE_BACK) but those trades turn LATE, so a speed-gated take cannot reach them. Backtest (T ≥ 2): the +1 / +2 rows lose in every T; "
  f"the best bar cell (+{h['bestbt'][0][0]:g} / {h['bestbt'][0][1]} min, {h['bestbt'][1]:+.3f} / fill, 90 % CI [{h['bestbt'][2]:+.3f}, "
  f"{h['bestbt'][3]:+.3f}]) crosses 0 and the same cell on the real fills is a pure winner cut — master over backtest.")
P(f"- **WILLY variant A (brief: X above the fill's own target)** — fires only on RUNNER rows still open past their target: 1 fill in 28 "
  f"(BARD 11-16, +{wa['sbest']:.2f} pts on +3 within 15 min — an IMPROVED winner, the 'cut' column here is positive), LOO → 0. Backtest the "
  f"same cell {wa['bt']['best real cell'][1]:+.3f} / fill (CI [{wa['bt']['best real cell'][2]:+.3f}, {wa['bt']['best real cell'][3]:+.3f}], "
  "2026-H2 strongly negative): locking a runner at +X early chops the runner that DL 541 exists to keep. **Nothing.**")
P(f"- **WILLY variant B (X below the target — where the operator's '+1 % within 1 min' lives; every WILLY target is ≥ +1.25)** — every cell "
  f"negative; +1 within 1 min: Σ Δ {wb['sop']:+.1f} pts, 8 fires, 0 losers saved (WILLY's 2 kept losers never reached +1 %), 8 winners cut "
  f"(IOTX 12-09 +20.7 runner → +0.93 alone −19.8). Backtest +1 / 2 min {wb['bt']['operator cell read at T = 2 (bars)'][1]:+.3f} / fill "
  f"(CI [{wb['bt']['operator cell read at T = 2 (bars)'][2]:+.3f}, {wb['bt']['operator cell read at T = 2 (bars)'][3]:+.3f}]). WILLY's loss is on the "
  "ENTRY side (NEVER_WORKED / STOPPED_RECOVERED, 0 GAVE_BACK) — no exit can fix it. The only positive backtest cells (+5 within 2–15 min, "
  f"≤ 15 fires in 2 years) have 1 real fire and it LOSES {wb['sbest']:+.1f} pts. **Nothing.**")
P("- **Ship / observe / nothing: NOTHING on either sleeve** (no cell clears the two-sided rule; no observe line — unlike FB / DIST, there is no "
  "pocket of fast give-back losers to protect). Same mechanism as the EXH null: a quick take on a sleeve whose winners are its fast movers "
  "collects +1–2 % on the trades that would have run to the TP. Re-open trigger: GAVE_BACK HT losers that reach +2 % within 2 min "
  "(today 0 of 6).")
P("")
P("Caveats: master HT rows are re-walked (TP 6), so their bound is the stop only; 3 B28 HT rows are ADMITTED refusals (modelled entry, +6 upper "
  "bound); pre-DL 541 WILLY master rows have no runner stamp (treated as non-runner); the WILLY backtest entry = the entry-minute 1m open.")

open(MD, "w").write("\n".join(L) + "\n")
pd.to_pickle({k: {kk: vv for kk, vv in v.items() if kk not in ("G", "cells")} for k, v in RES.items()}, os.path.join(OUT, "res.pkl"))
print("\nwritten", MD)
