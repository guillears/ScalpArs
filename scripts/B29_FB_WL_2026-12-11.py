#!/usr/bin/env python3
"""B29 (batch 11-18 → 12-11 11:00 UTC, no reset since B28) — FLATBASE_SHORT winners vs losers on TODAY's stack (research only, no bot change).

Cohort (today's stack, reconciled first):
  master 20  = DL 704 cohort_real.csv master rows (KEPT_LIST 17 at the modelled confirm entry + DL 692's 3 higher-high re-admits).
  batch  20  = DL 704 B28 rows (15 kept fills re-walked net TP + price stop, + ZKC / FLOCK / STABLE HH shadows) + the 2 fills opened after the
               12-09 12:29 export (WET 12-09 20:00, UMA 12-11 00:00 — both ran today's exit live; booked % kept, their 72 h path is not
               complete so walk_fill cannot re-price them).
  Input: reports/FLATBASE_CRASH_STATE_2026-12-10_data/cohort_real.csv (built by scripts/FLATBASE_CRASH_STATE_2026-12-10.py) + the 12-11 exports.
Labels (DL 406): W = net > 0 · WORKED = +1 % our way before the stop (scripts/path_labels.py, 1m, 24 h) · REACH = best move our way before the stop.
Variables: every entry_* column (stamps from MASTER_POOL_stacked for master rows — the real fill's stamps; the export for batch rows) with ≥ 80 %
coverage on the 37 stamped fills (the 3 HH shadows have no stamps) + computed macro: BTC % off its 30-day high, BTC 1D EMA50 < EMA200 (bear),
the DL 693 crash state at entry / in the 24 h before (R1 / R2), BTC 7-day return. 1D (sign / median / terciles) and EXHAUSTIVE 2D (every pair at
the median, 4 quadrants vs rest) with a shuffled-label null (max statistic over the whole family). Candidates → locked expectancy bar,
per period, leave-one-out, DCR at one size 0.2 (X = 0.2 × 0.24375 × 5) before → after per block.
Network: ≤ 6 Binance klines requests (BTC 1d / 1h, ETH 1h after the local cache end) + the 1m windows of the 2 new fills (path_labels budget).
Usage: venv/bin/python -I scripts/B29_FB_WL_2026-12-11.py"""
import json
import os
import sys
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
import path_labels as PL  # noqa: E402
import review_math as RM  # noqa: E402
import scout_willy_timecap as WT  # noqa: E402
from services import distribution as DI  # noqa: E402

OUT = os.path.join(R, "reports", "B29_FB_WL_2026-12-11_data")
os.makedirs(OUT, exist_ok=True)
D28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
ORD = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-11_13-20-11.csv")
DEC = os.path.join(R, "exports_archive", "scalpars_decisions_paper_2026-12-11_13-21-11.csv")
CUT_B28 = "2026-12-09T12:29"
HR, DAY, MIN = 3_600_000, 86_400_000, 60_000
X = 0.2 * 0.24375 * 5
NPERM = 1000
rng = np.random.default_rng(1211)
ms = lambda s: int(pd.Timestamp(str(s)[:19]).value // 10**6)
P = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    P.append(s)


# ───────────────────────── Binance klines (public, budgeted, cached)
def klines(sym, iv, start, end):
    fn = os.path.join(OUT, f"k_{sym}_{iv}.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    rows, t = [], start
    while t < end and len(rows) < 3000:
        u = f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval={iv}&startTime={t}&limit=500"
        with urllib.request.urlopen(u, timeout=20) as r:
            w = int(r.headers.get("X-MBX-USED-WEIGHT-1M", "0") or 0)
            js = json.loads(r.read())
        if w > 1000:
            raise SystemExit(f"Binance weight {w} — stop")
        if not js:
            break
        rows += js
        t = int(js[-1][0]) + 1
        time.sleep(0.3)
    json.dump(rows, open(fn, "w"))
    return rows


# ───────────────────────── cohort
F = pd.read_csv(os.path.join(R, "reports", "FLATBASE_CRASH_STATE_2026-12-10_data", "cohort_real.csv"))
F["real_te"] = F.real_te.astype("int64")
o = pd.read_csv(ORD, low_memory=False)
o = o[(o.entry_strategy == "FLATBASE_SHORT") & (o.status == "CLOSED")].copy()
o["rte"] = [ms(s) for s in o.opened_at]
new = o[o.opened_at.astype(str) >= CUT_B28]
say("## 0 · Reconciliation")
say(f"export: {len(o)} closed FLATBASE fills · {len(o) - len(new)} before {CUT_B28} (B28 review: 16 = 15 kept + PHAROS dropped by DL 601) · "
    f"{len(new)} new: " + ", ".join(f"{p} {str(t)[5:16]} {v:+.2f} {c}" for p, t, v, c in zip(new.pair, new.opened_at, new.pnl_percentage, new.close_reason)))
fa_new = pd.to_numeric(new.entry_funding_rate, errors="coerce")
say(f"new fills on today's filters: entry funding {', '.join(f'{x:+.6f}' for x in fa_new)} ≤ +0.00005 (FUNDING_ABOVE_BASE passes); exit = today's (net TP, "
    "price stop) live → booked % used (72 h path incomplete, walk_fill cannot re-price yet)")
# decisions journal after the cut: any FB refusal that today's filters would admit?
dj = []
for ch in pd.read_csv(DEC, usecols=["t", "e", "pair", "gate", "strategy", "reason"], chunksize=200_000, low_memory=False):
    mk = ch.gate.astype(str).str.contains("FLATBASE") | ch.strategy.astype(str).str.contains("FLATBASE")
    dj.append(ch[mk & (ch.t.astype(str) >= CUT_B28)])
dj = pd.concat(dj)
say("decisions journal after the cut (FLATBASE rows by gate): " + " · ".join(f"{g} {n}" for g, n in dj.groupby("gate").size().items())
    + " → no HIGHER_HIGH / NEAR_BASE / FUNDING_ABOVE_BASE / depth skip to re-admit")

rows = []
for r in new.itertuples():
    rows.append(dict(src="batch", era="B29", pair=r.pair, te=r.rte, E=float(r.entry_price), net=float(r.pnl_percentage), real_te=r.rte,
                     kind="kept (real fill, after the B28 export)", tx=ms(r.closed_at)))
N2 = pd.DataFrame(rows)
fr = pd.DataFrame(dict(entry_strategy="FLATBASE_SHORT", pair=N2.pair, direction="SHORT", entry_price=N2.E,
                       opened_at=pd.to_datetime(N2.te, unit="ms").dt.strftime("%Y-%m-%dT%H:%M:%S"),
                       closed_at=pd.to_datetime(N2.tx, unit="ms").dt.strftime("%Y-%m-%dT%H:%M:%S"), pnl_percentage=N2.net, close_reason="FRENZY_TP"))
notes = []
PL.label_frame(fr, fetch=True, notes=notes)
for x in notes:
    say("  note:", x)
Y = PL.stop_y("FLATBASE_SHORT", PL._stop_table(exports_key=tuple(PL._exports())))[0]
gl, ll, rl, r72 = [], [], [], []
now = int(time.time() * 1000)
for r in fr.itertuples():
    te_, tc_ = PL._ms(r.opened_at), PL._ms(r.closed_at)
    WT._K1.pop(r.pair, None)
    k = WT.load_1m(r.pair)
    fa = PL.label_from_bars(k, te_, tc_, r.entry_price, "SHORT", r.pnl_percentage, PL.ENTRY_X, Y, stopped=False, now_ms=now)
    gl.append(PL.finish(fa, r.pnl_percentage)["group"]); ll.append(fa["label"]); rl.append(fa["reach"])
    t, h, l = k.open_time.values.astype("int64"), k.h.values.astype(float), k.l.values.astype(float)
    sel = (t >= te_) & (t < te_ + 72 * HR)
    fav, adv = (1 - l[sel] / r.entry_price) * 100, (h[sel] / r.entry_price - 1) * 100
    hit = np.flatnonzero(adv >= 10.0)
    r72.append(float(np.max(fav[:hit[0] + 1])) if len(hit) else (float(np.max(fav)) if len(fav) else np.nan))
N2["group"], N2["label"], N2["reach24"], N2["reach"] = gl, ll, rl, r72
F["src"] = F.src.replace({"B28": "batch"})
F = pd.concat([F, N2], ignore_index=True)
F["W"] = F.net > 0
F["acct"] = F.net * X
F["day"] = (F.te // DAY).astype("int64")
for s, g in F.groupby("src", sort=False):
    say(f"{s}: {len(g)} · {g.W.mean():.0%} · {g.net.mean():+.2f} %/fill · Σ {g.net.sum():+.1f}")
b28 = F[(F.src == "batch") & (F.era == "B28")]
say(f"B28 part reproduces the review: {len(b28)} · {b28.W.mean():.0%} · {b28.net.mean():+.2f} (review: 18 · 61 % · −1.32) · "
    f"pooled real {len(F)} · {F.W.mean():.0%} · {F.net.mean():+.2f}")
w_, l_ = F.net[F.W].mean(), -F.net[~F.W].mean()
BE = l_ / (w_ + l_)
say(f"breakeven WR (pooled {len(F)}): avg win {w_:+.2f} / avg loss {-l_:+.2f} → {BE:.1%}")

# ───────────────────────── macro (computed for all 40, incl. the shadows)
d = pd.read_pickle(os.path.join(D28, "btc_1d_2023.pkl")).drop_duplicates("t").set_index("t").sort_index()
kd = klines("BTCUSDT", "1d", int(d.index.max()) + 1, now)
for z in kd:
    d.loc[int(z[0]), ["h", "c"]] = [float(z[2]), float(z[4])]
d = d.sort_index()
ema = lambda s, n: s.ewm(span=n, adjust=False).mean()
d["bear"] = ema(d.c, 50) < ema(d.c, 200)
D1 = [[int(t), r.c, r.h, r.c, r.c] for t, r in d.iterrows()]
jd = lambda te: max(int(np.searchsorted(d.index.values, (te // DAY) * DAY, side="left")) - 1, 0)   # last CLOSED daily bar
F["m_btc_dd30"] = [DI.btc_dd30(D1, int(t)) for t in F.te]
F["m_btc_bear1d"] = [bool(d.bear.values[jd(t)]) for t in F.te]
F["m_btc_ret7d"] = [(d.c.values[jd(t)] / d.c.values[max(jd(t) - 7, 0)] - 1) * 100 for t in F.te]
F["m_btc_above_ema20_1d"] = [bool(d.c.values[jd(t)] > ema(d.c, 20).values[jd(t)]) for t in F.te]
# crash state for the 2 new fills (DL 693 study rule; old rows keep DL 704's R1 / R2)
b = pd.read_pickle(os.path.join(D28, "btc_1h_2024hl.pkl")).drop_duplicates("t").set_index("t").sort_index()
e = pd.read_pickle(os.path.join(D28, "eth_1h_2024hl.pkl")).drop_duplicates("t").set_index("t").sort_index()
for sym, fr_ in (("BTCUSDT", b), ("ETHUSDT", e)):
    for z in klines(sym, "1h", int(fr_.index.max()) + 1, now):
        if int(z[0]) + HR <= now:
            fr_.loc[int(z[0]), ["h", "l", "c"]] = [float(z[2]), float(z[3]), float(z[4])]
b, e = b.sort_index(), e.sort_index().reindex(b.sort_index().index).ffill()
b["c1"] = (b.c / b.h.rolling(24).max() - 1) * 100 <= -5
b["c2"] = b.c < ema(b.c, 50)
jj = np.clip(np.searchsorted(d.index.values, (b.index.values // DAY) * DAY - DAY, side="right") - 1, 0, len(d) - 1)
b["c3"] = d.bear.values[jj]
rv = np.log(b.c).diff().rolling(24).std() * np.sqrt(24)
b["c4"] = rv >= 2 * rv.rolling(720).median()
b["c5"] = (e.c / e.h.rolling(24).max() - 1) * 100 <= -5
b["crash"] = b.c1 & b.c2 & b.c3 & (b.c4 | b.c5)
t_h, on = b.index.values, b.crash.values
for i in F.index[F.era == "B29"]:
    ii = int(np.clip(np.searchsorted(t_h, (F.te[i] // HR) * HR - HR, side="right") - 1, 0, len(t_h) - 1))
    F.loc[i, "R1"] = bool(on[ii])
    F.loc[i, "R2"] = bool(on[max(ii - 23, 0): ii + 1].any())
F["m_crash_R1"], F["m_crash_R2"] = F.R1.astype(bool), F.R2.astype(bool)
say(f"new fills macro: " + "; ".join(f"{r.pair} BTC off 30d high {r.m_btc_dd30:.1f} % · 1D bear {r.m_btc_bear1d} · crash R1 {r.m_crash_R1} / R2 {r.m_crash_R2}"
                                     for r in F[F.era == "B29"].itertuples()))

# ───────────────────────── stamps
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
m = m[m.entry_strategy == "FLATBASE_SHORT"].copy()
m["real_te"] = [ms(s) for s in m.opened_at]
o2 = o.rename(columns={"rte": "real_te"})
BOOK = {"entry_price", "entry_fee", "entry_strategy", "entry_order_type"}
ent = sorted((set(c for c in m.columns if c.startswith("entry_")) | set(c for c in o2.columns if c.startswith("entry_"))) - BOOK)
st = []
for r in F.itertuples():
    srcdf = m if r.src == "master" else o2
    q = srcdf[(srcdf.pair == r.pair) & (srcdf.real_te == r.real_te)]
    st.append(q.iloc[0].reindex(ent) if len(q) else pd.Series(index=ent, dtype=object))
S = pd.DataFrame(st).reset_index(drop=True)
F = pd.concat([F.reset_index(drop=True), S], axis=1)
F["stamped"] = S.notna().sum(1).values > 10
say(f"stamps: {int(F.stamped.sum())} of {len(F)} rows carry entry_* stamps (the 3 HH shadows have none) · {len(ent)} entry_* columns seen")

# ───────────────────────── coverage + blind spots
FS = F[F.stamped].reset_index(drop=True)
num, lev, blind, empty = [], [], [], []
for c in ent:
    v = FS[c]
    cov = v.notna().mean()
    if cov == 0:
        empty.append(c); continue
    x = pd.to_numeric(v, errors="coerce")
    if cov < 0.8:
        blind.append((c, cov)); continue
    if x.notna().sum() >= 0.8 * v.notna().sum() and x.nunique() > 3:
        num.append(c)
    elif 2 <= v.astype(str).nunique() <= 6:
        lev.append(c)
    elif v.astype(str).nunique() < 2 or x.nunique() <= 1:
        empty.append(c)
    else:
        blind.append((c, cov))
MAC = ["m_btc_dd30", "m_btc_ret7d"]
MACL = ["m_btc_bear1d", "m_btc_above_ema20_1d", "m_crash_R1", "m_crash_R2"]
DASH = ["entry_rsi", "entry_adx", "entry_adx_delta", "entry_atr_pct", "entry_ema20_slope", "entry_range_position", "entry_ema5_stretch",
        "entry_global_volume_ratio", "entry_pair_volume_24h_usd", "entry_btc_rsi", "entry_btc_adx", "entry_btc_trend_gap_pct", "entry_btc_1h_slope",
        "entry_btc_ema20_slope", "entry_bull_pct", "entry_bear_pct", "entry_alt_corr24", "entry_alt_beta24", "entry_mkt_up4h_pct",
        "entry_pair_ema20_ema50_gap_pct", "entry_dist_from_ema13_pct", "entry_btc_dist_from_ema13_pct", "entry_fan_ratio", "entry_gap58_pct"]
say("\n## 1 · Coverage (37 stamped real fills) + blind spots — FIRST")
say(f"tested: {len(num)} numeric entry_* + {len(lev)} flag / level entry_* + {len(MAC)} numeric macro + {len(MACL)} flag macro (computed, all 40 rows)")
say("dashboard W/L columns: " + " · ".join(f"{c[6:]} {'✓' if c in num or c in lev else ('blind ' + format(FS[c].notna().mean(), '.0%') if c in FS else 'not a column')}" for c in DASH))
say(f"BLIND SPOTS (< 80 % scored, NOT in the screen): {len(blind)} — " + ", ".join(f"{c[6:]} {v:.0%}" for c, v in sorted(blind, key=lambda z: -z[1])[:60])
    + (" …" if len(blind) > 60 else ""))
say(f"never stamped / constant on Flatbase: {len(empty)} columns (other sleeves' stamps)")
say("structural blind spots: the 3 HH shadow rows (ZKC / FLOCK / STABLE, all TP) carry no stamps → in macro reads only · master rows are the "
    "MODELLED confirm entry but their stamps are the REAL fill's (10 of 17 shifted 4–20 h, DL 652) · book / capacity stamps exist only since "
    "11-15/11-18 (batch only) · Route B book / tape covers only part of B28 (DL 704) · no backtest cross-check unless a master-backed candidate appears")

# ───────────────────────── decomposition
say("\n## 2 · Path decomposition (today's exit · one size 0.2 · acct % = net × X)")
F["blk"] = np.where(F.src == "master", "master", np.where(F.era == "B29", "batch 12-09→12-11", "batch B28"))
say("| group | master N · acct % | batch B28 N · acct % | batch new N · acct % | pooled N · acct % |")
say("|---|---|---|---|---|")
for gname in PL.GROUPS:
    cells = [F[(F.blk == k) & (F.group == gname)] for k in ("master", "batch B28", "batch 12-09→12-11")] + [F[F.group == gname]]
    if any(len(c) for c in cells):
        say(f"| {gname} | " + " | ".join(f"{len(c)} · {c.acct.sum():+.2f}" for c in cells) + " |")
for nm, g in (("batch (B28 + new)", F[F.src == "batch"]), ("pooled 40", F)):
    el = g.acct[g.group.isin(["NEVER_WORKED", "STOPPED_RECOVERED", "DRIFT_LOSS"])].sum()
    xl = g.acct[g.group == "GAVE_BACK"].sum()
    say(f"{nm}: entry-side loss {el:+.2f} acct % · exit-side (GAVE_BACK) {xl:+.2f} · DL 406 pointer: {PL.next_study(el, xl)}")
L = F[~F.W]
say(f"losers {len(L)}: REACH (72 h, before the stop) median {L.reach.median():+.2f} [{L.reach.min():+.2f} … {L.reach.max():+.2f}] · "
    f"≥ +1 {int((L.reach >= 1).sum())} · ≥ +2.5 {int((L.reach >= 2.5).sum())} · ≥ +4 {int((L.reach >= 4).sum())} · winners' median {F.reach[F.W].median():+.1f}")
say(f"losers by pair: {L.pair.nunique()} pairs (top {L.groupby('pair').net.sum().min() / L.net.sum():.0%} of the loss) · by UTC day: {L.day.nunique()} days, "
    f"top day {L.groupby('day').net.sum().min() / L.net.sum():.0%} (11-26: BIGTIME / LAYER / SLX opened the same day, MOVE 20:00)")
say(f"losers by funding paid sign: entry funding < 0 (shorts paid by longs? no — negative = SHORTS pay) "
    f"{int((pd.to_numeric(L.entry_funding_rate, errors='coerce') < 0).sum())} of {int(pd.to_numeric(L.entry_funding_rate, errors='coerce').notna().sum())} stamped losers")

# ───────────────────────── targets
F["T_W"] = F.W.astype(float)
F["T_WORKED"] = F.label.map({"WORKED": 1.0, "NEVER": 0.0})
F["T_REACH"] = F.reach.rank(pct=True)          # rank-normalised REACH (72 h before the stop) — robust to the +41 tail
say(f"\ntargets: W {int(F.W.sum())} / {len(F)} · WORKED {int((F.T_WORKED == 1).sum())} · NEVER {int((F.T_WORKED == 0).sum())} "
    f"(⚠ {int((F.T_WORKED == 0).sum())} NEVER fills: the path ENTRY label cannot be screened — too few negatives; REACH is the exit-independent "
    "target used instead) · REACH = rank of the 72 h best move before the stop")


# ───────────────────────── 1D screen
def splits(df):
    """→ list of (name, mask, scored) on df: numeric sign / median / low-tercile / high-tercile; flags: each level vs rest."""
    out = []
    for c in num + MAC:
        x = pd.to_numeric(df[c], errors="coerce")
        ok = x.notna().values
        if ok.sum() < 10:
            continue
        xv = x.values
        cuts = [("med", np.nanmedian(xv), ">"), ("t1", np.nanpercentile(xv, 100 / 3), "<="), ("t3", np.nanpercentile(xv, 200 / 3), ">")]
        if np.nanmin(xv) < 0 < np.nanmax(xv):
            cuts.append(("sign", 0.0, ">"))
        for nm, ct, op in cuts:
            mk = ok & ((xv > ct) if op == ">" else (xv <= ct))
            out.append((f"{c.replace('entry_', '')} {op} {ct:.4g} ({nm})", mk, ok))
    for c in lev + MACL:
        v = df[c].astype(str).str.lower().replace({"1.0": "true", "0.0": "false", "1": "true", "0": "false"})
        ok = (df[c].notna()).values
        lv = v[ok].value_counts()
        for L_ in lv.index[: (1 if len(lv) == 2 else len(lv))]:
            out.append((f"{c.replace('entry_', '')} = {L_}", ok & (v == L_).values, ok))
    return out


def screen1d(df, tgt, minn=5):
    y = df[tgt].values.astype(float)
    okt = ~np.isnan(y)
    sp = [(n, mk & okt, sc & okt) for n, mk, sc in splits(df)]
    sp = [(n, mk, sc) for n, mk, sc in sp if mk.sum() >= minn and (sc & ~mk).sum() >= minn]
    M_ = np.array([mk for _, mk, _ in sp], float)
    Sc = np.array([sc for _, _, sc in sp], float)
    yy = np.nan_to_num(y)

    def stat(Y):
        a = (M_ @ Y) / M_.sum(1)[:, None]
        b = ((Sc - M_) @ Y) / (Sc - M_).sum(1)[:, None]
        return a - b
    obs = stat(yy[:, None])[:, 0]
    perm = np.array([rng.permutation(np.flatnonzero(okt)) for _ in range(NPERM)])
    Yp = np.zeros((len(y), NPERM))
    for k in range(NPERM):
        Yp[np.flatnonzero(okt), k] = yy[perm[k]]
    nul = np.abs(stat(Yp)).max(0)
    res = pd.DataFrame(dict(test=[n for n, _, _ in sp], n_in=M_.sum(1).astype(int), n_out=(Sc - M_).sum(1).astype(int), delta=obs))
    res["fam_p"] = [(nul >= abs(v) - 1e-12).mean() for v in obs]
    return res.reindex(res.delta.abs().sort_values(ascending=False).index), nul


say("\n## 3 · 1D screen (sign / median / terciles; Δ = cohort − rest; family p = shuffled-label max-|Δ| null over ALL tests of that target)")
TOP1 = {}
for tgt, dfu, nm in (("T_REACH", F, "REACH rank (all 40, stamps on 37)"), ("T_W", F, "W (booked net > 0)")):
    res, nul = screen1d(dfu, tgt)
    TOP1[tgt] = res
    say(f"\n### {nm}: {len(res)} tests · null 95th pct of max |Δ| {np.percentile(nul, 95):.3f} · best |Δ| {res.delta.abs().max():.3f} · "
        f"family p {res.fam_p.min():.3f}")
    say("| test | N in | N rest | Δ | family p |")
    say("|---|---|---|---|---|")
    for r in res.head(10).itertuples():
        say(f"| {r.test} | {r.n_in} | {r.n_out} | {r.delta:+.3f} | {r.fam_p:.3f} |")


# ───────────────────────── exhaustive 2D
def screen2d(df, tgt, minn=5):
    y = df[tgt].values.astype(float)
    okt = ~np.isnan(y)
    bins, names = [], []
    for c in num + MAC:
        x = pd.to_numeric(df[c], errors="coerce").values
        ok = ~np.isnan(x) & okt
        if ok.sum() < 10:
            continue
        md = np.nanmedian(x[ok])
        bins.append((ok, ok & (x > md))); names.append((c.replace("entry_", ""), f"> {md:.4g}", f"<= {md:.4g}"))
    for c in lev + MACL:
        v = df[c].astype(str).str.lower().replace({"1.0": "true", "0.0": "false", "1": "true", "0": "false"}).values
        ok = df[c].notna().values & okt
        lv = pd.Series(v[ok]).value_counts()
        if len(lv) < 2:
            continue
        bins.append((ok, ok & (v == lv.index[0]))); names.append((c.replace("entry_", ""), f"= {lv.index[0]}", f"≠ {lv.index[0]}"))
    cells, lab = [], []
    nb = len(bins)
    for i in range(nb):
        for j in range(i + 1, nb):
            sc = bins[i][0] & bins[j][0]
            for si in (True, False):
                for sj in (True, False):
                    a = bins[i][1] if si else (bins[i][0] & ~bins[i][1])
                    c_ = bins[j][1] if sj else (bins[j][0] & ~bins[j][1])
                    mk = a & c_ & sc
                    if mk.sum() >= minn and (sc & ~mk).sum() >= minn:
                        cells.append((mk, sc))
                        lab.append(f"{names[i][0]} {names[i][1] if si else names[i][2]} × {names[j][0]} {names[j][1] if sj else names[j][2]}")
    M_ = np.array([c[0] for c in cells], np.float32)
    Sc = np.array([c[1] for c in cells], np.float32)
    R_ = Sc - M_
    yy = np.nan_to_num(y).astype(np.float32)
    ni, nr = M_.sum(1), R_.sum(1)
    obs = (M_ @ yy) / ni - (R_ @ yy) / nr
    idx = np.flatnonzero(okt)
    nul = []
    for k in range(0, NPERM, 100):
        Yp = np.zeros((len(y), 100), np.float32)
        for q in range(100):
            Yp[idx, q] = yy[rng.permutation(idx)]
        nul.append(np.abs((M_ @ Yp) / ni[:, None] - (R_ @ Yp) / nr[:, None]).max(0))
    nul = np.concatenate(nul)
    res = pd.DataFrame(dict(cell=lab, n_in=ni.astype(int), n_out=nr.astype(int), delta=obs))
    res["fam_p"] = [(nul >= abs(v) - 1e-7).mean() for v in obs[:]] if len(obs) < 1 else np.nan
    top = res.reindex(res.delta.abs().sort_values(ascending=False).index).head(15).copy()
    top["fam_p"] = [(nul >= abs(v) - 1e-7).mean() for v in top.delta]
    return top, nul, len(res), nb, (M_, Sc, lab)


say("\n## 4 · EXHAUSTIVE 2D (every variable pair at the median / main level → 4 quadrants, each quadrant vs the rest scored on both; "
    "≥ 5 fills in the quadrant and the rest; family p = shuffled-label null of the max |Δ| over ALL cells)")
TOP2 = {}
for tgt, nm in (("T_REACH", "REACH rank"), ("T_W", "W")):
    top, nul, ncell, nb, _ = screen2d(F, tgt)
    TOP2[tgt] = top
    say(f"\n### {nm}: {nb} variables → {ncell:,} quadrant cells · null 95th pct of max |Δ| {np.percentile(nul, 95):.3f} · best |Δ| "
        f"{top.delta.abs().max():.3f} · family p {top.fam_p.min():.3f}")
    say("| cell | N in | N rest | Δ | family p |")
    say("|---|---|---|---|---|")
    for r in top.head(8).itertuples():
        say(f"| {r.cell} | {r.n_in} | {r.n_out} | {r.delta:+.3f} | {r.fam_p:.3f} |")


# ───────────────────────── candidates → locked bar, per period, LOO, DCR before → after
def mask_from(test):
    """rebuild the blocked cohort of a 1D test or a 2D cell on F."""
    def one(s):
        s = s.strip()
        for c in num + MAC + lev + MACL:
            nm = c.replace("entry_", "")
            if s.startswith(nm + " "):
                rest = s[len(nm) + 1:].split(" (")[0]
                op, val = rest.split(" ", 1)
                if op in (">", "<="):
                    x = pd.to_numeric(F[c], errors="coerce")
                    v = float(val)
                    return (x > v).values if op == ">" else (x <= v).values
                v = F[c].astype(str).str.lower().replace({"1.0": "true", "0.0": "false", "1": "true", "0": "false"})
                return (v == val).values & F[c].notna().values if op == "=" else (v != val).values & F[c].notna().values
        raise KeyError(s)
    parts = test.split(" × ")
    mk = np.ones(len(F), bool)
    for p_ in parts:
        mk &= one(p_)
    return mk


def boot_hi(net, cl, nb=10_000):
    u = pd.Series(net).groupby(cl)
    S_, N_ = u.sum().values, u.size().values
    if len(S_) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(S_), (nb, len(S_)))
    mu = S_[idx].sum(1) / N_[idx].sum(1)
    return np.percentile(mu, 95), (mu < 0).mean()


def dpath(g, d0, d1):
    Dd = pd.date_range(d0, d1)
    cl = pd.to_datetime(g.tx.astype("int64"), unit="ms").dt.normalize()
    r = pd.Series(g.net.values * X / 100, index=cl.values).groupby(level=0).sum().reindex(Dd).fillna(0)
    eq = np.r_[1, (1 + r.values).cumprod()]
    return (eq[-1] ** (1 / len(Dd)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100, r.min() * 100


mall = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False, usecols=["era", "opened_at", "closed_at"])
mall["o"] = pd.to_datetime(mall.opened_at.astype(str).str[:19], errors="coerce")
mall["c"] = pd.to_datetime(mall.closed_at.astype(str).str[:19], errors="coerce")
span = mall.groupby("era").agg(d0=("o", "min"), d1=("c", "max"))
BLOCKS = [(f"master {e_}", (F.src == "master") & (F.era == e_), span.loc[e_, "d0"].normalize(), span.loc[e_, "d1"].normalize())
          for e_ in sorted(F[F.src == "master"].era.unique())]
BLOCKS += [("batch 11-18 → 12-11", (F.src == "batch").values, pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-11"))]

cands = []
for tgt in ("T_REACH", "T_W"):
    for r in TOP1[tgt].head(3).itertuples():
        if r.delta < 0:
            cands.append(("1D " + tgt[2:], r.test, r.fam_p))
        elif " > " in r.test or " <= " in r.test:      # winner-side test → block its complement (the loser side)
            t_ = r.test.split(" (")[0]
            t_ = t_.replace(" > ", " <= ") if " > " in t_ else t_.replace(" <= ", " > ")
            cands.append(("1D " + tgt[2:] + " (complement)", t_, r.fam_p))
    for r in TOP2[tgt].head(3).itertuples():
        if r.delta < 0:
            cands.append(("2D " + tgt[2:], r.cell, r.fam_p))
seen, C2 = set(), []
for c in cands:
    if c[1] not in seen:
        seen.add(c[1]); C2.append(c)
say("\n## 5 · Candidates (the strongest LOSER-side cohorts above, blocked) — locked expectancy bar · per period · LOO · DCR one size 0.2")
say(f"bar: ① WR < BE {BE:.0%} · ② avg < 0 at 95 % (UTC-day window bootstrap) · ③ ≥ 8 windows, no window / pair ≥ 50 % of the loss · ④ N ≥ 15")
say("| source | blocked cohort | family p | N (master / batch) | WR | avg % | windows | top day / pair share of loss | ① | ② (95 % hi · P<0) | ③ | ④ | verdict |")
say("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
BA = []
for src, test, fp in C2:
    mk = mask_from(test)
    g = F[mk]
    if not len(g):
        continue
    hi, pn = boot_hi(g.net.values, g.day.values)
    Lg = g[g.net < 0]
    dsh = (Lg.groupby("day").net.sum().min() / Lg.net.sum()) if len(Lg) else 0
    psh = (Lg.groupby("pair").net.sum().min() / Lg.net.sum()) if len(Lg) else 0
    b1, b2, b3, b4 = g.W.mean() < BE, bool(hi < 0), g.day.nunique() >= 8 and max(dsh, psh) < 0.5, len(g) >= 15
    say(f"| {src} | {test} | {fp:.3f} | {len(g)} ({int((g.src == 'master').sum())} / {int((g.src == 'batch').sum())}) | {g.W.mean():.0%} | "
        f"{g.net.mean():+.2f} | {g.day.nunique()} | {dsh:.0%} / {psh:.0%} | {'✓' if b1 else '✗'} | {'✓' if b2 else '✗'} ({hi:+.2f} · {pn:.2f}) | "
        f"{'✓' if b3 else '✗'} | {'✓' if b4 else '✗'} | {'PASS' if (b1 and b2 and b3 and b4) else 'fail'} |")
    BA.append((src, test, mk))

say("\n### Before → after, block each candidate (one size 0.2: N · avg % · DCR-cal %/day · max DD % · worst day %) — ⚠ batch in-sample "
    "(30–50 % haircut on any gain); master rows = modelled confirm entries (no as-traded twin; the batch as-traded path is in the B28 review)")
hdr = "| block | days | today |" + "".join(f" block #{i + 1} |" for i in range(len(BA)))
say(hdr)
say("|" + "---|" * (3 + len(BA)))
for nm, bm, d0, d1 in BLOCKS + [("pooled real (master eras + batch, own days)", None, None, None)]:
    if bm is None:
        continue
    g = F[bm]
    cells = []
    a, dd_, wd = dpath(g, d0, d1)
    cells.append(f"{len(g)} · {g.net.mean():+.2f} · {a:+.3f} · {dd_:.1f} · {wd:.1f}")
    for _, _, mk in BA:
        k = F[bm & ~mk]
        a, dd_, wd = dpath(k, d0, d1) if len(k) else (0, 0, 0)
        cells.append(f"{len(k)} · {k.net.mean():+.2f} · {a:+.3f} · {dd_:.1f} · {wd:.1f}" if len(k) else "0")
    say(f"| {nm} | {(d1 - d0).days + 1} | " + " | ".join(cells) + " |")
say("\nblock # → cohort: " + " · ".join(f"#{i + 1} {t}" for i, (_, t, _) in enumerate(BA)))
say("\n### Leave-one-out (Δ Σ net % of blocking = − Σ blocked) and winners cut")
for i, (src, test, mk) in enumerate(BA):
    g = F[mk]
    say(f"- #{i + 1}: " + RM.loo_text(list(-g.net.values), [f"{p} {pd.to_datetime(t, unit='ms'):%m-%d}" for p, t in zip(g.pair, g.te)])
        + f" · cuts {int(g.W.sum())} winners of {len(g)} (master {int((g.W & (g.src == 'master')).sum())}) · per period: "
        + " · ".join(f"{k} {len(gg)} · {gg.W.mean():.0%} · {gg.net.mean():+.2f}" for k, gg in g.groupby('blk')))

# ───────────────────────── theory: mechanism → stamped variables (best 1D test of each, both targets)
MECH = [("① base holds / grinds up (no distribution after the pump)", ["flatbase_", "frenzy_vs_vwap", "frenzy_run", "frenzy_hours", "frenzy_spike"]),
        ("② squeeze / crowded shorts (funding, OI, long-short)", ["funding_rate", "oi_", "ls_", "taker", "top_trader"]),
        ("③ market up-drift / BTC regime", ["btc_", "eth_", "m_btc", "m_crash", "mkt_", "bull_pct", "bear_pct", "global_volume", "alt_"]),
        ("④ late entry (short into the low of the range → bounce)", ["rsi", "range_position", "dist_from_ema13", "ema5_stretch", "price_vs_ema5", "gap", "stretch"]),
        ("⑤ size / execution (notional, lag, slippage, depth)", ["desired_notional", "order_lag", "slippage", "depth", "book_", "liquidity_cap", "pair_volume"])]
say("\n## 3b · Theory check — each loser mechanism's stamped variables, best 1D test (Δ, family p) per target")
say("| mechanism | REACH best | W best |")
say("|---|---|---|")
for nm, keys in MECH:
    cells = []
    for tgt in ("T_REACH", "T_W"):
        r_ = TOP1[tgt]
        r_ = r_[[any(k_ in t_.split(" ")[0] or ("m_" + t_.split(" ")[0]).startswith(k_) for k_ in keys) for t_ in r_.test]]
        cells.append(f"{r_.test.iloc[0]} · {r_.delta.iloc[0]:+.2f} · p {r_.fam_p.iloc[0]:.2f} ({len(r_)} tests)" if len(r_) else "–")
    say(f"| {nm} | " + " | ".join(cells) + " |")

# ───────────────────────── the recurring BTC 72 h trend read (entry_btc_above72_pct) — market-wide → window units + backtest cross-check
say("\n## 7 · entry_btc_above72_pct (% of the last 72 h of BTC 5m closes above their EMA20; market-wide → window units)")
say("prior: DIST_FB_LOSERS 11-20 sweep (31 fills) listed it at the median (+1.88 / +3.74 both eras) among 34 'consistent' dims, never taken further; "
    "DL 692's 80-variable B28 read did not rank it; not in DL 652 / 671 / 672 / 704 (those read BTC off its 30-day high, the 1D EMAs, crash state).")
x72 = pd.to_numeric(F.entry_btc_above72_pct, errors="coerce")
for cut in (46.6, 50.0):
    z = (x72 <= cut).values
    g, k_ = F[z], F[~z & x72.notna().values]
    run = (F.assign(z=z).sort_values("te").z.astype(int).diff().fillna(1) != 0).cumsum()
    say(f"cut ≤ {cut:g}: zone {len(g)} · {g.W.mean():.0%} · {g.net.mean():+.2f} (master {int((g.src == 'master').sum())} · {g[g.src == 'master'].W.mean():.0%} / batch "
        f"{int((g.src == 'batch').sum())} · {g[g.src == 'batch'].W.mean():.0%}) · {g.day.nunique()} UTC days · rest {len(k_)} · {k_.W.mean():.0%} · {k_.net.mean():+.2f} · "
        f"losers in zone {int((~g.W).sum())} of {int((~F.W & x72.notna()).sum())}")
# backtest: rebuild the stamp from BTC 5m (engine: 1000 5m bars, EMA20 seeded at the first, 864 closed bars) at each backtest entry
k5 = pd.read_pickle(os.path.join(D28, "btc_5m_2024.pkl")).drop_duplicates("open_time").sort_values("open_time")
kt, kc = k5.open_time.values.astype("int64"), k5.c.values.astype(float)


def above72(te):
    j = int(np.searchsorted(kt, (te // 300_000) * 300_000))      # bars that OPENED before the entry bar = closed
    cl = kc[max(j - 999, 0): j]
    if len(cl) < 940:
        return np.nan
    e_ = cl[0]; fl = []
    for c_ in cl:
        e_ = c_ * (2 / 21) + e_ * (19 / 21); fl.append(c_ > e_)
    return 100.0 * sum(fl[-864:]) / 864


F["a72_rebuilt"] = [above72(int(t)) for t in F.real_te]
okp = F.a72_rebuilt.notna() & x72.notna()
say(f"parity, rebuilt vs stamp on {int(okp.sum())} real fills: mean |Δ| {np.abs(F.a72_rebuilt[okp] - x72[okp]).mean():.2f} pts · corr "
    f"{np.corrcoef(F.a72_rebuilt[okp], x72[okp])[0, 1]:.3f} · same side of 46.6 {int(((F.a72_rebuilt[okp] <= 46.6) == (x72[okp] <= 46.6)).sum())} / {int(okp.sum())}")
Bt = pd.read_csv(os.path.join(R, "reports", "FLATBASE_NOPROGRESS_STOP_2026-11-27_data", "base.csv"))
Bt = Bt[Bt.src == "BT"].copy()
Bt["a72"] = [above72(int(t)) for t in Bt.te]
Bt["W"] = Bt.net > 0
Bt["day"] = (Bt.te // DAY).astype("int64")
Bt["half"] = pd.to_datetime(Bt.te, unit="ms").dt.strftime("%Y-H") + np.where(pd.to_datetime(Bt.te, unit="ms").dt.month <= 6, "1", "2")
say(f"backtest (base.csv, {len(Bt)} kept · price TP +5 / stop +10 / 72 h era · secondary cross-check, refute-only): scored {int(Bt.a72.notna().sum())}")
say("| cut | zone N · WR · avg | rest N · WR · avg | zone 95 % hi (day bootstrap) · P(avg<0) | per half-year zone avg (N) vs rest |")
say("|---|---|---|---|---|")
for cut in (46.6, 50.0, 40.0):
    z = Bt.a72 <= cut
    g, k_ = Bt[z], Bt[~z & Bt.a72.notna()]
    hi, pn = boot_hi(g.net.values, g.day.values)
    hh = " · ".join(f"{h} {gg[gg.a72 <= cut].net.mean():+.2f} ({int((gg.a72 <= cut).sum())}) vs {gg[gg.a72 > cut].net.mean():+.2f}" for h, gg in Bt.groupby("half"))
    say(f"| ≤ {cut:g} | {len(g)} · {g.W.mean():.0%} · {g.net.mean():+.2f} | {len(k_)} · {k_.W.mean():.0%} · {k_.net.mean():+.2f} | {hi:+.2f} · {pn:.2f} | {hh} |")
bd0, bd1 = pd.to_datetime(Bt.te.min(), unit="ms").normalize(), pd.to_datetime(Bt.tx.max(), unit="ms").normalize()
a0 = dpath(Bt, bd0, bd1)
a1 = dpath(Bt[~(Bt.a72 <= 46.6)], bd0, bd1)
say(f"backtest DCR one size 0.2 ({(bd1 - bd0).days + 1} days): today {len(Bt)} · {Bt.net.mean():+.2f} · {a0[0]:+.3f} %/day · DD {a0[1]:.1f} · worst day {a0[2]:.1f} → "
    f"block ≤ 46.6: {int((~(Bt.a72 <= 46.6)).sum())} · {Bt.net[~(Bt.a72 <= 46.6)].mean():+.2f} · {a1[0]:+.3f} · DD {a1[1]:.1f} · worst {a1[2]:.1f}")

# ───────────────────────── exit side (the larger realised loss side by the DL 406 pointer) — two-sided, live-stopped cohort first
say("\n## 8 · Exit side, two-sided (lower TP T, gross; a live-stopped loser is SAVED when its REACH before the stop ≥ T; every winner books T "
    "instead of ≈ +4.94; fees 0.09; no funding; REACH from 5m / 1m bars, TP assumed to fill first) — prior DL 603 / 679 refuted lower TPs on the backtest")
say("| T % | losers saved (of 8) | Δ saved pts | winners cut pts | Δ total pts | Δ per fill | batch Δ | master Δ |")
say("|---|---|---|---|---|---|---|---|")
for T in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
    sv = F[~F.W & (F.reach >= T)]
    d_sv = ((T - 0.09) - sv.net).sum()
    d_w = ((T - 0.09) - F.net[F.W]).sum()
    tot = d_sv + d_w
    bt_ = ((T - 0.09) - F[(F.src == "batch") & ((~F.W & (F.reach >= T)) | F.W)].net).sum()
    ms_ = ((T - 0.09) - F[(F.src == "master") & ((~F.W & (F.reach >= T)) | F.W)].net).sum()
    say(f"| {T:g} | {len(sv)} | {d_sv:+.1f} | {d_w:+.1f} | {tot:+.1f} | {tot / len(F):+.2f} | {bt_:+.1f} | {ms_:+.1f} |")

# ───────────────────────── re-open triggers
say("\n## 6 · Re-open triggers")
k = F[(F.te >= ms("2026-11-27 16:00")) & (F.kind.astype(str).str.startswith("kept"))].sort_values("te").head(10)
say(f"DL 652 (the next 10 kept REAL fills from ME 11-27 16:00 < 60 % WR → re-open): {len(k)} fills · {k.W.mean():.0%} → "
    + ("FIRED" if len(k) == 10 and k.W.mean() < 0.6 else ("not fired" if len(k) == 10 else "still counting")))
nn = F[(F.era == "B29")]
say(f"DL 672 (≥ 10 new 'below EMA20 ∧ noisy' fills while BTC > −20 % off its 30-day high): the 2 new fills sit at BTC "
    + ", ".join(f"{v:.1f} %" for v in nn.m_btc_dd30) + " → " + ("count +" + str(int((nn.m_btc_dd30 > -20).sum())) + " at most; not fired"))
say("DL 704 offered off rule (next 15 frozen-rule fills WR < 60 % ∧ avg < 0): NOT registered (operator) — informative count since 12-10: "
    f"{len(nn)} · {nn.W.mean():.0%} · {nn.net.mean():+.2f}")
say("FBX_RISK (DL 679): froze SWITCH CANDIDATE 11-30, declined after the audit; no re-run (exit side, DL 603 / 679 / 704).")

F.drop(columns=[c for c in ent if c not in num + lev], errors="ignore").to_csv(os.path.join(OUT, "cohort.csv"), index=False)
with open(os.path.join(OUT, "tables.txt"), "w") as f:
    f.write("\n".join(P) + "\n")
