#!/usr/bin/env python3
"""B29 — FLATBASE_SHORT + DISTRIBUTION_SHORT PAUSE in the BTC bear-crash state: before (today) → after (pause), research only, NO bot change.

Candidate (operator 2026-12-11, definition FIXED, no re-fit): no NEW Flatbase / DIST entry on a UTC day when, on BTC's CLOSED daily bars,
  ① BEAR  daily EMA50 < EMA200 — services.market_crash leg ③ (its _ema, the engine's 400-bar 1d fetch → the last 399 closed days, ≥ 220 needed)
  ② CRASH last closed close ≤ −20 % below the max high of the 30 closed days ending with it — services.distribution.btc_dd30 (DL 651 read)
Both are the engine's own functions, imported unchanged; the state is known at 00:00 UTC and held for the whole day (both inputs change daily).
Unreadable → fail-open (trade). −15 / −25 % are sensitivity only.

Inputs: FB backtest reports/B29_FB_PARITY_2026-12-11_data/backtest_extended.csv (mode TODAY = today's stack; RULE545 cross-check) · DIST backtest
reports/B29_DIST_PARITY_2026-12-11_data/selected_rows.csv (kept) · FB real reports/B29_FB_WL_2026-12-11_data/cohort.csv · DIST real
reports/B29_DIST_WL_2026-12-11_data/kept_fills_summary.csv · book: reports/BATCH28_REVIEW_2026-12-09_data/today_stack.csv minus blk, DL 693 / 694
(as scripts/BATCH28_PORTFOLIO_2026-12-09.py) + the export exports_archive/scalpars_orders_paper_2026-12-11_14-12-49.csv fills after it.
One size: X = invest × 0.24375 × lev (FB 0.2 × 5, DIST 0.5 × 5, EXH 0.5 × 5, WILLY 0.75 × 5, ENCORE 0.3 × 5, HT 0.75 × 8). DCR over EVERY calendar day,
P&L on the close day. Output: reports/B29_SHORT_CRASH_PAUSE_2026-12-11.md (+ _data/)."""
import os, sys
import numpy as np, pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R)
from services.distribution import btc_dd30          # noqa: E402  (DL 651 engine read)
from services import market_crash as MC              # noqa: E402  (DL 693 engine read, leg ③)

DAY = 86_400_000
OUTD = os.path.join(R, "reports", "B29_SHORT_CRASH_PAUSE_2026-12-11_data"); os.makedirs(OUTD, exist_ok=True)
SF = 0.24375
X = dict(FLATBASE_SHORT=.2 * SF * 5, DISTRIBUTION_SHORT=.5 * SF * 5, EXHAUSTION_SHORT=.5 * SF * 5, FRENZY_WILLY=.75 * SF * 5,
         ENCORE_LONG=.3 * SF * 5, FRENZY_WILLY_HT=.75 * SF * 8)
RNG = np.random.default_rng(20261211)
L = []
def out(s=""):
    L.append(s); print(s)

# ── 1. the BTC daily state, engine functions ────────────────────────────────────────────────────────────────────────────────────────
b = pd.read_csv(os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "btc1d.csv")).sort_values("open_time")
rows = [[int(t), 0.0, float(h), float(l), float(c)] for t, h, l, c in b[["open_time", "h", "l", "c"]].values]
t0 = rows[0][0]; tend = rows[-1][0] + DAY
ST = {}
for i in range(len(rows) + 1):
    now = t0 + i * DAY                                   # 00:00 UTC of day i: rows[:i] are closed
    closed = rows[max(0, i - 399):i]                     # engine fetches 400 1d bars incl. the open one
    bear = None
    if len(closed) >= MC.D_SLOW + 20:
        dc = [r[4] for r in closed]; bear = MC._ema(dc, MC.D_FAST) < MC._ema(dc, MC.D_SLOW)
    dd = btc_dd30(rows[max(0, i - 40):i], now)           # engine fetches 40
    ST[now // DAY] = (bear, dd)
def paused(day, th=-20.0):
    bear, dd = ST.get(int(day), (None, None))
    return bool(bear is True and dd is not None and dd <= th + 1e-12)
def state_series(th=-20.0):
    return pd.Series({d: paused(d, th) for d in ST})

# ── helpers ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def path(te_day, tx_day, net, x, d0, d1):
    """one-size daily compound over every calendar day d0..d1 (day numbers), P&L on the close day"""
    D = np.arange(d0, d1 + 1)
    r = pd.Series(np.asarray(net, float) * x / 100.0).groupby(np.asarray(tx_day, int)).sum().reindex(D).fillna(0.0).values
    e = np.r_[1.0, np.cumprod(1 + r)]
    dcr = (e[-1] ** (1 / len(D)) - 1) * 100 if e[-1] > 0 else -100.0
    return dcr, (e / np.maximum.accumulate(e) - 1).min() * 100, min(r.min(), 0) * 100, (e[-1] - 1) * 100
def boot(net, day, n=4000, q=(5, 95)):
    net = np.asarray(net, float); day = np.asarray(day)
    if len(net) == 0: return (np.nan, np.nan)
    u = np.unique(day); idx = [np.where(day == d)[0] for d in u]; s = np.array([net[i].sum() for i in idx]); c = np.array([len(i) for i in idx])
    k = RNG.integers(0, len(u), (n, len(u))); m = s[k].sum(1) / c[k].sum(1)
    return tuple(np.percentile(m, q))
def nwa(net):
    net = np.asarray(net, float)
    return f"{len(net)} · {(net > 0).mean():.0%} · {net.mean():+.2f}" if len(net) else "0"
def episodes(days):
    """contiguous paused-day runs → (raw runs, runs merged over gaps ≤ 3 days)"""
    days = sorted(set(int(d) for d in days)); raw = []; mer = []
    for d in days:
        if raw and d - raw[-1][1] == 1: raw[-1][1] = d
        else: raw.append([d, d])
        if mer and d - mer[-1][1] <= 4: mer[-1][1] = d
        else: mer.append([d, d])
    return raw, mer
def fmt_day(d): return pd.Timestamp(int(d) * DAY, unit="ms").strftime("%Y-%m-%d")

def block_rows(name, G, x, d0, d1, th=-20.0):
    """G: DataFrame te_day, tx_day, net. returns one before/after row + the paused cohort"""
    P = G.te_day.map(lambda d: paused(d, th)).values
    A = G[~P]; C = G[P]
    bd = path(G.te_day, G.tx_day, G.net, x, d0, d1); ad = path(A.te_day, A.tx_day, A.net, x, d0, d1)
    sday = [d for d in range(d0, d1 + 1) if paused(d, th)]
    lo, hi = boot(C.net, C.te_day)
    return dict(block=name, before=nwa(G.net), b_sum=round(G.net.sum(), 1), b_dcr=bd[0], b_dd=bd[1], b_worst=bd[2],
                after=nwa(A.net), a_sum=round(A.net.sum(), 1), a_dcr=ad[0], a_dd=ad[1], a_worst=ad[2],
                paused_days=len(sday), off_days=int(C.te_day.nunique()), cohort=nwa(C.net), ci=f"{lo:+.2f} … {hi:+.2f}" if len(C) else "–",
                days=d1 - d0 + 1)
def table(rows):
    out("| block | days | BEFORE N · WR · avg | Σ % | DCR %/day | max DD | worst day | AFTER N · WR · avg | Σ % | DCR %/day | max DD | worst day | paused days | days a fill was blocked | paused cohort N · WR · avg | 90 % day CI |")
    out("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        out(f"| {r['block']} | {r['days']} | {r['before']} | {r['b_sum']:+.1f} | {r['b_dcr']:+.3f} | {r['b_dd']:.1f} % | {r['b_worst']:.1f} % | {r['after']} | {r['a_sum']:+.1f} | "
            f"{r['a_dcr']:+.3f} | {r['a_dd']:.1f} % | {r['a_worst']:.1f} % | {r['paused_days']} | {r['off_days']} | {r['cohort']} | {r['ci']} |")

def halves(d0, d1):
    s = pd.Timestamp(d0 * DAY, unit="ms"); res = []
    y, h = s.year, (1 if s.month <= 6 else 2)
    while True:
        a = pd.Timestamp(y, 1 if h == 1 else 7, 1); z = pd.Timestamp(y, 7, 1) if h == 1 else pd.Timestamp(y + 1, 1, 1)
        da, dz = max(int(a.value // 10**6 // DAY), d0), min(int(z.value // 10**6 // DAY) - 1, d1)
        if da > d1: break
        res.append((f"{y}-H{h}", da, dz)); y, h = (y, 2) if h == 1 else (y + 1, 1)
    return res

# ── 0. state checks vs the stamped columns ───────────────────────────────────────────────────────────────────────────────────
FBB = pd.read_csv(os.path.join(R, "reports", "B29_FB_PARITY_2026-12-11_data", "backtest_extended.csv"))
DS = pd.read_csv(os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "selected_rows.csv"))
for G, tc in ((FBB, "te"), (DS, "entry_ms")):
    G["te_day"] = (G[tc] // DAY).astype(int)
FBB["tx_day"] = (FBB.tx // DAY).astype(int)
DS["tx_day"] = (DS.LIVE_x.fillna(DS.entry_ms + DAY) // DAY).astype(int)
out("# B29 — FLATBASE + DIST pause in the BTC bear-crash state: before → after (2026-12-11, research only, NO bot / config change)")
out()
out("Script: scripts/B29_SHORT_CRASH_PAUSE_2026-12-11.py · state = `services.market_crash` leg ③ (`_ema`, BTC 1d EMA50 < EMA200, the engine's 400-bar fetch)"
    " ∧ `services.distribution.btc_dd30` ≤ −20 % (DL 651 read), both on closed daily bars, imported unchanged; fail-open when unreadable.")
out()
mm = []
for nm, G, bc in (("FB backtest", FBB, "bull1d"), ("DIST backtest", DS, "bull")):
    eb = G.te_day.map(lambda d: ST.get(d, (None, None))[0]); ed = G.te_day.map(lambda d: ST.get(d, (None, None))[1])
    m1 = int(((eb == True) != (~G[bc].astype(bool))).sum()); m2 = int((np.abs(ed.astype(float) - G.dd30) > 0.01).sum())
    mm.append(f"{nm}: trend mismatches vs stamped `{bc}` {m1} / {len(G)}, dd30 mismatches (> 0.01 pt) {m2} / {len(G)}")
out("**State check vs the studies' stamped columns:** " + " · ".join(mm))
out()

# ── 1. backtests ───────────────────────────────────────────────────────────────────────────────────────────────────────────
FBT = FBB[FBB["mode"] == "TODAY"].copy(); FBR = FBB[FBB["mode"] == "RULE545"].copy()
DK = DS[DS.kept.astype(bool)].copy()
FB_DES = (pd.Timestamp("2024-11-15").value // 10**6, pd.Timestamp("2026-11-13 14:10").value // 10**6)
DI_DES = pd.Timestamp("2025-07-01").value // 10**6
res_half = {}
for nm, G, x, tc, des in (("FLATBASE_SHORT — backtest TODAY stack (HH off, NEAR_BASE, FUNDING_ABOVE_BASE, confirm close; net TP / stop +10 / real funding)", FBT, X["FLATBASE_SHORT"], "te", "FB"),
                          ("DISTRIBUTION_SHORT — backtest kept (RSI1h ≥ 74.07 + DL 651; Exit B)", DK, X["DISTRIBUTION_SHORT"], "entry_ms", "DI")):
    d0, d1 = int(G.te_day.min()), int(max(G.tx_day.max(), G.te_day.max()))
    out(f"## ① {nm}"); out()
    rows_ = []
    for h, a, z in halves(d0, d1):
        g = G[(G.te_day >= a) & (G.te_day <= z)]
        zz = max(z, int(g.tx_day.max())) if len(g) else z
        rows_.append(block_rows(h, g, x, a, zz))
    if des == "FB":
        D_ = G[(G[tc] >= FB_DES[0]) & (G[tc] < FB_DES[1])]; H_ = G[(G[tc] < FB_DES[0]) | (G[tc] >= FB_DES[1] + 600_000)]
        rows_.append(block_rows("DESIGN 2024-11-15 → 2026-11-13", D_, x, int(D_.te_day.min()), int(D_.tx_day.max())))
        h1 = H_[H_[tc] < FB_DES[0]]; h2 = H_[H_[tc] >= FB_DES[1]]
        rows_.append(block_rows("HOLDOUT H-2024 (< 2024-11-15)", h1, x, int(h1.te_day.min()), int(h1.tx_day.max())))
        rows_.append(block_rows("HOLDOUT H-FWD (≥ 2026-11-13 14:20)", h2, x, int(h2.te_day.min()), int(max(h2.tx_day.max(), h2.te_day.max()))))
    else:
        D_ = G[G[tc] < DI_DES]; H_ = G[G[tc] >= DI_DES]
        rows_.append(block_rows("DESIGN < 2025-07", D_, x, int(D_.te_day.min()), int(DI_DES // DAY) - 1))
        rows_.append(block_rows("HOLDOUT ≥ 2025-07", H_, x, int(DI_DES // DAY), d1))
    cut = int(pd.Timestamp("2026-11-18").value // 10**6)
    g1 = G[G[tc] < cut]; g2 = G[G[tc] >= cut]
    rows_.append(block_rows("PRE-READ entries < 2026-11-18", g1, x, d0, int(g1.tx_day.max())))
    rows_.append(block_rows("THIS BATCH's days 11-18 → 12-11 (backtest)", g2, x, int(cut // DAY), d1))
    rows_.append(block_rows("ALL", G, x, d0, d1))
    table(rows_); res_half[des] = rows_
    hy = [r for r in rows_ if "-H" in r["block"]]
    ch = [r for r in hy if r["off_days"] > 0]
    out()
    out(f"Half-years where the pause blocked ≥ 1 fill: {len(ch)} of {len(hy)} · after better on DCR in {sum(r['a_dcr'] > r['b_dcr'] + 1e-9 for r in ch)}, "
        f"on max DD in {sum(r['a_dd'] > r['b_dd'] + 1e-9 for r in ch)}, on worst day in {sum(r['a_worst'] > r['b_worst'] + 1e-9 for r in ch)} (of {len(ch)}).")
    # sensitivity
    out(); out("Sensitivity (NOT for picking — the −20 % definition is fixed): ALL block")
    out("| crash cut | paused cohort | 90 % day CI | DCR before → after | max DD before → after |"); out("|---|---|---|---|---|")
    for th in (-15.0, -20.0, -25.0):
        r = block_rows("ALL", G, x, d0, d1, th)
        out(f"| ≤ {th:.0f} % | {r['cohort']} | {r['ci']} | {r['b_dcr']:+.3f} → {r['a_dcr']:+.3f} | {r['b_dd']:.1f} → {r['a_dd']:.1f} % |")
    # expectancy bar on the paused cohort (ALL)
    P = G.te_day.map(paused).values; C = G[P]; K_ = G[~P]
    w = G.net[G.net > 0].mean(); l = -G.net[G.net <= 0].mean(); be = l / (w + l)
    raw, mer = episodes([d for d in range(d0, d1 + 1) if paused(d)])
    epi = np.zeros(len(C), int)
    for j, (a, z) in enumerate(mer):
        epi[(C.te_day.values >= a) & (C.te_day.values <= z)] = j
    lo95 = boot(C.net, epi, q=(2.5, 97.5)); lo90 = boot(C.net, epi)
    ne = len(set(epi)); per = pd.Series(C.net.values).groupby(epi).sum()
    loss = -per[per < 0].sum()
    out(); out(f"**Expectancy bar on the paused cohort (ALL):** N {len(C)} · WR {(C.net > 0).mean():.0%} vs breakeven {be:.0%} (all kept fills) · avg {C.net.mean():+.2f} · "
               f"episode-clustered 95 % CI {lo95[0]:+.2f} … {lo95[1]:+.2f} (90 % {lo90[0]:+.2f} … {lo90[1]:+.2f}) · episodes with fills {ne} of {len(mer)} paused episodes "
               f"(raw runs {len(raw)}; merged over gaps ≤ 3 days) · positive episodes {int((per > 0).sum())} of {ne} · largest single-episode share of the cohort's gross episode loss "
               f"{(-per[per < 0].min() / loss * 100 if loss > 0 else 0):.0f} % · kept-outside avg {K_.net.mean():+.2f}")
    out(); out("Paused episodes with fills (merged):"); out()
    out("| episode | days paused | fills | WR | avg | Σ % |"); out("|---|---|---|---|---|---|")
    for j, (a, z) in enumerate(mer):
        g = C[epi == j] if j in set(epi) else C.iloc[0:0]
        if len(g): out(f"| {fmt_day(a)} → {fmt_day(z)} | {sum(paused(d) for d in range(a, z + 1))} | {len(g)} | {(g.net > 0).mean():.0%} | {g.net.mean():+.2f} | {g.net.sum():+.1f} |")
    out()
    if des == "FB":
        out("Cross-check RULE545 stack (the 545's filters, HH refused; today's pricer `net`): paused " + nwa(FBR[FBR.te_day.map(paused)].net) +
            f" · 90 % day CI {'%+.2f … %+.2f' % boot(FBR[FBR.te_day.map(paused)].net, FBR[FBR.te_day.map(paused)].te_day)} · rest " + nwa(FBR[~FBR.te_day.map(paused)].net))
        out()

# ── 2. switch behaviour ──────────────────────────────────────────────────────────────────────────────────────────────────────
S = state_series(); ds0 = int(pd.Timestamp("2023-07-01").value // 10**6 // DAY); dsN = max(ST)
Sx = S[(S.index >= ds0) & (S.index <= dsN)]
raw, mer = episodes(Sx[Sx].index)
out("## ③ The switch's behaviour (2023-07-01 → 2026-12-11)"); out()
out(f"ON {int(Sx.sum())} of {len(Sx)} days ({Sx.mean():.1%}) · {len(raw)} raw runs / {len(mer)} episodes (gaps ≤ 3 days merged):")
out(); out("| episode | ON days | BTC dd30 at start | min dd30 |"); out("|---|---|---|---|")
for a, z in mer:
    dd = [ST[d][1] for d in range(a, z + 1)]
    out(f"| {fmt_day(a)} → {fmt_day(z)} | {sum(paused(d) for d in range(a, z + 1))} | {ST[a][1]:.1f} % | {min(dd):.1f} % |")
M = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), usecols=["era", "opened_at"], low_memory=False)
M["d"] = pd.to_datetime(M.opened_at, format="mixed").map(lambda t: int(t.value // 10**6 // DAY))
out(); out("Master batches (MASTER_POOL_stacked era span, entry days) — days the switch is ON:"); out()
out("| era | span | days | ON days |"); out("|---|---|---|---|")
for e, g in M.groupby("era"):
    a, z = int(g.d.min()), int(g.d.max())
    out(f"| {e} | {fmt_day(a)} → {fmt_day(z)} | {z - a + 1} | {sum(paused(d) for d in range(a, z + 1))} |")
bd0, bd1 = int(pd.Timestamp("2026-11-18").value // 10**6 // DAY), int(pd.Timestamp("2026-12-11").value // 10**6 // DAY)
out(f"| B28+B29 (this batch) | 2026-11-18 → 2026-12-11 | {bd1 - bd0 + 1} | {sum(paused(d) for d in range(bd0, bd1 + 1))} |")
out()

# ── 4. real fills ────────────────────────────────────────────────────────────────────────────────────────────────────────────
FR = pd.read_csv(os.path.join(R, "reports", "B29_FB_WL_2026-12-11_data", "cohort.csv"), usecols=["src", "era", "pair", "te", "tx", "net"])
FR["te_day"] = (FR.te // DAY).astype(int); FR["tx_day"] = (FR.tx.fillna(FR.te) // DAY).astype(int)
DR = pd.read_csv(os.path.join(R, "reports", "B29_DIST_WL_2026-12-11_data", "kept_fills_summary.csv"))
DR["te_day"] = pd.to_datetime(DR.opened_at).map(lambda t: int(t.value // 10**6 // DAY)); DR["tx_day"] = pd.to_datetime(DR.closed_at, format="mixed").map(lambda t: int(t.value // 10**6 // DAY))
out("## ② Real fills (today's stack)"); out()
rr = []
for e, g in FR[FR.src == "master"].groupby("era"):
    rr.append(block_rows(f"FB master {e}", g, X["FLATBASE_SHORT"], int(g.te_day.min()), int(g.tx_day.max())))
g = FR[FR.src == "master"]; rr.append(block_rows("FB master all (DCR over its span)", g, X["FLATBASE_SHORT"], int(g.te_day.min()), int(g.tx_day.max())))
g = FR[FR.src == "batch"]; rr.append(block_rows("FB this batch 11-18 → 12-11", g, X["FLATBASE_SHORT"], bd0, bd1))
rr.append(block_rows("DIST this batch 11-18 → 12-11", DR, X["DISTRIBUTION_SHORT"], bd0, bd1))
table(rr); out()
out("DIST master per batch is not re-read: the switch is OFF on every master day (③), so master DIST after = before.")
out()

# ── 5. whole book this batch ─────────────────────────────────────────────────────────────────────────────────────────────────
OUT28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
T = pd.read_csv(os.path.join(OUT28, "today_stack.csv")); T = T[T.blk.isna()].copy()
for c in ("op", "cl"): T[c] = pd.to_datetime(T[c], format="mixed")
te = np.array([x.value // 10**6 for x in T.op])
bb = pd.read_pickle(os.path.join(OUT28, "crash_multi_state.pkl")); bt = bb.index.values
T["crash"] = bb.crash.values[np.clip(np.searchsorted(bt, (te // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(bt) - 1)]
Fu = pd.read_pickle(os.path.join(OUT28, "btc_funding_2024.pkl")).sort_values("t")
T["crowd"] = Fu.r.values[np.clip(np.searchsorted(Fu.t.values, te, side="right") - 1, 0, len(Fu) - 1)] < 0
LONGS = ["FRENZY_WILLY_HT", "FRENZY_WILLY", "ENCORE_LONG"]
T = T[~(T.crash & T.s.isin(LONGS)) & ~(T.crowd & (T.s == "EXHAUSTION_SHORT"))]
OTH = ["EXHAUSTION_SHORT", "FRENZY_WILLY_HT", "FRENZY_WILLY", "ENCORE_LONG"]
B = T[T.s.isin(OTH)][["s", "pair", "op", "cl", "net"]].copy()
E = pd.read_csv(os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-11_14-12-49.csv"),
                usecols=["pair", "status", "entry_strategy", "opened_at", "closed_at", "pnl_percentage"])
E["op"] = pd.to_datetime(E.opened_at, format="mixed"); E["cl"] = pd.to_datetime(E.closed_at, format="mixed")
E = E[(E.status == "CLOSED") & E.entry_strategy.isin(OTH) & (E.op > T.op.max())]
B = pd.concat([B, E.rename(columns={"entry_strategy": "s", "pnl_percentage": "net"})[["s", "pair", "op", "cl", "net"]]], ignore_index=True)
B["te_day"] = B.op.map(lambda t: int(t.value // 10**6 // DAY)); B["tx_day"] = B.cl.map(lambda t: int(t.value // 10**6 // DAY))
fb = FR[FR.src == "batch"].assign(s="FLATBASE_SHORT")[["s", "pair", "te_day", "tx_day", "net"]]
di = DR.assign(s="DISTRIBUTION_SHORT")[["s", "pair", "te_day", "tx_day", "net"]]
BOOK = pd.concat([B[["s", "pair", "te_day", "tx_day", "net"]], fb, di], ignore_index=True); BOOK["X"] = BOOK.s.map(X)
BOOK["P"] = BOOK.s.isin(["FLATBASE_SHORT", "DISTRIBUTION_SHORT"]) & BOOK.te_day.map(paused)
def bpath(G):
    D = np.arange(bd0, bd1 + 1)
    r = (G.net * G.X / 100).groupby(G.tx_day).sum().reindex(D).fillna(0).values; e = np.r_[1, np.cumprod(1 + r)]
    return (e[-1] ** (1 / len(D)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100, (G.net * G.X).sum()
out("## ② Whole book, this batch 11-18 → 12-11 (24 days; one size; HT 0.75 × 8×, Flatbase 0.2 × 5×, others × 5×)"); out()
out("| sleeve | N before → after | Σ acct % before → after | sleeve-alone DCR before → after | share of the book's Σ before → after |"); out("|---|---|---|---|---|")
A_ = BOOK[~BOOK.P]; tb, ta = (BOOK.net * BOOK.X).sum(), (A_.net * A_.X).sum()
for s in ["FRENZY_WILLY_HT", "EXHAUSTION_SHORT", "FRENZY_WILLY", "ENCORE_LONG", "DISTRIBUTION_SHORT", "FLATBASE_SHORT"]:
    g, h = BOOK[BOOK.s == s], A_[A_.s == s]
    sb, sa = (g.net * g.X).sum(), (h.net * h.X).sum()
    out(f"| {s} | {len(g)} → {len(h)} | {sb:+.1f} → {sa:+.1f} | {bpath(g)[0]:+.2f} → {bpath(h)[0] if len(h) else 0:+.2f} | {sb / tb:.0%} → {sa / ta:.0%} |")
b1, a1 = bpath(BOOK), bpath(A_)
out(f"| **BOOK** | {len(BOOK)} → {len(A_)} | {b1[3]:+.1f} → {a1[3]:+.1f} | **DCR {b1[0]:+.2f} → {a1[0]:+.2f} %/day · max DD {b1[1]:.1f} → {a1[1]:.1f} % · worst day {b1[2]:.1f} → {a1[2]:.1f} %** | |")
fd = BOOK[BOOK.s.isin(["FLATBASE_SHORT", "DISTRIBUTION_SHORT"])]
out(); out(f"FB + DIST together: before {nwa(fd.net)} · Σ acct {(fd.net * fd.X).sum():+.1f} % · DCR {bpath(fd)[0]:+.2f} %/day · DD {bpath(fd)[1]:.1f} % → after "
           f"{nwa(fd[~fd.P].net)} (paused {int(fd.P.sum())} fills, {int(fd[fd.P].te_day.nunique())} entry days, {sum(paused(d) for d in range(bd0, bd1 + 1))} of 24 days ON)")
out()
open(os.path.join(OUTD, "tables.md"), "w").write("\n".join(L) + "\n")
BOOK.to_csv(os.path.join(OUTD, "book_b29.csv"), index=False)
pd.DataFrame([dict(day=fmt_day(d), bear=v[0], dd30=v[1], paused=paused(d)) for d, v in sorted(ST.items())]).to_csv(os.path.join(OUTD, "btc_state_daily.csv"), index=False)
