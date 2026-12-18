#!/usr/bin/env python3
"""Sizing per ACTIVE sleeve at TODAY's sizes (operator 2026-12-18: "show me the sizing per active sleeve please, the analysis" · "max drawdown etc").
Re-runs the DL 716 three limits (SIZING_THREE_LIMITS_2026-12-10) with the fills through 12-18 and for every active sleeve (HT · WILLY · EXH · DIST ·
ENCORE · Flatbase; NOSPOT off since DL 779):
 ① EDGE — real kept fills (master on today's stack + the 11-18 → 12-18 batch on today's filters, 'admitted' priced rows out): growth-optimal Kelly K
    (multiple of today's size), its bootstrap 5th pct, and the CLAUDE.md binary Kelly at the one-sided 95 % Wilson WR floor.
 ② LIQUIDATION — max leverage with liquidation (100/L − 0.5 % maintenance) ≥ 2 pts beyond the backstop (max stop + 0.5).
 ③ WORST DAY ≥ −20 % — the batch book (this sleeve × K, others at today's size) and the sleeve's backtest at today's size.
Drawdowns: batch (per sleeve and book, today's size, every calendar day 11-18 → 12-18) and backtest per sleeve (uncapped) plus ONE combined
backtest book 2025-02-03 → 2026-11-13 (all sleeves with a backtest file, ≤ 4 open positions, a fill opened while 4 are open is skipped).
Caveats: backtests are older-stack files (HT + MARKET_CRASH, WILLY + MARKET_CRASH, EXH + CROWDED_SHORTS — later EXH / DIST blocks DL 650 / 651 / 761
not applied; DIST = the L1 + RSI ≥ 74.07 rule at the EXH exit with no exit time in the file → closed 12 h after entry, an assumption); Flatbase has
no per-fill backtest file with net % (2-yr summary 619 · 74 % · +0.97 quoted only); ENCORE = the crash-guarded one-per-coin set (ENCORE_SIZE_SCAN).
Per-fill Kelly treats fills as independent; clustered stops → true Kelly lower. Research only, no bot change."""
import os, sys, importlib
from math import sqrt
import numpy as np, pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(R, "scripts"))
O = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
TS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "reports", "SIZING_PER_SLEEVE_2026-12-18_today_stack.csv")   # 12-18 batch on today's stack (B30_TODAY_STACK rebuild, NOSPOT 0.2; frozen copy)
rng = np.random.default_rng(20261218); KS = np.arange(0.05, 60.0001, 0.05); SLOT = 0.24375; BOOK = 4; BUDGET = -20.0
# today's sizes (trading_config.json 12-18, after DL 780 / 783): invest, leverage, max own stop (price %)
CFG = {"FRENZY_WILLY_HT": (0.75, 8, 4.0), "FRENZY_WILLY": (0.75, 5, 4.0), "EXHAUSTION_SHORT": (0.5, 5, 6.0),
       "DISTRIBUTION_SHORT": (0.5, 5, 6.0), "ENCORE_LONG": (0.75, 5, 10.0), "FLATBASE_SHORT": (0.2, 1, 10.0)}
NAME = {"FRENZY_WILLY_HT": "HT", "FRENZY_WILLY": "WILLY", "EXHAUSTION_SHORT": "EXH", "DISTRIBUTION_SHORT": "DIST", "ENCORE_LONG": "ENCORE", "FLATBASE_SHORT": "Flatbase"}
X0 = {s: i * SLOT * l for s, (i, l, _) in CFG.items()}
out = []
def P(s=""): print(s); out.append(s)

def kstar(x):
    G = np.array([np.mean(np.log(np.maximum(1 + K * x, 1e-12))) for K in KS]); return 0.0 if G.max() <= 0 else KS[int(np.argmax(G))]
def wil(k, n, z=1.645):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - r) / d
def stats(r):                                        # daily account returns → DCR %/day, max DD %, worst day %
    e = np.r_[1, np.cumprod(1 + np.clip(r, -0.99, None))]
    return (e[-1] ** (1 / len(r)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100, r.min() * 100
def daily(cl_ms, net, x, d0=None, d1=None):
    day = pd.to_datetime(np.asarray(cl_ms), unit="ms").normalize()
    s = pd.Series(np.asarray(net) * np.asarray(x) / 100, index=day).groupby(level=0).sum()
    return s.reindex(pd.date_range(d0 or s.index.min(), d1 or s.index.max()), fill_value=0.0).values
def book_cap(op, cl):
    keep, open_ = [], []
    for i in np.argsort(op, kind="stable"):
        open_ = [c for c in open_ if c > op[i]]
        if len(open_) < BOOK: keep.append(i); open_.append(cl[i])
    return np.array(sorted(keep), int)

# ---------- real fills ----------
T = pd.read_csv(TS); T = T[T.blk.isna() & (T.note != "admitted") & T.s.isin(CFG)].copy()
T["op"] = pd.to_datetime(T.o, format="mixed").values.astype("datetime64[ms]").astype(np.int64); T["clm"] = pd.to_datetime(T.cl, format="mixed").values.astype("datetime64[ms]").astype(np.int64)
T["X"] = T.s.map(X0)
D0, D1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-18")
H = pd.read_csv(os.path.join(O, "ht_cohort.csv"), low_memory=False); H = H[H.blk.isna() & (H.era != "B28")]
FB = pd.read_csv(os.path.join(O, "fb_cohort.csv"), low_memory=False); FB = FB[FB.src == "master"]
m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False)
WM = m[(m.entry_strategy == "FRENZY_WILLY") & m.stack_keep.astype(bool)]
MASTER = {"FRENZY_WILLY_HT": H.net.values, "FLATBASE_SHORT": FB.net.values, "FRENZY_WILLY": pd.to_numeric(WM.stack_pct, errors="coerce").dropna().values}

# ---------- backtests (open ms, close ms, net %) ----------
b = pd.read_pickle(os.path.join(O, "crash_multi_state.pkl")); bt = b.index.values
def crash_at(ms):
    ms = np.asarray(ms, np.int64); i = np.clip(np.searchsorted(bt, (ms // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(bt) - 1)
    return b.crash.values[i] & (ms >= bt[0])
BT = {}
h = pd.read_csv(os.path.join(O, "ht_bt_btc.csv")); h = h[~crash_at(h.te.values)]; BT["FRENZY_WILLY_HT"] = (h.te.values, h.xt.values, h.net.values)
w = pd.read_csv(os.path.join(R, "reports", "BASELINE_TRADES_WILLY_HT_2026-11-18.csv")); w = w[(w.sleeve == "FRENZY_WILLY") & ~crash_at(w.entry_ms.values)]
BT["FRENZY_WILLY"] = (w.entry_ms.values, w.exit_ms.values, w.net.values)
e = pd.read_csv(os.path.join(O, "exh_combo_bt.csv")); e = e[~e.crowd]; BT["EXHAUSTION_SHORT"] = (e.entry_ms.values, e.xm.values, e.net.values)
d = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False)
d = d[(d.top_pos_chg4h <= -0.011) & (d.rsi1h >= 74.07)].dropna(subset=["net_LIVE"])
BT["DISTRIBUTION_SHORT"] = (d.entry_ms.values, d.entry_ms.values + 12 * 3_600_000, d.net_LIVE.values)
SE = importlib.import_module("ENCORE_EXIT_SEARCH_2026-12-18")
hi = pd.read_pickle(os.path.join(R, "reports", "ENCORE_PRESS_WINNER_2026-12-18_data", "hi.pkl"))
hi["era"] = np.where(hi.nm == "OOS", "2021-24", "2025-26")
en = pd.concat([SE.one(hi[hi.era == x], "TODAY") for x in ("2025-26", "2021-24")])
BT["ENCORE_LONG"] = (en.ent_t.values, (en.ent_t + en.TODAY_h * 3.6e6).values.astype(np.int64), en.TODAY.values)

P("# Sizing per active sleeve at today's sizes — 2026-12-18\n")
P(f"Script: scripts/SIZING_PER_SLEEVE_2026-12-18.py (re-run of DL 716's three limits with fills through 12-18, every active sleeve). "
  "K = multiple of today's size. Batch = 11-18 → 12-18 on today's filters and sizes (in-sample for the filters built on it: 30–50 % haircut). "
  "Worst-day budget −20 % of the account. Caveats in the script docstring (older-stack backtests; DIST close time assumed; Flatbase has no per-fill backtest).\n")
P("## ① Today's sizes\n")
P("| Sleeve | Invest × lev | Margin (% of account) | Position size = margin × leverage (% of account) | Max stop | One full stop (% of account) | Liquidation at |")
P("|---|---|---|---|---|---|---|")
for s, (i, l, st) in CFG.items():
    P(f"| {NAME[s]} | {i} × {l}× | {i * SLOT * 100:.0f} % | {X0[s] * 100:.0f} % | −{st:.0f} % | {st * X0[s]:.1f} % | {'≈ −' + format(100 / l - 0.5, '.1f') + ' % (stop + ' + format(100 / l - 0.5 - st, '.1f') + ' pts)' if l > 1 else 'none in range'} |")

P("\n## ② Edge on real fills (master + batch) → Kelly\n")
P("| Sleeve | Real fills (master + batch) | WR | Avg % | Breakeven WR | WR floor (95 %) | Full Kelly K | K, 5th pct | Wilson-floor Kelly K | ½ × K 5th pct → leverage at today's invest |")
P("|---|---|---|---|---|---|---|---|---|---|")
SUM = {}
for s in CFG:
    g = T[T.s == s]; ev = np.r_[MASTER.get(s, np.array([])), g.net.values]; n = len(ev); x0 = X0[s]; i, l, st = CFG[s]
    row = dict(n=n)
    if n >= 10:
        k_ = int((ev > 0).sum()); aw, al = ev[ev > 0].mean(), -ev[ev <= 0].mean(); be = al / (aw + al); fl = wil(k_, n)
        kr = kstar(ev / 100 * x0); k5 = np.percentile([kstar(rng.choice(ev, n) / 100 * x0) for _ in range(1000)], 5)
        bb = aw / al; kw = max(fl - (1 - fl) / bb, 0) / (al * x0) * 100
        row.update(kr=kr, k5=k5, kw=kw)
        P(f"| {NAME[s]} | {n} ({len(MASTER.get(s, []))} + {len(g)}) | {k_ / n:.0%} | {ev.mean():+.2f} | {be:.0%} | {fl:.0%} | {'≥ 60 (ceiling)' if kr >= KS[-1] - 1e-9 else format(kr, '.2f')} | {k5:.2f} | {kw:.2f} | {l * k5 / 2:.1f}× |")
    else:
        P(f"| {NAME[s]} | {n} ({len(MASTER.get(s, []))} + {len(g)}) | {(ev > 0).mean():.0%} | {ev.mean():+.2f} | — | — | too few | — | — | — |")
    SUM[s] = row

P("\n## ③ Drawdowns at today's size\n")
P("| Sleeve | Batch N · WR · avg | Batch %/day | Batch max DD | Batch worst day | Backtest N · avg | Backtest span | Backtest %/day | Backtest max DD | Backtest worst day | K at worst day −20 % (batch book · backtest) |")
P("|---|---|---|---|---|---|---|---|---|---|---|")
for s in CFG:
    g = T[T.s == s]; x0 = X0[s]
    a, dd, wd = stats(daily(g.clm, g.net, g.X, D0, D1)) if len(g) else (np.nan,) * 3
    kd = np.nan
    if len(g) >= 10:
        kd = 0.0
        for K in np.arange(0.05, 20.0001, 0.05):
            gg = T.copy(); gg.loc[gg.s == s, "X"] *= K
            if stats(daily(gg.clm, gg.net, gg.X, D0, D1))[2] < BUDGET: break
            kd = K
    if s in BT:
        op, cl, net = BT[s]; r = daily(cl, net, np.full(len(net), x0)); ba, bdd, bwd = stats(r)
        span = f"{pd.to_datetime(op.min(), unit='ms'):%Y-%m} → {pd.to_datetime(op.max(), unit='ms'):%Y-%m}"
        kb = BUDGET / bwd if bwd < 0 else np.nan; SUM[s]["kbt"] = kstar(net / 100 * x0)
        bt_txt = f"{len(net)} · {np.mean(net):+.2f} | {span} | {ba:+.2f} | {bdd:.0f} % | {bwd:.1f} %"
    else:
        kb = np.nan; bt_txt = "— (2-yr summary 619 · 74 % · +0.97, no per-fill file) | 2024-11 → 2026-11 | — | — | —"
    SUM[s].update(kd=kd, kb=kb)
    P(f"| {NAME[s]} | {len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f} | {a:+.2f} | {dd:.1f} % | {wd:.1f} % | {bt_txt} | "
      f"{'≥ 20 (ceiling)' if kd == kd and kd >= 19.99 else (format(kd, '.2f') if kd == kd else '—')} · {format(kb, '.2f') if kb == kb else '—'} |")

a, dd, wd = stats(daily(T.clm, T.net, T.X, D0, D1))
P(f"\n**Batch book, all active sleeves at today's sizes:** {len(T)} fills · {(T.net > 0).mean():.0%} · avg {T.net.mean():+.2f} · **{a:+.2f} %/day · max DD {dd:.1f} % · worst day {wd:.1f} %** "
  f"(31 calendar days; in-sample for the filters built on this batch).")

# ---------- combined backtest book ----------
B0, B1 = pd.Timestamp("2025-02-03").value // 10**6, pd.Timestamp("2026-11-14").value // 10**6
rows = []
for s, (op, cl, net) in BT.items():
    k = (op >= B0) & (op < B1); rows.append(pd.DataFrame(dict(s=s, op=op[k], cl=cl[k], net=net[k], X=X0[s])))
A = pd.concat(rows, ignore_index=True)
ki = book_cap(A.op.values, A.cl.values); K_ = A.iloc[ki]
P("\n## ④ Combined backtest book (2025-02-03 → 2026-11-13, HT · WILLY · EXH · DIST · ENCORE, today's sizes, ≤ 4 open positions)\n")
P("| Book | Fills kept | %/day | Max DD | Worst day |"); P("|---|---|---|---|---|")
for lab, G in (("Uncapped (every fill)", A), ("Through the live 4-position book", K_)):
    a, dd, wd = stats(daily(G.cl, G.net, G.X, pd.Timestamp("2025-02-03"), pd.Timestamp("2026-11-13")))
    P(f"| {lab} | {len(G)} | {a:+.2f} | {dd:.1f} % | {wd:.1f} % |")
P("\n| Sleeve inside the 4-position book | Kept / all | Avg % | Share of book $ |"); P("|---|---|---|---|")
tot = (K_.net * K_.X).sum()
for s in BT:
    kk = K_[K_.s == s]; P(f"| {NAME[s]} | {len(kk)} / {int((A.s == s).sum())} | {kk.net.mean():+.2f} | {(kk.net * kk.X).sum() / tot * 100:+.0f} % |")
K2 = K_.copy(); K2["day"] = pd.to_datetime(K2.cl, unit="ms").dt.normalize(); K2["acct"] = K2.net * K2.X
dser = K2.groupby("day").acct.sum(); rr = dser.reindex(pd.date_range("2025-02-03", "2026-11-13"), fill_value=0) / 100
eq = np.cumprod(1 + rr.values); ddv = eq / np.maximum.accumulate(eq) - 1; i_ = int(ddv.argmin()); j_ = int(np.argmax(eq[:i_ + 1]))
ww = K2[(K2.day > rr.index[j_]) & (K2.day <= rr.index[i_])]
P(f"\n**Where the book's max drawdown came from** ({rr.index[j_]:%Y-%m-%d} → {rr.index[i_]:%Y-%m-%d}, {ddv[i_] * 100:.1f} %): "
  + " · ".join(f"{NAME[k]} {int(v['size'])} fills {v['sum']:+.1f} % of the account" for k, v in ww.groupby("s").acct.agg(["size", "sum"]).iterrows()) + " (simple sum, not compounded).")
P("\n**Worst 3 days of the book:** " + " · ".join(f"{dd_:%Y-%m-%d} {dser[dd_]:+.1f} % (" + ", ".join(f"{NAME[k]} {v:+.1f}" for k, v in K2[K2.day == dd_].groupby("s").acct.sum().items()) + ")" for dd_ in dser.sort_values().index[:3]))
for lab, sel in (("without HT", A.s != "FRENZY_WILLY_HT"), ("without ENCORE", A.s != "ENCORE_LONG")):
    G = A[sel].reset_index(drop=True); G = G.iloc[book_cap(G.op.values, G.cl.values)]
    a, dd, wd = stats(daily(G.cl, G.net, G.X, pd.Timestamp("2025-02-03"), pd.Timestamp("2026-11-13")))
    P(f"\nBook {lab}: {a:+.2f} %/day · max DD {dd:.1f} % · worst day {wd:.1f} %")

P("\n## ⑤ Allowed size = min(½ × real-fill Kelly 5th pct, liquidation, worst day) vs today\n")
P("| Sleeve | Today | ① Edge (½ K 5th pct; 0 = not proven, then ignored) | ① cross-check: backtest ½ Kelly K (caveat, not a veto) | ② Liquidation | ③ Worst day (batch · backtest) | Allowed (× today) | Allowed leverage at today's invest | Verdict |")
P("|---|---|---|---|---|---|---|---|---|")
for s, (i, l, st) in CFG.items():
    r = SUM[s]; e_ = r.get("k5", np.nan) / 2; kl = (100 / (st + 3.0)) / l
    risk = np.nanmin([kl, r["kd"], r["kb"]])                       # liquidation + worst day only
    lim = np.nanmin([e_, risk]) if (e_ == e_ and e_ > 0) else risk
    tag = lambda k: "over the limit → smaller" if k < 0.95 else ("room to grow" if k > 1.2 else "≈ at the limit")
    if e_ != e_: v = f"edge not measurable (too few real fills); liquidation + backtest worst day: {tag(lim)}"
    elif e_ == 0 and s not in BT: v = f"real-fill edge not proven at 95 % (borderline); no per-fill backtest → liquidation / batch only: {tag(lim)}"
    elif e_ == 0: v = f"real-fill edge not proven at 95 % (borderline for EXH / Flatbase) → size rests on the backtest; worst-day / liquidation: {tag(lim)}"
    else: v = tag(lim)
    kbt = r.get("kbt", np.nan) / 2
    P(f"| {NAME[s]} | {i} × {l}× | {format(e_, '.2f') if e_ == e_ else '—'} | {format(kbt, '.2f') if kbt == kbt else '—'} | {kl:.2f} ({100 / (st + 3):.1f}×) | "
      f"{('≥ 20 (ceiling)' if r['kd'] >= 19.99 else format(r['kd'], '.2f')) if r['kd'] == r['kd'] else '—'} · {format(r['kb'], '.2f') if r['kb'] == r['kb'] else '—'} | "
      f"{format(lim, '.2f') if lim == lim else '—'} | {format(l * lim, '.1f') + '×' if lim == lim else '—'} | {v} |")
P("\n## ⑥ HT at 8× (today) vs 10× (operator ask 12-18)\n")
P("| HT | One full stop | HT batch %/day · max DD · worst day | Batch book %/day · max DD · worst day | HT backtest %/day · max DD · worst day | Backtest book (4 positions) %/day · max DD · worst day |")
P("|---|---|---|---|---|---|")
for lev in (8, 10):
    k = lev / 8; x = X0["FRENZY_WILLY_HT"] * k; h = T[T.s == "FRENZY_WILLY_HT"]
    a1 = stats(daily(h.clm, h.net, np.full(len(h), x), D0, D1)); TT = T.copy(); TT.loc[TT.s == "FRENZY_WILLY_HT", "X"] *= k
    a2 = stats(daily(TT.clm, TT.net, TT.X, D0, D1)); op, cl, net = BT["FRENZY_WILLY_HT"]; a3 = stats(daily(cl, net, np.full(len(net), x)))
    AA = A.copy(); AA.loc[AA.s == "FRENZY_WILLY_HT", "X"] *= k; KK = AA.iloc[book_cap(AA.op.values, AA.cl.values)]
    a4 = stats(daily(KK.cl, KK.net, KK.X, pd.Timestamp("2025-02-03"), pd.Timestamp("2026-11-13")))
    P(f"| {lev}× | {4 * x:.1f} % | " + " | ".join(f"{u[0]:+.2f} · {u[1]:.1f} % · {u[2]:.1f} %" for u in (a1, a2, a3, a4)) + " |")
P("\nHT's real-fill edge allows ≈ 20× (½ × 5th-pct Kelly) and liquidation 14×, but its 2-year backtest worst day binds at 8.9×; 27 of its 40 real fills are the "
  "batch its current filters were built on (as traded 38 · 47 % · +0.48 → today's filters 27 · 63 % · +2.30). Verdict: keep 8×; re-read at the January go-live review (DL 755) on fills after the filters froze.")
open(os.path.join(R, "reports", "SIZING_PER_SLEEVE_2026-12-18.md"), "w").write("\n".join(out) + "\n")
