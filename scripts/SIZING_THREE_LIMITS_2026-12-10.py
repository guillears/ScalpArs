#!/usr/bin/env python3
"""Size by the smallest of three limits (operator 2026-12-10, "show me that analysis now"): for HT / WILLY / EXH / ENCORE —
 ① EDGE: ½ Kelly on REAL kept fills (master + B28 fills only — priced 'admitted' setups excluded; bootstrap 5th pct, with the CLAUDE.md
    one-sided 95 % Wilson-floor Kelly beside it). The 2-year backtest's Kelly is shown as a CROSS-CHECK row, never a veto (MASTER OVER BACKTEST).
 ② LIQUIDATION: the leverage at which liquidation (100/L − maintenance) still sits ≥ 2 pts beyond the backstop (own max stop + 0.5); 0.5 %
    maintenance (the engine's MANUAL_MAINT_MARGIN_PCT) and a 2.5 % small-cap tier as sensitivity.
 ③ WORST DAY ≥ −20 %: the B28 book (this sleeve × K, the others at today's size) and the sleeve's backtest REPLAYED THROUGH THE LIVE BOOK
    (≤ 4 open positions — max_open_positions; a fill opened while 4 are open is skipped; days by close). Uncapped shown for reference.
Units: K = multiple of today's size (all four are 5× today; K 1.6 = 8×, K 2 = 10×). Kelly = argmax mean log(1 + K·x), x = fill % × today's
notional / account. Caveats: per-fill Kelly treats fills as independent one-at-a-time bets (clustered stops → true Kelly lower); WILLY's master
fills are the ones its DL 527 filters were fitted on (in-sample, overstated). Deep review 2026-12-10 applied. Research only, no bot change."""
import os
from math import sqrt
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
src = open(os.path.join(R, "scripts", "BATCH28_PORTFOLIO_2026-12-09.py")).read()
__file__ = os.path.join(R, "scripts", "BATCH28_PORTFOLIO_2026-12-09.py"); exec(src[:src.index("rows = []")])   # T, X, path, wil, master, b (crash state)
rng = np.random.default_rng(20261210); KS = np.arange(0.05, 60.0001, 0.05); BUDGET = -20.0; BOOK = 4
SL = dict(FRENZY_WILLY_HT=4.0, FRENZY_WILLY=4.0, EXHAUSTION_SHORT=6.0, ENCORE_LONG=10.0)           # max own stop, price % (trading_config.json)
def kstar(x):
    x = np.asarray(x, float)
    if not len(x): return np.nan
    G = np.array([np.mean(np.log(np.maximum(1 + K * x, 1e-12))) for K in KS]); k = KS[int(np.argmax(G))]
    return 0.0 if G.max() <= 0 else k
def crash_at(ms):
    ms = np.asarray(ms, np.int64); i = np.clip(np.searchsorted(bt, (ms // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(bt) - 1)
    return b.crash.values[i] & (ms >= bt[0])
def book_cap(op, cl):
    """indices kept when at most BOOK positions can be open (a fill opened while BOOK are open is skipped)."""
    keep, open_ = [], []
    for i in np.argsort(op, kind="stable"):
        open_ = [c for c in open_ if c > op[i]]
        if len(open_) < BOOK: keep.append(i); open_.append(cl[i])
    return np.array(sorted(keep))
def day_series(cl, net, x0):
    d = pd.Series(net * x0 / 100, index=pd.to_datetime(cl, unit="ms").normalize()).groupby(level=0).sum()
    return d.reindex(pd.date_range(d.index.min(), d.index.max()), fill_value=0)
def dd(r): e = np.r_[1, np.cumprod(1 + r)]; return (e / np.maximum.accumulate(e) - 1).min() * 100
# backtests on today's stack (as close as the files allow): (open ms, close ms, net %, half-year)
H = pd.read_csv(os.path.join(OUT, "ht_bt_btc.csv")); H = H[~crash_at(H.te.values)]                                   # + MARKET_CRASH (DL 693)
W = pd.read_csv(os.path.join(R, "reports", "BASELINE_TRADES_WILLY_HT_2026-11-18.csv")); W = W[W.sleeve == "FRENZY_WILLY"]; W = W[~crash_at(W.entry_ms.values)]
E = pd.read_csv(os.path.join(OUT, "exh_combo_bt.csv")); E = E[~E.crowd]                                              # + EXH_CROWDED_SHORTS (DL 694)
BT = {"FRENZY_WILLY_HT": (H.te.values, H.xt.values, H.net.values, H.half.values),
      "FRENZY_WILLY": (W.entry_ms.values, W.exit_ms.values, W.net.values, W.half.values),
      "EXHAUSTION_SHORT": (E.entry_ms.values, E.xm.values, E.net.values, E.hl.values)}
ENC = pd.read_csv(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09.csv")); ENC = ENC[ENC.case == "after"].set_index("era")
NAME = dict(FRENZY_WILLY_HT="HT", FRENZY_WILLY="WILLY", EXHAUSTION_SHORT="EXH", ENCORE_LONG="ENCORE")
f = lambda k: "—" if k != k else ("0 (no edge)" if k == 0 else f"{k:.2f} ({5 * k:.0f}×)")
out, summ = [], []
def P(s=""): print(s); out.append(s)
P("# SIZING — the smallest of three limits (2026-12-10, deep review applied)\n")
P("K = multiple of today's size (today 5× → K 1.6 = 8×, K 2.0 = 10×). Kelly = growth-optimal size on the fills shown. Worst-day budget −20 % of the account. "
  "**Allowed = min(① edge on real fills, ② liquidation, ③ worst day — B28 book and the backtest replayed through the live 4-position book).** "
  "The backtest Kelly is a cross-check (a caveat, never a veto). Caveats: per-fill Kelly assumes independent one-at-a-time bets (clustered stops → true Kelly lower); "
  "WILLY's master fills are the ones its filters were fitted on (in-sample); 'admitted' priced HT setups are excluded from the edge.\n")
for s in ["FRENZY_WILLY_HT", "FRENZY_WILLY", "EXHAUSTION_SHORT", "ENCORE_LONG"]:
    x0 = X[s] * 0.24375 * 5; g = T[T.s == s]; gr = g[g.src == "fill"] if "src" in g else g
    ev = np.r_[master.get(s, np.array([])), gr.net.values]; n = len(ev)
    P(f"## {NAME[s]} — today {X[s]} invest × 5× · notional ≈ {x0 * 100:.0f} % of the account · max stop {SL[s]:.0f} % → one full stop ≈ {SL[s] * x0:.1f} % of the account\n")
    P("| Evidence | N | WR | Avg % | Full Kelly K | ½ Kelly K |"); P("|---|---|---|---|---|---|")
    kr = kr5 = kw = np.nan
    lab_real = f"Real fills (master {len(master.get(s, []))} + B28 {len(gr)}" + (f"; {len(g) - len(gr)} priced 'admitted' excluded)" if len(g) > len(gr) else ")")
    if n >= 10:
        kr = kstar(ev / 100 * x0); boot = np.array([kstar(rng.choice(ev, n) / 100 * x0) for _ in range(1000)]); kr5 = np.percentile(boot, 5)
        k_, aw, al = int((ev > 0).sum()), ev[ev > 0].mean(), -ev[ev <= 0].mean(); fl = wil(k_, n); bb = aw / al
        kw = max(fl - (1 - fl) / bb, 0) / (al * x0) * 100   # binary Kelly at the Wilson floor (acct fraction per avg loss) → K
        P(f"| {lab_real} | {n} | {(ev > 0).mean():.0%} | {ev.mean():+.2f} | {f(kr)} | {f(kr / 2)} |")
        P(f"| Real fills, pessimistic (bootstrap 5th pct) | | | | {f(kr5)} | {f(kr5 / 2)} |")
        P(f"| Real fills, Wilson-floor Kelly (CLAUDE.md rule; WR floor {fl:.0%}) | | | | {f(kw)} | {f(kw / 2)} |")
    else:
        P(f"| {lab_real} | {n} | {(ev > 0).mean():.0%} | {ev.mean():+.2f} | too few | — |")
    kb = np.nan; dmax_bt = dmax_cap = np.nan; ddb = ddc = np.nan; ncap = None
    if s in BT:
        op, cl, net, half = BT[s]; kb = kstar(net / 100 * x0)
        P(f"| Backtest, all half-years (cross-check) | {len(net)} | {(net > 0).mean():.0%} | {net.mean():+.2f} | {f(kb)} | {f(kb / 2)} |")
        for hh in sorted(pd.unique(half)):
            m_ = half == hh
            if m_.sum() < 15: continue
            k_ = kstar(net[m_] / 100 * x0); P(f"| · {hh} | {m_.sum()} | {(net[m_] > 0).mean():.0%} | {net[m_].mean():+.2f} | {f(k_)} | {f(k_ / 2)} |")
        dsr = day_series(cl, net, x0); dmax_bt = dsr.min() * 100; ddb = dd(dsr.values)
        ki = book_cap(op, cl); ncap = (len(ki), len(net))
        dsc = day_series(cl[ki], net[ki], x0); dmax_cap = dsc.min() * 100; ddc = dd(dsc.values)
    else:
        for era in ENC.index:
            r_ = ENC.loc[era]; kk = max(r_.kelly, 0) / (abs(r_.avg_loss) * x0)                 # binary Kelly (acct % per avg loss) → K
            P(f"| Backtest {era} (binary formula, era summary; cross-check) | {int(r_.n)} | {r_.wr:.0f}% | {r_.avg:+.2f} | {f(kk)} | {f(kk / 2)} |")
        kb = min(max(ENC.loc[e_].kelly, 0) / (abs(ENC.loc[e_].avg_loss) * x0) for e_ in ENC.index)
        dmax_cap = float(ENC["worstday_0.3"].min()); ddc = float(ENC["maxdd_0.3"].min())   # 0.3 invest × 5× = today's size (closed-trade, no concurrency)
    P("")
    e_real = kr5 / 2 if kr5 == kr5 else np.nan
    Lmax = 100 / (SL[s] + 3.0); kl = Lmax / 5                          # 100/L − 0.5 ≥ stop + 0.5 + 2
    Lmax25 = 100 / (SL[s] + 5.0)                                         # 2.5 % maintenance tier
    kd_real, capped = np.nan, False
    if len(g) >= 10:
        for K in np.arange(1, 20.0001, 0.05):
            gg = T.copy(); gg.loc[gg.s == s, "X"] *= K
            if path(gg)[2] < BUDGET: break
            kd_real = K
        else:
            capped = True
    kd_bt = BUDGET / dmax_cap if dmax_cap == dmax_cap and dmax_cap < 0 else np.nan
    kd = np.nanmin([kd_real, kd_bt]) if (kd_real == kd_real or kd_bt == kd_bt) else np.nan
    P("| Limit | K | Leverage at today's invest | One full stop (% of account) |"); P("|---|---|---|---|")
    rows = [("① Edge — real fills: ½ × pessimistic Kelly", e_real),
            ("① cross-check — backtest ½ Kelly (caveat, not a veto)", kb / 2 if kb == kb else np.nan),
            (f"② Liquidation (≤ {Lmax:.1f}× at 0.5 % maintenance; {Lmax25:.1f}× at a 2.5 % small-cap tier)", kl),
            ("③ Worst day ≥ −20 % — B28 book" + (" (search ceiling, ≥)" if capped else "") + ("" if len(g) >= 10 else f" — {len(g)} fills, not read"), kd_real),
            (f"③ Worst day ≥ −20 % — backtest through the live 4-position book (worst day at today's size {dmax_cap:.1f} %"
             + (f"; uncapped {dmax_bt:.1f} %" if dmax_bt == dmax_bt else "; ENCORE era summary") + ")", kd_bt)]
    for lab, k in rows:
        P(f"| {lab} | {f(k) if k == k else '—'} | {'—' if k != k else f'{5 * k:.1f}×'} | {'—' if k != k else f'{SL[s] * x0 * k:.1f} %'} |")
    lim = np.nanmin([e_real, kl, kd]) if e_real == e_real else np.nan
    if lim == lim:
        P(f"\n**Allowed size:** K {lim:.2f} → **{5 * lim:.1f}×** (binding: " + ", ".join(n_ for n_, v in [("edge", e_real), ("liquidation", kl), ("worst day", kd)] if v == v and abs(v - lim) < 1e-9) + ")")
    else:
        P("\n**Allowed size:** not computable on real fills (too few); liquidation alone caps it at " + f"**{Lmax:.1f}×**")
    if ncap: P(f"Backtest through the 4-position book keeps {ncap[0]} of {ncap[1]} fills · max drawdown at today's size {ddc:.0f} % (uncapped {ddb:.0f} %).")
    elif s == "ENCORE_LONG": P(f"ENCORE backtest at today's size (era summary): worst day {dmax_cap:.1f} %, max drawdown {ddc:.1f} %.")
    P("")
    summ.append(dict(sleeve=NAME[s], today="5×", real_N=n, kelly_real_p5=kr5, kelly_wilson=kw, kelly_bt=kb, edge_real=e_real, liq=kl,
                     worst_day_b28=kd_real, worst_day_bt_book4=kd_bt, allowed_lev=5 * lim if lim == lim else np.nan))
S = pd.DataFrame(summ); P("## Summary (K = × today's size; allowed_lev = leverage at today's invest)\n"); P(S.round(2).to_string(index=False))
open(os.path.join(R, "reports", "SIZING_THREE_LIMITS_2026-12-10.md"), "w").write("\n".join(out) + "\n")
S.to_csv(os.path.join(R, "reports", "SIZING_THREE_LIMITS_2026-12-10.csv"), index=False)
