#!/usr/bin/env python3
"""WILLY (plain FRENZY_WILLY) 2-year backtest rebuilt on TODAY's full live stack (operator 2026-12-10: "Rebuild the WILLY backtest with current
filters"). Research only, no bot change. Template: the HT audit (DL 701 — scripts/HT_BACKTEST_AUDIT_2026-12-09.py, HT_UNIVERSE_2026-12-09.py).

Base = reports/BASELINE_TRADES_WILLY_HT_2026-11-18.csv, sleeve FRENZY_WILLY (545 fills 2025-01-13 → 2026-11-17; the independent WILLY rebuild
`wsim.run_portfolio` on the 11-18 stack: entry A · red bar · cold window 3 bars · R_NOMISS + 24 h $ floor · turnover R < 1 (else HT) · WILLY_GAP +
FAILED_SPIKE (DL 527) · DISLOC proxy · pair-held · 10 slots · exit V2b (spike-high target, k 1 %, cap +8) + late TP +0.25 from 30 min + runner
(1h EMA20 < EMA200 coins, 2×ATR trail, +0.10 floor) + −4 stop + 90-min cap; 1m paths, 0.10 % slip, fees, real funding). The rebuild code / signal
pickles (sig_all.pkl) are no longer on disk, so gates are ADDED to the file's rows; a removal never re-admits a setup the file's portfolio refused.

Gates added (today's live config, read from services/ + trading_config.json):
  ① MARKET_CRASH (DL 693) — the B28 crash state (reports/BATCH28_REVIEW_2026-12-09_data/crash_multi_state.pkl, closed-hour read) exactly as
     scripts/SIZING_THREE_LIMITS_2026-12-10.py applies it (so step ① reproduces its 538).
  ② G1 FRENZY read list (services/trading_engine.py frenzy_shortlist / _parts): a WILLY A flag starts only while the coin is READ; read = on the
     shortlist (max(|24 h chg|, 24 h range) ≥ 15 % ∧ 24 h $ vol ≥ $20M ∧ COIN ∧ ≥ 90 d listed ∧ not blacklisted; |chg| qualifiers first, then the
     biggest move; non-Alpha cap 25 + Alpha cap 25) or already flagged (≤ 96 h). Rebuilt from reports/HT_UNIVERSE_2026-12-09_data/qualifiers.pkl
     (every 5m pass, ticker replication median gap 0.18 pt / volume 1.000). STRICT = on the list at a pass from the spike bar's close to +3 bars
     (the cold window; R_NOMISS rows: through the entry pass) · CARRY = STRICT, or the coin was on the list in the 96 h before the spike AND had a
     rebuild spike in those 96 h (a live flag keeps it read) · LENIENT = on the list at any pass in [spike − 96 h, entry].
  ③ FUNDING GUARD (DL 566; FRENZY longs NOT exempt since DL 663): skip when the next funding settles ≤ 15 min after the entry and its rate is
     ≥ +0.05 % (a long pays). Proxy for premiumIndex lastFundingRate = the settled rate of that next payment (episodes' funding arrays).
  ④ DISLOCATION cap 1.0 → 0.95 one-sided (DL 660 / 667) — counted on the file's DISLOC proxy.
  ⑤ shared book: ≤ 4 open positions (max_open_positions 4; a fill opened while 4 are open is skipped) — sleeve alone, and WILLY + HT together
     (HT = the sizing study's today-stack HT backtest, one position per coin across both sleeves).
Not rebuildable (stated in the report): depth guard (no book history) · Alpha market-cap fallback (DL 646 — turnover-unreadable setups are not in
the file) · favourable dislocations > 1 % (one-sided since DL 660; the rebuild ended those episodes) · restarts / re-anchor rate.
Parity: the 86 real WILLY fills 10-09 → 11-17 (reports/WILLY_BACKTEST_WHY_2026-11-18_fills.csv: today's filters on the real stamps + today's exit on
the real entry) matched to backtest rows on pair ± 15 min.
Stats at ONE size: notional = 0.75 × 0.24375 × 5 of the account per fill; days by close; DCR over every calendar day 2025-01-13 → 2026-11-17."""
import os, pickle
import numpy as np, pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RP = os.path.join(R, "reports")
OUTP = os.path.join(RP, "WILLY_BACKTEST_TODAY_2026-12-10")
X0 = 0.75 * 0.24375 * 5
M5, H1, DAY = 300_000, 3_600_000, 86_400_000
BOOK = 4
KS = np.arange(0.05, 60.0001, 0.05)
OUT = []
def say(s=""):
    print(s, flush=True); OUT.append(str(s))

# ------------------------------------------------------------------ base file
B = pd.read_csv(os.path.join(RP, "BASELINE_TRADES_WILLY_HT_2026-11-18.csv"))
W = B[B.sleeve == "FRENZY_WILLY"].sort_values("entry_ms").reset_index(drop=True).copy()
W["xt"] = W.exit_ms.astype("int64"); W["te"] = W.entry_ms.astype("int64")
say(f"# base: {len(W)} FRENZY_WILLY fills {W.opened.min()} → {W.opened.max()} · R max {W.R.max():.3f} (< 1 = plain WILLY) · "
    f"ADX max {W.adx.max():.1f} (≤ 55) · gap813 min {W.gap813.min():.3f} (> 0.90) · vs_vwap min {W.vs_vwap.min():.3f} (> 0) · "
    f"runner rows {int(W.runner.sum())} = g1h < 0 rows {int((W.g1h < 0).sum())}")

# ------------------------------------------------------------------ ① MARKET_CRASH (same read as the sizing study)
cb = pd.read_pickle(os.path.join(RP, "BATCH28_REVIEW_2026-12-09_data", "crash_multi_state.pkl")); cbt = cb.index.values
def crash_at(ms):
    ms = np.asarray(ms, np.int64); i = np.clip(np.searchsorted(cbt, (ms // H1) * H1 - H1, side="right") - 1, 0, len(cbt) - 1)
    return cb.crash.values[i] & (ms >= cbt[0])
W["g_crash"] = crash_at(W.te.values)

# ------------------------------------------------------------------ ② G1 read list (HT_UNIVERSE machinery)
Q, VAL, META = pd.read_pickle(os.path.join(RP, "HT_UNIVERSE_2026-12-09_data", "qualifiers.pkl"))
META = META.set_index("pair")
Q = Q[Q.pair.map(META.elig).fillna(False).astype(bool) & (Q["T"] >= Q.pair.map(META.onboard) + 90 * DAY)].copy()
Q["move"] = np.maximum(Q.chg.abs(), Q.rng); Q["chgq"] = Q.chg.abs() < 15.0; Q["alpha"] = Q.pair.map(META.alpha).fillna(False).astype(bool)
Q = Q.sort_values(["T", "chgq", "move"], ascending=[True, True, False]).reset_index(drop=True)
Q["rk_grp"] = Q.groupby(["T", "alpha"]).cumcount() + 1
Q["rk_all"] = Q.groupby("T").cumcount() + 1
ON = {name: Q[m].groupby("pair")["T"].apply(lambda s: np.sort(s.values)).to_dict()
      for name, m in {"SPLIT": Q.rk_grp <= 25, "ONE50": Q.rk_all <= 50}.items()}
QUAL = Q.groupby("pair")["T"].apply(lambda s: np.sort(s.values)).to_dict()
def on_list(lst, p, a, b):
    t = lst.get(p)
    if t is None: return False
    j = np.searchsorted(t, a, side="left"); return j < len(t) and t[j] <= b
E = pickle.load(open(os.path.join(RP, "WILLY_HT_THEORY_2026-11-19_data", "episodes_main.pkl"), "rb"))
EX, PATHS = E["X"], E["paths"]
SPK = pd.concat([EX[["pair", "spike_ms"]], B[["pair", "spike_ms"]]]).drop_duplicates().groupby("pair").spike_ms.apply(lambda s: np.sort(s.values)).to_dict()
def g1(row, name="SPLIT"):
    s_close = int(row.spike_ms) + M5
    hi = max(s_close + 3 * M5, int(row.te)) if bool(row.nomiss) else s_close + 3 * M5
    hi = min(hi, int(row.te))                                       # no look-ahead: only list passes at or before the entry (deep review 12-10)
    strict = on_list(ON[name], row.pair, s_close - M5, hi)          # −1 pass tolerance (the live pass may judge a bar seconds late)
    sp = SPK.get(row.pair, np.array([]))
    prior = sp[(sp < int(row.spike_ms)) & (sp >= int(row.spike_ms) - 96 * H1)]
    carry = strict or any(on_list(ON[name], row.pair, int(p) + M5 - M5, int(p) + 4 * M5) for p in prior)
    lenient = on_list(ON[name], row.pair, int(row.spike_ms) - 96 * H1, int(row.te))
    qual = on_list(QUAL, row.pair, s_close - M5, hi)               # passes move / volume / age / universe before any cap
    return strict, carry, lenient, qual
g = [g1(r) for r in W.itertuples()]
W["rd_strict"], W["rd_carry"], W["rd_lenient"], W["qualifies"] = map(np.array, zip(*g))
W["rd_one50"] = [g1(r, "ONE50")[1] for r in W.itertuples()]
W["alpha_today"] = W.pair.map(META.alpha).fillna(False).astype(bool)
W["in_meta"] = W.pair.isin(META.index)

# ------------------------------------------------------------------ ③ funding guard (next settlement ≤ 15 min, rate ≥ +0.05 %)
def fguard(r):
    pp = PATHS.get((r.pair, int(r.te)))
    if pp is None:
        return np.nan
    f = pp["fund"]
    nx = f[f[:, 0] > r.te] if len(f) else f
    if not len(nx):
        return False
    return bool(nx[0, 0] - r.te <= 15 * 60_000 and nx[0, 1] >= 0.0005)
W["g_fund"] = [fguard(r) for r in W.itertuples()]
# ④ dislocation band (0.95, 1.0]
W["g_disloc"] = (W.disloc > 0.95) & (W.disloc <= 1.0)

# ------------------------------------------------------------------ helpers
def days_all(end="2026-11-17"):
    return pd.date_range(pd.Timestamp("2025-01-13"), pd.Timestamp(end))
def dser(g_, end="2026-11-17"):
    r = (g_.net * X0 / 100).groupby(pd.to_datetime(g_.xt, unit="ms").dt.normalize().values).sum()
    return r.reindex(days_all(end).union(r.index)).fillna(0.0)   # fills closing after `end` are kept, never dropped
def ddmax(r):
    e = np.r_[1, np.cumprod(1 + r.values)]; return (e / np.maximum.accumulate(e) - 1).min() * 100
def kstar(net):
    x = np.asarray(net, float) / 100 * X0
    if not len(x): return np.nan
    G = np.array([np.mean(np.log(np.maximum(1 + K * x, 1e-12))) for K in KS]); return 0.0 if G.max() <= 0 else KS[int(np.argmax(G))]
def book_cap(g_, n=BOOK):
    keep, open_ = [], []
    for i, r in zip(g_.index, g_.itertuples()):
        open_ = [c for c in open_ if c > r.te]
        if len(open_) < n:
            keep.append(i); open_.append(r.xt)
    return g_.loc[keep]
def pf(n):
    return n[n > 0].sum() / -n[n <= 0].sum() if (n <= 0).any() else np.inf
def line(g_, lab, end="2026-11-17"):
    if not len(g_):
        say(f"| {lab} | 0 |" + " |" * 10); return
    n = g_.net; d = dser(g_, end); dcr = (np.prod(1 + d.values) ** (1 / len(d)) - 1) * 100
    hs = " · ".join(f"{h} {len(x)}·{x.net.mean():+.2f}" for h, x in g_.groupby("half"))
    say(f"| {lab} | {len(g_)} | {(n > 0).mean():.0%} | {n.mean():+.2f} | {n.sort_values().iloc[:-3].mean():+.2f} | {pf(n):.2f} | "
        f"{dcr:+.3f} | {ddmax(d):.0f} % | {d.min() * 100:.1f} % | {kstar(n):.2f} | {hs} |")

# ------------------------------------------------------------------ the stack, step by step
say("\n## Gate removals vs the 11-18 file (each gate alone on the 545 · and sequential)")
cnt = [("① MARKET_CRASH (DL 693)", W.g_crash), ("② G1 read list STRICT (cold window)", ~W.rd_strict), ("② G1 read list CARRY (+ flag ≤ 96 h)", ~W.rd_carry),
       ("② G1 read list LENIENT (list any time 96 h before)", ~W.rd_lenient), ("② G1 ONE list cap 50 (CARRY)", ~W.rd_one50),
       ("③ funding guard (≤ 15 min, ≥ +0.05 %)", W.g_fund.fillna(False).astype(bool)), ("④ dislocation 0.95–1.0 band", W.g_disloc)]
say("| gate | removes | WR of removed | avg % of removed | Σ % removed |"); say("|---|---|---|---|---|")
for lab, m in cnt:
    m = np.asarray(m, bool); x = W[m]
    say(f"| {lab} | {m.sum()} | {(x.net > 0).mean():.0%} | {x.net.mean():+.2f} | {x.net.sum():+.1f} |" if m.any() else f"| {lab} | 0 | — | — | 0 |")
say(f"funding-guard read unavailable (no path) on {int(W.g_fund.isna().sum())} rows · coins not in the kline universe {int((~W.in_meta).sum())} · "
    f"rows that pass move/volume/age/universe before the cap at the cold window {W.qualifies.mean():.0%}")

S0 = W
S1 = S0[~S0.g_crash]
S2 = S1[S1.rd_carry]
S3 = S2[~S2.g_fund.fillna(False).astype(bool)]
S4 = S3[~S3.g_disloc]
TODAY = S4
say("\n## Today's stack, sleeve alone, uncapped (DCR %/day at 0.75 × 0.24375 × 5 = notional "
    f"{X0:.3f} of the account; worst day = the worst UTC close-day; Kelly K = multiple of today's size)")
say("| set | N | WR | avg % | w/o best 3 | PF | DCR %/d | max DD | worst day | Kelly K | per half (N·avg) |"); say("|---|---|---|---|---|---|---|---|---|---|---|")
line(S0, "11-18 file (as the sizing study read it, before crash)")
line(S1, "+ ① MARKET_CRASH (= the sizing study's 538)")
line(S2, "+ ② G1 read list (CARRY — main)")
line(S3, "+ ③ funding guard")
line(S4, "+ ④ dislocation 0.95 = **TODAY'S STACK**")
line(S1[S1.rd_strict & ~S1.g_fund.fillna(False).astype(bool)], "  sens: G1 STRICT instead of CARRY")
line(S1[S1.rd_lenient & ~S1.g_fund.fillna(False).astype(bool)], "  sens: G1 LENIENT instead of CARRY")
line(S1[S1.rd_one50 & ~S1.g_fund.fillna(False).astype(bool)], "  sens: G1 ONE list cap 50")
line(TODAY[TODAY.te < pd.Timestamp("2026-10-08").value // 10**6], "  today's stack before WILLY went live (≤ 10-07; days to 10-07)", end="2026-10-07")

say("\n## Through the shared book (≤ 4 open; a fill opened while 4 are open is skipped)")
say("| set | N | WR | avg % | w/o best 3 | PF | DCR %/d | max DD | worst day | Kelly K | per half (N·avg) |"); say("|---|---|---|---|---|---|---|---|---|---|---|")
S1b = book_cap(S1); TBb = book_cap(TODAY)
line(S1b, "11-18 file + crash, sleeve alone through 4 (the sizing study's 531)")
line(TBb, "TODAY'S STACK, sleeve alone through 4")
# WILLY + HT together (HT = the sizing study's today-stack HT backtest), one position per coin across both, ≤ 4 open
H = pd.read_csv(os.path.join(RP, "BATCH28_REVIEW_2026-12-09_data", "ht_bt_btc.csv")); H = H[~crash_at(H.te.values)].copy()
H = H.rename(columns={})[["pair", "te", "xt", "net", "half"]].assign(s="FRENZY_WILLY_HT")
H["net"] = H.net * 1.6                                                # HT at 8× since DL 717 (same margin, 1.6× the notional of 5×)
J = pd.concat([TODAY[["pair", "te", "xt", "net", "half"]].assign(s="FRENZY_WILLY"), H]).sort_values("te", kind="stable").reset_index(drop=True)
J = J[(J.te >= TODAY.te.min()) & (J.te <= TODAY.te.max() + DAY)]
def joint_book(g_, n=BOOK):
    keep, open_ = [], []
    for i, r in zip(g_.index, g_.itertuples()):
        open_ = [o for o in open_ if o[1] > r.te]
        if len(open_) < n and all(o[0] != r.pair for o in open_):
            keep.append(i); open_.append((r.pair, r.xt))
    return g_.loc[keep]
Jb = joint_book(J)
line(Jb[Jb.s == "FRENZY_WILLY"], "TODAY'S STACK, WILLY's fills inside a WILLY + HT book of 4")
line(Jb, "  the whole WILLY + HT book (WILLY 0.75 × 5×, HT 0.75 × 8×)")

# ------------------------------------------------------------------ worst days
say("\n## The 5 worst UTC days (by close) at today's size, % of the account")
def worst(g_, lab, k=5):
    d = dser(g_); w = d.sort_values().iloc[:k]
    say(f"- **{lab}:** " + " · ".join(f"{i:%Y-%m-%d} {v * 100:+.1f} % ({int((pd.to_datetime(g_.xt, unit='ms').dt.normalize() == i).sum())} fills)" for i, v in w.items()))
worst(S1, "11-18 file + crash, uncapped"); worst(S1b, "11-18 file + crash, through 4")
worst(TODAY, "TODAY'S STACK, uncapped"); worst(TBb, "TODAY'S STACK, through 4")
worst(Jb, "WILLY + HT book of 4 (both sleeves)")
for lab, g_ in [("TODAY uncapped", TODAY), ("TODAY through 4", TBb), ("WILLY + HT book", Jb)]:
    wd = dser(g_).min() * 100
    say(f"  {lab}: worst day {wd:.1f} % → the −20 % worst-day budget allows K {(-20 / wd):.2f} = {5 * (-20 / wd):.1f}× (today 5×)")

# ------------------------------------------------------------------ 2025-10-10
say("\n## 2025-10-10 under today's rules (the 11-18 file's 20 fills that day)")
d10 = W[pd.to_datetime(W.te, unit="ms").dt.strftime("%Y-%m-%d") == "2025-10-10"].copy()
say(f"file: {len(d10)} fills · stops {int((d10.reason == 'STOP_LOSS').sum())} · Σ {d10.net.sum():+.1f} % of notional = {d10.net.sum() * X0:+.1f} % of the account")
st = d10
for lab, col, inv in [("① MARKET_CRASH", "g_crash", True), ("② G1 read list STRICT", "rd_strict", False), ("② G1 CARRY", "rd_carry", False),
                      ("② G1 LENIENT", "rd_lenient", False), ("③ funding guard", "g_fund", True), ("④ dislocation 0.95", "g_disloc", True)]:
    m = d10[col].fillna(False).astype(bool); keep = ~m if inv else m
    say(f"- {lab} alone keeps {int(keep.sum())} of {len(d10)} (Σ kept {d10[keep].net.sum():+.1f} %)")
t10 = TODAY[pd.to_datetime(TODAY.te, unit="ms").dt.strftime("%Y-%m-%d") == "2025-10-10"]
b10 = TBb[pd.to_datetime(TBb.te, unit="ms").dt.strftime("%Y-%m-%d") == "2025-10-10"]
say(f"- **today's stack keeps {len(t10)}** ({', '.join(t10.pair.str.replace('USDT', ''))}) · Σ {t10.net.sum():+.1f} % = {t10.net.sum() * X0:+.1f} % of the account; "
    f"through 4: {len(b10)} · {b10.net.sum() * X0:+.1f} % of the account")
qa = d10.copy(); qa["rank_info"] = ""
for r in d10.itertuples():
    s_close = int(r.spike_ms) + M5
    sl = Q[(Q.pair == r.pair) & (Q["T"] >= s_close - M5) & (Q["T"] <= s_close + 3 * M5)]
    qa.loc[r.Index, "rank_info"] = (f"rank in group {int(sl.rk_grp.min())} (alpha {bool(sl.alpha.iloc[0])})" if len(sl) else "not a qualifier")
n_q = Q[(Q["T"] == int(d10.spike_ms.max()) + M5)]
say(f"- the 21:55 pass: {len(n_q)} coins qualified (non-Alpha {int((~n_q.alpha).sum())}, Alpha {int(n_q.alpha.sum())}) for 25 + 25 places; "
    f"the file's 19 crash-bounce buys ranked: " + ", ".join(f"{p.replace('USDT', '')} {i}" for p, i in zip(qa.pair, qa.rank_info) if p != "ZENUSDT"))

# ------------------------------------------------------------------ Kelly per half
say("\n## Kelly (argmax mean log(1 + K·x), x = fill % × 0.914) — K = multiple of today's size")
say("| set | all | " + " | ".join(sorted(TODAY.half.unique())) + " |"); say("|---|---|" + "---|" * TODAY.half.nunique())
for lab, g_ in [("11-18 file + crash", S1), ("TODAY'S STACK", TODAY), ("TODAY through 4", TBb)]:
    say(f"| {lab} | {kstar(g_.net):.2f} | " + " | ".join(f"{kstar(x.net):.2f} ({len(x)}·{x.net.mean():+.2f})" for _, x in g_.groupby("half")) + " |")
# day-block bootstrap of today's avg
rng = np.random.default_rng(20261210)
gd = TODAY.assign(d=pd.to_datetime(TODAY.te, unit="ms").dt.strftime("%Y-%m-%d")).groupby("d").net.agg(["sum", "count"]).values
bs = [gd[i, 0].sum() / gd[i, 1].sum() for i in rng.integers(0, len(gd), (4000, len(gd)))]
say(f"today's stack avg {TODAY.net.mean():+.2f} %/fill · entry-day bootstrap 90 % CI [{np.percentile(bs, 5):+.2f}, {np.percentile(bs, 95):+.2f}] "
    f"over {len(gd)} entry days · LOO best day {TODAY.groupby(pd.to_datetime(TODAY.te, unit='ms').dt.date).net.sum().max():+.1f} pts")

# ------------------------------------------------------------------ parity vs real fills
say("\n## Parity — real WILLY fills 10-09 → 11-17 vs the backtest (pair ± 15 min)")
F = pd.read_csv(os.path.join(RP, "WILLY_BACKTEST_WHY_2026-11-18_fills.csv"))
F = F[F.sleeve == "FRENZY_WILLY"].copy()
F["te"] = [pd.Timestamp(x[:19]).value // 10**6 for x in F.opened]
F["today_crash"] = crash_at(F.te.values)
def match(df, r):
    c = df[(df.pair == r.pair) & ((df.te - r.te).abs() <= 15 * 60_000)]
    return c.iloc[(c.te - r.te).abs().argmin()] if len(c) else None
rows = []
for r in F.itertuples():
    a, b = match(W, r), match(TODAY, r)
    rows.append(dict(pair=r.pair, opened=r.opened, real_keep=bool(r.today_keep) and not r.today_crash, real_blk=r.today_blk, real_today=r.today_exit_net,
                     in_file=a is not None, file_net=(a.net if a is not None else np.nan), in_today=b is not None,
                     g1_carry=(bool(a.rd_carry) if a is not None else None)))
P = pd.DataFrame(rows)
k = P[P.real_keep]
say(f"real WILLY fills {len(P)} · kept by today's filters on their own stamps {len(k)} (real at today's exit {k.real_today.mean():+.2f}) · blocked {len(P) - len(k)}")
say(f"- recall, all real fills: in the 11-18 file {P.in_file.mean():.0%} · in today's stack {P.in_today.mean():.0%}")
say(f"- recall, real KEPT fills: in the file {k.in_file.mean():.0%} ({int(k.in_file.sum())}/{len(k)}) · in today's stack {k.in_today.mean():.0%}")
f_ = P[P.in_file]
say(f"- price parity, matched (file net vs the real entry re-priced at today's exit): {len(f_)} · real {f_.real_today.mean():+.2f} vs backtest {f_.file_net.mean():+.2f} · "
    f"same sign {(np.sign(f_.real_today) == np.sign(f_.file_net)).mean():.0%} · |gap| ≤ 0.5 pt {((f_.real_today - f_.file_net).abs() <= 0.5).mean():.0%}")
fk = f_[f_.real_keep]
say(f"- matched kept: {len(fk)} · real {fk.real_today.mean():+.2f} vs backtest {fk.file_net.mean():+.2f} · |gap| ≤ 0.5 pt {((fk.real_today - fk.file_net).abs() <= 0.5).mean():.0%}")
nf = k[~k.in_file]
say(f"- real kept fills NOT in the backtest: {len(nf)} · real avg {nf.real_today.mean():+.2f}" if len(nf) else "- every real kept fill is in the backtest")
say(f"- real fills the G1 read-list rebuild calls UNREAD (matched rows): {int((f_.g1_carry == False).sum())} of {len(f_)} — the live bot DID read them "
    f"(a G1 false-negative rate; those had real today-exit avg {f_[f_.g1_carry == False].real_today.mean():+.2f})")
wl = W[W.te >= F.te.min() - 15 * 60_000]
wk = TODAY[TODAY.te >= F.te.min() - 15 * 60_000]
say(f"- backtest over the live weeks: file {len(wl)} · {wl.net.mean():+.2f} · today's stack {len(wk)} · {wk.net.mean():+.2f}")

# ------------------------------------------------------------------ save
cols = ["pair", "opened", "te", "xt", "spike_ms", "half", "R", "nomiss", "runner", "target", "reason", "net", "disloc", "alpha_today",
        "g_crash", "rd_strict", "rd_carry", "rd_lenient", "rd_one50", "qualifies", "g_fund", "g_disloc"]
W2 = W[cols].copy(); W2["today_keep"] = W2.index.isin(TODAY.index); W2["today_book4_keep"] = W2.index.isin(TBb.index)
W2.to_csv(OUTP + "_trades.csv", index=False)
P.to_csv(OUTP + "_parity.csv", index=False)
open(OUTP + "_output.txt", "w").write("\n".join(OUT) + "\n")
print("saved", OUTP + "_trades.csv")
