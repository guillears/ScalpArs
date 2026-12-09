#!/usr/bin/env python3
"""HT universe study (operator 12-09): the WILLY_HT backtest trades coins the LIVE bot never reads. Rebuild FRENZY's live read list
(services/trading_engine.py frenzy_shortlist / frenzy_shortlist_parts / frenzy_read_order, the FRENZY pass ~10200) from 5m klines for
every USD-M USDT perpetual (delisted included), mark each backtest HT signal REACHABLE (the pair was on the shortlist at some 5m pass in
[te − W, te]) and re-read HT's 2-year result on reachable coins only. Research only, no bot change.

Live rule replicated (every 5m pass, today's config):
  universe  = USDT perps with a ticker · underlyingType COIN (unknown → kept, fail-open) · onboardDate ≥ 90 days old (new_listing_filter_days;
              unknown → first kline) · not in pair_blacklist ∪ no_trade_pairs ∪ frenzy_pair_blacklist · ASCII name
  ticker    = ccxt fetch_tickers ← Binance /fapi/v1/ticker/24hr (rolling 24 h): change_24h = priceChangePercent (last vs price 24 h ago),
              range_24h = (high / low − 1) × 100 over 24 h, volume_24h = quoteVolume over 24 h
  shortlist = max(|change|, range) ≥ 15 % and quoteVolume ≥ $20M · |change| qualifiers first, then biggest move · cap 25
              (Alpha coins = their own list, cap 25, appended — alpha_filter_frenzy is OFF)
  read list = shortlist + every flagged coin (a flag lives ≤ frenzy_max_hours 96 h and is only set while the coin is read)
Replication: 5m klines, rolling 288 bars ending at the pass's bar close (the live pass runs ~4 s after each 5m close).
Variants: ONE list cap 25 · ONE list cap 50 · SPLIT (non-Alpha 25 + Alpha 25, Alpha = TODAY's underlyingSubType tag — no Alpha history).
Inputs: reports/backtest_cache_2025/k5m_full, reports/backtest_cache/k5m_full, reports/HT_UNIVERSE_2026-12-09_data/k5m_add (fetch script),
reports/HT_FILTER_THEORY_AUDIT_2026-11-28.csv, the MARKET_CRASH hours of scripts/HT_BACKTEST_AUDIT_2026-12-09.py, the decisions journals."""
import glob, json, os, sys
import numpy as np, pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_data")
C25 = os.path.join(R, "reports", "backtest_cache_2025", "k5m_full"); C26 = os.path.join(R, "reports", "backtest_cache", "k5m_full")
ADD = os.path.join(D, "k5m_add")
T0 = pd.Timestamp("2024-12-20").value // 10**6; T1 = pd.Timestamp("2026-12-09").value // 10**6
CHG, VMIN, AGE_D = 15.0, 20e6, 90
H = 3_600_000; M5 = 300_000
OUT = []
def say(s=""):
    print(s, flush=True); OUT.append(s)

# ---------------------------------------------------------------- metadata
cfg = json.load(open(os.path.join(R, "trading_config.json")))
th = cfg.get("thresholds", cfg)
def _l(x): return {s.strip().upper() for s in str(x or "").split(",") if s.strip()}
SKIP = _l(cfg.get("pair_blacklist")) | _l(cfg.get("no_trade_pairs")) | _l(th.get("frenzy_pair_blacklist", cfg.get("frenzy_pair_blacklist")))
assert float(th.get("frenzy_min_volume_usd", VMIN)) == VMIN and float(th.get("frenzy_shortlist_change_pct", CHG)) == CHG
assert int(cfg.get("new_listing_filter_days", AGE_D)) == AGE_D and cfg.get("coin_underlying_only") is True and cfg.get("alpha_filter_frenzy") is False
EX = {}
for p in (os.path.join(R, "reports", "backtest_cache_2025", "exchange_info.json"), os.path.join(R, "reports", "backtest_cache", "exchange_info.json"),
          os.path.join(D, "exinfo.json")):            # later files override earlier (fresh exchangeInfo last)
    for k, v in json.load(open(p)).items():
        if v.get("_yr6a_synthetic"):
            EX.setdefault(k, {})
            continue
        EX[k] = v

# ---------------------------------------------------------------- per symbol rolling 24 h ticker → qualifier rows
CACHE = os.path.join(D, "qualifiers.pkl")
syms = sorted({os.path.basename(f)[:-4] for d in (C25, C26, ADD) for f in glob.glob(os.path.join(d, "*.csv"))})
# journal events (live) whose ticker numbers we compare: (pair, pass time)
J = pd.read_csv(os.path.join(D, "follow_raw.csv"), low_memory=False, usecols=["t", "e", "pair", "gate", "reason", "fl_chg24_pct", "fl_range24_pct",
                                                                               "fl_vol24_usd", "fl_rank"])
J = J.drop_duplicates(["t", "pair", "gate"]).copy()
J["ts"] = pd.to_datetime(J.t.astype(str).str[:23]).values.astype("datetime64[ms]").astype("int64")
J["T"] = J.ts // M5 * M5                              # the pass's bar close (the pass runs seconds after it)
need = J.groupby("pair").T.apply(lambda s: np.unique(s.values)).to_dict()

if os.path.exists(CACHE) and "--rebuild" not in sys.argv:
    Q, VAL, META = pd.read_pickle(CACHE)
else:
    qs, vals, meta = [], [], []
    for i, s in enumerate(syms):
        parts = [pd.read_csv(os.path.join(d, f"{s}.csv")) for d in (C25, C26, ADD) if os.path.exists(os.path.join(d, f"{s}.csv"))]
        parts = [p for p in parts if len(p)]
        if not parts:
            continue
        k = pd.concat(parts).drop_duplicates("open_time", keep="last").sort_values("open_time")
        first_kline = int(k.open_time.iloc[0])
        k = k[(k.open_time >= T0) & (k.open_time < T1)]
        if len(k) < 2:
            continue
        g = k.set_index("open_time").reindex(np.arange(k.open_time.iloc[0], k.open_time.iloc[-1] + M5, M5))
        o = g.o.values.astype(float)
        o_first = pd.Series(o).bfill().shift(287).values          # first traded open in the 24 h window
        o_first = np.where(np.isnan(o_first), o[~np.isnan(o)][0], o_first)
        c = g.c.ffill().values
        hi = g.h.rolling(288, min_periods=1).max().values; lo = g.l.rolling(288, min_periods=1).min().values
        qv = g.qvol.fillna(0).rolling(288, min_periods=1).sum().values
        chg = (c / o_first - 1) * 100
        rng = np.where((lo > 0) & (hi >= lo), (hi / np.where(lo > 0, lo, 1) - 1) * 100, 0.0)
        T = g.index.values + M5
        move = np.maximum(np.abs(chg), rng)
        ok = (move >= CHG) & (qv >= VMIN)
        e = EX.get(s, {})
        ob = e.get("onboardDate") or first_kline
        ut = e.get("underlyingType")
        alpha = "Alpha" in (e.get("underlyingSubType") or [])
        elig = (s.upper() not in SKIP) and s.isascii() and (ut in (None, "COIN"))
        meta.append(dict(pair=s, onboard=int(ob), ut=ut, alpha=alpha, elig=elig, first=first_kline, last=int(k.open_time.iloc[-1])))
        if ok.any():
            qs.append(pd.DataFrame(dict(T=T[ok], pair=s, chg=chg[ok], rng=rng[ok], vol=qv[ok])))
        if s in need:
            j = np.searchsorted(T, need[s]); j = np.clip(j, 0, len(T) - 1); hit = T[j] == need[s]
            vals.append(pd.DataFrame(dict(pair=s, T=need[s][hit], chg=chg[j[hit]], rng=rng[j[hit]], vol=qv[j[hit]])))
        if i % 100 == 0:
            print(f"  {i}/{len(syms)} {s}", flush=True)
    Q = pd.concat(qs, ignore_index=True); VAL = pd.concat(vals, ignore_index=True); META = pd.DataFrame(meta)
    pd.to_pickle((Q, VAL, META), CACHE)

META = META.set_index("pair")
say(f"# universe: {len(META)} USDT perps with 5m klines in 2024-12-20 → 2026-12-08 · eligible (COIN / unknown, not blacklisted) "
    f"{int(META.elig.sum())} · Alpha-tagged today {int(META.alpha.sum())} · non-COIN dropped {int((~META.ut.isin(['COIN']) & META.ut.notna()).sum())}")
Q = Q[Q.pair.map(META.elig) & (Q["T"] >= Q.pair.map(META.onboard) + AGE_D * 86_400_000)].copy()
Q["move"] = np.maximum(Q.chg.abs(), Q.rng); Q["chgq"] = Q.chg.abs() < CHG; Q["alpha"] = Q.pair.map(META.alpha).astype(bool)
Q = Q.sort_values(["T", "chgq", "move"], ascending=[True, True, False]).reset_index(drop=True)
Q["rk_all"] = Q.groupby("T").cumcount() + 1
Q["rk_grp"] = Q.groupby(["T", "alpha"]).cumcount() + 1
VAR = {"ONE cap 25": Q.rk_all <= 25, "ONE cap 50": Q.rk_all <= 50, "SPLIT 25 + Alpha 25": Q.rk_grp <= 25}
say(f"# qualifier rows (pass × coin passing move / volume / age / universe): {len(Q):,} over {Q['T'].nunique():,} passes · "
    f"median qualifiers per pass {Q.groupby('T').size().median():.0f} · passes where cap 25 binds {(Q.groupby('T').size() > 25).mean():.1%}")

# ---------------------------------------------------------------- ① ticker replication check vs the live journal numbers
v = J[J.gate == "FRENZY_FOLLOW"].merge(VAL, on=["pair", "T"], how="inner")
v = v[v.fl_vol24_usd.notna()]
say("\n## ① Ticker replication (live FRENZY_FOLLOW rows' own 24 h numbers vs the 5m rebuild at the same pass)")
say(f"rows {len(v)} · |change| gap median {np.nanmedian((v.fl_chg24_pct - v.chg).abs()):.2f} pt (p90 {np.nanpercentile((v.fl_chg24_pct - v.chg).abs(), 90):.2f}) · "
    f"range gap median {np.nanmedian((v.fl_range24_pct - v.rng).abs()):.2f} pt (p90 {np.nanpercentile((v.fl_range24_pct - v.rng).abs(), 90):.2f}) · "
    f"volume ratio median {np.nanmedian(v.vol / v.fl_vol24_usd):.3f} (p10 {np.nanpercentile(v.vol / v.fl_vol24_usd, 10):.3f} / p90 {np.nanpercentile(v.vol / v.fl_vol24_usd, 90):.3f})")

# ---------------------------------------------------------------- ② parity vs the live followed list
say("\n## ② Parity vs the live FRENZY followed list (journal FRENZY_FOLLOW / UNFOLLOW, 2026-11-19 → 12-08)")
J = J[J["T"] < pd.Timestamp("2026-12-09").value // 10**6].sort_values("ts")
mem = {name: set(zip(Q.pair[m], Q["T"][m])) for name, m in VAR.items()}
qual = set(zip(Q.pair, Q["T"]))
def near(S, p, T, k=1):                                 # on the list at this pass or ±k passes (the live pass may judge a bar a few s late)
    return any((p, T + d * M5) in S for d in range(-k, k + 1))
fs = J[(J.gate == "FRENZY_FOLLOW") & J.reason.str.contains("shortlist")]
fs_new = fs[~fs.reason.str.startswith("process start")]
uf = J[(J.gate == "FRENZY_UNFOLLOW") & J.reason.str.contains("below|cap displaced", regex=True)]
rows = []
for name, S in mem.items():
    rows.append(dict(variant=name,
                     follow_all=f"{np.mean([near(S, p, T) for p, T in zip(fs.pair, fs['T'])]):.0%}",
                     follow_new=f"{np.mean([near(S, p, T) for p, T in zip(fs_new.pair, fs_new['T'])]):.0%}",
                     follow_new_alpha=f"{np.mean([near(S, p, T) for p, T, a in zip(fs_new.pair, fs_new['T'], fs_new.pair.map(META.alpha)) if a]):.0%}",
                     follow_new_nonalpha=f"{np.mean([near(S, p, T) for p, T, a in zip(fs_new.pair, fs_new['T'], fs_new.pair.map(META.alpha)) if not a]):.0%}",
                     unfollow_off=f"{np.mean([not (p, T) in S for p, T in zip(uf.pair, uf['T'])]):.0%}"))
say(f"live 'shortlist' FOLLOW rows {len(fs)} (of which mid-process {len(fs_new)}) · move/volume/cap UNFOLLOW rows {len(uf)}")
say(f"qualifies before any cap (move ≥ 15 · vol ≥ $20M · age · universe) on live shortlist FOLLOW rows: "
    f"{np.mean([near(qual, p, T) for p, T in zip(fs.pair, fs['T'])]):.0%}")
say(pd.DataFrame(rows).to_string(index=False))
# hourly snapshot: reconstruct the live followed set (a process start resets it)
live_sets, cur, last_ps = {}, set(), -10**15
ev = J[["ts", "pair", "gate", "reason"]].values
hours = np.arange(pd.Timestamp("2026-11-20").value // 10**6, pd.Timestamp("2026-12-09").value // 10**6, H)
hi_ = 0
for ts, p, gate, reason in ev:
    while hi_ < len(hours) and hours[hi_] < ts:
        live_sets[hours[hi_]] = set(cur); hi_ += 1
    if str(reason).startswith("process start"):
        if ts - last_ps > 120_000:
            cur = set()
        last_ps = ts
    if gate == "FRENZY_FOLLOW":
        cur.add(p)
    else:
        cur.discard(p)
while hi_ < len(hours):
    live_sets[hours[hi_]] = set(cur); hi_ += 1
srows = []
Qh = Q[Q["T"].isin(hours)]
for name in VAR:
    a = b = na = nb = 0
    byh = Qh[VAR[name].loc[Qh.index]].groupby("T").pair.apply(set).to_dict()
    for h in hours:
        mine = byh.get(h, set()); lv = live_sets.get(h, set())
        a += len(mine & lv); na += len(mine); nb += len(lv)
        b += len(lv & mine)
    srows.append(dict(variant=name, mine_per_h=f"{na / len(hours):.1f}", live_per_h=f"{nb / len(hours):.1f}",
                      mine_in_live=f"{a / max(na, 1):.0%}", live_in_mine=f"{b / max(nb, 1):.0%}"))
say("hourly snapshot (live set = shortlist + flagged + restart seeds, so 'live in mine' is a floor):")
say(pd.DataFrame(srows).to_string(index=False))

# ---------------------------------------------------------------- ③ HT backtest: reachability
A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
A = A[A.cohort == "BACKTEST"].sort_values("te").reset_index(drop=True)
A["FS"], A["BU"] = A.FS.astype(bool), A.BU.astype(bool); A["dipn"] = pd.to_numeric(A.dip, errors="coerce")
CH = pd.read_pickle(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data", "crash_hours.pkl")).sort_values("t")
i = np.searchsorted(CH.t.values, A.te.values, side="right") - 1
A["crash"] = CH.on.values[np.clip(i, 0, len(CH) - 1)] == 1
per = {name: Q[m].groupby("pair")["T"].apply(lambda s: np.sort(s.values)).to_dict() for name, m in VAR.items()}
def reach(name, Wh):
    out = []
    for p, te in zip(A.pair, A.te):
        t = per[name].get(p)
        if t is None:
            out.append(False); continue
        j = np.searchsorted(t, te, side="right")
        out.append(j > 0 and t[j - 1] >= te - Wh * H)
    return np.array(out)
for name in VAR:
    for Wh in (0, 24, 96):
        A[f"R{Wh}|{name}"] = reach(name, Wh) if Wh else reach(name, 5 / 60)   # W 0 = the pass at te (or the one before)
# HISTORICAL rule: before DL 464 (commit a6d9cdb2, 2026-11-04 19:32 UTC) FRENZY read NO Alpha-tagged coin (alpha_subtype_filter_enabled ON since
# 2026-05-05). Alpha tag = TODAY's underlyingSubType (no tag history; Binance re-tagged ~62 coins on Oct-30/31, so this over-blocks before then).
ALPHA_OFF_UNTIL = pd.Timestamp("2026-11-04 19:32").value // 10**6
A["alpha_today"] = A.pair.map(lambda p: bool(META.alpha.get(p, False)))
for Wh in (0, 24, 96):
    A[f"R{Wh}|HIST Alpha-blocked pre-11-04"] = A[f"R{Wh}|SPLIT 25 + Alpha 25"] & ~(A.alpha_today & (A.te < ALPHA_OFF_UNTIL))
VARS_ALL = list(VAR) + ["HIST Alpha-blocked pre-11-04"]
A["in_universe"] = A.pair.map(lambda p: p in META.index and bool(META.elig.get(p, False)))
A["age_ok"] = [p in META.index and te >= META.onboard[p] + AGE_D * 86_400_000 for p, te in zip(A.pair, A.te)]

X = 0.75 * 0.24375 * 5
DAYS = pd.date_range(pd.to_datetime(A.te.min(), unit="ms").normalize(), pd.Timestamp("2026-11-17"))
def one_per_coin(g):
    keep, busy = [], {}
    for r in g.itertuples():
        if r.te < busy.get(r.pair, -1): keep.append(False); continue
        keep.append(True); busy[r.pair] = r.xt
    return np.array(keep, bool)
def today(g):                                          # step ③ of the audit: FS · dip ≥ 0.7 · BU, one per coin, MARKET_CRASH
    k = g[~g.FS & (g.dipn >= 0.7) & ~g.BU]; k = k[one_per_coin(k)]; return k[~k.crash.values]
def dcr(g):
    d = pd.to_datetime(g.xt, unit="ms").dt.normalize()
    r = (g.net * X / 100).groupby(d.values).sum().reindex(DAYS).fillna(0); e = np.r_[1, (1 + r).cumprod()]
    return (e[-1] ** (1 / len(DAYS)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100
def row(g, lab):
    if not len(g): return dict(set=lab, N=0)
    c, dd = dcr(g)
    return dict(set=lab, N=len(g), WR=f"{(g.net > 0).mean():.0%}", avg=f"{g.net.mean():+.2f}",
                wo_best3=f"{g.net.sort_values().iloc[:-3].mean():+.2f}" if len(g) > 3 else "", sum_pct=f"{g.net.sum():+.0f}",
                DCR=f"{c:+.3f}", maxDD=f"{dd:.0f}%",
                **{h: (f"{len(x)}·{(x.net > 0).mean():.0%}·{x.net.mean():+.2f}") for h, x in g.groupby("half")})
rng_ = np.random.default_rng(7)
def boot(g_r, g_u, n=4000):
    """day-clustered bootstrap (entry day): 90 % CI of reachable avg and of reachable − unreachable avg"""
    g = pd.concat([g_r.assign(R=True), g_u.assign(R=False)]); g["d"] = pd.to_datetime(g.te, unit="ms").dt.normalize()
    days = g.d.unique(); by = {d: x for d, x in g.groupby("d")}
    ra, df = [], []
    for _ in range(n):
        s = pd.concat([by[d] for d in rng_.choice(days, len(days))])
        r, u = s[s.R].net, s[~s.R].net
        ra.append(r.mean()); df.append(r.mean() - u.mean() if len(u) else np.nan)
    return np.nanpercentile(ra, [5, 95]), np.nanpercentile(df, [5, 95])

say("\n## ③ HT backtest signals vs the rebuilt read list")
say(f"signals {len(A)} · pair in the eligible universe {A.in_universe.mean():.0%} · listed ≥ 90 days at the signal {A.age_ok.mean():.0%}")
cov = []
for name in VARS_ALL:
    cov.append(dict(variant=name, **{f"reach W{Wh}h": f"{A[f'R{Wh}|{name}'].mean():.0%}" for Wh in (0, 24, 96)}))
say(pd.DataFrame(cov).to_string(index=False))

# live-window check (the 30 kept signals 10-23 → 11-17 of the audit)
LW = pd.read_csv(os.path.join(R, "reports", "HT_BACKTEST_AUDIT_2026-12-09_livewindow.csv"))
LW = LW.merge(A[["pair", "te"] + [c for c in A.columns if c.startswith("R")] + ["age_ok", "in_universe", "alpha_today"]], on=["pair", "te"], how="left")
say("\n### live-window kept signals (taken live = a real HT fill ± 15 min) vs reachability, ONE cap 25")
for lab, g in (("taken", LW[LW.taken]), ("never taken", LW[~LW.taken])):
    say(f"{lab:12s} {len(g):3d} · reachable W24 {int(g['R24|ONE cap 25'].sum())} · W96 {int(g['R96|ONE cap 25'].sum())} · W0 {int(g['R0|ONE cap 25'].sum())} "
        f"· SPLIT W24 {int(g['R24|SPLIT 25 + Alpha 25'].sum())} · cap50 W24 {int(g['R24|ONE cap 50'].sum())} · HIST W24 {int(g['R24|HIST Alpha-blocked pre-11-04'].sum())}")
LW["t"] = pd.to_datetime(LW.te, unit="ms").dt.strftime("%m-%d %H:%M")
say(LW[["pair", "t", "net", "taken", "age_ok", "R0|ONE cap 25", "R24|ONE cap 25", "R96|ONE cap 25", "R24|SPLIT 25 + Alpha 25", "R24|ONE cap 50", "R24|HIST Alpha-blocked pre-11-04", "alpha_today"]]
    .rename(columns=lambda c: c.replace("|ONE cap 25", "").replace("|SPLIT 25 + Alpha 25", " split").replace("|ONE cap 50", " c50").replace("|HIST Alpha-blocked pre-11-04", " hist")).to_string(index=False))

# ---------------------------------------------------------------- ④ results on today's stack
ALL = today(A)
res = []
for name in VARS_ALL:
    for Wh in (24, 96):
        col = f"R{Wh}|{name}"
        Rk = today(A[A[col]])                          # the reachable world: unreachable signals never happen (they hold no coin)
        Uk = ALL[~ALL[col].values]                     # what the full backtest booked on coins live could not read
        res.append((name, Wh, Rk, Uk))
say("\n## ④ HT on today's stack (FS off · dip ≥ 0.7 · BU off · one position per coin · MARKET_CRASH), 2025-01-19 → 2026-11-17")
say(f"one size X = 0.75 × 0.24375 × 5 = {X:.4f} · DCR over {len(DAYS)} calendar days")
tab = [row(ALL, "ALL (the backtest as read today)")]
for name, Wh, Rk, Uk in res:
    tab.append(row(Rk, f"REACHABLE W{Wh}h · {name}")); tab.append(row(Uk, f"  unreachable W{Wh}h · {name}"))
T4 = pd.DataFrame(tab); say(T4.fillna("").to_string(index=False))
T4.to_csv(os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_results.csv"), index=False)
say("\nday-clustered bootstrap 90 % CI (4,000 draws, entry day):")
for name, Wh, Rk, Uk in res:
    if not len(Uk):
        a, _ = boot(Rk, Rk.iloc[:0]); say(f"  W{Wh}h · {name:28s} reachable avg [{a[0]:+.2f}, {a[1]:+.2f}] · no unreachable kept trade"); continue
    a, d = boot(Rk, Uk)
    say(f"  W{Wh}h · {name:28s} reachable avg [{a[0]:+.2f}, {a[1]:+.2f}] · reachable − unreachable [{d[0]:+.2f}, {d[1]:+.2f}]")
say("\nby DESIGN / HOLDOUT block (the file's blk):")
for name, Wh, Rk, Uk in res:
    if name not in ("SPLIT 25 + Alpha 25", "HIST Alpha-blocked pre-11-04"): continue
    for b in ("DESIGN", "HOLDOUT"):
        r_, u_ = Rk[Rk.blk == b], Uk[Uk.blk == b]
        say(f"  {name[:12]} W{Wh}h {b:8s} reachable {len(r_)}·{(r_.net > 0).mean():.0%}·{r_.net.mean():+.2f} · unreachable {len(u_)}·"
            f"{(u_.net > 0).mean() if len(u_) else float('nan'):.0%}·{u_.net.mean() if len(u_) else float('nan'):+.2f}")
# why unreachable (HIST, W24): split by cause
U = ALL[~ALL["R24|HIST Alpha-blocked pre-11-04"].values].copy()
def cause(in_u, age, alpha, te, c50):
    if not in_u: return "not in universe (non-COIN / blacklist / no klines)"
    if not age: return "listed < 90 days"
    if alpha and te < ALPHA_OFF_UNTIL: return "Alpha coin before DL 464 (FRENZY blocked Alpha)"
    if c50: return "qualified but cap-displaced"
    return "24 h move < 15 % or volume < $20M"
U["cause"] = [cause(*x) for x in zip(U.in_universe, U.age_ok, U.alpha_today, U.te, U["R24|ONE cap 50"])]
say("\nwhy the kept signals are unreachable under the HISTORICAL rule (W 24 h):")
say(U.groupby("cause").net.agg(N="size", WR=lambda x: f"{(x > 0).mean():.0%}", avg=lambda x: f"{x.mean():+.2f}").to_string() if len(U) else "  none")
say("\nHT on today's stack split by TODAY's Alpha tag (the only thing that separates the live read list from the backtest):")
T5 = pd.DataFrame([row(ALL[~ALL.alpha_today.values], "non-Alpha coins"), row(ALL[ALL.alpha_today.values], "Alpha coins (today's tag)"),
                   row(ALL[ALL.alpha_today.values & (ALL.te < ALPHA_OFF_UNTIL).values], "  Alpha, before 2026-11-04 19:32 UTC"),
                   row(ALL[ALL.alpha_today.values & (ALL.te >= ALPHA_OFF_UNTIL).values], "  Alpha, after (FRENZY reads Alpha)")])
say(T5.fillna("").to_string(index=False)); T5.to_csv(os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_alpha.csv"), index=False)
A.to_csv(os.path.join(R, "reports", "HT_UNIVERSE_2026-12-09_signals.csv"), index=False)
open(os.path.join(D, "run_output.txt"), "w").write("\n".join(OUT))
