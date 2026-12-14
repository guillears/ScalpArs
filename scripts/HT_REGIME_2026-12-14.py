#!/usr/bin/env python3
"""WILLY_HT x market regime ("does the pump market follow through?") — 2026-12-14, research only (no bot / config / service change).
Pre-registration: reports/HT_REGIME_2026-12-14_PREREG.md (frozen; the only edit = the R3 DESIGN tercile addendum, written by `--cuts`
BEFORE any outcome is read).

Stages
  --cuts   loads the HT cohort's entry times only, computes R3 (spikes / day over [T-7d, T)) and prints the DESIGN (< 2026-01-01) terciles.
           The `net` column is dropped before R3 is computed — outcome-blind.
  (none)   full study: R1 / R2 / R3 per signal, zone tables DESIGN / HOLDOUT / full, the 5 pass legs, OFF and 1/2-size before -> after DCR /
           max DD per half-year, month-by-month descriptive table + correlations, real HT fills per zone (window units).

Cohorts (HT_BACKTEST_REAUDIT_2026-12-14)
  G-363     rebuild today's stack (A = HT_FILTER_THEORY_AUDIT_2026-11-28 BACKTEST rows, FS off / dip >= 0.7 / BURST off / one per coin /
            MARKET_CRASH; 335 to 11-17) + the G generator extension 11-17 -> 12-14 on today's stack (28) = the report's "363". DECIDES.
  RB-333    the 12-09 rebuild after the funding guard (to 11-17) — shown beside.
Variables (market-wide, known at T)
  R1  median 24 h post-peak drawdown (DL 744 P1 retrace) over every FRENZY spike with spike bar in [T-7d, T-24h) AND its 24 h follow-up
      closed by T (known_ms <= T); >= 5 spikes else unscored. HOLDING > -10 · MIXED -15..-10 · FADING <= -15.
  R2  median 7-day return of the top-100 USDT perps by 7-day quote volume (ex BTC / ETH / BTCDOM / USDC) minus BTC 7-day return, at the
      last closed daily bar before T. Sign; buckets <= -5 / -5..+5 / >= +5.
  R3  FRENZY spikes with spike bar in [T-7d, T) / 7. Buckets = DESIGN terciles (addendum).
Stats: day-block bootstrap (seed 14, 5,000), episodes = zone signal days merged when consecutive zone days are <= 3 days apart,
one-size DCR X = 1.4625 over every calendar day (close day), Bonferroni 98.33 % on leg 2.
Usage: venv/bin/python -I scripts/HT_REGIME_2026-12-14.py [--cuts]"""
import glob, importlib, json, os, sys, time, urllib.request, warnings
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
RA = importlib.import_module("HT_BACKTEST_REAUDIT_2026-12-14")
D = os.path.join(R, "reports", "HT_REGIME_2026-12-14_data"); os.makedirs(D, exist_ok=True)
MIN, HR, DAY = 60_000, 3_600_000, 86_400_000
X = 1.4625
SPAN0, SPAN1 = "2025-01-19", "2026-12-14"
HOLD0 = pd.Timestamp("2026-01-01").value // 10**6
HALVES = [("2025-H1", "2025-01-19", "2025-06-30"), ("2025-H2", "2025-07-01", "2025-12-31"),
          ("2026-H1", "2026-01-01", "2026-06-30"), ("2026-H2", "2026-07-01", "2026-12-14")]
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(str(s))


def tms(s):
    return int(pd.Timestamp(s).value // 10**6)


# ───────────────────────────── cohorts ─────────────────────────────
def cohorts():
    A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
    A = A[A.cohort == "BACKTEST"].sort_values("te").reset_index(drop=True)
    A["FS"], A["BU"] = A.FS.astype(bool), A.BU.astype(bool); A["dipn"] = pd.to_numeric(A.dip, errors="coerce")
    bt_end = int(A.te.max())
    H = pd.read_pickle(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data", "crash_hours.pkl")).sort_values("t").reset_index(drop=True)
    A["crash"] = RA.crash_at(H, A.te.values)
    A["fguard"] = (A.f_min <= 15) & (A.f_rate >= 0.05)
    k3 = RA.one_per_coin(A[~A.FS & (A.dipn >= 0.7) & ~A.BU]); k3 = k3[~k3.crash.values]
    rb = k3[~k3.fguard.values]
    G = pd.read_pickle(os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data", "g_priced.pkl"))
    Gx = G[G.te > bt_end]; gk = RA.one_per_coin(Gx[Gx.filt_keep]); gk = gk[~gk.crash.values]
    cols = ["pair", "te", "xt", "net"]
    g363 = pd.concat([k3[cols].assign(src="rebuild"), gk[cols].assign(src="G")]).sort_values("te").reset_index(drop=True)
    rb = rb[cols].assign(src="rebuild").sort_values("te").reset_index(drop=True)
    for d in (g363, rb):
        d["te"] = d.te.astype(np.int64); d["xt"] = d.xt.astype(np.int64)
        d["day"] = pd.to_datetime(d.te, unit="ms").dt.normalize()
        d["set"] = np.where(d.te < HOLD0, "DESIGN", "HOLDOUT")
    return g363, rb


# ───────────────────────────── spikes (R1 / R3) ─────────────────────────────
def spikes():
    S = pd.read_csv(os.path.join(R, "reports", "DIST_PUMP_STATE_2026-12-12_data", "spikes_retrace.csv"))
    S = S.drop_duplicates(["pair", "spike_ms"]).sort_values("spike_ms").reset_index(drop=True)
    return S


SPK_END = None


def r3_of(S, T):
    sm = S.spike_ms.values
    return ((sm >= T - 7 * DAY) & (sm < T)).sum() / 7.0


def r1_of(S, T):
    sm, km, rt = S.spike_ms.values, S.known_ms.values, S.retrace.values
    m = (sm >= T - 7 * DAY) & (sm < T - DAY) & (km <= T) & ~np.isnan(rt)
    return (float(np.median(rt[m])) if m.sum() >= 5 else np.nan), int(m.sum())


# ───────────────────────────── daily klines (R2) ─────────────────────────────
def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=20) as r:
        w = int(r.headers.get("X-MBX-USED-WEIGHT-1M", "0") or 0)
        return json.loads(r.read()), w


def daily_store():
    """2025 store (open_time in ms/1e6, includes delisted pairs) + backtest_cache/k1d (to 11-15) + fapi tail 11-14 -> 12-14 (cached)."""
    f = os.path.join(D, "k1d_all.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    parts = []
    for p in glob.glob(os.path.join(R, "reports", "backtest_cache_2025", "k1d", "*.csv")):
        a = pd.read_csv(p); a["open_time"] = a.open_time.astype(np.int64) * 1_000_000; a["pair"] = os.path.basename(p)[:-4]; parts.append(a)
    alive = []
    for p in glob.glob(os.path.join(R, "reports", "backtest_cache", "k1d", "*.csv")):
        a = pd.read_csv(p); a["pair"] = os.path.basename(p)[:-4]; parts.append(a)
        if len(a) and a.open_time.iloc[-1] >= tms("2026-11-14"):
            alive.append(a.pair.iloc[0])
    tdir = os.path.join(D, "k1d_tail"); os.makedirs(tdir, exist_ok=True)
    t0 = tms("2026-11-13"); n = 0; peak = 0
    for p in sorted(x for x in alive if x.isascii()):
        tf = os.path.join(tdir, p + ".csv")
        if not os.path.exists(tf):
            try:
                js, w = _get(f"https://fapi.binance.com/fapi/v1/klines?symbol={p}&interval=1d&startTime={t0}&limit=40")
            except urllib.error.HTTPError as e:
                if e.code in (418, 429):
                    raise SystemExit(f"rate limit {e.code} — stop")
                js, w = [], 0
            peak = max(peak, w); n += 1
            pd.DataFrame([[int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]), float(x[7])] for x in js],
                         columns=["open_time", "o", "h", "l", "c", "vol", "qvol"]).to_csv(tf, index=False)
            if w > 900:
                time.sleep(30)
            time.sleep(0.08)
        a = pd.read_csv(tf); a["pair"] = p; parts.append(a)
    say(f"daily tail fetched: {n} requests · peak used weight {peak} / min")
    K = pd.concat(parts, ignore_index=True).drop_duplicates(["pair", "open_time"], keep="last")
    now = tms("2026-12-14")
    K = K[K.open_time < now]                      # closed bars only (12-14's bar is still forming)
    K.to_pickle(f)
    return K


def r2_table(K):
    """per day d (UTC 00:00): R2 from the bars closed by d (last closed bar = d - 1 day)."""
    K = K[~K.pair.isin(["BTCDOMUSDT", "USDCUSDT", "FDUSDUSDT"])].copy()
    K["d"] = pd.to_datetime(K.open_time, unit="ms").dt.normalize()
    K = K.drop_duplicates(["pair", "d"], keep="last")          # the 2025 store keeps open_time in ms / 1e6 (rounded) → same day twice
    C = K.pivot_table(index="d", columns="pair", values="c")
    Q = K.pivot_table(index="d", columns="pair", values="qvol")
    full = pd.date_range(C.index.min(), C.index.max())
    C, Q = C.reindex(full), Q.reindex(full)
    r7 = (C / C.shift(7) - 1) * 100
    q7 = Q.rolling(7, min_periods=7).sum()
    btc = r7["BTCUSDT"]
    alts = [c for c in C.columns if c not in ("BTCUSDT", "ETHUSDT")]
    sma20 = C.rolling(20, min_periods=20).mean()
    rows = []
    for d in full:
        q = q7.loc[d, alts].where(r7.loc[d, alts].notna()).dropna()
        top = q.sort_values(ascending=False).index[:100]
        med = float(r7.loc[d, top].median()) if len(top) >= 50 else np.nan
        br = float((C.loc[d, top] > sma20.loc[d, top]).mean() * 100) if len(top) >= 50 else np.nan
        rows.append(dict(bar=d, n_top=len(top), alt_med7=med, btc7=float(btc.loc[d]), breadth20=br))
    T = pd.DataFrame(rows)
    T["R2"] = T.alt_med7 - T.btc7
    T["known_day"] = T.bar + pd.Timedelta(days=1)          # bar d closes at d + 1 day 00:00
    bc = C["BTCUSDT"]
    T["btc30"] = ((bc / bc.shift(30) - 1) * 100).values
    T["btc_vs_30dh"] = ((bc / K[K.pair == "BTCUSDT"].set_index("d").h.reindex(full).rolling(30, min_periods=30).max() - 1) * 100).values
    return T.set_index("known_day")


def r2_of(T2, T):
    kd = pd.to_datetime(T, unit="ms").normalize()          # last closed daily bar before T = the bar that closed at kd 00:00
    return float(T2.R2.get(kd, np.nan))


# ───────────────────────────── stats ─────────────────────────────
def spear(a, b):
    m = a.notna() & b.notna()
    return a[m].rank().corr(b[m].rank())


def sline(x):
    return f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}" if len(x) else "0"


def episodes(days):
    d = sorted(pd.to_datetime(pd.Series(days).unique()))
    if not d:
        return []
    ep, cur = [], [d[0]]
    for a in d[1:]:
        if (a - cur[-1]).days <= 3:
            cur.append(a)
        else:
            ep.append(cur); cur = [a]
    ep.append(cur)
    return ep


def dcr(g, d0, d1):
    if not len(g):
        Dd = pd.date_range(d0, d1); return 0.0, 0.0
    d = pd.to_datetime(g.xt, unit="ms").dt.normalize()
    Dd = pd.date_range(pd.Timestamp(d0), pd.Timestamp(d1))
    r = (g.net * g.w * X / 100).groupby(d.values).sum().reindex(Dd).fillna(0)
    e = np.r_[1, (1 + r).cumprod()]
    return (e[-1] ** (1 / len(Dd)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100


def boot_delta(df, zmask, lvl, B=5000, seed=14):
    rng = np.random.default_rng(seed)
    days = df.day.values; ud = np.unique(days)
    idx = {d: np.where(days == d)[0] for d in ud}
    net = df.net.values; z = zmask
    obs = net[z].mean() - net[~z].mean()
    out = []
    for _ in range(B):
        pick = rng.choice(ud, len(ud), replace=True)
        ii = np.concatenate([idx[d] for d in pick])
        zz = z[ii]
        if zz.sum() == 0 or (~zz).sum() == 0:
            continue
        out.append(net[ii][zz].mean() - net[ii][~zz].mean())
    a = (1 - lvl) / 2
    return obs, np.quantile(out, a), np.quantile(out, 1 - a)


def ztab(df, var, order):
    rows = []
    for st in ("DESIGN", "HOLDOUT", "full"):
        s = df if st == "full" else df[df.set == st]
        for z in order + ["unscored"]:
            x = s[s[var] == z]
            rows.append(dict(set=st, zone=z, N=len(x), WR=f"{(x.net > 0).mean():.0%}" if len(x) else "—",
                             avg=f"{x.net.mean():+.2f}" if len(x) else "—", sum=f"{x.net.sum():+.1f}",
                             days=x.day.nunique(), episodes=len(episodes(x.day))))
    return pd.DataFrame(rows)


def md(df):
    cols = list(df.columns)
    s = "| " + " | ".join(map(str, cols)) + " |\n|" + "---|" * len(cols) + "\n"
    for r in df.itertuples(index=False):
        s += "| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:+.2f}" if isinstance(v, float) else str(v)) for v in r) + " |\n"
    return s


def legs(df, var, bad, mid, other, lvl=1 - 0.05 / 3, rb=None):
    sc = df[df[var] != "unscored"]
    res = {}
    # 1 — zone < 0 and rest > 0 on DESIGN and HOLDOUT (rest = scored non-zone)
    l1 = []
    for st in ("DESIGN", "HOLDOUT"):
        s = sc[sc.set == st]; zn, rs = s[s[var] == bad].net, s[s[var] != bad].net
        l1.append((st, zn.mean() if len(zn) else np.nan, rs.mean() if len(rs) else np.nan, len(zn)))
    res["1"] = all(len_ > 0 and z < 0 and r > 0 for _, z, r, len_ in l1)
    res["1_txt"] = " · ".join(f"{st} zone {z:+.2f} (N {n}) vs rest {r:+.2f}" for st, z, r, n in l1)
    # 2 — day-block bootstrap of zone − rest, full span, 98.33 %
    obs, lo, hi = boot_delta(sc.reset_index(drop=True), (sc[var] == bad).values, lvl)
    res["2"] = hi < 0; res["2_txt"] = f"Δ {obs:+.2f} · 98.33 % CI {lo:+.2f} … {hi:+.2f}"
    # 3 — >= 8 episodes, no episode >= 50 % of the zone loss
    zz = sc[sc[var] == bad]; ep = episodes(zz.day)
    es = [zz[zz.day.isin(e)].net.sum() for e in ep]
    neg = [x for x in es if x < 0]; tot_neg = -sum(neg)
    share = (max(-x for x in neg) / tot_neg) if neg else np.nan
    res["3"] = len(ep) >= 8 and bool(neg) and share < 0.5 and zz.net.sum() < 0
    res["3_txt"] = f"{len(ep)} episodes · zone Σ {zz.net.sum():+.1f} · worst episode {share:.0%} of the episodes' losses" if neg else f"{len(ep)} episodes · no losing episode"
    # 4 — OFF in zone: DCR up AND max DD shallower, full span and >= 3 of 4 halves
    base = df.assign(w=1.0); off = df.assign(w=np.where(df[var] == bad, 0.0, 1.0)); half = df.assign(w=np.where(df[var] == bad, 0.5, 1.0))
    rows = []; ok_h = 0
    for lab, a, b in [("full", SPAN0, SPAN1)] + HALVES:
        sel = lambda g: g if lab == "full" else g[(pd.to_datetime(g.xt, unit="ms") >= pd.Timestamp(a)) & (pd.to_datetime(g.xt, unit="ms") < pd.Timestamp(b) + pd.Timedelta(days=1))]
        b0, o0, h0 = dcr(sel(base), a, b), dcr(sel(off), a, b), dcr(sel(half), a, b)
        good = o0[0] > b0[0] and o0[1] > b0[1]
        if lab != "full":
            ok_h += good
        else:
            full_good = good
        rows.append(dict(span=lab, base_DCR=b0[0], base_maxDD=b0[1], OFF_DCR=o0[0], OFF_maxDD=o0[1], half_DCR=h0[0], half_maxDD=h0[1],
                         OFF_better="✓" if good else "✗"))
    res["4"] = full_good and ok_h >= 3; res["4_txt"] = f"full {'✓' if full_good else '✗'} · halves {ok_h} / 4"
    res["4_tab"] = pd.DataFrame(rows)
    # 5 — dose: middle between the two others (full span)
    m = {z: sc[sc[var + "_b"] == z].net.mean() for z in (bad, mid, other)} if var + "_b" in sc else {}
    res["5"] = (min(m[bad], m[other]) < m[mid] < max(m[bad], m[other])) if m and all(not np.isnan(v) for v in m.values()) else False
    res["5_txt"] = " · ".join(f"{k} {v:+.2f}" for k, v in m.items())
    return res


# ───────────────────────────── main ─────────────────────────────
def main(cuts_only):
    g, rb = cohorts()
    S = spikes()
    spk_end = int(S.spike_ms.max())
    if cuts_only:
        blind = g.drop(columns=["net", "xt"])
        blind["R3"] = [r3_of(S, int(t)) for t in blind.te]
        dz = blind[blind.set == "DESIGN"].R3
        q1, q2 = dz.quantile(1 / 3), dz.quantile(2 / 3)
        print(f"G-363 cohort: {len(blind)} signals · DESIGN {len(dz)} · R3 DESIGN terciles (outcome-blind) = {q1:.2f} / {q2:.2f} spikes per day "
              f"(DESIGN R3 min {dz.min():.2f} · median {dz.median():.2f} · max {dz.max():.2f}) · computed {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC")
        json.dump(dict(q1=round(float(q1), 2), q2=round(float(q2), 2), at=f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC"), open(os.path.join(D, "r3_cuts.json"), "w"))
        return
    cuts = json.load(open(os.path.join(D, "r3_cuts.json")))
    q1, q2 = cuts["q1"], cuts["q2"]
    say("# HT regime study — run output (2026-12-14)")
    say(f"R3 cuts (frozen, addendum written {cuts['at']}): {q1} / {q2} spikes per day")
    K = daily_store(); T2 = r2_table(K)
    T2.reset_index().to_csv(os.path.join(D, "daily_market_state.csv"), index=False)

    def score(df):
        r1 = [r1_of(S, int(t)) for t in df.te]
        df["R1v"] = [a for a, _ in r1]; df["R1n"] = [b for _, b in r1]
        df["R2v"] = [r2_of(T2, int(t)) for t in df.te]
        df["R3v"] = [r3_of(S, int(t)) for t in df.te]
        df["R1"] = np.select([df.R1v.isna(), df.R1v > -10, df.R1v > -15], ["unscored", "HOLDING", "MIXED"], "FADING")
        df["R1_b"] = df.R1
        df["R2"] = np.select([df.R2v.isna(), df.R2v > 0], ["unscored", "alts stronger (> 0)"], "alts weaker (≤ 0)")
        df["R2_b"] = np.select([df.R2v.isna(), df.R2v <= -5, df.R2v < 5], ["unscored", "≤ −5", "−5 … +5"], "≥ +5")
        df["R3"] = np.select([df.R3v.isna(), df.R3v < q1, df.R3v < q2], ["unscored", "low", "mid"], "high")
        df["R3_b"] = df.R3
        df["spk_partial"] = df.te > spk_end
        return df
    g = score(g); rb = score(rb)
    g.to_csv(os.path.join(D, "ht_signals_g363.csv"), index=False); rb.to_csv(os.path.join(D, "ht_signals_rb333.csv"), index=False)

    say(f"\n## Coverage\nG-363: {len(g)} signals {g.day.min():%Y-%m-%d} → {g.day.max():%Y-%m-%d} · DESIGN {int((g.set == 'DESIGN').sum())} · HOLDOUT {int((g.set == 'HOLDOUT').sum())} · "
        f"{sline(g.net)} · RB-333 {sline(rb.net)}")
    say(f"R1 scored {g.R1v.notna().mean():.0%} (median spikes per read {int(g.R1n.median())}) · R2 scored {g.R2v.notna().mean():.0%} (top-N median "
        f"{int(T2.n_top.median())}) · R3 scored {g.R3v.notna().mean():.0%} · spike file ends {pd.to_datetime(spk_end, unit='ms'):%Y-%m-%d %H:%M} → "
        f"{int(g.spk_partial.sum())} signals after it read a partial R3 window (R1 needs spikes ≤ T − 24 h: partial for {int((g.te - DAY > spk_end).sum())})")
    sp = S.assign(m=pd.to_datetime(S.spike_ms, unit="ms").dt.to_period("Q")).groupby("m").agg(spikes=("pair", "size"), coins=("pair", "nunique"))
    say("spike count per quarter (universe grows → R3 drifts up): " + " · ".join(f"{k} {r.spikes}/{r.coins}c" for k, r in sp.loc["2024Q4":].iterrows()))
    say(f"variable correlations on G-363 (Spearman): R1×R2 {spear(g.R1v, g.R2v):+.2f} · R1×R3 {spear(g.R1v, g.R3v):+.2f} · "
        f"R2×R3 {spear(g.R2v, g.R3v):+.2f}")

    VARS = [("R1", "FADING", "MIXED", "HOLDING", ["HOLDING", "MIXED", "FADING"]),
            ("R2", "alts weaker (≤ 0)", None, None, ["alts stronger (> 0)", "alts weaker (≤ 0)"]),
            ("R3", "low", "mid", "high", ["low", "mid", "high"])]
    summary = []
    for var, bad, mid, oth, order in VARS:
        say(f"\n## {var}")
        say("### G-363 (decides)"); say(md(ztab(g, var, order)))
        if var == "R2":
            say("buckets (dose):"); say(md(ztab(g, "R2_b", ["≤ −5", "−5 … +5", "≥ +5"])))
            res = legs(g.assign(R2_b=g.R2_b.replace({"≤ −5": "alts weaker (≤ 0)"})), var, bad, None, None)
            m = {z: g[g.R2_b == z].net.mean() for z in ("≤ −5", "−5 … +5", "≥ +5")}
            res["5"] = min(m["≤ −5"], m["≥ +5"]) < m["−5 … +5"] < max(m["≤ −5"], m["≥ +5"])
            res["5_txt"] = " · ".join(f"{k} {v:+.2f}" for k, v in m.items())
        else:
            res = legs(g, var, bad, mid, oth)
        say("### RB-333 (12-09 rebuild after the funding guard, to 11-17)"); say(md(ztab(rb, var, order)))
        say(f"\n**pass legs (G-363, predicted-bad zone = {bad})**")
        for k, nm in (("1", "zone < 0 & rest > 0, DESIGN and HOLDOUT"), ("2", "Δ CI below 0 (day-block, 98.33 %)"),
                      ("3", "≥ 8 episodes, no episode ≥ 50 % of loss"), ("4", "OFF raises DCR and lowers max DD, full + ≥ 3/4 halves"),
                      ("5", "dose: middle bucket between")):
            say(f"- leg {k} {'✓' if res[k] else '✗'} {nm}: {res[k + '_txt']}")
        say("\nbefore → after (OFF in zone; ½ size in zone), one size X 1.4625, DCR %/day / max DD %:"); say(md(res["4_tab"]))
        summary.append(dict(variable=var, zone=bad, **{f"leg{k}": "✓" if res[k] else "✗" for k in "12345"},
                            verdict="OBSERVE candidate" if all(res[k] for k in "12345") else "FAIL"))
    say("\n## Summary of pass legs"); say(md(pd.DataFrame(summary)))

    # ───── month by month ─────
    g["month"] = g.day.dt.to_period("M")
    dm = T2.copy(); dm.index = pd.to_datetime(dm.index)
    drows = []
    for d in pd.date_range(SPAN0, SPAN1):
        T = tms(d)
        drows.append(dict(d=d, R1=r1_of(S, T)[0], R3=r3_of(S, T), R2=float(T2.R2.get(d, np.nan)), btc30=float(T2.btc30.get(d, np.nan)),
                          btc_vs_30dh=float(T2.btc_vs_30dh.get(d, np.nan)), breadth=float(T2.breadth20.get(d, np.nan))))
    DS = pd.DataFrame(drows); DS["month"] = DS.d.dt.to_period("M"); DS.to_csv(os.path.join(D, "daily_regime_vars.csv"), index=False)
    mrows = []
    for mth, dd in DS.groupby("month"):
        x = g[g.month == mth]
        a, b = dd.d.min(), dd.d.max()
        dc = dcr(x.assign(w=1.0), a, b)[0] if len(x) else 0.0
        mrows.append(dict(month=str(mth), N=len(x), WR=f"{(x.net > 0).mean():.0%}" if len(x) else "—", avg=x.net.mean() if len(x) else np.nan,
                          DCR=dc, R1=dd.R1.mean(), R2=dd.R2.mean(), R3=dd.R3.mean(), btc30=dd.btc30.iloc[-1], btc_vs_30dh=dd.btc_vs_30dh.mean(),
                          breadth=dd.breadth.mean()))
    M = pd.DataFrame(mrows); M.to_csv(os.path.join(D, "monthly.csv"), index=False)
    say("\n## Month by month (descriptive; R1 / R2 / R3 / breadth / BTC vs 30-d high = month mean of the daily 00:00 read, BTC 30 d = month end)")
    say(md(M))
    mm = M[M.N >= 3]
    say(f"correlation of monthly HT avg with each (months with N ≥ 3: {len(mm)}): " + " · ".join(
        f"{c} Pearson {mm.avg.corr(mm[c]):+.2f} / Spearman {spear(mm.avg, mm[c]):+.2f}" for c in ("R1", "R2", "R3", "btc30", "btc_vs_30dh", "breadth")))
    good, bad_ = mm[mm.avg > 0], mm[mm.avg <= 0]
    say("good (avg > 0) vs bad months, mean of each feature: " + " · ".join(f"{c} {good[c].mean():+.1f} vs {bad_[c].mean():+.1f}" for c in ("R1", "R2", "R3", "btc30", "btc_vs_30dh", "breadth")))

    # ───── real fills (operator addition 12-14: in-sample / descriptive, never decisive) ─────
    C = RA.C
    rf = pd.read_csv(os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data", "real_fills.csv"), low_memory=False)
    n_all = len(rf)
    rf["te"] = rf.te.astype(np.int64)
    def fguard(p, te):
        ft, fr = C.funding(p); j = np.searchsorted(ft, te, side="right")
        return bool(j < len(ft) and ft[j] - te <= 15 * MIN and fr[j] * 100 >= 0.05)
    rf["fguard"] = [fguard(p, t) for p, t in zip(rf.pair, rf.te)]
    rf["blk2"] = np.where(rf.blk.fillna("").astype(str) != "", rf.blk.fillna("").astype(str),
                          np.where(rf.crash.astype(bool), "MARKET_CRASH", np.where(rf.fguard, "FUNDING_GUARD", "")))
    say(f"\n## Real HT fills — master + every batch through 12-14 (in-sample / descriptive, never decisive)")
    say(f"Source: every FRENZY_WILLY_HT fill in exports_archive (latest scalpars_orders_paper_2026-12-14_14-06-10.csv), dedup opened_at · pair · "
        f"direction: {n_all} fills {rf.k.min()[:10]} → {rf.k.max()[:10]} (the 35 HT fills of the B25–B29 cohort.csv are all inside; its 28 other rows are plain "
        f"FRENZY_WILLY, not HT). Today's filters: " + " · ".join(f"{k or 'kept'} {v}" for k, v in rf.blk2.value_counts().items()))
    rf = rf[(rf.blk2 == "") & rf.r6.notna()].copy()
    rf["day"] = pd.to_datetime(rf.te, unit="ms").dt.normalize()
    rf = score(rf.assign(net=rf.r6, xt=rf.r6_xt.astype(np.int64), set="REAL"))
    rf["month"] = rf.day.dt.to_period("M")
    rf[["pair", "k", "day", "r6", "r6_why", "booked", "era", "R1v", "R2v", "R3v", "R1", "R2", "R3"]].to_csv(os.path.join(D, "real_fills_regime.csv"), index=False)
    say(f"Kept on today's filters: {sline(rf.net)} on {rf.day.nunique()} windows (UTC days), re-priced at today's HT exit from the booked entry "
        f"(booked as traded {rf.booked.mean():+.2f}; {int((rf.era != 'TP6 (today\'s exit)').sum())} of them were booked on older WILLY exits).")
    # exit parity
    M2 = pd.read_csv(os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data", "item2_matched.csv"))
    def par(m):
        gp = m.r6 - m.bt
        return f"{len(m)} matched · within 0.5 pt {(gp.abs() <= 0.5).mean():.0%} · same outcome {(m.r6_why == m.bt_why).mean():.0%} · mean gap (real − backtest) {gp.mean():+.2f} · median {gp.median():+.2f}"
    say("\n### Exit parity — the SAME exit on both sides")
    say("Both sides run one walker (STATE_EXIT_2026-11-21_common.walk on 1m): TP +6 net (maker) / stop −4 (stop first inside a bar, 0.10 stop slip, taker) / "
        "24 h time exit, taker + maker fees, real funding settlements. Backtest entry = 1m open × 1.001; real entry = the booked fill price and minute. "
        "No real fill below carries its old booked exit.")
    say(f"- all real fills with a backtest twin (pair ± 15 min): {par(M2)}")
    say(f"- twins of fills kept by today's filters: {par(M2[M2.kept.astype(bool)])}")
    say("- the gap is entry price, not exit: the outcome flips are fills 0.4–0.6 % above the backtest's assumed entry (re-audit item 2).")
    sh = rf.copy(); sh["day_s"] = sh.day.dt.strftime("%Y-%m-%d")
    say("\n### Every kept real fill with its regime read (operator ask)")
    say(md(sh[["day_s", "pair", "r6", "r6_why", "R1v", "R1", "R2v", "R2", "R3v", "R3"]].rename(columns={"day_s": "day", "r6": "net today's exit", "r6_why": "exit"})))
    # real vs backtest per zone
    say("\n### Real vs backtest per zone (G-363 2-year · G-363 in the live window 10-23 → 12-14 · real) — window units for real")
    lw0 = tms("2026-10-23")
    for var, _, _, _, order in VARS:
        rows = []
        for z in order + ["unscored"]:
            b, bl, x = g[g[var] == z], g[(g[var] == z) & (g.te >= lw0)], rf[rf[var] == z]
            if not (len(b) or len(x)):
                continue
            dsum = x.groupby("day").net.mean()
            rows.append(dict(zone=z, bt_2y=sline(b.net), bt_live_window=sline(bl.net), real=sline(x.net), real_windows=x.day.nunique(),
                             real_window_avg=dsum.mean() if len(dsum) else np.nan, real_windows_pos=f"{int((dsum > 0).sum())}/{len(dsum)}"))
        say(f"**{var}**"); say(md(pd.DataFrame(rows)))
    say("### Real vs backtest per month")
    rows = []
    for mth in sorted(set(rf.month)):
        b, x = g[g.month == mth], rf[rf.month == mth]
        rows.append(dict(month=str(mth), bt=sline(b.net), real=sline(x.net), real_windows=x.day.nunique(),
                         R1=float(M.set_index("month").R1.get(str(mth), np.nan)), R2=float(M.set_index("month").R2.get(str(mth), np.nan)),
                         R3=float(M.set_index("month").R3.get(str(mth), np.nan))))
    say(md(pd.DataFrame(rows)))
    # where the real fills sit vs the backtest's 2-year average
    bavg = g.net.mean()
    mon = g.groupby("month").net.mean(); w_m = rf.month.value_counts()
    bt_in_months = float((mon.reindex(w_m.index) * w_m).sum() / w_m.sum())
    lines = [f"backtest 2-year avg {bavg:+.2f} / fill",
             f"backtest avg in the real fills' months, weighted by real fill count {bt_in_months:+.2f} ({', '.join(f'{k}: {mon.get(k, np.nan):+.2f}' for k in sorted(w_m.index))})",
             f"backtest in the live window 10-23 → 12-14 {sline(g[g.te >= lw0].net)}"]
    for var in ("R1", "R2", "R3"):
        zm = g.groupby(var).net.mean(); wz = rf[var].value_counts()
        lines.append(f"backtest avg in the real fills' {var} zones, weighted by real fill count {float((zm.reindex(wz.index) * wz).sum() / wz.sum()):+.2f} "
                     f"(real mix: {', '.join(f'{k} {v}' for k, v in wz.items())})")
    mz = g.groupby(["month", "R1"]).net.mean(); wmz = rf.groupby(["month", "R1"]).size()
    v = mz.reindex(wmz.index)
    lines.append(f"backtest avg in the real fills' exact month × R1 cells {float((v * wmz).sum() / wmz[v.notna()].sum()):+.2f} (cells with a backtest read {int(v.notna().sum())}/{len(v)})")
    lines.append(f"real kept fills {rf.net.mean():+.2f} / fill")
    say("\n### Are the real fills where the backtest also wins?"); [say("- " + l) for l in lines]
    open(os.path.join(D, "run_output.txt"), "w").write("\n".join(OUT))


def decomp():
    """Addendum (operator 12-14 "this is not good at all!"): the live-window backtest signals (G, entered 10-23 → 12-14) vs the real today's-stack
    fills (real_fills_regime.csv, today's exit r6), matched on pair with entries ≤ 60 min apart → both / backtest-only / live-only."""
    g = pd.read_csv(os.path.join(D, "ht_signals_g363.csv")); r = pd.read_csv(os.path.join(D, "real_fills_regime.csv"))
    g["t"] = pd.to_datetime(g.te, unit="ms"); r["t"] = pd.to_datetime(r.k)
    w = g[(g.t >= "2026-10-23") & (g.t < "2026-12-15")].reset_index(drop=True)
    used, m = set(), []
    for x in w.itertuples():
        c = r[(r.pair == x.pair) & ((r.t - x.t).abs() <= pd.Timedelta(minutes=60))]
        m.append(c.index[0] if len(c) else None)
        if len(c):
            used.add(c.index[0])
    w["real"] = m

    def s_(v):
        v = pd.Series(v, dtype=float)
        return f"{len(v)} · {(v > 0).mean():.0%} · {v.mean():+.2f} · Σ {v.sum():+.1f}" if len(v) else "0"
    mt, bo, ro = w[w.real.notna()], w[w.real.isna()], r[~r.index.isin(used)]
    print("both — backtest", s_(mt.net), "| real", s_(r.loc[mt.real.astype(int)].r6))
    print("backtest-only (live did not take)", s_(bo.net))
    print("live-only (no backtest twin)", s_(ro.r6))


if __name__ == "__main__":
    if "--decomp" in sys.argv:
        decomp()
    else:
        main("--cuts" in sys.argv)
