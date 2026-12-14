#!/usr/bin/env python3
"""EXH x "are pumps being bought?" — three market-state variables (P1 second-leg rate, P2 relief state, P3 pump retrace). 2026-12-14,
research only (no bot / config / service change). Pre-registration: reports/EXH_PUMP_MARKET_2026-12-14_PREREG.md (frozen). The observe-line
section of that file (EXH_BTC_DD30) is NOT run here.

Variables (market-wide, known at the EXH signal time T)
  P1  SECOND-LEG RATE (main): over every FRENZY coin (spike set allspk_ext.csv, extended 12-11 -> 12-14 with the same generator
      exh_expand_realis.spikes_one on the HT re-audit 5m tail) every 15m RSI(14) cross > 70 -> <= 70 (frenzy_ta_build.rsi = services.exhaustion.rsi,
      Wilder, CLOSED 15m bars built from the 5m grid by open // 15 min) whose cross-bar CLOSE lies in the coin's FRENZY window
      [spike close, spike close + 72 h] (EXH's universe). second leg = a 15m high in the 24 h after the cross close ABOVE the max high of the
      3 h before the cross (the 12 15m bars ending with the cross bar). P1(T) = share over crosses with cross close in [T - 7 d, T - 24 h)
      (24 h follow-up closed by T; crosses whose 24 h follow-up runs past the data end are dropped); >= 10 crosses else unscored.
      Zones >= 50 % (predicted WORSE) · 30 .. 50 % · < 30 %.
  P2  RELIEF: BTC last closed daily close >= +8 % above min(last 7 closed daily lows) AND <= -20 % under max(last 30 closed daily highs).
  P3  PUMP RETRACE (DL 744 P1): median 24 h post-peak drawdown over FRENZY spikes with spike bar in [T - 7 d, T - 24 h) and known_ms <= T, >= 5
      else unscored. HOLDING > -10 · MIXED -15 .. -10 · FADING <= -15; predicted-bad zone = HOLDING + MIXED (not FADING).
Cohorts: EXH backtest 1,672 kept fills (THEORY6_ADD1 bt_exh.csv.gz: te, net0 = today's TP 7 exit, x0) · real B30 EXH fills on today's stack
(B30_TODAY_STACK today_stack.csv, kept = blk empty, net = today's stack %; 68 rows = the 12-14 17:43 export's 68 EXH fills).
Pass bar = HT_REGIME window-unit switch bar: DESIGN < 2025-07 / HOLDOUT; day-block bootstrap seed 14 · 5,000 · Bonferroni 98.33 %; episodes = zone
days merged over gaps <= 3 days; one-size DCR X = 0.609375 over every calendar day (exit day).
Usage: venv/bin/python -I scripts/EXH_PUMP_MARKET_2026-12-14.py [--stage spikes|retrace|crosses|run]   (no arg = all, cached)"""
import glob, importlib, json, os, sys, warnings
import multiprocessing as mp
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
DP = importlib.import_module("DIST_PUMP_STATE_2026-12-12")   # imports UB (patches TB sources) + appends the B29 DIST 5m tail (to 12-11)
TB = DP.TB
K5_EXT = os.path.join(R, "reports", "HT_BACKTEST_REAUDIT_2026-12-14_data", "k5m_ext")   # 12-09 -> 12-14 14:15 (634 pairs), read-only
TB.K5M_SRC.append(K5_EXT)
from services import exhaustion as EX  # noqa: E402

D = os.path.join(R, "reports", "EXH_PUMP_MARKET_2026-12-14_data"); os.makedirs(D, exist_ok=True)
BAR, M15, HR, DAY = 300_000, 900_000, 3_600_000, 86_400_000
X = 0.5 * 0.24375 * 5
SPAN0, SPAN1 = "2024-06-02", "2026-11-16"
HOLD0 = int(pd.Timestamp("2025-07-01").value // 10**6)
HALVES = [("2024 (Jun-Dec)", "2024-06-02", "2024-12-31"), ("2025-H1", "2025-01-01", "2025-06-30"), ("2025-H2", "2025-07-01", "2025-12-31"),
          ("2026-H1", "2026-01-01", "2026-06-30"), ("2026-H2", "2026-07-01", "2026-11-16")]
B30_SPLIT = pd.Timestamp("2026-12-06")
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(str(s))


def tms(s):
    return int(pd.Timestamp(s).value // 10**6)


# ───────────────────────────── stage spikes: extend allspk_ext to 12-14 ─────────────────────────────
def stage_spikes():
    f = os.path.join(D, "spikes_all.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    import exh_expand_realis as XR
    import study_frenzy_swing_short_walk as W
    old = pd.read_csv(os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "allspk_ext.csv")).drop_duplicates(["pair", "spike_ms"])
    pairs = sorted({os.path.basename(x)[:-4] for x in glob.glob(os.path.join(K5_EXT, "*USDT.csv"))})
    skip = W.blacklist(); out = []
    with mp.get_context("fork").Pool(6) as pool:
        for r in pool.imap_unordered(XR.spikes_one, [(p, skip) for p in pairs], chunksize=4):
            out += r
    new = pd.DataFrame(out)
    cut = int(old.spike_ms.max())                     # 2026-12-11 15:35 — the old set's end
    a = set(zip(old.pair[old.spike_ms >= tms("2026-11-01")], old.spike_ms[old.spike_ms >= tms("2026-11-01")]))
    b = set(zip(new.pair[(new.spike_ms >= tms("2026-11-01")) & (new.spike_ms <= cut)], new.spike_ms[(new.spike_ms >= tms("2026-11-01")) & (new.spike_ms <= cut)]))
    add = new[new.spike_ms > cut].copy()
    # a new spike must also respect the 72 h one-per-window rule against the OLD set's last spike of that pair
    last = old.groupby("pair").spike_ms.max()
    add = add[[(p not in last.index) or (s >= last[p] + 72 * HR) for p, s in zip(add.pair, add.spike_ms)]]
    add["off_ms"] = add.spike_ms + 24 * HR; add["chk_ms"] = add.on_ms; add["chk_vwap"] = np.nan; add["src"] = "ext_1214"
    S = pd.concat([old, add], ignore_index=True).sort_values(["pair", "spike_ms"]).reset_index(drop=True)
    S.to_csv(f, index=False)
    json.dump(dict(old=len(old), added=len(add), validation_nov=f"old {len(a)} · re-run {len(b)} · both {len(a & b)}",
                   end=str(pd.to_datetime(S.spike_ms.max(), unit="ms"))), open(os.path.join(D, "spikes_ext.json"), "w"))
    print("spikes: old", len(old), "added", len(add), "| Nov 1 -> 12-11 validation old", len(a), "re-run", len(b), "both", len(a & b), flush=True)
    return S


# ───────────────────────────── stage retrace: DL 744 P1 retrace (DIST script's _spike_stats) for the added spikes ─────────────────────────────
def stage_retrace(S):
    f = os.path.join(D, "spikes_retrace_all.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    old = pd.read_csv(os.path.join(R, "reports", "DIST_PUMP_STATE_2026-12-12_data", "spikes_retrace.csv")).drop_duplicates(["pair", "spike_ms"])
    add = S[S.src == "ext_1214"].reset_index(drop=True)
    res = []
    for p, g in add.groupby("pair"):
        res += DP._spike_stats((p, g))
    z = pd.DataFrame(res, columns=["i", "retrace", "known_ms"]).set_index("i")
    add = add.join(z)
    A = pd.concat([old, add], ignore_index=True).sort_values("spike_ms").reset_index(drop=True)
    A.to_csv(f, index=False)
    return A


# ───────────────────────────── stage crosses (P1) ─────────────────────────────
def _crosses(args):
    pair, spk = args
    x = TB.load(pair)
    if x is None:
        return []
    t, o, h, l, c = x[0], x[1], x[2], x[3], x[4]
    g = t // M15
    b = pd.DataFrame({"g": g, "h": h, "l": l, "c": c}).groupby("g").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("c", "size"))
    t15 = b.index.values * M15; H15 = b.h.values; C15 = b.c.values; n = len(t15)
    if n < 30:
        return []
    r = TB.rsi(C15, 14)
    cl = t15 + M15                                       # close time of each 15m bar
    prev = np.r_[np.nan, r[:-1]]
    with np.errstate(invalid="ignore"):
        xs = np.nonzero((prev > 70) & (r <= 70))[0]
    out = []
    for s in spk:
        a0, a1 = np.searchsorted(cl, s), np.searchsorted(cl, s + 72 * HR, side="right")
        for k in xs[(xs >= a0) & (xs < a1)]:
            if k < 11:
                continue
            pre = H15[k - 11:k + 1].max()
            if k + 96 >= n:                               # 24 h follow-up not complete in the data
                out.append((pair, int(s), int(cl[k]), float(pre), np.nan, np.nan, float(r[k - 1]), float(r[k]))); continue
            post = H15[k + 1:k + 97].max()
            out.append((pair, int(s), int(cl[k]), float(pre), float(post), float(post > pre), float(r[k - 1]), float(r[k])))
    return out


def stage_crosses(S):
    f = os.path.join(D, "crosses.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    jobs = [(p, sorted(g.spike_ms.astype(np.int64).tolist())) for p, g in S.groupby("pair")]
    res = []
    with mp.get_context("fork").Pool(6) as pool:
        for o in pool.imap_unordered(_crosses, jobs, chunksize=4):
            res += o
    C = pd.DataFrame(res, columns=["pair", "spike_ms", "cross_ms", "pre3h_max", "post24h_max", "second_leg", "rsi_prev", "rsi"])
    C = C.sort_values("cross_ms").reset_index(drop=True)
    C.to_csv(f, index=False)
    return C


# ───────────────────────────── state readers ─────────────────────────────
class State:
    def __init__(self, C, A, btc):
        C = C[C.second_leg.notna()].sort_values("cross_ms")
        self.cm, self.cs = C.cross_ms.values.astype(np.int64), C.second_leg.values
        A = A[A.retrace.notna()].sort_values("spike_ms")
        self.sm, self.km, self.rt = A.spike_ms.values.astype(np.int64), A.known_ms.values, A.retrace.values
        b = btc.sort_values("open_time").reset_index(drop=True)
        b["low7"] = b.l.rolling(7, min_periods=7).min(); b["high30"] = b.h.rolling(30, min_periods=30).max()
        b["up7"] = (b.c / b.low7 - 1) * 100; b["dd30"] = (b.c / b.high30 - 1) * 100
        b["relief"] = (b.up7 >= 8) & (b.dd30 <= -20)
        b["known"] = b.open_time + DAY
        self.b = b

    def p1(self, T):
        a, z = np.searchsorted(self.cm, T - 7 * DAY), np.searchsorted(self.cm, T - DAY)
        n = z - a
        return (float(self.cs[a:z].mean() * 100) if n >= 10 else np.nan), int(n)

    def p2(self, T):
        j = np.searchsorted(self.b.known.values, T, side="right") - 1   # last bar whose close (open + 1 d) <= T
        if j < 0:
            return np.nan, np.nan, np.nan
        r = self.b.iloc[j]
        if np.isnan(r.low7) or np.isnan(r.high30):
            return np.nan, np.nan, np.nan
        return float(bool(r.relief)), float(r.up7), float(r.dd30)

    def p3(self, T):
        m = (self.sm >= T - 7 * DAY) & (self.sm < T - DAY) & (self.km <= T)
        return (float(np.median(self.rt[m])) if m.sum() >= 5 else np.nan), int(m.sum())


def score(df, st):
    a = [st.p1(int(t)) for t in df.te]; df["P1v"] = [x for x, _ in a]; df["P1n"] = [y for _, y in a]
    b = [st.p2(int(t)) for t in df.te]; df["P2v"] = [x for x, _, _ in b]; df["btc_up7"] = [y for _, y, _ in b]; df["btc_dd30"] = [z for _, _, z in b]
    c = [st.p3(int(t)) for t in df.te]; df["P3v"] = [x for x, _ in c]; df["P3n"] = [y for _, y in c]
    df["P1"] = np.select([df.P1v.isna(), df.P1v >= 50, df.P1v >= 30], ["unscored", "≥ 50 %", "30 … 50 %"], "< 30 %")
    df["P2"] = np.select([df.P2v.isna(), df.P2v == 1], ["unscored", "RELIEF"], "not relief")
    df["P3"] = np.select([df.P3v.isna(), df.P3v > -10, df.P3v > -15], ["unscored", "HOLDING", "MIXED"], "FADING")
    return df


# ───────────────────────────── stats (HT_REGIME machinery, adapted) ─────────────────────────────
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
    Dd = pd.date_range(pd.Timestamp(d0), pd.Timestamp(d1))
    if not len(g):
        return 0.0, 0.0
    d = pd.to_datetime(g.xt, unit="ms").dt.normalize()
    r = (g.net * g.w * X / 100).groupby(d.values).sum().reindex(Dd).fillna(0)
    e = np.r_[1, (1 + r).cumprod()]
    return (e[-1] ** (1 / len(Dd)) - 1) * 100, (e / np.maximum.accumulate(e) - 1).min() * 100


def boot_delta(df, z, lvl, B=5000, seed=14):
    rng = np.random.default_rng(seed)
    days = df.day.values; ud = np.unique(days)
    idx = {d: np.where(days == d)[0] for d in ud}
    net = df.net.values
    obs = net[z].mean() - net[~z].mean(); out = []
    for _ in range(B):
        ii = np.concatenate([idx[d] for d in rng.choice(ud, len(ud), replace=True)])
        zz = z[ii]
        if zz.sum() == 0 or (~zz).sum() == 0:
            continue
        out.append(net[ii][zz].mean() - net[ii][~zz].mean())
    a = (1 - lvl) / 2
    return obs, np.quantile(out, a), np.quantile(out, 1 - a)


def sline(x):
    return f"{len(x)} · {(x > 0).mean():.0%} · {x.mean():+.2f}" if len(x) else "0"


def ztab(df, var, order, sets=("DESIGN", "HOLDOUT", "full")):
    rows = []
    for st in sets:
        s = df if st == "full" else df[df.set == st]
        for z in order + ["unscored"]:
            x = s[s[var] == z]
            if z == "unscored" and not len(x):
                continue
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


def legs(df, var, bad, dose, lvl=1 - 0.05 / 3):
    """bad = set of zone labels (predicted-bad); dose = (bad-end, middle, other-end) labels or None."""
    sc = df[df[var] != "unscored"].reset_index(drop=True)
    inz = sc[var].isin(bad).values
    res = {}
    l1 = []
    for st in ("DESIGN", "HOLDOUT"):
        m = (sc.set == st).values
        zn, rs = sc.net.values[m & inz], sc.net.values[m & ~inz]
        l1.append((st, zn.mean() if len(zn) else np.nan, rs.mean() if len(rs) else np.nan, len(zn), len(rs)))
    res["1"] = all(nz > 0 and nr > 0 and z < 0 and r > 0 for _, z, r, nz, nr in l1)
    res["1_txt"] = " · ".join(f"{st} zone {z:+.2f} (N {nz}) vs rest {r:+.2f} (N {nr})" for st, z, r, nz, nr in l1)
    obs, lo, hi = boot_delta(sc, inz, lvl)
    res["2"] = hi < 0; res["2_txt"] = f"Δ zone − rest {obs:+.2f} · 98.33 % CI {lo:+.2f} … {hi:+.2f}"
    res["delta"] = (obs, lo, hi)
    zz = sc[inz]; ep = episodes(zz.day)
    es = [zz[zz.day.isin(e)].net.sum() for e in ep]
    neg = [x for x in es if x < 0]; tot = -sum(neg)
    share = (max(-x for x in neg) / tot) if neg else np.nan
    res["3"] = len(ep) >= 8 and bool(neg) and share < 0.5 and zz.net.sum() < 0
    res["3_txt"] = (f"{len(ep)} episodes · zone Σ {zz.net.sum():+.1f} % · worst losing episode {share:.0%} of the losing episodes' loss"
                    if neg else f"{len(ep)} episodes · no losing episode · zone Σ {zz.net.sum():+.1f} %")
    zmask = df[var].isin(bad)
    base, off, half = df.assign(w=1.0), df.assign(w=np.where(zmask, 0.0, 1.0)), df.assign(w=np.where(zmask, 0.5, 1.0))
    rows = []; ok_h = 0; ok_hh = 0
    for lab, a, b in [("full", SPAN0, SPAN1)] + HALVES:
        def sel(g):
            if lab == "full":
                return g
            xt = pd.to_datetime(g.xt, unit="ms")
            return g[(xt >= pd.Timestamp(a)) & (xt < pd.Timestamp(b) + pd.Timedelta(days=1))]
        b0, o0, h0 = dcr(sel(base), a, b), dcr(sel(off), a, b), dcr(sel(half), a, b)
        good = o0[0] > b0[0] and o0[1] > b0[1]; goodh = h0[0] > b0[0] and h0[1] > b0[1]
        if lab == "full":
            full_good, full_goodh = good, goodh
        else:
            ok_h += good; ok_hh += goodh
        rows.append(dict(span=lab, base_DCR=b0[0], base_maxDD=b0[1], OFF_DCR=o0[0], OFF_maxDD=o0[1], half_DCR=h0[0], half_maxDD=h0[1],
                         OFF_better="✓" if good else "✗", half_better="✓" if goodh else "✗"))
    res["4"] = full_good and ok_h >= 4
    res["4_txt"] = f"OFF: full {'✓' if full_good else '✗'} · halves {ok_h} / 5 (need ≥ 4) | ½ size: full {'✓' if full_goodh else '✗'} · halves {ok_hh} / 5"
    res["4half"] = full_goodh and ok_hh >= 4
    res["4_tab"] = pd.DataFrame(rows)
    if dose:
        m = {z: sc[sc[var] == z].net.mean() for z in dose}
        ok = all(not np.isnan(v) for v in m.values())
        res["5"] = ok and (min(m[dose[0]], m[dose[2]]) < m[dose[1]] < max(m[dose[0]], m[dose[2]])) and m[dose[0]] < m[dose[2]]
        res["5_txt"] = " · ".join(f"{k} {v:+.2f}" for k, v in m.items()) + " (middle between AND the bad end the worst)"
    else:
        res["5"] = None; res["5_txt"] = "n/a — binary variable, no frozen buckets"
    res["zone_avg"] = zz.net.mean(); res["rest_avg"] = sc.net.values[~inz].mean()
    return res


# ───────────────────────────── main ─────────────────────────────
def btc_daily():
    a = pd.read_csv(os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "btc1d.csv"))
    a = a[a.open_time < tms("2026-12-11")]                          # the 12-11 row was fetched mid-day (partial)
    K = pd.read_pickle(os.path.join(R, "reports", "HT_REGIME_2026-12-14_data", "k1d_all.pkl"))
    k = K[(K.pair == "BTCUSDT") & (K.open_time >= tms("2026-12-11"))][["open_time", "h", "l", "c"]]
    return pd.concat([a, k]).drop_duplicates("open_time", keep="last").sort_values("open_time").reset_index(drop=True)


def main():
    S = stage_spikes(); A = stage_retrace(S); C = stage_crosses(S)
    st = State(C, A, btc_daily())
    say("# EXH × pump market — run output (2026-12-14)")
    ext = json.load(open(os.path.join(D, "spikes_ext.json")))
    say(f"spikes: {len(S)} (old {ext['old']} + {ext['added']} added 12-11 → 12-14, end {ext['end']}; Nov re-run check {ext['validation_nov']}) · "
        f"retrace read {A.retrace.notna().sum()} / {len(A)}")
    say(f"crosses: {len(C)} on {C.pair.nunique()} coins in {C.groupby(['pair', 'spike_ms']).ngroups} FRENZY windows · follow-up complete "
        f"{C.second_leg.notna().sum()} · second-leg share overall {C.second_leg.mean():.1%} · pairs with spikes but no 5m data "
        f"{len(set(S.pair) - set(C.pair))}")

    # ── RSI parity with services/exhaustion.rsi (one coin, the full series) and backtest fills = crosses?
    B = pd.read_csv(os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data", "bt_exh.csv.gz"))
    B = B.rename(columns={"net0": "net", "x0": "xt"})[["pair", "te", "net", "xt", "hl"]].sort_values("te").reset_index(drop=True)
    B["te"] = B.te.astype(np.int64); B["xt"] = B.xt.astype(np.int64)
    ck = set(zip(C.pair, C.cross_ms))
    hit0 = np.mean([(p, t) in ck for p, t in zip(B.pair, B.te)]); hit1 = np.mean([(p, t - M15) in ck or (p, t) in ck or (p, t - BAR) in ck for p, t in zip(B.pair, B.te)])
    p0 = B.pair.iloc[0]; x = TB.load(p0); g = x[0] // M15
    c15 = pd.DataFrame({"g": g, "c": x[4]}).groupby("g").c.last().values[-3000:]
    a1, a2 = TB.rsi(c15, 14), EX.rsi(list(map(float, c15)), 14)
    mx = np.nanmax(np.abs(a1[14:] - np.array(a2[14:], dtype=float)))
    say(f"parity: services.exhaustion.rsi vs frenzy_ta_build.rsi on {p0} (3,000 15m bars) max |Δ| {mx:.2e} · backtest EXH fills whose (pair, te) is "
        f"one of my crosses (te = cross close) {hit0:.1%} (±1 bar {hit1:.1%})")

    B["day"] = pd.to_datetime(B.te, unit="ms").dt.normalize(); B["set"] = np.where(B.te < HOLD0, "DESIGN", "HOLDOUT")
    B = score(B, st)
    T = pd.read_csv(os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv"))
    T = T[T.s == "EXHAUSTION_SHORT"].copy(); n_all = len(T); n_blk = int(T.blk.notna().sum())
    T = T[T.blk.isna()].copy()
    T["te"] = (pd.to_datetime(T.o) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    T["xt"] = (pd.to_datetime(T.cl) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    T["day"] = pd.to_datetime(T.o).dt.normalize(); T["set"] = "REAL"
    T["era"] = np.where(pd.to_datetime(T.o) >= B30_SPLIT, "12-06 → 12-14", "11-18 → 12-05")
    T = score(T, st)
    B.to_csv(os.path.join(D, "bt_exh_state.csv"), index=False); T.to_csv(os.path.join(D, "b30_exh_state.csv"), index=False)

    say("\n## Coverage")
    for nm, df in (("backtest", B), ("B30 real", T)):
        say(f"- {nm}: {len(df)} fills · P1 scored {df.P1v.notna().mean():.0%} (median crosses per read {int(df.P1n.median())}, min {int(df.P1n.min())}) · "
            f"P2 scored {df.P2v.notna().mean():.0%} · P3 scored {df.P3v.notna().mean():.0%} (median spikes per read {int(df.P3n.median())})")
    say(f"- B30 EXH rows in today_stack {n_all}: {n_blk} blocked by today's filters, {len(T)} kept (real cohort)")
    sp = lambda a, b: a.rank().corr(b.rank())
    say(f"- Spearman on the backtest: P1×P3 {sp(B.P1v, B.P3v):+.2f} · P1×P2 {sp(B.P1v, B.P2v):+.2f} · P3×P2 {sp(B.P3v, B.P2v):+.2f} · "
        f"P1×BTC up7 {sp(B.P1v, B.btc_up7):+.2f}")

    VARS = [("P1", ["≥ 50 %", "30 … 50 %", "< 30 %"], {"≥ 50 %"}, ("≥ 50 %", "30 … 50 %", "< 30 %")),
            ("P2", ["RELIEF", "not relief"], {"RELIEF"}, None),
            ("P3", ["HOLDING", "MIXED", "FADING"], {"HOLDING", "MIXED"}, ("HOLDING", "MIXED", "FADING"))]

    say("\n## BATCH first — real B30 EXH fills on today's stack (in-sample, window units; never decisive)")
    say(f"all kept: {sline(T.net)} on {T.day.nunique()} days · 11-18 → 12-05 {sline(T[T.era == '11-18 → 12-05'].net)} · 12-06 → 12-14 "
        f"{sline(T[T.era == '12-06 → 12-14'].net)}")
    for var, order, bad, _ in VARS:
        rows = []
        for era in ("11-18 → 12-05", "12-06 → 12-14", "all B30"):
            s = T if era == "all B30" else T[T.era == era]
            for z in order + ["unscored"]:
                x = s[s[var] == z]
                if not len(x):
                    continue
                dm = x.groupby("day").net.mean()
                rows.append(dict(era=era, zone=z, N=len(x), WR=f"{(x.net > 0).mean():.0%}", avg=f"{x.net.mean():+.2f}", days=x.day.nunique(),
                                 days_pos=f"{int((dm > 0).sum())}/{len(dm)}"))
        say(f"\n**{var}** (predicted-bad zone: {', '.join(sorted(bad))}) — value range in B30 {T[var + 'v'].min():.1f} … {T[var + 'v'].max():.1f}")
        say(md(pd.DataFrame(rows)))
    dd = T.groupby("day").agg(N=("net", "size"), avg=("net", "mean"), P1=("P1v", "mean"), P2=("P2v", "mean"), P3=("P3v", "mean"),
                              btc_up7=("btc_up7", "mean"), btc_dd30=("btc_dd30", "mean")).reset_index()
    dd["day"] = dd.day.dt.strftime("%m-%d"); dd.to_csv(os.path.join(D, "b30_days.csv"), index=False)
    say("B30 day by day (aggregates per UTC day):"); say(md(dd))

    say("\n## BACKTEST — 1,672 kept EXH fills, today's TP 7 exit (DESIGN < 2025-07-01 · HOLDOUT ≥)")
    say(f"all: {sline(B.net)} · DESIGN {sline(B[B.set == 'DESIGN'].net)} · HOLDOUT {sline(B[B.set == 'HOLDOUT'].net)}")
    summary = []
    for var, order, bad, dose in VARS:
        say(f"\n### {var}")
        say(md(ztab(B, var, order)))
        res = legs(B, var, bad, dose)
        say(f"**pass legs (predicted-bad zone = {' + '.join(sorted(bad))})**")
        for k, nm in (("1", "zone < 0 & rest > 0 on DESIGN and HOLDOUT"), ("2", "Δ CI below 0 (day-block, 98.33 %)"),
                      ("3", "≥ 8 episodes, none ≥ 50 % of the zone loss"), ("4", "OFF raises DCR and lowers max DD, full + ≥ 4 / 5 half-years"),
                      ("5", "dose")):
            v = res[k]; mk = "n/a" if v is None else ("✓" if v else "✗")
            say(f"- leg {k} {mk} {nm}: {res[k + '_txt']}")
        say("\nbefore → after (OFF in zone · ½ size in zone), one size X 0.609, DCR %/day · max DD %:"); say(md(res["4_tab"]))
        allp = all(res[k] for k in "1234") and res["5"] is not False
        z, r_ = res["zone_avg"], res["rest_avg"]
        if allp:
            verdict = "SWITCH candidate → OBSERVE line (operator decides)"
        elif z < r_ and z > 0 and res["4half"]:
            verdict = "SIZE information (worse but profitable; ½ size improves DCR and DD)"
        elif z < r_ and z > 0:
            verdict = "worse-but-profitable zone, ½ size does NOT pass → REFUTED as a switch, no size action"
        else:
            verdict = "REFUTED (zone not worse than the rest)" if z >= r_ else "REFUTED (fails the switch bar)"
        summary.append(dict(variable=var, zone=" + ".join(sorted(bad)), N_zone=int(B[var].isin(bad).sum()), zone_avg=z, rest_avg=r_,
                            delta_CI=f"{res['delta'][0]:+.2f} ({res['delta'][1]:+.2f} … {res['delta'][2]:+.2f})",
                            **{f"leg{k}": ("n/a" if res[k] is None else ("✓" if res[k] else "✗")) for k in "12345"}, verdict=verdict))
    # ── P1 descriptive addendum (EXPLORATORY, never counted): the frozen zones put ~every fill in "≥ 50 %" → read the value itself
    say("\n### P1 descriptive addendum (EXPLORATORY — not a pre-registered test; never counted toward a verdict)")
    q = B.P1v.quantile([0, .05, .25, .5, .75, .95, 1]).round(1).tolist()
    say(f"P1 value distribution on the backtest fills (min · 5 · 25 · 50 · 75 · 95 % · max): {' · '.join(map(str, q))} · B30 fills "
        f"{T.P1v.min():.1f} … {T.P1v.max():.1f} (median {T.P1v.median():.1f})")
    cuts = B[B.set == "DESIGN"].P1v.quantile([.2, .4, .6, .8]).values      # outcome-blind: DESIGN fills' P1 values only
    lab = ["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]
    for df in (B, T):
        df["P1q"] = pd.cut(df.P1v, [-1] + list(cuts) + [101], labels=lab).astype(str)
    say(f"DESIGN quintile cuts (outcome-blind): {' / '.join(f'{c:.1f}' for c in cuts)} %")
    say(md(ztab(B, "P1q", lab)))
    say("B30 real per backtest quintile: " + " · ".join(f"{z} {sline(T[T.P1q == z].net)}" for z in lab if (T.P1q == z).any()))
    dB = B.groupby("day").agg(net=("net", "mean"), P1=("P1v", "mean"))
    say(f"Spearman P1 × net: fill level {sp(B.P1v, B.net):+.3f} (N {len(B)}) · day level {sp(dB.P1, dB.net):+.3f} ({len(dB)} days) · "
        f"DESIGN days {sp(dB[dB.index < pd.Timestamp('2025-07-01')].P1, dB[dB.index < pd.Timestamp('2025-07-01')].net):+.3f} · "
        f"HOLDOUT days {sp(dB[dB.index >= pd.Timestamp('2025-07-01')].P1, dB[dB.index >= pd.Timestamp('2025-07-01')].net):+.3f}")
    hi = B.P1q == "Q5 (highest)"
    o_, lo_, hi_ = boot_delta(B.reset_index(drop=True), hi.values, 0.90)
    say(f"Q5 − rest (day-block 90 % CI, descriptive): {o_:+.2f} ({lo_:+.2f} … {hi_:+.2f}) · Q5 by half-year: " +
        " · ".join(f"{h} {sline(B[(B.hl.str[:4] + ('-H' + B.hl.str[-1]) == h) & hi].net)}" for h in sorted(B.hl.unique())))

    say("\n## Summary"); say(md(pd.DataFrame(summary)))
    pd.DataFrame(summary).to_csv(os.path.join(D, "summary.csv"), index=False)

    # ── month by month (descriptive)
    drows = []
    for d in pd.date_range(SPAN0, "2026-12-14"):
        t = tms(d)
        drows.append(dict(d=d, P1=st.p1(t)[0], P2=st.p2(t)[0], P3=st.p3(t)[0]))
    DS = pd.DataFrame(drows); DS["month"] = DS.d.dt.to_period("M"); DS.to_csv(os.path.join(D, "daily_state.csv"), index=False)
    B["month"] = B.day.dt.to_period("M"); T["month"] = T.day.dt.to_period("M")
    mrows = []
    for mth, dd_ in DS.groupby("month"):
        x, y = B[B.month == mth], T[T.month == mth]
        dc = dcr(x.assign(w=1.0), dd_.d.min(), dd_.d.max())[0] if len(x) else np.nan
        mrows.append(dict(month=str(mth), bt_N=len(x), bt_WR=f"{(x.net > 0).mean():.0%}" if len(x) else "—", bt_avg=x.net.mean() if len(x) else np.nan,
                          bt_DCR=dc, real=sline(y.net) if len(y) else "", P1_pct=dd_.P1.mean(), P2_relief_days=f"{int((dd_.P2 == 1).sum())}/{len(dd_)}",
                          P3=dd_.P3.mean()))
    M = pd.DataFrame(mrows); M.to_csv(os.path.join(D, "monthly.csv"), index=False)
    say("\n## Month by month (descriptive; P1 / P3 = month mean of the daily 00:00 UTC read; P2 = relief days / days)"); say(md(M))
    mm = M[M.bt_N >= 5]
    say(f"months with ≥ 5 backtest fills: {len(mm)} · Spearman of monthly EXH avg with P1 {sp(mm.bt_avg, mm.P1_pct):+.2f} · with P3 {sp(mm.bt_avg, mm.P3):+.2f}")
    open(os.path.join(D, "run_output.txt"), "w").write("\n".join(OUT))


if __name__ == "__main__":
    stg = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else "all"
    if stg == "spikes":
        stage_spikes()
    elif stg == "retrace":
        stage_retrace(stage_spikes())
    elif stg == "crosses":
        stage_crosses(stage_spikes())
    else:
        main()
