#!/usr/bin/env python3
"""HT_WL_BT2REAL (2026-12-10, research only) — what separates FRENZY_WILLY_HT winners from losers? The 2-year backtest proposes, the real
fills decide. Pre-registration: reports/HT_WL_BT2REAL_2026-12-10_PREREG.md (written after the parity pass, before any stage-1 result).

Stages (run in order):
  --stage step0     backtest-vs-real gap on the same window (no feature search)
  --stage features  feature rebuild on both sets (identical code on 5m klines) + parity vs the bot's stamps on the real fills → feats.pkl
  --stage search    SEARCH (BT 2025) → HOLDOUT (BT 2026) → DECIDE (real) + family-wise shuffled null + before → after for survivors

Cohorts = the HT_BEAR2D / HT_BREADTH builders (today's HT stack + exit +6 / −4 / 24 h; MARKET_CRASH-kept):
  real = master B25 / B26 / B27 + B28 + post-B28 (reports/HT_BEAR2D_2026-12-10_data/real_fills.csv, 41 rows → 33 crash-kept)
  BT   = reports/HT_BEAR2D_2026-12-10_data/bt_fills.csv (342 rows → 336 crash-kept, 2025-01 → 2026-11-17, net priced on the 1m path).
Klines: frenzy_ta_build.K5M_SRC + reports/HT_BEAR2D_2026-12-10_data/k5m (fresh to 12-10). No network.
Run: venv/bin/python -I scripts/HT_WL_BT2REAL_2026-12-10.py --stage <name>"""
import argparse
import importlib
import itertools
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
import frenzy_ta_build as TB  # noqa: E402
TB.K5M_SRC.append(os.path.join(R, "reports", "HT_BEAR2D_2026-12-10_data", "k5m"))
HB = importlib.import_module("HT_BREADTH_2026-12-10")

D2 = os.path.join(R, "reports", "HT_BEAR2D_2026-12-10_data")
D28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
OUT = os.path.join(R, "reports", "HT_WL_BT2REAL_2026-12-10_data")
BAR, H1, DAY = 300_000, 3_600_000, 86_400_000
X = 0.75 * 0.24375 * 5
BE_HT = 40.0
RNG = np.random.default_rng(2026121003)


def qtr(te):
    d = pd.to_datetime(te, unit="ms")
    return d.dt.year.astype(str) + "-Q" + d.dt.quarter.astype(str)


def s_txt(g, col="net"):
    if not len(g):
        return "0"
    return f"{len(g)} · {(g[col] > 0).mean() * 100:.0f} % · {g[col].mean():+.2f} · {g.day.nunique()} d"


def load_sets():
    Rl = pd.read_csv(os.path.join(D2, "real_fills.csv"), low_memory=False)
    B = pd.read_csv(os.path.join(D2, "bt_fills.csv"), low_memory=False)
    return Rl, B


# ================================================================================================================ STEP 0
def step0():
    Rl, B = load_sets()
    A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
    raw = A[A.cohort == "BACKTEST"].copy(); raw["te"] = raw.te.astype("int64")
    LW = pd.read_csv(os.path.join(R, "reports", "HT_BACKTEST_AUDIT_2026-12-09_livewindow.csv"), low_memory=False)
    H = pd.read_csv(os.path.join(D28, "ht_cohort.csv"), low_memory=False)
    H["te"] = HB.ms(H.op)
    BK = B[B.crash != 1].copy(); RK = Rl[Rl.crash != 1].copy()
    for df in (BK, RK, B):
        df["q"] = qtr(df.te); df["h"] = pd.to_datetime(df.te, unit="ms").dt.year.astype(str) + "-H" + \
            ((pd.to_datetime(df.te, unit="ms").dt.month > 6) + 1).astype(str)
    print("=== BT crash-kept by quarter (N · WR · avg · days)")
    for q, g in BK.groupby("q"):
        print(f"  {q}: {s_txt(g)} · Σ {g.net.sum():+.1f}")
    print("  halves:", " | ".join(f"{h} {s_txt(g)}" for h, g in BK.groupby("h")))
    print(f"  all: {s_txt(BK)} · w/o best 3 {BK.net.sort_values().iloc[:-3].mean():+.2f}")
    print("\n=== REAL crash-kept by source")
    for s, g in RK.groupby("src"):
        print(f"  {s}: {s_txt(g)}")
    print(f"  all: {s_txt(RK)} · w/o best 3 {RK.net.sort_values().iloc[:-3].mean():+.2f}")

    # same window: BT ends 2026-11-17; real master spans 10-23 → 11-17
    t0 = pd.Timestamp("2026-10-23 20:00").value // 10**6; t1 = pd.Timestamp("2026-11-17 12:46").value // 10**6
    bw = BK[(BK.te >= t0) & (BK.te <= t1)]; rw = RK[(RK.te >= t0) & (RK.te <= t1)]
    print(f"\n=== SAME WINDOW 10-23 → 11-17 · BT crash-kept {s_txt(bw)} · REAL crash-kept {s_txt(rw)}")
    # matched pairs: same coin, |Δt| ≤ 30 min
    def twin(r, pool):
        c = pool[(pool.pair == r.pair) & ((pool.te - r.te).abs() <= 30 * 60_000)]
        return c.iloc[(c.te - r.te).abs().argsort()].iloc[0] if len(c) else None
    rows = []
    for _, r in rw.iterrows():
        t_k, t_raw = twin(r, bw), twin(r, raw)
        rows.append(dict(pair=r.pair, real=r.net, kept_twin=None if t_k is None else t_k.net,
                         raw_twin=None if t_raw is None else t_raw.net, raw_why=None if t_raw is None else
                         ("FS" if t_raw.FS else "NH" if t_raw.NH else "BU" if t_raw.BU else "dip<0.7" if (t_raw.dip < 0.7) else "kept")))
    M = pd.DataFrame(rows)
    mk = M.kept_twin.notna()
    print(f"  real crash-kept fills in window: {len(M)} · twin in BT kept set {mk.sum()} · twin only in the raw signals {(~mk & M.raw_twin.notna()).sum()}"
          f" · no twin {M.raw_twin.isna().sum()}")
    if mk.any():
        a, b = M.real[mk].astype(float), M.kept_twin[mk].astype(float)
        print(f"  outcome parity on twins: real {a.mean():+.2f} vs BT {b.mean():+.2f} · same sign {((a > 0) == (b > 0)).mean():.0%}"
              f" · |Δ| ≤ 0.5 pt {((a - b).abs() <= 0.5).mean():.0%}")
    print(f"  real without a kept twin: {s_txt(pd.DataFrame(dict(net=M.real[~mk], day=0)))}")
    # all real HT fills of the window (incl. those today's filters block) — recall of the backtest
    hw = H[(H.te >= t0) & (H.te <= t1)]
    rr = [twin(r, raw) is not None for _, r in hw.iterrows()]
    print(f"  backtest recall of ALL real HT fills in the window (raw signals, ±30 min): {sum(rr)} / {len(hw)}")
    # BT kept fills in window live never took
    taken = np.array([((RK.pair == b_.pair) & ((RK.te - b_.te).abs() <= 30 * 60_000)).any() or
                      ((H.pair == b_.pair) & ((H.te - b_.te).abs() <= 30 * 60_000)).any() for _, b_ in bw.iterrows()])
    print(f"  BT kept in window: {len(bw)} · taken live (any real HT fill ±30 min) {taken.sum()} {s_txt(bw[taken])} · never taken {s_txt(bw[~taken])}")
    if "taken" in LW:
        lw = LW[LW.crash != True] if "crash" in LW else LW  # noqa: E712
        print(f"  DL 701 live-window file (its own cut): taken {lw.taken.astype(bool).sum()} · {lw[lw.taken.astype(bool)].net.mean():+.2f} · "
              f"not taken {(~lw.taken.astype(bool)).sum()} · {lw[~lw.taken.astype(bool)].net.mean():+.2f}")
    # how does the BT window compare with the rest of the BT
    print(f"\n  BT outside the window: {s_txt(BK[(BK.te < t0) | (BK.te > t1)])}")
    # quarter ranking of the window
    qs = BK.groupby("q").net.mean()
    print("  rank of 2026-Q4 among quarters by avg:", int((qs > qs.get("2026-Q4", np.nan)).sum()) + 1, "of", len(qs))
    M.to_csv(os.path.join(OUT, "step0_twins.csv"), index=False)


# ================================================================================================================ FEATURES
_C = {}


def kl(p):
    """per pair: grid, o, h, l, c, v, qv + indicators on closed 5m bars (cached)."""
    if p in _C:
        return _C[p]
    z = TB.load(p)
    if z is None:
        _C[p] = None; return None
    g, o, h, l, c, v, qv = z
    adx, pdi, mdi = TB.adx_di(h, l, c, 14)
    _C[p] = dict(g=g, o=o, h=h, l=l, c=c, v=v, qv=qv, rsi=TB.rsi(c, 14), atr=TB.atr(h, l, c, 14), adx=adx,
                 e13=TB.ema(c, 13), e50=TB.ema(c, 50), cqv=np.r_[0.0, np.cumsum(qv)], cv=np.r_[0.0, np.cumsum(v)])
    return _C[p]


def btc_frame():
    k = kl("BTCUSDT")
    s = pd.Series(k["c"], index=pd.to_datetime(k["g"], unit="ms"))
    h1 = s.resample("1h", label="left", closed="left").last()
    r1h = pd.Series(TB.rsi(h1.values, 14), index=h1.index)
    return k, r1h


def pair_feats(p, te, e_price=None):
    k = kl(p)
    o = {}
    if k is None:
        return o
    b0 = (int(te) // BAR) * BAR - BAR
    j = int((b0 - k["g"][0]) // BAR)
    if j < 300 or j >= len(k["g"]) or k["g"][j] != b0:
        return o
    c, h, l, qv = k["c"], k["h"], k["l"], k["qv"]
    cj = c[j]
    o["k_ret1h"] = (cj / c[j - 12] - 1) * 100
    o["k_ret4h"] = (cj / c[j - 48] - 1) * 100
    o["k_ret24h"] = (cj / c[j - 288] - 1) * 100 if j >= 288 else np.nan
    hi6 = h[j - 71:j + 1]; im = int(np.argmax(hi6))
    o["k_dip6h"] = (cj / hi6.max() - 1) * 100
    o["k_hi_age_h"] = (71 - im) / 12
    lo24 = l[max(0, j - 287):j + 1].min()
    o["k_run24"] = (hi6.max() / lo24 - 1) * 100
    sv = k["cv"][j + 1] - k["cv"][j - 287]; sq = k["cqv"][j + 1] - k["cqv"][j - 287]
    o["k_vwap24"] = (cj / (sq / sv) - 1) * 100 if sv > 0 else np.nan
    q1 = k["cqv"][j + 1] - k["cqv"][j - 11]; q24 = sq
    o["k_prevol1h"] = q1 / (q24 / 24) if q24 > 0 else np.nan
    o["k_qv24_log"] = np.log10(q24) if q24 > 0 else np.nan
    if j >= 2016 + 288:
        q7 = (k["cqv"][j - 287] - k["cqv"][j - 287 - 2016]) / 7
        o["k_qv24_vs7d"] = q24 / q7 if q7 > 0 else np.nan
    o["k_atr"] = k["atr"][j] / cj * 100
    o["k_rsi"] = k["rsi"][j]; o["k_adx"] = k["adx"][j]
    o["k_gap13_50"] = (k["e13"][j] / k["e50"][j] - 1) * 100
    o["k_dist13"] = (cj / k["e13"][j] - 1) * 100
    o["k_bar_ret"] = (cj / k["o"][j] - 1) * 100
    return o


def btc_feats(te, BK, r1h):
    k = BK
    b0 = (int(te) // BAR) * BAR - BAR
    j = int((b0 - k["g"][0]) // BAR)
    o = {}
    if j < 8640 or j >= len(k["g"]) or k["g"][j] != b0:
        return o
    c, h = k["c"], k["h"]
    o["b_ret1h"] = (c[j] / c[j - 12] - 1) * 100
    o["b_ret4h"] = (c[j] / c[j - 48] - 1) * 100
    o["b_ret24h"] = (c[j] / c[j - 288] - 1) * 100
    o["b_off24h"] = (c[j] / h[j - 287:j + 1].max() - 1) * 100
    o["b_off30d"] = (c[j] / h[j - 8639:j + 1].max() - 1) * 100
    o["b_atr"] = k["atr"][j] / c[j] * 100
    hb = pd.Timestamp(b0, unit="ms").floor("1h") - pd.Timedelta(hours=1)
    o["b_rsi1h"] = float(r1h.get(hb, np.nan))
    return o


# feature → (stamp column, transform of the stamp to the rebuild's units, kind)
PAR = {"k_rsi": ("entry_rsi", None), "k_adx": ("entry_adx", None), "k_atr": ("entry_atr_pct", None),
       "k_gap13_50": ("entry_pair_ema20_ema50_gap_pct", None), "k_dist13": ("entry_dist_from_ema13_pct", None),
       "k_qv24_log": ("entry_pair_volume_24h_usd", np.log10), "k_bar_ret": ("entry_frenzy_bar_ret_pct", None),
       "b_off24h": ("entry_btc_off24h_pct", None), "b_off30d": ("entry_btc_off30d_high_pct", None),
       "b_ret24h": ("entry_btc_1d_ret_pct", None), "b_atr": ("entry_btc_atr_pct", None), "b_rsi1h": ("entry_btc_rsi_1h", None),
       "k_run24": ("entry_frenzy_run_pct", None), "k_dip6h": ("entry_frenzy_willy_dip_pct", lambda x: -x),
       "k_prevol1h": ("entry_frenzy_pre_vol15_vs60", None)}
MARKET = {"b_ret1h", "b_ret4h", "b_ret24h", "b_off24h", "b_off30d", "b_atr", "b_rsi1h", "bear", "dbear", "brsi", "drsi", "acorr"}


def features():
    os.makedirs(OUT, exist_ok=True)
    Rl, B = load_sets()
    H = pd.read_csv(os.path.join(D28, "ht_cohort.csv"), low_memory=False); H = H[H.blk.isna()]
    x = pd.read_csv(HB.EXPORT, low_memory=False)
    x = x[(x.entry_strategy == "FRENZY_WILLY_HT") & (x.status == "CLOSED") & (x.opened_at.astype(str).str[:19] > HB.B28_END)]
    stc = sorted({v[0] for v in PAR.values()} | {"entry_price", "entry_funding_rate", "entry_frenzy_hours"})
    S = pd.concat([H.assign(op19=H.op.astype(str).str[:19].str.replace("T", " "))[["pair", "op19"] + stc],
                   x.assign(op19=x.opened_at.astype(str).str[:19].str.replace("T", " "))[["pair", "op19"] + stc]], ignore_index=True)
    Rl = Rl.drop(columns=[c for c in stc if c in Rl]).merge(S.drop_duplicates(["pair", "op19"]), on=["pair", "op19"], how="left")
    assert len(Rl) == 41
    BK, r1h = btc_frame()
    for df in (Rl, B):
        pf = pd.DataFrame([pair_feats(p, t) for p, t in zip(df.pair, df.te)])
        bf = pd.DataFrame([btc_feats(t, BK, r1h) for t in df.te])
        for c in pf:
            df[c] = pf[c].values
        for c in bf:
            df[c] = bf[c].values
    # funding: BT = audit rebuild f_rate; real = stamp (parity checked on master fills where the audit also rebuilt it)
    A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
    ab = A[A.cohort == "BACKTEST"][["pair", "te", "f_rate", "dip", "pre_vol"]].copy(); ab["te"] = ab.te.astype("int64")
    B = B.merge(ab.drop_duplicates(["pair", "te"]), on=["pair", "te"], how="left")
    B["w_dip"], B["w_prevol"] = B.dip, B.pre_vol            # the WILLY rebuild's spike-high dip % and pre-volume (15 vs 60 min)
    ar = A[A.cohort == "REAL"][["pair", "te", "f_rate", "dip", "pre_vol"]].copy(); ar["te"] = ar.te.astype("int64")
    def arm(c):
        return np.array([ar[(ar.pair == p) & ((ar.te - t).abs() <= 10 * 60_000)][c].mean() for p, t in zip(Rl.pair, Rl.te)])
    Rl["f_rate_rb"], Rl["w_dip_rb"], Rl["w_prevol_rb"] = arm("f_rate"), arm("dip"), arm("pre_vol")
    # real: the same rebuild where the audit has the fill (master + B28 to 11-27), else the bot's stamp (parity below)
    Rl["w_dip"] = np.where(np.isfinite(Rl.w_dip_rb), Rl.w_dip_rb, pd.to_numeric(Rl.entry_frenzy_willy_dip_pct, errors="coerce"))
    Rl["w_prevol"] = np.where(np.isfinite(Rl.w_prevol_rb), Rl.w_prevol_rb, pd.to_numeric(Rl.entry_frenzy_pre_vol15_vs60, errors="coerce"))
    Rl["f_rate"] = Rl.entry_funding_rate * 100   # stamp is a fraction per interval; the audit's f_rate is % (checked below)

    # -------- labels from the price path (5m, entry = stamp price for real, close of the last closed bar for BT)
    def path(p, te, e):
        k = kl(p)
        if k is None:
            return np.nan, np.nan
        j0 = int(((int(te) // BAR) * BAR - k["g"][0]) // BAR)
        if j0 < 1 or j0 >= len(k["g"]):
            return np.nan, np.nan
        if not np.isfinite(e):
            e = k["c"][j0 - 1]
        j1 = min(len(k["g"]), j0 + 288)
        for jj in range(j0, j1):
            up, dn = k["h"][jj] >= e * 1.06, k["l"][jj] <= e * 0.96
            if dn:
                return 0.0, e
            if up:
                return 1.0, e
        return (0.0 if j1 - j0 == 288 else np.nan), e
    for df, ec in ((Rl, "entry_price"), (B, None)):
        lab = [path(p, t, (float(e) if ec else np.nan)) for p, t, e in zip(df.pair, df.te, (df[ec] if ec else [np.nan] * len(df)))]
        df["win_path5m"] = [a for a, _ in lab]
        df["win_net"] = (df.net >= 5.5).astype(float)
    Rl["hours"] = Rl.entry_frenzy_hours if "entry_frenzy_hours" in Rl else Rl.hours

    # -------- parity on the real fills
    print("=== LABEL: 5m path (+6 before −4, same-bar = loss) vs booked net ≥ 5.5")
    for n, df in (("REAL", Rl), ("BT", B)):
        m = df.win_path5m.notna()
        print(f"  {n}: N {m.sum()} · agree {(df.win_path5m[m] == df.win_net[m]).mean():.0%} · WR path {df.win_path5m[m].mean():.0%} · WR net {df.win_net[m].mean():.0%}")
    print("\n=== PARITY rebuild vs stamp (real fills with both)")
    par = []
    for f, (st, tf) in PAR.items():
        if st not in Rl:
            continue
        sv = pd.to_numeric(Rl[st], errors="coerce")
        sv = tf(sv.where(sv > 0)) if tf is np.log10 else (tf(sv) if tf else sv)
        m = sv.notna() & Rl[f].notna()
        if m.sum() < 5:
            par.append(dict(feature=f, stamp=st, N=int(m.sum()), corr=np.nan, same_side=np.nan)); continue
        cut = float(np.nanmedian(B[f]))
        cr = float(np.corrcoef(sv[m], Rl[f][m])[0, 1])
        ss = float(((sv[m] > cut) == (Rl[f][m] > cut)).mean())
        par.append(dict(feature=f, stamp=st, N=int(m.sum()), corr=cr, same_side=ss, cut=cut, med_abs_diff=float((sv[m] - Rl[f][m]).abs().median())))
    m = Rl.f_rate_rb.notna() & Rl.f_rate.notna()
    if m.sum() >= 5:
        par.append(dict(feature="f_rate", stamp="entry_funding_rate×100 vs audit rebuild", N=int(m.sum()),
                        corr=float(np.corrcoef(Rl.f_rate[m], Rl.f_rate_rb[m])[0, 1]),
                        same_side=float(((Rl.f_rate[m] > np.nanmedian(B.f_rate)) == (Rl.f_rate_rb[m] > np.nanmedian(B.f_rate))).mean())))
    for f, st in (("w_dip_rb", "entry_frenzy_willy_dip_pct"), ("w_prevol_rb", "entry_frenzy_pre_vol15_vs60")):
        sv = pd.to_numeric(Rl[st], errors="coerce"); m = sv.notna() & Rl[f].notna(); cut = float(np.nanmedian(B[f[:-3]]))
        par.append(dict(feature=f[:-3], stamp=st + " vs audit rebuild", N=int(m.sum()), corr=float(np.corrcoef(sv[m], Rl[f][m])[0, 1]),
                        same_side=float(((sv[m] > cut) == (Rl[f][m] > cut)).mean()), cut=cut, med_abs_diff=float((sv[m] - Rl[f][m]).abs().median())))
    P = pd.DataFrame(par); print(P.to_string(index=False))
    P.to_csv(os.path.join(OUT, "parity.csv"), index=False)
    Rl.to_pickle(os.path.join(OUT, "real_feats.pkl")); B.to_pickle(os.path.join(OUT, "bt_feats.pkl"))
    cov = pd.DataFrame({"REAL kept": Rl[Rl.crash != 1].notna().sum(), "BT kept": B[B.crash != 1].notna().sum()})
    print("\n=== COVERAGE (non-null)"); print(cov.loc[[c for c in cov.index if c.startswith(("k_", "b_", "w_", "f_rate", "bear", "dbear",
                                                                                         "brsi", "drsi", "acorr", "hours", "rs", "own_corr"))]].to_string())


# ================================================================================================================ SEARCH
def load_frozen():
    Rl = pd.read_pickle(os.path.join(OUT, "real_feats.pkl")); B = pd.read_pickle(os.path.join(OUT, "bt_feats.pkl"))
    return Rl[Rl.crash != 1].reset_index(drop=True), B[B.crash != 1].reset_index(drop=True)


FEATS = None   # set from the pre-registration list in search()


def cells_for(df, cuts, feats):
    """→ list of (name, mask) — 1D: ≤t1, >t2, ≤med, >med · 2D: every pair, 4 quadrants at the medians."""
    out = []
    for f in feats:
        v = df[f]; t1, md, t2 = cuts[f]
        out += [(f"{f} ≤ {t1:.4g}", v <= t1), (f"{f} > {t2:.4g}", v > t2), (f"{f} ≤ {md:.4g}", v <= md), (f"{f} > {md:.4g}", v > md)]
    for a, b in itertools.combinations(feats, 2):
        va, vb, ma, mb = df[a], df[b], cuts[a][1], cuts[b][1]
        for sa, sb in itertools.product((0, 1), (0, 1)):
            za = va > ma if sa else va <= ma; zb = vb > mb if sb else vb <= mb
            out.append((f"{a} {'>' if sa else '≤'} {ma:.4g} ∧ {b} {'>' if sb else '≤'} {mb:.4g}", za & zb))
    return out


def scored(df, name, feats):
    fs = [f for f in feats if f in name.split(" ")]
    m = np.ones(len(df), bool)
    for f in fs:
        m &= df[f].notna().values
    return m


def cl_t(M, S, y, Dm):
    """cluster(day)-robust t of zone − rest for every cell. M zone (cells × n, 0/1), S scored mask, y outcome, Dm (n × days)."""
    Z = M * S; Rr = (1 - M) * S
    nz, nr = Z.sum(1), Rr.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mz, mr = Z @ y / nz, Rr @ y / nr
        U = Z * (y[None, :] - mz[:, None]) / nz[:, None] - Rr * (y[None, :] - mr[:, None]) / nr[:, None]
        se = np.sqrt(((U @ Dm) ** 2).sum(1))
        t = (mz - mr) / se
    return t, mz - mr, nz


def search():
    Rl, B = load_frozen()
    pre = open(os.path.join(R, "reports", "HT_WL_BT2REAL_2026-12-10_PREREG.md")).read()
    feats = [l.split("`")[1] for l in pre.splitlines() if l.startswith("- FEAT `")]
    print("features from the pre-registration:", len(feats), feats)
    B["yr"] = pd.to_datetime(B.te, unit="ms").dt.year
    B["half"] = pd.to_datetime(B.te, unit="ms").dt.month > 6
    S1 = B[B.yr == 2025].reset_index(drop=True); S2 = B[B.yr == 2026].reset_index(drop=True)
    cuts = {f: tuple(np.nanpercentile(S1[f], q) for q in (100 / 3, 50, 200 / 3)) for f in feats}
    pd.DataFrame(cuts, index=["t1", "median", "t2"]).T.to_csv(os.path.join(OUT, "cuts_frozen.csv"))
    cl = cells_for(S1, cuts, feats)
    names = [c[0] for c in cl]
    M = np.array([c[1].fillna(False).values for c in cl], float)
    Sm = np.array([scored(S1, n, feats) for n in names], float)
    y = S1.net.values.astype(float)
    days = S1.day.values; ud, di = np.unique(days, return_inverse=True)
    Dm = np.zeros((len(S1), len(ud))); Dm[np.arange(len(S1)), di] = 1
    hH = S1.half.values
    def run(yy):
        t, eff, nz = cl_t(M, Sm, yy, Dm)
        _, e1, n1 = cl_t(M * (~hH), Sm * (~hH), yy, Dm)
        _, e2, n2 = cl_t(M * hH, Sm * hH, yy, Dm)
        zd = (M * Sm) @ Dm > 0
        ok = (nz >= 20) & ((Sm - M * Sm).sum(1) >= 20) & (zd.sum(1) >= 10) & (n1 >= 5) & (n2 >= 5) & (np.sign(e1) == np.sign(e2)) & np.isfinite(t)
        return t, eff, nz, zd.sum(1), ok, e1, e2
    t, eff, nz, nd, ok, e1, e2 = run(y)
    print(f"\n=== STAGE 1 SEARCH (BT 2025: {len(S1)} fills · {len(ud)} days · {S1.net.mean():+.2f}) · cells {len(names)} · eligible (N, days, both halves same sign) {ok.sum()}")
    T = pd.DataFrame(dict(cell=names, t=t, eff=eff, N=nz, days=nd, ok=ok, eff_H1=e1, eff_H2=e2))
    T["mkt"] = [any(f in MARKET for f in n.split(" ")) for n in names]
    T.to_csv(os.path.join(OUT, "stage1_all.csv"), index=False)
    obs_max = np.nanmax(np.abs(np.where(ok, t, np.nan)))
    NSH = 1000; nul = np.empty(NSH)
    for k in range(NSH):
        tt, _, _, _, oo, _, _ = run(RNG.permutation(y))
        nul[k] = np.nanmax(np.abs(np.where(oo, tt, np.nan))) if oo.any() else 0
    p_fw = float((nul >= obs_max).mean())
    print(f"  family-wise null (fill-level shuffle of net, {NSH}×, statistic = max |cluster t| over eligible cells): observed {obs_max:.2f} · "
          f"null 95th {np.percentile(nul, 95):.2f} · p {p_fw:.3f}")
    # shortlist ≤ 10: by |t|, eligible, Jaccard ≤ 0.6 with a higher-ranked cell of the same sign
    E = T[T.ok].copy(); E["abs_t"] = E.t.abs(); E = E.sort_values("abs_t", ascending=False)
    short = []
    for i, r in E.iterrows():
        mi = M[i] * Sm[i]
        if any(np.sign(r.eff) == np.sign(T.eff[j]) and (mi * M[j] * Sm[j]).sum() / max(1, ((mi + M[j] * Sm[j]) > 0).sum()) > 0.6 for j in short):
            continue
        short.append(i)
        if len(short) == 10:
            break
    # per-cell null p (same shuffles, rank of |t| in the null of the max): adjusted p
    res = []
    print("\n=== SHORTLIST (frozen) → STAGE 2 HOLDOUT (BT 2026) → STAGE 3 DECIDE (real)")
    for i in short:
        n = names[i]; sgn = np.sign(T.eff[i])
        row = dict(cell=n, dir="BLOCK" if sgn < 0 else "KEEP", mkt=T.mkt[i], s1_N=int(nz[i]), s1_days=int(nd[i]), s1_t=t[i], s1_eff=eff[i],
                   s1_p_adj=float((nul >= abs(t[i])).mean()))
        z1 = S1[(M[i] * Sm[i]).astype(bool)]; r1 = S1[((1 - M[i]) * Sm[i]).astype(bool)]
        row.update(s1_zone=s_txt(z1), s1_rest=s_txt(r1))
        for tag, D in (("s2", S2), ("re", Rl), ("rm", Rl[Rl.src == "master"]), ("rb", Rl[Rl.src != "master"])):
            mz = dict(cells_for(D, cuts, feats))[n].fillna(False).values & scored(D, n, feats)
            sc = scored(D, n, feats)
            zz, rr = D[mz], D[sc & ~mz]
            row[f"{tag}_zone"], row[f"{tag}_rest"] = s_txt(zz), s_txt(rr)
            row[f"{tag}_N"], row[f"{tag}_days"] = len(zz), zz.day.nunique()
            row[f"{tag}_eff"] = (zz.net.mean() - rr.net.mean()) if len(zz) and len(rr) else np.nan
        row["holdout_pass"] = bool(np.sign(row["s2_eff"]) == sgn) if np.isfinite(row["s2_eff"]) else False
        row["real_same_sign"] = bool(np.sign(row["re_eff"]) == sgn) if np.isfinite(row["re_eff"]) else False
        row["real_ship_N"] = row["re_N"] >= 15 and row["re_days"] >= 8
        res.append(row)
        print(f"\n[{row['dir']}{' · MKT' if row['mkt'] else ''}] {n}\n  S1 2025 zone {row['s1_zone']} | rest {row['s1_rest']} · t {t[i]:+.2f} · "
              f"H1 {e1[i]:+.2f} / H2 {e2[i]:+.2f} · p_adj {row['s1_p_adj']:.3f}\n  S2 2026 zone {row['s2_zone']} | rest {row['s2_rest']} · Δ {row['s2_eff']:+.2f} → "
              f"{'PASS' if row['holdout_pass'] else 'DROP'}\n  REAL zone {row['re_zone']} | rest {row['re_rest']} · Δ {row['re_eff']:+.2f} (master {row['rm_zone']} · "
              f"B28+post {row['rb_zone']}) · same sign {row['real_same_sign']} · ship-N {row['real_ship_N']}")
    Rs = pd.DataFrame(res); Rs.to_csv(os.path.join(OUT, "shortlist.csv"), index=False)
    # top cells by direction for the report (information)
    print("\n=== top-5 eligible BLOCK / KEEP cells by |t| (information; shortlist above is the frozen set)")
    for sg, nm in ((-1, "BLOCK"), (1, "KEEP")):
        q = E[np.sign(E.eff) == sg].head(5)
        for _, r in q.iterrows():
            print(f"  {nm} {r.cell}: N {r.N:.0f} · {r.days:.0f} d · Δ {r.eff:+.2f} · t {r.t:+.2f}")
    # stage funnel
    surv = Rs[Rs.holdout_pass & Rs.real_same_sign]
    print(f"\n=== FUNNEL: cells {len(names)} → eligible {ok.sum()} → shortlist {len(Rs)} → holdout {Rs.holdout_pass.sum()} → real same sign "
          f"{len(surv)} → real ship-N {int(surv.real_ship_N.sum())}")
    # bars + before → after for every survivor (holdout ∧ real same sign)
    t0r, t1r = "2026-10-23", "2026-12-10"
    for _, r in surv.iterrows():
        n = r.cell; sgn = -1 if r.dir == "BLOCK" else 1
        print(f"\n=== SURVIVOR {r.dir} {n}")
        for tag, D, a, b in (("BT all", B, "2025-01-01", "2026-11-17"), ("BT 2026", S2, "2026-01-01", "2026-11-17"),
                             ("master", Rl[Rl.src == "master"], "2026-10-23", "2026-11-17"),
                             ("B28+post", Rl[Rl.src != "master"], "2026-11-18", "2026-12-10")):
            mz = dict(cells_for(D, cuts, feats))[n].fillna(False).values & scored(D, n, feats)
            zz = D[mz]
            after = D[~mz] if sgn < 0 else D  # block: drop the zone; keep cell: size-up is not simulated (Pattern-W shape read only)
            bdcr, bdd, bwd = HB.day_path(D, a, b); adcr, add, awd = HB.day_path(after, a, b)
            lo, hi, pn = np.nan, np.nan, np.nan
            if len(zz) >= 2:
                g = zz.net.groupby(zz.day).agg(["sum", "count"])
                ii = RNG.integers(0, len(g), (4000, len(g)))
                mm = g["sum"].values[ii].sum(1) / g["count"].values[ii].sum(1)
                lo, hi, pn = np.percentile(mm, 2.5), np.percentile(mm, 97.5), float((mm < 0).mean())
            neg = zz.net[zz.net < 0]
            tday = (zz.net.clip(upper=0).groupby(zz.day).sum().min() / neg.sum() * 100) if len(neg) else 0
            tpair = (zz.net.clip(upper=0).groupby(zz.pair).sum().min() / neg.sum() * 100) if len(neg) else 0
            loo = [zz.net.drop(k).mean() for k in zz.index] if len(zz) > 1 else [np.nan]
            print(f"  {tag}: zone {s_txt(zz)} · 95 % CI {lo:+.2f} … {hi:+.2f} · P(<0) {pn:.2f} · top day {tday:.0f} % / pair {tpair:.0f} % · "
                  f"LOO {np.nanmin(loo):+.2f} … {np.nanmax(loo):+.2f}\n    DCR %/day {bdcr:+.3f} → {adcr:+.3f} · max DD {bdd:+.1f} → {add:+.1f} · worst day "
                  f"{bwd:+.2f} → {awd:+.2f}" + ("" if sgn < 0 else " (keep cell: 'after' = unchanged, read the zone's Pattern-W shape)"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["step0", "features", "search"]); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"step0": step0, "features": features, "search": search}[a.stage]()


if __name__ == "__main__":
    main()
