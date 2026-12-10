#!/usr/bin/env python3
"""HT_BEAR2D (2026-12-10, research only) — why would an HT long work in a bearish market? Five pre-registered 2D reads.
Pre-registration: reports/HT_BEAR2D_2026-12-10_PREREG.md (written before any outcome). Follow-up to HT_BREADTH_2026-12-10 (1D refuted).

Theory A (general reversal): A1 breadth > 80 × Δbear (30 min) · A2 BTC 5m RSI < 30 × ΔRSI (30 min).
Theory B (coin strength):    B1 breadth > 80 × coin RS 60 min vs BTC · B2 breadth > 80 × entry_alt_corr24 · B3 breadth > 80 × hours since spike.
Info only: B2c (coin's own 24 h corr to BTC) · REANCHORED (trigger A ∧ hours > 1.0) × breadth counts.
Cuts: A1 / A2 at 0 (fixed); B1 / B2 / B3 / B2c at the median of the 336 crash-kept BACKTEST fills, applied unchanged to real fills.
Cohorts = the HT_BREADTH builders (real master + B28 + post after MARKET_CRASH; backtest 336). Window = UTC day.
Data: local 5m store (frenzy_ta_build.K5M_SRC) + reports/HT_BEAR2D_2026-12-10_data/k5m (fetched by HT_BEAR2D_2026-12-10_fetch.py: top-100
perps 11-14 → 12-10 and every real-fill pair + BTC 10-25 → 12-10) — needed because the store ends ≈ 11-15.
Run: venv/bin/python -I scripts/HT_BEAR2D_2026-12-10.py [--procs 7] → reports/HT_BEAR2D_2026-12-10_data/*.csv + printed tables."""
import argparse
import importlib
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
OUT = os.path.join(R, "reports", "HT_BEAR2D_2026-12-10_data")
import frenzy_ta_build as TB  # noqa: E402
TB.K5M_SRC.append(os.path.join(OUT, "k5m"))          # fetched klines win on overlap (TB.load keeps the last source)
EB = importlib.import_module("EXH_BREADTH_2026-11-25")
HB = importlib.import_module("HT_BREADTH_2026-12-10")
import review_math as RM  # noqa: E402

BAR, H1, DAY = 300_000, 3_600_000, 86_400_000
X = HB.X
RNG = np.random.default_rng(202612102)
NB, NSH = 4000, 2000
BE_HT = 40.0


# ----------------------------------------------------------------------------------------------------------------- features
def breadth_dir(te_all, procs):
    """rebuild bear % at the last closed bar b0 and at b0 − 6 bars → (bear_now, bear_30m_before)."""
    b0 = (np.asarray(te_all, "int64") // BAR) * BAR - BAR
    times = np.unique(np.r_[b0, b0 - 6 * BAR])
    pairs = sorted({f[:-4] for d in TB.K5M_SRC if os.path.isdir(d) for f in os.listdir(d) if f.endswith(".csv")})
    with mp.get_context("fork").Pool(procs) as pool:
        res = list(pool.imap_unordered(EB.pair_reads, [(p, times) for p in pairs], chunksize=4))
    bear, _bull, _n = EB.breadth(res, times)
    ti = {t: k for k, t in enumerate(times)}
    return np.array([bear[ti[t]] for t in b0]), np.array([bear[ti[t - 6 * BAR]] for t in b0])


_CACHE = {}


def series(p):
    if p not in _CACHE:
        z = TB.load(p)
        _CACHE[p] = None if z is None else (z[0], z[4])
    return _CACHE[p]


def coin_feats(pairs, te):
    """per fill: coin RS 60 min vs BTC (%), coin own corr to BTC (288 closed 5m log returns), BTC RSI14 + RSI 6 bars before (closed)."""
    bt, bc = series("BTCUSDT")
    brsi = TB.rsi(bc, 14)
    blr = np.r_[np.nan, np.diff(np.log(bc))]
    out = []
    for p, t in zip(pairs, te):
        b0 = (int(t) // BAR) * BAR - BAR
        jb = int((b0 - bt[0]) // BAR)
        o = dict(btc_rsi_rb=np.nan, btc_rsi6_rb=np.nan, rs=np.nan, own_corr=np.nan)
        if 300 <= jb < len(bt) and bt[jb] == b0:
            o["btc_rsi_rb"], o["btc_rsi6_rb"] = brsi[jb], brsi[jb - 6]
            s = series(p)
            if s is not None:
                ct, cc = s
                j = int((b0 - ct[0]) // BAR)
                if 12 <= j < len(ct) and ct[j] == b0 and ct[-1] >= b0:
                    o["rs"] = ((cc[j] / cc[j - 12] - 1) - (bc[jb] / bc[jb - 12] - 1)) * 100
                    if j >= 289:
                        x = np.diff(np.log(cc[j - 288:j + 1])); y = blr[jb - 287:jb + 1]
                        if np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and x.std() > 0 and y.std() > 0:
                            o["own_corr"] = float(np.corrcoef(x, y)[0, 1])
        out.append(o)
    return pd.DataFrame(out)


def alt_corr_bt(te):
    """br_corr24h_top20 = the entry_alt_corr24 frozen definition (study_ml_regime_wl_build.breadth_feats)."""
    S = importlib.import_module("study_ml_regime_wl_build")
    return S.breadth_feats(np.asarray(te, "int64"))["br_corr24h_top20"].values


def spike_hours_bt(B):
    k = pd.read_pickle(os.path.join(R, "reports", "HT_WILLY_2026-11-20_data", "cohorts.pkl"))["HT_nodip"][["pair", "ts", "spike"]]
    k = k.rename(columns={"ts": "te"}).drop_duplicates(["pair", "te"])
    m = B[["pair", "te"]].merge(k, on=["pair", "te"], how="left")
    return ((m.te - m.spike) / H1).values


# ----------------------------------------------------------------------------------------------------------------- stats
def boot_mean(v, w):
    g = pd.Series(v).groupby(np.asarray(w)).agg(["sum", "count"])
    if len(g) < 2:
        return np.nan, np.nan, np.nan, np.nan
    s, c = g["sum"].values, g["count"].values
    i = RNG.integers(0, len(g), (NB, len(g)))
    m = s[i].sum(1) / c[i].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5), float((m < 0).mean()), np.percentile(m, 5)


def boot_gap(v, w, bad):
    """day bootstrap of bad − good inside the zone → (5 %, 95 %, 2.5 %, 97.5 %)."""
    df = pd.DataFrame(dict(v=v, w=w, b=bad))
    g = df.groupby(["w", "b"]).v.agg(["sum", "count"]).unstack(fill_value=0)
    if True not in g["sum"].columns or False not in g["sum"].columns:
        return (np.nan,) * 4
    bs, bc, gs, gc = g["sum"][True].values, g["count"][True].values, g["sum"][False].values, g["count"][False].values
    i = RNG.integers(0, len(g), (NB, len(g)))
    a, b = bc[i].sum(1), gc[i].sum(1); ok = (a > 0) & (b > 0)
    d = bs[i].sum(1)[ok] / a[ok] - gs[i].sum(1)[ok] / b[ok]
    return tuple(np.percentile(d, q) for q in (5, 95, 2.5, 97.5))


def stat(g):
    if not len(g):
        return dict(N=0)
    neg = g.net[g.net < 0]
    wl = g.net.clip(upper=0).groupby(g.day).sum(); pl = g.net.clip(upper=0).groupby(g.pair).sum()
    return dict(N=len(g), WR=(g.net > 0).mean() * 100, avg=g.net.mean(), sum=g.net.sum(), days=g.day.nunique(),
                top_day=(wl.min() / neg.sum() * 100) if len(neg) else 0.0, top_pair=(pl.min() / neg.sum() * 100) if len(neg) else 0.0)


def s_txt(s):
    return "—" if not s.get("N") else f"{s['N']} · {s['WR']:.0f} % · {s['avg']:+.2f} · Σ {s['sum']:+.1f} · {s['days']} d"


def bar(s, p_neg):
    if not s.get("N"):
        return False, "empty"
    chk = [("WR<BE", s["WR"] < BE_HT), ("P(<0)≥.95", p_neg >= 0.95), ("≥8 d", s["days"] >= 8), ("day<50%", s["top_day"] < 50),
           ("pair<50%", s["top_pair"] < 50), ("N≥15", s["N"] >= 15)]
    return all(x for _, x in chk), " ".join(f"{n}{'✓' if x else '✗'}" for n, x in chk)


def masks(df, cuts):
    """→ {read: (zone, bad)} — zone = the bearish condition; bad = the theory-bad split (NaN split → unscored)."""
    br = df.bear > 80
    return {"A1": (br, df.dbear > 0, df.dbear), "A2": (df.brsi < 30, df.drsi <= 0, df.drsi),
            "B1": (br, df.rs <= cuts["rs"], df.rs), "B2": (br, df.acorr > cuts["acorr"], df.acorr),
            "B3": (br, df.hours > cuts["hours"], df.hours), "B2c": (br, df.own_corr > cuts["own_corr"], df.own_corr)}


def family_null(df, cuts, reads=("A1", "A2", "B1", "B2", "B3")):
    M = masks(df, cuts); zs = []
    for r in reads:
        z, b, v = M[r]
        zok = df.brsi.notna() if r == "A2" else df.bear.notna()
        ok = (z.fillna(False) & v.notna() & zok).values
        zs.append((df.net.values[ok], b.values[ok].astype(bool)))
    def gap(n, b):
        return n[b].mean() - n[~b].mean() if b.sum() and (~b).sum() else np.nan
    obs = [gap(n, b) for n, b in zs]
    o = np.nanmin(obs)
    nul = np.empty(NSH)
    for k in range(NSH):
        nul[k] = np.nanmin([gap(RNG.permutation(n), b) for n, b in zs])
    return obs, o, float((nul <= o).mean())


def day_path(df, t0, t1):
    return HB.day_path(df, t0, t1)


# ----------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=7); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    Rl = pd.read_csv(os.path.join(R, "reports", "HT_BREADTH_2026-12-10_data", "real_fills.csv"), low_memory=False)
    B = pd.read_csv(os.path.join(R, "reports", "HT_BREADTH_2026-12-10_data", "bt_fills.csv"), low_memory=False)
    # stamps for the real fills (B28 cohort file + the 12-10 export for the post fill)
    H = pd.read_csv(os.path.join(HB.D28, "ht_cohort.csv"), low_memory=False); H = H[H.blk.isna()]
    x = pd.read_csv(HB.EXPORT, low_memory=False)
    x = x[(x.entry_strategy == "FRENZY_WILLY_HT") & (x.status == "CLOSED") & (x.opened_at.astype(str).str[:19] > HB.B28_END)]
    cols = ["entry_btc_rsi", "entry_btc_rsi_prev6", "entry_alt_corr24", "entry_frenzy_hours", "entry_frenzy_willy_trigger"]
    S = pd.concat([H[["pair", "op"] + cols], x.assign(op=x.opened_at)[["pair", "op"] + cols]], ignore_index=True)
    S["op19"] = S.op.astype(str).str[:19].str.replace("T", " ")
    Rl["op19"] = Rl.op.astype(str).str[:19].str.replace("T", " ")
    Rl = Rl.merge(S.drop(columns="op").drop_duplicates(["pair", "op19"]), on=["pair", "op19"], how="left")
    assert len(Rl) == 41, len(Rl)

    # ---- features
    allte = np.r_[Rl.te.values, B.te.values]
    bn, b6 = breadth_dir(allte, a.procs)
    Rl["rb_bear_now"], Rl["rb_bear_6"] = bn[:len(Rl)], b6[:len(Rl)]
    B["rb_bear_now"], B["rb_bear_6"] = bn[len(Rl):], b6[len(Rl):]
    for df in (Rl, B):
        df["dbear"] = df.rb_bear_now - df.rb_bear_6
        cf = coin_feats(df.pair.values, df.te.values)
        for c in cf:
            df[c] = cf[c].values
    # real: stamps where present; BT: rebuilds
    Rl["brsi"], Rl["drsi"] = Rl.entry_btc_rsi, Rl.entry_btc_rsi - Rl.entry_btc_rsi_prev6
    Rl["acorr"], Rl["hours"] = Rl.entry_alt_corr24, Rl.entry_frenzy_hours
    B["brsi"], B["drsi"] = B.btc_rsi_rb, B.btc_rsi_rb - B.btc_rsi6_rb
    B["acorr"] = alt_corr_bt(B.te.values)
    B["hours"] = spike_hours_bt(B)
    B["entry_frenzy_willy_trigger"] = np.nan

    # ---- parity on real fills
    print("=== PARITY (real fills)")
    m = Rl.bear.notna() & Rl.rb_bear_now.notna()
    print(f"  breadth rebuild vs stamp: N {m.sum()} · corr {np.corrcoef(Rl.bear[m], Rl.rb_bear_now[m])[0, 1]:.3f} · median |diff| "
          f"{(Rl.bear[m] - Rl.rb_bear_now[m]).abs().median():.1f} · same >80 side {((Rl.bear[m] > 80) == (Rl.rb_bear_now[m] > 80)).mean():.0%}")
    for st_, rb in (("entry_btc_rsi", "btc_rsi_rb"), ("entry_btc_rsi_prev6", "btc_rsi6_rb")):
        m = Rl[st_].notna() & Rl[rb].notna()
        print(f"  {st_} vs closed-bar rebuild: N {m.sum()} · corr {np.corrcoef(Rl[st_][m], Rl[rb][m])[0, 1]:.3f} · median |diff| {(Rl[st_][m] - Rl[rb][m]).abs().median():.1f}"
              f" · same <30 side {((Rl[st_][m] < 30) == (Rl[rb][m] < 30)).mean():.0%}")
    m = Rl.entry_btc_rsi.notna() & Rl.btc_rsi_rb.notna()
    dr = (Rl.btc_rsi_rb - Rl.btc_rsi6_rb)[m]
    print(f"  ΔRSI sign agreement stamp vs rebuild: {((Rl.drsi[m] > 0) == (dr > 0)).mean():.0%}")
    try:
        S2 = importlib.import_module("study_ml_regime_wl_build")
        mm = Rl.src == "master"
        rc = S2.breadth_feats(Rl.te.values[mm].astype("int64"))["br_corr24h_top20"].values
        ok = np.isfinite(rc) & Rl.acorr[mm].notna().values
        print(f"  alt_corr24 rebuild vs stamp (master, universe file ends 11-15): N {ok.sum()} · corr "
              f"{np.corrcoef(rc[ok], Rl.acorr[mm].values[ok])[0, 1]:.3f} · median |diff| {np.median(np.abs(rc[ok] - Rl.acorr[mm].values[ok])):.3f}")
    except Exception as e:
        print("  alt_corr parity failed:", e)

    # ---- cuts on the BACKTEST (crash-kept, scored on breadth)
    K = {"BT": B[(B.crash != 1) & np.isfinite(B.bear)].copy()}
    RK = Rl[(Rl.crash != 1)].copy()
    K["REAL"] = RK[RK.bear.notna()].copy()
    K["REAL master"] = K["REAL"][K["REAL"].src == "master"]; K["REAL B28+post"] = K["REAL"][K["REAL"].src != "master"]
    cuts = {c: float(np.nanmedian(K["BT"][c])) for c in ("rs", "acorr", "hours", "own_corr")}
    print("\n=== CUTS (BT median, n scored):", {c: f"{v:.4g} (n {K['BT'][c].notna().sum()})" for c, v in cuts.items()})

    # ---- coverage
    print("\n=== COVERAGE (crash-kept fills scored per read: zone var AND split var)")
    cov = []
    for name in ("REAL master", "REAL B28+post", "BT"):
        df = K[name] if name != "BT" else K["BT"]
        base = RK[RK.src == "master"] if name == "REAL master" else (RK[RK.src != "master"] if name == "REAL B28+post" else K["BT"])
        row = dict(source=name, kept=len(base), breadth=int(base.bear.notna().sum()))
        for r, (zc, vc) in dict(A1=("bear", "dbear"), A2=("brsi", "drsi"), B1=("bear", "rs"), B2=("bear", "acorr"), B3=("bear", "hours"),
                                B2c=("bear", "own_corr")).items():
            row[r] = int((base[zc].notna() & base[vc].notna()).sum())
        cov.append(row)
    cov = pd.DataFrame(cov); print(cov.to_string(index=False)); cov.to_csv(os.path.join(OUT, "coverage.csv"), index=False)

    # zone variable validity per read (A2's zone is BTC RSI, not breadth) — A2 on real uses ALL crash-kept fills with an RSI stamp
    K["REAL_A2"] = RK.copy()

    # ---- the 2×2 tables
    rows = []
    print("\n=== 2×2 (zone × split): theory-GOOD / theory-BAD · inside the zone and outside")
    for name in ("REAL", "REAL master", "REAL B28+post", "BT"):
        for r in ("A1", "A2", "B1", "B2", "B3", "B2c"):
            base = K[name]
            if r == "A2" and name.startswith("REAL"):
                base = RK if name == "REAL" else (RK[RK.src == "master"] if name == "REAL master" else RK[RK.src != "master"])
            z, b, v = masks(base, cuts)[r]
            z = z.fillna(False) & v.notna() & (base.brsi.notna() if r == "A2" else base.bear.notna())
            outz = (~z) & v.notna() & (base.brsi.notna() if r == "A2" else base.bear.notna())
            c = {"in_good": base[z & ~b], "in_bad": base[z & b], "out_good": base[outz & ~b], "out_bad": base[outz & b]}
            st_ = {k: stat(g) for k, g in c.items()}
            lo, hi, pn, _ = boot_mean(c["in_bad"].net.values, c["in_bad"].day.values) if len(c["in_bad"]) else (np.nan,) * 4
            g5, g95, g25, g975 = boot_gap(base[z].net.values, base[z].day.values, b[z].values.astype(bool)) if z.sum() else (np.nan,) * 4
            ok, why = bar(st_["in_bad"], pn if pn == pn else 0)
            sk = base[(base.pair == "SKYAIUSDT") & (base.src == "post")] if name.startswith("REAL") and "src" in base else base.iloc[:0]
            sky = ""
            if len(sk):
                cell = "in" if bool(z[sk.index].iloc[0]) else ("out" if bool(outz[sk.index].iloc[0]) else "unscored")
                sky = f"{cell}-{'bad' if bool(b[sk.index].iloc[0]) else 'good'}" if cell != "unscored" else "unscored"
            print(f"\n[{name}] {r}: IN good {s_txt(st_['in_good'])} | IN bad {s_txt(st_['in_bad'])} | OUT good {s_txt(st_['out_good'])} | OUT bad {s_txt(st_['out_bad'])}"
                  f"\n    IN-bad 95 % CI {lo:+.2f} … {hi:+.2f} · P(<0) {pn:.2f} · gap bad−good 90 % {g5:+.2f} … {g95:+.2f} (95 % {g25:+.2f} … {g975:+.2f})"
                  f" · top day {st_['in_bad'].get('top_day', np.nan):.0f} % / pair {st_['in_bad'].get('top_pair', np.nan):.0f} %"
                  f" · bar {'PASS' if ok else 'FAIL'} {why}" + (f" · SKYAI {sky}" if sky else ""))
            rows.append(dict(source=name, read=r, **{f"{k}_{m}": s.get(m, np.nan) for k, s in st_.items() for m in ("N", "WR", "avg", "sum", "days")},
                             bad_ci_lo=lo, bad_ci_hi=hi, bad_p_neg=pn, gap90_lo=g5, gap90_hi=g95, bar_pass=ok, bar_why=why, skyai=sky))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "cells.csv"), index=False)

    # ---- family-wise null (5 reads; B2c excluded)
    print("\n=== FAMILY-WISE NULL (5 reads, outcomes shuffled within each read's zone, stat = most negative bad − good)")
    for name in ("REAL", "BT"):
        base = K[name] if name == "BT" else RK
        obs, o, p = family_null(base, cuts)
        print(f"  {name}: per-read gaps " + " · ".join(f"{r} {g:+.2f}" for r, g in zip(("A1", "A2", "B1", "B2", "B3"), obs)) + f" · min {o:+.2f} · p {p:.3f}")

    # ---- BT half-year consistency of the inside-zone gap
    bt = K["BT"]; bt["half"] = pd.to_datetime(bt.te, unit="ms").dt.year.astype(str) + "-H" + ((pd.to_datetime(bt.te, unit="ms").dt.month > 6) + 1).astype(str)
    print("\n=== BT half-years: inside-zone bad / good (N · avg)")
    for r in ("A1", "A2", "B1", "B2", "B3"):
        z, b, v = masks(bt, cuts)[r]; z = z.fillna(False) & v.notna()
        parts = []
        for h, idx in bt.groupby("half").groups.items():
            zz, bb = z[idx], b[idx]
            gb, gg = bt.loc[idx][zz & bb], bt.loc[idx][zz & ~bb]
            parts.append(f"{h} bad {len(gb)} · {gb.net.mean() if len(gb) else np.nan:+.2f} / good {len(gg)} · {gg.net.mean() if len(gg) else np.nan:+.2f}")
        print(f"  {r}: " + " | ".join(parts))

    # ---- REANCHORED info
    print("\n=== REANCHORED (trigger A ∧ hours > 1.0) × breadth — information only")
    for name, df in (("REAL", RK), ("BT (no trigger stamp → hours > 1.0 only)", K["BT"])):
        ra = (df.hours > 1.0) & ((df.entry_frenzy_willy_trigger.astype(str).str.upper() == "A") if name == "REAL" else True)
        for zn, zz in (("bear>80", df.bear > 80), ("bear≤80", df.bear <= 80)):
            g = df[ra & zz]; g2 = df[~ra & zz & df.hours.notna()]
            print(f"  {name} {zn}: REANCHORED {s_txt(stat(g))} | not {s_txt(stat(g2))}")
    Rl.to_csv(os.path.join(OUT, "real_fills.csv"), index=False); B.to_csv(os.path.join(OUT, "bt_fills.csv"), index=False)
    print("\ncuts", cuts)


if __name__ == "__main__":
    main()
