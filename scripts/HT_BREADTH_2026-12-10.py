#!/usr/bin/env python3
"""HT_BREADTH (2026-12-10, research only) — do FRENZY_WILLY_HT longs opened when > 80 % of the market is bearish do worse?
Pre-registration: reports/HT_BREADTH_2026-12-10_PREREG.md (written before any outcome). Trigger SKYAI 12-10 08:55 (bear 91.1) = in-sample.

Breadth = entry_bear_pct (share of the top-50 USDT perps by 24 h quote volume whose 5m EMA20 fell > 0.02 % over 3 bars). Real fills use
the bot's stamp; the backtest uses the EXH_BREADTH_2026-11-25 rebuild (same statistic, local 5m store, last CLOSED bar). The rebuild is
also run on the real fills (parity vs the stamp; it scores the 3 B28 admitted refusals, which carry no stamp — flagged REBUILT).
Reads (no others): R1 bear > 80 · R2 bear > 90 · R3 thirds + sign (bear > bull) · R4 overlap with MARKET_CRASH (DL 693 state file).
Cohorts (all on today's stack incl. MARKET_CRASH unless R4 says otherwise):
  REAL  reports/BATCH28_REVIEW_2026-12-09_data/ht_cohort.csv kept rows (master B25/B26/B27 + B28 on today's filters + the +6/−4/24 h exit,
        the B28 review machinery) + the post-B28 HT fill(s) from the 12-10 export (booked %).
  BT    reports/HT_FILTER_THEORY_AUDIT_2026-11-28.csv BACKTEST rows, today's filters (FS off, BURST out, dip ≥ 0.7), net = +6/−4/24 h.
Windows = UTC days (market-wide variable → window units); 6 h-gap episodes also counted. Bootstrap resamples windows.
Run: venv/bin/python -I scripts/HT_BREADTH_2026-12-10.py [--procs 7] → reports/HT_BREADTH_2026-12-10_data/*.csv + printed tables."""
import argparse
import importlib
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), R]
EB = importlib.import_module("EXH_BREADTH_2026-11-25")
import frenzy_ta_build as TB  # noqa: E402
import review_math as RM  # noqa: E402

D28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
OUT = os.path.join(R, "reports", "HT_BREADTH_2026-12-10_data")
EXPORT = os.path.expanduser("~/Downloads/scalpars_orders_paper_2026-12-10_12-28-53.csv")
B28_END = "2026-12-09T11:55:08"
X = 0.75 * 0.24375 * 5          # HT one size (fraction of the account)
H1, DAY = 3_600_000, 86_400_000
SPAN = {"B25": ("2026-10-23 20:00", "2026-11-11 15:13"), "B26": ("2026-11-11 20:49", "2026-11-14 21:15"),
        "B27": ("2026-11-15 03:15", "2026-11-17 12:46"), "B28": ("2026-11-18 08:30", "2026-12-09 12:28"),
        "B28+post": ("2026-11-18 08:30", "2026-12-10 12:28")}
RNG = np.random.default_rng(20261210)
NB = 4000


def ms(v):
    return np.array([pd.Timestamp(str(x)[:19]).value // 10**6 for x in v], dtype="int64")


# ----------------------------------------------------------------------------------------------------------------- cohorts
def load_real():
    H = pd.read_csv(os.path.join(D28, "ht_cohort.csv"), low_memory=False)
    H = H[H.blk.isna()].copy()
    H["src"] = np.where(H.era == "B28", "B28", "master")
    x = pd.read_csv(EXPORT, low_memory=False)
    x = x[(x.entry_strategy == "FRENZY_WILLY_HT") & (x.status == "CLOSED") & (x.opened_at.astype(str).str[:19] > B28_END)]
    if "close_reason" in x:
        x = x[~x.close_reason.astype(str).str.contains("MANUAL|OPERATOR", case=False)]
    P = pd.DataFrame(dict(era="post", src="post", pair=x.pair.values, op=x.opened_at.astype(str).str[:19].values,
                          cl=x.closed_at.astype(str).str[:19].values, net=pd.to_numeric(x.pnl_percentage).values,
                          entry_bear_pct=pd.to_numeric(x.entry_bear_pct).values, entry_bull_pct=pd.to_numeric(x.entry_bull_pct).values,
                          stamp_crash=pd.to_numeric(x.get("entry_mkt_crash"), errors="coerce").values))
    H = pd.concat([H[["era", "src", "pair", "op", "cl", "net", "entry_bear_pct", "entry_bull_pct"]], P], ignore_index=True)
    H["te"] = ms(H.op); H["tc"] = ms(H.cl)
    return H


def load_bt():
    A = pd.read_csv(os.path.join(R, "reports", "HT_FILTER_THEORY_AUDIT_2026-11-28.csv"), low_memory=False)
    A = A[(A.cohort == "BACKTEST") & ~A.FS.astype(bool) & ~A.BU.astype(bool) & (pd.to_numeric(A.dip, errors="coerce").fillna(99) >= 0.7)
          & A.net.notna()].copy()
    A["te"] = A.te.astype("int64"); A["src"] = "BT"; A["era"] = "BT"
    xt = pd.to_numeric(A.xt, errors="coerce")
    A["tc"] = np.where(xt.notna() & (xt > 1e12), xt, A.te + DAY).astype("int64")
    return A[["era", "src", "pair", "te", "tc", "net"]].reset_index(drop=True)


def rebuild(te_all, procs):
    """the EXH_BREADTH rebuild at the last 5m bar CLOSED before each entry → (bear, bull, n) arrays aligned to te_all."""
    times, b0 = EB.need_times(te_all)
    times = np.unique(b0)
    pairs = sorted({f[:-4] for d in TB.K5M_SRC if os.path.isdir(d) for f in os.listdir(d) if f.endswith(".csv")})
    with mp.get_context("fork").Pool(procs) as pool:
        res = list(pool.imap_unordered(EB.pair_reads, [(p, times) for p in pairs], chunksize=4))
    bear, bull, n = EB.breadth(res, times)
    ti = {t: k for k, t in enumerate(times)}
    k = np.array([ti[t] for t in b0])
    return bear[k], bull[k], n[k]


def crash_at(te):
    b = pd.read_pickle(os.path.join(D28, "crash_multi_state.pkl"))
    t = b.index.values.astype("int64"); te = np.asarray(te, "int64")
    i = np.searchsorted(t, (te // H1) * H1 - H1, side="right") - 1
    ok = (i >= 0) & ((te // H1) * H1 - H1 <= t[-1])
    out = np.where(ok, b.crash.values[np.clip(i, 0, len(t) - 1)], np.nan)
    return out


# ----------------------------------------------------------------------------------------------------------------- stats
def episodes(te):
    o = np.argsort(te); e = np.zeros(len(te), int); cur = -1; prev = -10**18
    for j in o:
        if te[j] - prev > 6 * H1:
            cur += 1
        e[j] = cur; prev = te[j]
    return e


def zone_boot(v, w):
    """window bootstrap of the zone mean: resample windows (UTC days) with replacement; mean = Σ pnl ÷ Σ fills."""
    g = pd.Series(v).groupby(w).agg(["sum", "count"])
    if len(g) < 2:
        return dict(lo90=np.nan, hi90=np.nan, lo95=np.nan, hi95=np.nan, p_neg=np.nan)
    s, c = g["sum"].values, g["count"].values
    i = RNG.integers(0, len(g), (NB, len(g)))
    m = s[i].sum(1) / c[i].sum(1)
    return dict(lo90=np.percentile(m, 5), hi90=np.percentile(m, 95), lo95=np.percentile(m, 2.5), hi95=np.percentile(m, 97.5),
                p_neg=float((m < 0).mean()))


def delta_boot(v, w, z):
    """window bootstrap of zone − rest (all windows resampled together)."""
    df = pd.DataFrame(dict(v=v, w=w, z=z))
    g = df.groupby(["w", "z"]).v.agg(["sum", "count"]).unstack(fill_value=0)
    if True not in g["sum"].columns or False not in g["sum"].columns:
        return np.nan, np.nan
    zs, zc, rs, rc = g["sum"][True].values, g["count"][True].values, g["sum"][False].values, g["count"][False].values
    i = RNG.integers(0, len(g), (NB, len(g)))
    a, b = zc[i].sum(1), rc[i].sum(1); ok = (a > 0) & (b > 0)
    d = zs[i].sum(1)[ok] / a[ok] - rs[i].sum(1)[ok] / b[ok]
    return np.percentile(d, 5), np.percentile(d, 95)


def cell(df, z, be):
    zz, rr = df[z], df[~z]
    if not len(zz):
        return dict(N=0, rest_N=len(rr), rest_avg=rr.net.mean() if len(rr) else np.nan)
    neg = zz.net[zz.net < 0]
    wl = zz.net.clip(upper=0).groupby(zz.day).sum(); pl = zz.net.clip(upper=0).groupby(zz.pair).sum()
    b = zone_boot(zz.net.values, zz.day.values); d90 = delta_boot(df.net.values, df.day.values, z.values)
    return dict(N=len(zz), WR=(zz.net > 0).mean() * 100, avg=zz.net.mean(), sum=zz.net.sum(), win=zz.day.nunique(), epi=zz.epi.nunique(),
                top_win_loss=(wl.min() / neg.sum() * 100) if len(neg) else 0.0, top_pair_loss=(pl.min() / neg.sum() * 100) if len(neg) else 0.0,
                rest_N=len(rr), rest_WR=(rr.net > 0).mean() * 100 if len(rr) else np.nan, rest_avg=rr.net.mean() if len(rr) else np.nan,
                d_lo90=d90[0], d_hi90=d90[1], BE=be, **b)


def bar(c):
    """the locked Pattern-C expectancy bar → (pass, reasons)."""
    if not c.get("N"):
        return False, "empty"
    chk = [("WR < BE", c["WR"] < c["BE"]), ("P(avg<0) ≥ 95 %", c["p_neg"] >= 0.95), ("≥ 8 windows", c["win"] >= 8),
           ("no window ≥ 50 % of loss", c["top_win_loss"] < 50), ("no pair ≥ 50 % of loss", c["top_pair_loss"] < 50), ("N ≥ 15", c["N"] >= 15)]
    return all(x for _, x in chk), " · ".join(f"{n} {'✓' if x else '✗'}" for n, x in chk)


def breakeven(v):
    w, l = v[v > 0], v[v <= 0]
    return -l.mean() / (w.mean() - l.mean()) * 100 if len(w) and len(l) else np.nan


def reads(df):
    q1, q2 = np.nanpercentile(df.bear, [100 / 3, 200 / 3])
    return {"R1 bear > 80": df.bear > 80, "R2 bear > 90": df.bear > 90, f"R3 top third (> {q2:.0f})": df.bear > q2,
            "R3 sign bear > bull": df.bear > df.bull}, (q1, q2)


def null_test(df, nshuf=2000):
    """circular-shift null: bear / bull rotated by a random offset over the time-sorted fills (keeps clustering), the ≤ 4 reads
    re-run; stat = the most negative zone − rest Δ across reads. p = share of shifts at least as negative as observed."""
    d = df.sort_values("te").reset_index(drop=True)
    def stat(bear, bull):
        out = []
        q2 = np.nanpercentile(bear, 200 / 3)
        for z in (bear > 80, bear > 90, bear > q2, bear > bull):
            if z.sum() and (~z).sum():
                out.append(d.net.values[z].mean() - d.net.values[~z].mean())
        return min(out) if out else 0.0
    obs = stat(d.bear.values, d.bull.values); n = len(d)
    sh = RNG.integers(1, n, nshuf)
    nul = np.array([stat(np.roll(d.bear.values, k), np.roll(d.bull.values, k)) for k in sh])
    return obs, float((nul <= obs).mean())


def day_path(df, t0, t1):
    """one-size daily compound: r_d = Σ net × X ÷ 100 over fills CLOSED that UTC day, every calendar day t0..t1."""
    days = pd.date_range(pd.Timestamp(t0).normalize(), pd.Timestamp(t1).normalize(), freq="D")
    r = (df.net * X / 100).groupby(pd.to_datetime(df.tc, unit="ms").dt.normalize()).sum().reindex(days).fillna(0.0)
    eq = (1 + r).cumprod(); dd = (eq / eq.cummax().clip(lower=1.0) - 1).min() * 100
    return ((1 + r).prod() ** (1 / len(days)) - 1) * 100, dd, r.min() * 100


def fmt(c):
    if not c.get("N"):
        return f"zone 0 · rest {c.get('rest_N', 0)} · {c.get('rest_avg', np.nan):+.2f}"
    return (f"zone {c['N']} · {c['WR']:.0f} % · {c['avg']:+.2f} · Σ {c['sum']:+.1f} · {c['win']} days / {c['epi']} episodes · "
            f"top day {c['top_win_loss']:.0f} % / pair {c['top_pair_loss']:.0f} % of loss | rest {c['rest_N']} · {c['rest_WR']:.0f} % · "
            f"{c['rest_avg']:+.2f} | zone mean 90 % CI {c['lo90']:+.2f} … {c['hi90']:+.2f} · 95 % {c['lo95']:+.2f} … {c['hi95']:+.2f} · "
            f"P(<0) {c['p_neg']:.2f} | Δ 90 % CI {c['d_lo90']:+.2f} … {c['d_hi90']:+.2f}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=7); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    Rl, B = load_real(), load_bt()
    print("REAL rows", len(Rl), Rl.src.value_counts().to_dict(), "· BT rows", len(B))
    allte = np.r_[Rl.te.values, B.te.values]
    bear, bull, n = rebuild(allte, a.procs)
    Rl["rb_bear"], Rl["rb_bull"], Rl["rb_n"] = bear[:len(Rl)], bull[:len(Rl)], n[:len(Rl)]
    B["bear"], B["bull"], B["rb_n"] = bear[len(Rl):], bull[len(Rl):], n[len(Rl):]
    # real: stamp first; no stamp → rebuilt (flagged)
    Rl["scored_by"] = np.where(Rl.entry_bear_pct.notna(), "stamp", np.where(np.isfinite(Rl.rb_bear), "rebuilt", "unscored"))
    Rl["bear"] = Rl.entry_bear_pct.where(Rl.entry_bear_pct.notna(), Rl.rb_bear)
    Rl["bull"] = Rl.entry_bull_pct.where(Rl.entry_bull_pct.notna(), Rl.rb_bull)
    pm = Rl.entry_bear_pct.notna() & np.isfinite(Rl.rb_bear)
    print(f"\nPARITY stamp vs rebuild on {pm.sum()} real fills: corr {np.corrcoef(Rl.entry_bear_pct[pm], Rl.rb_bear[pm])[0, 1]:.3f} · "
          f"median |diff| {(Rl.entry_bear_pct[pm] - Rl.rb_bear[pm]).abs().median():.1f} pts · same >80 side "
          f"{((Rl.entry_bear_pct[pm] > 80) == (Rl.rb_bear[pm] > 80)).mean():.0%}")
    print("COVERAGE real:", Rl.groupby(["src", "scored_by"]).size().to_dict(), "· BT unscored (< 50 pairs at the bar):", int((~np.isfinite(B.bear)).sum()))
    for df in (Rl, B):
        df["crash"] = crash_at(df.te.values); df["day"] = df.te // DAY; df["epi"] = episodes(df.te.values)
    # post-B28 fills sit after the local crash state file's end → use the fill's own stamp (entry_mkt_crash, the live guard's read)
    pc = Rl.src == "post"
    Rl.loc[pc, "crash"] = Rl.loc[pc, "stamp_crash"]
    # ---- reproduce B28 after the crash guard (stop if it does not match 19 · 74 % · +3.32)
    b28 = Rl[(Rl.src == "B28") & (Rl.crash != 1)]
    print(f"\nB28 HT after MARKET_CRASH: {len(b28)} · {(b28.net > 0).mean():.0%} · {b28.net.mean():+.2f}  (review: 19 · 74 % · +3.32)")
    assert len(b28) == 19 and abs(b28.net.mean() - 3.32) < 0.01, "B28 baseline does not reproduce — stop"
    Rl.to_csv(os.path.join(OUT, "real_fills.csv"), index=False); B.to_csv(os.path.join(OUT, "bt_fills.csv"), index=False)

    # ---- R4 first: overlap with MARKET_CRASH (pre-crash cohorts)
    print("\n=== R4 overlap with MARKET_CRASH (bear > 80 zone, before the crash guard)")
    for name, df in (("REAL", Rl[Rl.bear.notna()]), ("BT", B[np.isfinite(B.bear)])):
        z = df.bear > 80; c = df.crash == 1
        print(f"{name}: R1 zone {z.sum()} fills ({df.day[z].nunique()} days) · crash blocks {(z & c).sum()} of them "
              f"(avg {df.net[z & c].mean():+.2f}) · R1 on crash-kept {(z & ~c).sum()} · avg {df.net[z & ~c].mean():+.2f} · crash ON fills total {c.sum()}")

    K = {"REAL": Rl[(Rl.crash != 1) & Rl.bear.notna()].copy(), "BT": B[(B.crash != 1) & np.isfinite(B.bear)].copy()}
    K["REAL master"] = K["REAL"][K["REAL"].src == "master"]; K["REAL B28+post"] = K["REAL"][K["REAL"].src != "master"]
    be = {"REAL": breakeven(K["REAL"].net.values), "BT": breakeven(K["BT"].net.values)}
    print(f"\nbreakeven WR (crash-kept): REAL {be['REAL']:.1f} % · BT {be['BT']:.1f} % · theory 40 %")
    rows = []
    for name in ("REAL", "REAL master", "REAL B28+post", "BT"):
        df = K[name]; BE = be["BT" if name == "BT" else "REAL"]
        rd, (q1, q2) = reads(df)
        print(f"\n=== {name}: {len(df)} · {(df.net > 0).mean():.0%} · {df.net.mean():+.2f} · {df.day.nunique()} days · thirds cut {q1:.0f} / {q2:.0f}")
        for rn, z in rd.items():
            c = cell(df, z.fillna(False), BE); ok, why = bar(c)
            print(f"  {rn}: {fmt(c)}" + (f"\n     bar: {'PASS' if ok else 'FAIL'} — {why}" if rn.startswith("R1") else ""))
            rows.append(dict(cohort=name, read=rn, bar_pass=ok if rn.startswith("R1") else None, **c))
        t3 = pd.cut(df.bear, [-1, q1, q2, 101], labels=["low", "mid", "high"])
        print("  R3 thirds: " + " · ".join(f"{k} {len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f} ({g.day.nunique()} d)"
                                         for k, g in df.groupby(t3, observed=True)))
        if name in ("REAL", "BT"):
            obs, p = null_test(df)
            print(f"  shuffled null (circular shift, 4 reads): most negative Δ {obs:+.2f} · p {p:.2f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "reads.csv"), index=False)

    # ---- half-year consistency (BT) and SKYAI
    bt = K["BT"]; bt["half"] = pd.to_datetime(bt.te, unit="ms").dt.year.astype(str) + "-H" + ((pd.to_datetime(bt.te, unit="ms").dt.month > 6) + 1).astype(str)
    print("\n=== BT by half-year (R1 zone vs rest)")
    for h, g in bt.groupby("half"):
        z = g.bear > 80
        print(f"  {h}: zone {z.sum()} · {(g.net[z] > 0).mean() if z.sum() else np.nan:.0%} · {g.net[z].mean():+.2f} ({g.day[z].nunique()} d) vs rest {(~z).sum()} · {g.net[~z].mean():+.2f}")
    r = K["REAL"]; sk = (r.pair == "SKYAIUSDT") & (r.src == "post")
    z = r.bear > 80
    print(f"\nSKYAI: bear {r.bear[sk].values} · net {r.net[sk].values} · REAL R1 zone with {z.sum()} · {r.net[z].mean():+.2f} → without {(z & ~sk).sum()} · {r.net[z & ~sk].mean():+.2f}")

    # ---- before → after at one size (block R1)
    print(f"\n=== before → after (block R1 bear > 80) at one size X = {X:.4f}: DCR %/day · max DD % · worst day %")
    out = []
    RK = Rl[Rl.crash != 1]      # every crash-kept fill; an UNSCORED fill (no stamp, no rebuild) is never blocked (fail-open) and stays in both arms
    print(f"  (unscored crash-kept fills kept in both arms: {int(RK.bear.isna().sum())})")
    blocks = [(e, RK[RK.era == e], *SPAN[e]) for e in ("B25", "B26", "B27")] + \
             [("B28", RK[RK.src == "B28"], *SPAN["B28"]), ("B28+post", RK[RK.src != "master"], *SPAN["B28+post"]),
              ("BT 2025-26", K["BT"], pd.to_datetime(B.te.min(), unit="ms"), pd.to_datetime(B.tc.max(), unit="ms"))]
    for nm, df, t0, t1 in blocks:
        if not len(df):
            print(f"  {nm}: no kept fill"); continue
        z = (df.bear > 80).fillna(False)
        b0, a0 = day_path(df, t0, t1), day_path(df[~z], t0, t1)
        lo = RM.loo_text(-df.net[z].values * X, [f"{p[:-4]} {pd.to_datetime(t, unit='ms'):%m-%d}" for p, t in zip(df.pair[z], df.te[z])], unit="% acct")
        print(f"  {nm}: {len(df)} → {(~z).sum()} fills · DCR {b0[0]:+.2f} → {a0[0]:+.2f} · DD {b0[1]:.1f} → {a0[1]:.1f} · worst day {b0[2]:.1f} → {a0[2]:.1f}"
              f"\n     LOO: {lo}")
        out.append(dict(block=nm, n_before=len(df), n_after=int((~z).sum()), dcr_b=b0[0], dcr_a=a0[0], dd_b=b0[1], dd_a=a0[1], worst_b=b0[2], worst_a=a0[2]))
    pd.DataFrame(out).to_csv(os.path.join(OUT, "before_after.csv"), index=False)


if __name__ == "__main__":
    main()
