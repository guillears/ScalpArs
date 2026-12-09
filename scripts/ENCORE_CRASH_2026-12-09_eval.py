#!/usr/bin/env python3
"""ENCORE_CRASH 2026-12-09 — step 4: parity with reports/ENCORE_TRAIL_2026-12-03.csv / DL 689, the MARKET_CRASH windows per year, and
before → after (entries in the crash state blocked) under today's exit (A5 + buyers-fade) per era and pooled at size 0.3 and 0.5.
Cohort = the live rule as ENCORE_TRAIL_EVAL: R ≥ 1, ≥ $130M, CHURN skip, one position per coin. → reports/ENCORE_CRASH_2026-12-09*.csv
Usage: venv/bin/python -I -B scripts/ENCORE_CRASH_2026-12-09_eval.py"""
import math, os, pickle, sys
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_data"); sys.path[:0] = [R]
from services import market_crash as MC
HR, DAY = 3_600_000, 86_400_000
SIZES = {"0.3": 0.3 * 0.24375 * 5, "0.5": 0.5 * 0.24375 * 5}


def one(d, c):
    end, k = {}, []
    for i, r in d.sort_values("ent_t").iterrows():
        if r.ent_t >= end.get(r.pair, 0): k.append(i); end[r.pair] = r.ent_t + r[c + "_h"] * 3.6e6
    return d.loc[k]


def daily(d, c, X, t0, t1):
    day = ((d.ent_t + d[c + "_h"] * 3.6e6) // DAY).astype(int); r = (d[c] * X / 100).groupby(day).sum(); days = np.arange(t0 // DAY, t1 // DAY + 1)
    return r.reindex(days, fill_value=0.0).clip(lower=-0.99)


def dcr(d, c, X, t0, t1):
    r = daily(d, c, X, t0, t1); eq = np.r_[1.0, np.cumprod(1 + r.values)]; dd = (eq / np.maximum.accumulate(eq) - 1).min() * 100
    return (eq[-1] ** (1 / len(r)) - 1) * 100, dd, r.min() * 100


def wilson_lo(k, n, z=1.645):
    if n == 0: return float("nan")
    p = k / n; den = 1 + z * z / n; return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den


def streak(x):
    b = m = 0
    for v in x: b = b + 1 if v <= 0 else 0; m = max(m, b)
    return m


def cluster(d, c, X):
    """largest account loss (Σ fill % × X) of the fills CLOSED within any 24 h window"""
    t = (d.ent_t + d[c + "_h"] * 3.6e6).values; v = (d[c] * X).values; o = np.argsort(t); t, v = t[o], v[o]; worst = 0.0
    for i in range(len(t)):
        s = v[i:np.searchsorted(t, t[i] + DAY)].sum(); worst = min(worst, s)
    return worst


def stats(k, c, t0, t1):
    x = k[c].values; s = np.sort(x)[::-1]; w, l = x[x > 0], x[x <= 0]; n = len(x); wr = len(w) / n if n else np.nan; lo = wilson_lo(len(w), n)
    aw, al = (w.mean() if len(w) else 0.0), (-l.mean() if len(l) else np.nan); b = aw / al if al and al > 0 else np.nan
    q = dict(n=n, wr=wr * 100, avg=x.mean(), wo1=s[1:].mean(), wo3=s[3:].mean(), sum=x.sum(), avg_win=aw, avg_loss=-al, be_wr=al / (aw + al) * 100 if al == al else np.nan,
             wr_floor=lo * 100, kelly=(wr - (1 - wr) / b) * 100 if b == b else np.nan, kelly_floor=(lo - (1 - lo) / b) * 100 if b == b else np.nan,
             streak=streak(k.assign(_x=(k.ent_t + k[c + "_h"] * 3.6e6)).sort_values("_x")[c].values))
    for s_, X in SIZES.items():
        g, dd, wd = dcr(k, c, X, t0, t1); q[f"dcr_{s_}"], q[f"maxdd_{s_}"], q[f"worstday_{s_}"], q[f"cluster24_{s_}"] = g, dd, wd, cluster(k, c, X)
    return q


def windows(M, check=600):
    """the crash state at the close of every BTC hour, VECTORISED (the live rule called per hour is too slow for 56k hours), on the rows the
    engine reads (1,000 BTC 1h · 60 ETH 1h · 400 BTC 1d incl. the forming bar → the daily EMAs seeded 399 closed days back); checked against
    services.market_crash.state on every ON hour + `check` random hours (mismatches printed) → ON hours + windows (gaps ≤ 6 h merged)"""
    b, e, d = (np.array(M[k], float) for k in ("btc_1h", "eth_1h", "btc_1d")); TH = type("TH", (), {MC.FIELDS[k]: v for k, v in MC.DEFAULTS.items()})()
    t = b[:, 0].astype("int64"); c = pd.Series(b[:, 4]); now = t + HR
    hi24 = pd.Series(b[:, 2]).rolling(24).max(); off = (c / hi24 - 1) * 100; ema = c.ewm(span=50, adjust=False).mean()
    lr = np.log(c / c.shift(1)); vol = lr.rolling(24).std(ddof=1) * math.sqrt(24); med = vol.rolling(720).median()
    es = pd.Series(e[:, 4], index=e[:, 0].astype("int64")); eh = pd.Series(e[:, 2], index=es.index).rolling(24).max(); eoff = ((es / eh - 1) * 100).reindex(t)
    dc = d[:, 4]; dt = d[:, 0].astype("int64"); bear = {}
    for j in range(len(d)):           # j = number of closed days; EMAs over the last 399 of them (as the 400-row live read)
        if j >= MC.D_SLOW + 20:
            xs = dc[max(j - 399, 0):j]; bear[j] = MC._ema(xs, MC.D_FAST) < MC._ema(xs, MC.D_SLOW)
    nd = np.searchsorted(dt + DAY, now, "right"); c3 = np.array([bear.get(int(j), np.nan) for j in nd], float)
    on = (off <= -5).values & (c < ema).values & (c3 == 1) & (((vol >= 2 * med) & (med > 0)).values | (eoff <= -5).values)
    ok = (np.arange(len(t)) >= 800) & ~np.isnan(c3) & eoff.notna().values & med.notna().values
    H = pd.DataFrame(dict(t=now, on=np.where(ok, on, np.nan)))[np.arange(len(t)) >= 800].reset_index(drop=True)
    idx = list(np.nonzero(H.on.values == 1)[0]) + list(np.random.default_rng(1).choice(len(H), check, replace=False)); mis = 0
    for i in idx:
        nw = int(H.t.iloc[i]); ib = int(np.searchsorted(t, nw, "right")); ie = int(np.searchsorted(e[:, 0], nw, "right")); idd = int(np.searchsorted(dt, nw, "right"))
        o_, _, _ = MC.state(b[max(ib - 1000, 0):ib].tolist(), e[max(ie - 60, 0):ie].tolist(), d[max(idd - 400, 0):idd].tolist(), nw, TH)
        mis += (o_ is None) != np.isnan(H.on.iloc[i]) or (o_ is not None and bool(o_) != bool(H.on.iloc[i] == 1))
    print(f"window parity vs market_crash.state: {len(idx)} hours checked, {mis} mismatches", flush=True)
    onl = H[H.on == 1].t.values; W_ = []
    for x in onl:
        if W_ and x - W_[-1][1] <= 7 * HR: W_[-1][1] = x
        else: W_.append([x, x])
    return H.assign(on=H.on.map({1.0: True, 0.0: False})), pd.DataFrame(W_, columns=["start", "end"])


def main():
    F = pd.read_pickle(os.path.join(W, "enc_walk.pkl")); F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613); F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26")
    L = F[(F.R >= 1) & ~F.zone].reset_index(drop=True); print("live-rule rows before one-per-coin", L.groupby("era").size().to_dict(), "· features missing", int(L.taker24h.isna().sum()))
    # ---- parity
    P = []
    for era, d in L.groupby("era"):
        t0, t1 = int(d.ent_t.min()), int(d.ent_t.max() + 5 * DAY)
        for c in ("A5", "FADE"):
            k = one(d, c); x = np.sort(k[c].values)[::-1]; g, dd, _ = dcr(k, c, 1.5, t0, t1)
            P.append(dict(era=era, exit=c, n=len(k), wr=(x > 0).mean() * 100, avg=x.mean(), wo3=x[3:].mean(), dcr_X1p5=g, maxdd_X1p5=dd))
    P = pd.DataFrame(P); print("\nPARITY (eval's X = 1.5)\n", P.round(2).to_string(index=False))
    # ---- crash windows
    mp = pickle.load(open(os.path.join(W, "macro.pkl"), "rb")); H, WN = windows(mp)
    H.to_pickle(os.path.join(W, "crash_hours.pkl")); WN.to_csv(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_windows.csv"), index=False)
    H["y"] = pd.to_datetime(H.t, unit="ms").dt.year; WN["y"] = pd.to_datetime(WN.start, unit="ms").dt.year
    Y = H.groupby("y").agg(hours=("on", "size"), on_h=("on", lambda s: int((s == True).sum())), unread_h=("on", lambda s: int(s.isna().sum()))).join(WN.groupby("y").size().rename("windows")).fillna(0)
    Y["on_pct"] = Y.on_h / Y.hours * 100; print("\nCRASH per year\n", Y.round(2).to_string())
    Y.to_csv(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_years.csv"))
    # ---- before → after under today's exit
    c = "FADE"; out, blk = [], []
    eras = [(e, L[L.era == e]) for e in ("2021-24", "2025-26")] + [("pooled", L)]
    for era, d in eras:
        t0, t1 = int(d.ent_t.min()), int(d.ent_t.max() + 5 * DAY)
        if era == "pooled":
            spans = [(int(z.ent_t.min()), int(z.ent_t.max() + 5 * DAY)) for _, z in eras[:2]]
        before = one(d, c); after = one(d[d.crash != True], c)          # blocked entries never open → the coin is free for a later re-buy
        for tag, k in (("before", before), ("after", after)):
            if era == "pooled":   # DCR / DD over the calendar days of both eras (gap between eras excluded)
                q = stats(k, c, t0, t1)
                for s_, X in SIZES.items():
                    r = pd.concat([daily(k[k.era == e_], c, X, a, b) for e_, (a, b) in zip(("2021-24", "2025-26"), spans)]); eq = np.cumprod(1 + r.values)
                    q[f"dcr_{s_}"], q[f"maxdd_{s_}"], q[f"worstday_{s_}"] = (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100, r.min() * 100
            else: q = stats(k, c, t0, t1)
            q.update(era=era, case=tag, days=(t1 // DAY - t0 // DAY + 1)); out.append(q)
        b = before[before.crash == True]
        for r in b.itertuples():
            wi = WN[(WN.start <= r.ent_t + HR) & (WN.end >= r.ent_t - HR)]
            blk.append(dict(era=era, pair=r.pair, entry=pd.to_datetime(r.ent_t, unit="ms").strftime("%Y-%m-%d %H:%M"), window=(pd.to_datetime(wi.start.iloc[0], unit="ms").strftime("%Y-%m-%d") if len(wi) else "?"),
                            pnl=r.FADE, a5=r.A5, peak=r.peak, btc_off24=r.mc_btc_off24_pct, eth_off24=r.mc_eth_off24_pct, vol_ratio=r.mc_vol_ratio))
        added = after[~after.index.isin(before.index)]
        print(f"{era}: blocked {len(b)} in the one-per-coin book · new fills freed by a block {len(added)}")
    O = pd.DataFrame(out); B = pd.DataFrame(blk)
    cols = ["era", "case", "n", "wr", "avg", "wo1", "wo3", "sum", "avg_win", "avg_loss", "be_wr", "wr_floor", "kelly", "kelly_floor", "streak",
            "dcr_0.3", "maxdd_0.3", "worstday_0.3", "cluster24_0.3", "dcr_0.5", "maxdd_0.5", "worstday_0.5", "cluster24_0.5", "days"]
    O[cols].to_csv(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09.csv"), index=False); B.to_csv(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_blocked.csv"), index=False)
    P.to_csv(os.path.join(R, "reports", "ENCORE_CRASH_2026-12-09_parity.csv"), index=False)
    pd.set_option("display.width", 250); print("\nBEFORE → AFTER (today's exit)\n", O[cols].round(2).to_string(index=False)); print("\nBLOCKED\n", B.round(2).to_string(index=False))
    # all crash-state rows in the live-rule cohort (before one-per-coin), for the summary
    z = L[L.crash == True]; print("\ncrash-state rows in the cohort before one-per-coin", len(z), z.groupby("era").FADE.agg(["size", "mean"]).round(2).to_dict())


if __name__ == "__main__": main()
