#!/usr/bin/env python3
"""DIST_CRASH_FUNDING_INTERVAL_2026-12-10 — does an interval-normalised funding cut separate crash-zone DIST winners from losers better
than DL 651's fixed +0.005 % per period? Research only, no bot change. Pre-registration: reports/DIST_CRASH_FUNDING_INTERVAL_2026-12-10_PREREG.md
R0 today: funding ≥ +0.005 % · R1 (≡ R2, base linear in interval): funding − 0.01 % × interval/8 ≥ 0. Crash zone only (BTC prior-day close
≤ −20 % below its 30 d high). Backtest = DL 651 cohort (1,536 kept); real = B27 + B28 fills + post-arm blocked journal rows (priced, cached)
+ post-B28 fills; SHELL (trigger) reported apart.
Usage: venv/bin/python -I scripts/DIST_CRASH_FUNDING_INTERVAL_2026-12-10.py [orders.csv]
"""
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
for p in (HERE, R):
    p in sys.path or sys.path.insert(0, p)
_argv = sys.argv[:]; sys.argv = sys.argv[:1]
sp = importlib.util.spec_from_file_location("dd", os.path.join(HERE, "DIST_DEEP_DIVE_2026-11-27.py"))
DD = importlib.util.module_from_spec(sp); sp.loader.exec_module(DD)
sys.argv = _argv
EXPORT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/scalpars_orders_paper_2026-12-10_16-19-34.csv")
CACHE = os.path.join(R, "reports", ".funding_cache")
OUT = os.path.join(R, "reports", "DIST_CRASH_FUNDING_INTERVAL_2026-12-10")
X = 0.5 * 0.24375 * 5          # one size 0.609375
DD.X = X
HOL = DD.HOL
BE_WR = 35.6
EPS = 1e-9
lines = []
P = lambda s="": (print(s), lines.append(s))  # noqa: E731


# ---------- funding interval at the time ----------
_used = {"w": 0}


def fetch_rates(pair, a, z):
    f = os.path.join(CACHE, f"rates_{pair}.csv")
    old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=["t", "rate", "mark"])
    if len(old) and old.t.min() <= a and old.t.max() >= z - 9 * 3_600_000:
        return old
    rows, s = [], a
    while s < z:
        r = requests.get("https://fapi.binance.com/fapi/v1/fundingRate", params=dict(symbol=pair, startTime=s, endTime=z, limit=1000),
                         headers={"User-Agent": "research-client/1.0"}, timeout=30)
        if r.status_code in (418, 429):
            raise SystemExit(f"Binance {r.status_code} — stop")
        _used["w"] = int(r.headers.get("x-mbx-used-weight-1m", 0) or 0)
        if _used["w"] > 1000:
            time.sleep(60)
        d = r.json()
        if not d:
            break
        rows += [dict(t=int(j["fundingTime"]), rate=float(j["fundingRate"]), mark=float(j.get("markPrice") or "nan")) for j in d]
        s = int(d[-1]["fundingTime"]) + 1
        if len(d) < 1000:
            break
        time.sleep(0.5)
    new = pd.concat([old, pd.DataFrame(rows, columns=["t", "rate", "mark"])]).drop_duplicates("t").sort_values("t")
    new.to_csv(f, index=False)
    time.sleep(0.5)
    return new


def info_map():
    try:
        r = requests.get("https://fapi.binance.com/fapi/v1/fundingInfo", headers={"User-Agent": "research-client/1.0"}, timeout=30)
        return {d["symbol"]: int(d["fundingIntervalHours"]) for d in r.json()}
    except Exception:
        return {}


INFO = None


_FF = {}


def interval_at(pair, t_ms, fetch=False):
    """→ (interval h, last settled rate %, source). Order: the DIST_WL feature builder's full funding history (ta_wl_features.funding_frame,
    the same source as fund_last / fund_hourly) → the funding-study cache / a fresh fundingRate fetch → current fundingInfo."""
    global INFO
    if not fetch:
        if pair not in _FF:
            import ta_wl_features as TA
            _FF[pair] = TA.funding_frame(pair)
        fr = _FF[pair]
        if fr is not None and len(fr) > 2:
            t = fr.t.values.astype("int64"); rt = fr.rate.values.astype(float)
            j = int(np.searchsorted(t, t_ms, "right"))
            if j >= 2:
                h = (t[j - 1] - t[j - 2]) / 3.6e6
                if min(abs(h - c) for c in (1, 2, 4, 8)) < 0.05:
                    return int(round(h)), rt[j - 1] * 100, "history"
    f = os.path.join(CACHE, f"rates_{pair}.csv")
    Rt = None
    if fetch:
        Rt = fetch_rates(pair, t_ms - 3 * 86_400_000, t_ms + 9 * 3_600_000)
    elif os.path.exists(f):
        Rt = pd.read_csv(f)
    if Rt is not None and len(Rt):
        t = Rt.t.values.astype("int64"); rt = Rt.rate.values.astype(float)
        j = int(np.searchsorted(t, t_ms, "right"))
        last = rt[j - 1] * 100 if j >= 1 else np.nan
        if j >= 2 and (t[j - 1] - t[j - 2]) <= 8.5 * 3.6e6:
            return round((t[j - 1] - t[j - 2]) / 3.6e6), last, "spacing"
        if 1 <= j < len(t) and (t[j] - t[j - 1]) <= 8.5 * 3.6e6:
            return round((t[j] - t[j - 1]) / 3.6e6), last, "around"
    if INFO is None:
        INFO = info_map()
    return INFO.get(pair, 8), np.nan, "current"


# ---------- rules ----------
def base(iv):
    return 0.01 * np.asarray(iv, float) / 8


def r0(f, iv):
    return np.asarray(f, float) >= 0.005 - EPS


def r1(f, iv):
    return np.asarray(f, float) - base(iv) >= -EPS


RULES = [("R0 fixed ≥ +0.005 %", r0), ("R1 = R2 (funding − interval base ≥ 0)", r1)]


def boot(net, grp, B=3000, seed=7):
    rng = np.random.default_rng(seed); ug = np.unique(grp); idx = {g: np.flatnonzero(grp == g) for g in ug}
    ms = np.array([net[np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])].mean() for _ in range(B)])
    return np.percentile(ms, 2.5), np.percentile(ms, 97.5), float(np.mean(ms < 0))


def cohort_line(C):
    if not len(C):
        return "0"
    return f"{len(C)} · {(C.net > 0).mean()*100:.0f} % · {C.net.mean():+.2f} · Σ {C.net.sum():+.1f}"


def bar(C, win_col):
    if len(C) < 2:
        return "n/a", {}
    lo, hi, pneg = boot(C.net.values, C[win_col].values)
    lo_d, hi_d, pneg_d = boot(C.net.values, C.day.values)
    loss = C[C.net < 0]
    tw = (loss.groupby(win_col).net.sum() / loss.net.sum()).max() * 100 if len(loss) else 0
    tp = (loss.groupby("pair").net.sum() / loss.net.sum()).max() * 100 if len(loss) else 0
    wr = (C.net > 0).mean() * 100
    ok = dict(WR=wr < BE_WR, conf=hi < 0, windows=C[win_col].nunique() >= 8, conc=tw < 50, N=len(C) >= 15)
    s = (f"WR {wr:.0f} % {'✓' if ok['WR'] else '✗'} · 95 % CI episode [{lo:+.2f}, {hi:+.2f}] {'✓' if ok['conf'] else '✗'} (day [{lo_d:+.2f}, "
         f"{hi_d:+.2f}], P(<0) {pneg_d:.2f}) · episodes {C[win_col].nunique()} / days {C.day.nunique()} {'✓' if ok['windows'] else '✗'} · "
         f"top episode {tw:.0f} % / top pair {tp:.0f} % of loss {'✓' if ok['conc'] else '✗'} · N {len(C)} {'✓' if ok['N'] else '✗'} → "
         f"{'PASS' if all(ok.values()) else 'FAIL'}")
    return s, ok


def episodes(days_series):
    zd = sorted(set(days_series))
    epi, k = {}, 0
    for i, d in enumerate(zd):
        if i and (d - zd[i - 1]) > 3:
            k += 1
        epi[d] = k
    return epi


def before_after(A, mask, label):
    b = DD.path(A.net, A.day); a = DD.path(A.net[~mask], A.day[~mask]) if (~mask).any() else (np.nan,) * 3
    if (~mask).any():   # keep the same calendar span
        sub = A[~mask]
        r = pd.Series(sub.net.values * X / 100).groupby(sub.day.values).sum().reindex(range(int(A.day.min()), int(A.day.max()) + 1), fill_value=0.0)
        eq = np.cumprod(1 + r.values)
        a = ((eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100, r.min() * 100)
    return f"{label}: DCR {b[0]:+.3f} → {a[0]:+.3f} %/day · max DD {b[1]:.1f} → {a[1]:.1f} % · worst day {b[2]:.1f} → {a[2]:.1f} %", b, a


# ---------- backtest ----------
def backtest():
    t = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False)
    K = t[t.rsi1h >= 74.07].sort_values("entry_ms").reset_index(drop=True).copy()
    K["net"] = K.net_LIVE
    dd = DD.btc_dd()
    K["dd30"] = pd.to_datetime(K.entry_ms, unit="ms").dt.floor("D").map(dd)
    K["zone"] = (K.dd30 <= -20).fillna(False)
    iv = [interval_at(p, int(e)) for p, e in zip(K.pair, K.entry_ms)]
    K["iv"] = [x[0] for x in iv]; K["last_chk"] = [x[1] for x in iv]; K["iv_src"] = [x[2] for x in iv]
    K["f"] = K.fund_last
    return K, dd


def main():
    os.makedirs(OUT + "_data", exist_ok=True)
    K, dd = backtest()
    Z = K[K.zone].copy()
    ep = episodes(Z.day); Z["ep"] = Z.day.map(ep)
    P(f"# DIST_CRASH_FUNDING interval normalisation — {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}")
    P(f"backtest kept {len(K)} · crash zone {len(Z)} fills · {Z.ep.nunique()} episodes · {Z.day.nunique()} days")
    chk = Z.last_chk.notna()
    P(f"interval source (zone): {Z.iv_src.value_counts().to_dict()} · interval mix {Z.iv.value_counts().to_dict()} · cached last-settled == fund_last on "
      f"{(np.abs(Z.last_chk[chk] - Z.f[chk]) < 1e-6).mean()*100:.0f} % of {chk.sum()}")
    P(f"interval mix (all kept): {K.iv.value_counts().to_dict()} · fund_hourly flag (≤4 h) vs iv≤4: agree {((K.fund_hourly > 0) == (K.iv <= 4)).mean()*100:.0f} %")
    P(f"zone funding by interval (count at exactly base / below / above): " + " · ".join(
        f"{h} h: {int((np.abs(g.f - 0.01*h/8) < 1e-6).sum())} / {int((g.f < 0.01*h/8 - 1e-6).sum())} / {int((g.f > 0.01*h/8 + 1e-6).sum())}"
        for h, g in Z.groupby("iv")))
    masks = {n: fn(Z.f.values, Z.iv.values) for n, fn in RULES}
    full = {n: pd.Series(False, index=K.index) for n, _ in RULES}
    for n in masks:
        full[n].loc[Z.index] = masks[n]
    P("\n## Backtest, crash zone — blocked / kept (N · WR · avg % · Σ)")
    rows = []
    for n, _ in RULES:
        m = masks[n]; Bk, Kp = Z[m], Z[~m]
        s, ok = bar(Bk, "ep")
        P(f"**{n}** blocked {cohort_line(Bk)} | kept {cohort_line(Kp)}")
        P(f"   bar: {s}")
        P(f"   DESIGN blocked {cohort_line(Bk[Bk.entry_ms < HOL])} · HOLDOUT blocked {cohort_line(Bk[Bk.entry_ms >= HOL])} | "
          f"HOLDOUT kept {cohort_line(Kp[Kp.entry_ms >= HOL])}")
        loo = [Bk.net[Bk.ep != e].mean() for e in Bk.ep.unique()]
        P(f"   LOO (drop each episode): blocked mean {min(loo):+.2f} … {max(loo):+.2f}")
        for lab, A, M in (("full", K, full[n].values), ("DESIGN", K[K.entry_ms < HOL], full[n].values[K.entry_ms < HOL]),
                          ("HOLDOUT", K[K.entry_ms >= HOL], full[n].values[K.entry_ms >= HOL])):
            txt, b, a = before_after(A.reset_index(drop=True), np.asarray(M), f"   sleeve {lab}")
            P(txt); rows.append(dict(rule=n, part=lab, dcr_before=b[0], dcr_after=a[0], dd_before=b[1], dd_after=a[1], worst_before=b[2], worst_after=a[2]))
    pd.DataFrame(rows).to_csv(OUT + "_data/backtest_before_after.csv", index=False)
    ch_un = masks[RULES[0][0]] & ~masks[RULES[1][0]]       # R0 blocks, R1 keeps
    ch_new = ~masks[RULES[0][0]] & masks[RULES[1][0]]      # R1 blocks, R0 keeps
    P(f"\n## Changed bucket (backtest zone): R1 un-blocks {cohort_line(Z[ch_un])} (by interval {Z[ch_un].iv.value_counts().to_dict()}) · "
      f"R1 newly blocks {cohort_line(Z[ch_new])} (by interval {Z[ch_new].iv.value_counts().to_dict()}) · total changed {int(ch_un.sum() + ch_new.sum())}")
    P(f"   all kept (incl. outside zone) that would change bucket if the zone were ignored: {int((r0(K.f, K.iv) != r1(K.f, K.iv)).sum())}")
    # family-wise null
    rng = np.random.default_rng(20261210)
    obs = min(Z.net.values[m].mean() for m in masks.values())
    nb = []
    for _ in range(2000):
        y = rng.permutation(Z.net.values)
        nb.append(min(y[m].mean() for m in masks.values()))
    pnull = float(np.mean(np.array(nb) <= obs))
    P(f"\n## Null (zone, 2,000 shuffles, min over R0 / R1): observed {obs:+.2f} · shuffled median {np.median(nb):+.2f} · 5th pct "
      f"{np.percentile(nb, 5):+.2f} → family-wise p {pnull:.3f}")
    Z.to_csv(OUT + "_data/backtest_zone.csv", index=False)

    # ---------- real ----------
    P("\n## Real decisions (B27 + B28 fills as traded · post-arm BLOCKED rows priced Exit B, 0 slip · post-B28 fills); SHELL apart")
    s = pd.read_csv(os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "today_stack.csv"))
    s = s[s.s == "DISTRIBUTION_SHORT"].copy()
    o = pd.read_csv(EXPORT, low_memory=False)
    o = o[(o.entry_strategy == "DISTRIBUTION_SHORT") & (o.status == "CLOSED")].copy()
    o["op"] = pd.to_datetime(o.opened_at.str[:19])
    s["op_t"] = pd.to_datetime(s.op.str[:19])
    fills = []
    for r in s.itertuples():
        m = o[(o.pair == r.pair) & (o.op == r.op_t.floor("s"))]
        fills.append(dict(pair=r.pair, t=r.op_t, net=r.net, f=float(m.entry_funding_rate.iloc[0]) * 100 if len(m) else np.nan, src="fill B27/B28"))
    post = o[(o.op > s.op_t.max()) & (o.pair != "SHELLUSDT")]
    for r in post.itertuples():
        fills.append(dict(pair=r.pair, t=r.op, net=r.pnl_percentage, f=r.entry_funding_rate * 100, src="fill post-B28"))
    shell = o[o.pair == "SHELLUSDT"]
    # blocked journal rows with funding
    import scout_dist_crash_funding_651 as SC
    import scout_distribution_586 as DS
    paths = sorted({p for pat in DS.DEC_PATTERNS for p in DS._EG.glob_exports(pat)}, key=os.path.getmtime)
    fr = []
    for f in paths:
        try:
            x = pd.read_csv(f, low_memory=False, usecols=lambda c: c in DS.JCOLS or c == "dist_funding_rate")
            fr.append(x[x.e.astype(str) == "DISTRIBUTION"])
        except Exception:
            continue
    J = pd.concat(fr, ignore_index=True).drop_duplicates(["pair", "dist_signal_at"], keep="last")
    jb = SC.one_per_coin(J)
    floor = int(pd.Timestamp("2026-11-27 12:00").value // 10**6)
    cache = json.load(open(SC.CACHE)) if os.path.exists(SC.CACHE) else {}
    for r in jb[jb.dist_block.astype(str) == SC.BLOCK].itertuples():
        t_ = pd.Timestamp(str(r.dist_signal_at)[:19])
        key = f"{r.pair}|{int(t_.value // 10**6)}|{float(r.dist_tp_pct)}|{float(r.dist_sl_pct)}|0.0"
        if key in cache and int(t_.value // 10**6) >= floor:
            fills.append(dict(pair=r.pair, t=t_, net=float(cache[key][0]), f=float(r.dist_funding_rate) * 100, src="blocked post-arm (priced)"))
    F = pd.DataFrame(fills).sort_values("t").reset_index(drop=True)
    ivs = [interval_at(p, int(t.value // 10**6), fetch=True) for p, t in zip(F.pair, F.t)]
    F["iv"] = [x[0] for x in ivs]; F["iv_src"] = [x[2] for x in ivs]
    F["day"] = (F.t.dt.floor("D") - pd.Timestamp("1970-01-01")).dt.days
    F["dd30"] = F.t.dt.floor("D").map(dd)
    F["zone"] = F.dd30 <= -20
    P(f"real decisions {len(F)} ({F.src.value_counts().to_dict()}) · in zone {int(F.zone.sum())} · BTC dd30 range {F.dd30.min():.1f} … "
      f"{F.dd30.max():.1f} % · interval {F.iv.value_counts().to_dict()} (source {F.iv_src.value_counts().to_dict()}) · funding read on {F.f.notna().sum()}")
    FZ = F[F.zone & F.f.notna()]
    for n, fn in RULES:
        m = fn(FZ.f.values, FZ.iv.values)
        P(f"**{n}** blocked {cohort_line(FZ[m])} | kept {cohort_line(FZ[~m])}")
        full_m = np.zeros(len(F), bool); full_m[FZ.index.values] = m
        P(before_after(F, full_m, "   real one size")[0])
    cu = r0(FZ.f, FZ.iv) & ~r1(FZ.f, FZ.iv); cn = ~r0(FZ.f, FZ.iv) & r1(FZ.f, FZ.iv)
    P(f"changed bucket (real): R1 un-blocks {cohort_line(FZ[cu])} · R1 newly blocks {cohort_line(FZ[cn])}")
    P(f"real funding vs base: " + " · ".join(f"{p} {iv}h {f:+.4f}% ({'≥' if f >= 0.01*iv/8 - EPS else '<'} base {0.01*iv/8:.5f})"
                                              for p, iv, f in zip(FZ.pair, FZ.iv, FZ.f)))
    F.to_csv(OUT + "_data/real.csv", index=False)
    # SHELL
    if len(shell):
        r = shell.iloc[0]; t_ = pd.Timestamp(r.opened_at[:19]); iv, _, src = interval_at("SHELLUSDT", int(t_.value // 10**6), fetch=True)
        f = r.entry_funding_rate * 100
        P(f"\n## SHELL (trigger, not evidence): funding {f:+.4f} % · interval {iv} h ({src}) · base {0.01*iv/8:.4f} % · premium part {f - 0.01*iv/8:+.4f} % · "
          f"per-8 h {f*8/iv:+.4f} % · BTC dd30 {dd.get(t_.floor('D'), np.nan):.1f} % → R0 {'BLOCK' if r0(f, iv) else 'keep'} · R1/R2 "
          f"{'BLOCK' if r1(f, iv) else 'keep'} · booked {r.pnl_percentage:+.2f} %")
    open(OUT + "_console.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
