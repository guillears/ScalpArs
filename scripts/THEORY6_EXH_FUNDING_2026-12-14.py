#!/usr/bin/env python3
"""THEORY6 Addendum 5 — ⑮ EXH entry on EXTREME negative COIN funding, run EXACTLY as pre-registered in
reports/THEORY6_ADDENDUM5_EXH_EXTREME_FUNDING_2026-12-14_PREREG.md with the common rules of reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md §1.
Research only — no bot / config change.

Variable F = the coin's LAST SETTLED funding rate strictly before the EXH signal time (fapi fundingRate history, per settlement, whatever the
interval). Zones (frozen): F ≤ −0.10 % (main, decides) · F ≤ −0.25 % (sensitivity). Reported only: F8 = F × 8 ÷ interval hours at the same cuts,
plus the dose table. One hypothesis → two-sided 95 % day-block CI (4,000 resamples, seed 14).

Cohorts: ① CURRENT BATCH = every closed EXH fill 11-18 → the latest export (exports_archive/scalpars_orders_paper_2026-12-14_16-58-15.csv),
today's stack per reports/B30_TODAY_STACK_2026-12-14_data/today_stack.csv (blk = blocked today; fills after that file = traded on today's
stack, as booked) — IN-SAMPLE; MIRA 12-14 #161 / #165 = the motivating fills, shown, never deciding. Signal = opened_at floored to 15 min.
③ BACKTEST = the 1,672 kept EXH fills (reports/THEORY6_ADD1_2026-12-14_data/bt_exh.csv.gz, ref = w7 = today's TP-7 exit, te = signal,
x0 = exit) with ep / blk from reports/BATCH28_REVIEW_2026-12-09_data/exh_crowded_2d.pkl — DECIDES.
Funding: local cache reports/STATE_EXIT_2026-11-21_data/fund/<PAIR>.csv (data.binance.vision monthly + fapi); any fill whose last settlement
is missing or stale in the cache (gap > interval + 10 min) is filled from fapi /fapi/v1/fundingRate (own 500 req / 5 min limit respected),
cached in this study's data folder. Helpers copied from scripts/THEORY6_EXH_ENTRY3_2026-12-14.py (not edited).
Usage: venv/bin/python -I scripts/THEORY6_EXH_FUNDING_2026-12-14.py
"""
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
TAG = "THEORY6_EXH_FUNDING_2026-12-14"
OUT = os.path.join(R, "reports", TAG + "_data"); os.makedirs(OUT, exist_ok=True)
FC = os.path.join(OUT, "fund_api"); os.makedirs(FC, exist_ok=True)
FUND = os.path.join(R, "reports", "STATE_EXIT_2026-11-21_data", "fund")
EXPORT = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-14_16-58-15.csv")
STACK = os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv")
A1 = os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data")
KP = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl")
MIN, M15, H1, DAY = 60_000, 900_000, 3_600_000, 86_400_000
X = 0.609375                     # one size = invest 0.5 × 0.24375 × lev 5 (today_stack X)
NB, SEED, CONF = 4000, 14, 95.0
B0, B1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-14")
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); LINES.append(s)


# ------------------------------------------------------------------ Binance public fapi fundingRate (own limit 500 / 5 min → ≤ 1.5 / s)
_N = {"calls": 0, "t0": time.time()}


def _get(url):
    _N["calls"] += 1
    if _N["calls"] % 400 == 0:                       # stay well under 500 / 5 min
        time.sleep(max(0, 300 - (time.time() - _N["t0"]))); _N["t0"] = time.time()
    time.sleep(0.7)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=20) as r:
            w = int(r.headers.get("X-MBX-USED-WEIGHT-1M") or 0)
            if w > 1000:
                time.sleep(61 - time.time() % 60)
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        if e.code in (418, 429, 403):
            raise SystemExit(f"Binance HTTP {e.code} — stopped")
        return None


def api_funding(sym, t0, t1):
    """settlements in [t0, t1] from fapi (cached per pair × window)."""
    f = os.path.join(FC, f"{sym}_{t0}_{t1}.json")
    if os.path.exists(f):
        with open(f) as fh:
            return json.load(fh)
    x = _get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&startTime={t0}&endTime={t1}&limit=1000")
    rows = [[int(r["fundingTime"]), float(r["fundingRate"])] for r in (x or [])]
    if x is not None:
        with open(f, "w") as fh:
            json.dump(rows, fh)
    return rows


_FCACHE = {}


def cache_funding(p):
    if p in _FCACHE:
        return _FCACHE[p]
    f = os.path.join(FUND, p + ".csv")
    if not os.path.exists(f):
        _FCACHE[p] = (np.array([], "int64"), np.array([])); return _FCACHE[p]
    x = pd.read_csv(f).dropna(subset=["rate"])
    x = x[x.t > 0].drop_duplicates("t").sort_values("t")
    _FCACHE[p] = (x.t.values.astype("int64"), x.rate.values.astype(float))
    return _FCACHE[p]


def _ivl_h(dt_ms):
    h = dt_ms / H1
    return min((1, 2, 4, 8), key=lambda c: abs(c - h))


def last_settled(t, r, sig):
    """F = last settlement strictly before sig (rate in %), its interval hours (from the previous settlement), the gap to sig (h). None if
    the series has no settlement within interval + 10 min before sig (cache hole / not listed)."""
    i = np.searchsorted(t, sig, side="left") - 1          # t[i] < sig strictly
    if i < 1:
        return None
    ivl = _ivl_h(t[i] - t[i - 1])
    gap = sig - t[i]
    if gap > ivl * H1 + 10 * MIN:
        return None
    return r[i] * 100, ivl, gap / H1


def score(pairs, sigs, src_tag):
    """F, interval, gap, source per fill: local cache first, fapi for fills the cache cannot score."""
    F, I, G, S = [], [], [], []
    for p, sg in zip(pairs, sigs):
        sg = int(sg); t, r = cache_funding(p)
        z = last_settled(t, r, sg); src = "cache"
        if z is None:
            rows = api_funding(p, sg - 3 * DAY, sg - 1)
            if rows:
                a = np.array(rows, float); a = a[np.argsort(a[:, 0])]
                z = last_settled(a[:, 0].astype("int64"), a[:, 1], sg); src = "fapi"
        if z is None:
            F.append(np.nan); I.append(np.nan); G.append(np.nan); S.append("none")
        else:
            F.append(z[0]); I.append(z[1]); G.append(z[2]); S.append(src)
    return np.array(F), np.array(I), np.array(G), np.array(S)


# ------------------------------------------------------------------ cohorts
def real_fills():
    a = pd.read_csv(EXPORT, low_memory=False)
    a["o"] = pd.to_datetime(a.opened_at); a["c"] = pd.to_datetime(a.closed_at, format="mixed")
    e = a[(a.entry_strategy == "EXHAUSTION_SHORT")].copy()
    n_open = int((e.status != "CLOSED").sum()); e = e[e.status == "CLOSED"].copy()
    S = pd.read_csv(STACK); S = S[S.s == "EXHAUSTION_SHORT"]
    inS = {(r.pair, str(r.o)[:16]) for r in S.itertuples()}
    blk = {(r.pair, str(r.o)[:16]) for r in S.itertuples() if str(r.blk) not in ("", "nan")}
    key = [(p, str(o)[:16]) for p, o in zip(e.pair, e.o)]
    e["kept"] = [k not in blk for k in key]
    e["in_stack_file"] = [k in inS for k in key]
    e["sig"] = [int((o.floor("15min") - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)) for o in e.o]
    e["F"], e["ivl"], e["gap"], e["fsrc"] = score(e.pair, e.sig, "real")
    e["F8"] = e.F * 8 / e.ivl
    e["stamp"] = pd.to_numeric(e.entry_funding_rate, errors="coerce") * 100
    e["net"] = e.pnl_percentage; e["xday"] = e.c.dt.normalize(); e["eday"] = e.o.dt.normalize()
    e["ep"] = e.pair + ":" + e.o.dt.strftime("%Y-%m-%d")
    e["insample_mira"] = (e.pair == "MIRAUSDT") & (e.o.dt.strftime("%Y-%m-%d") == "2026-12-14")
    return e, n_open, S.o.max()


def bt_fills():
    fp = os.path.join(OUT, "bt_exh_funding.csv.gz")
    if os.path.exists(fp):
        return pd.read_csv(fp)
    B = pd.read_csv(os.path.join(A1, "bt_exh.csv.gz"))
    Kp = pd.read_pickle(KP); Kp = Kp[~(Kp.btc_fund < 0)].drop_duplicates(["pair", "entry_ms"])
    B = B.merge(Kp[["pair", "entry_ms", "ep", "blk"]], left_on=["pair", "te"], right_on=["pair", "entry_ms"], how="left")
    B["F"], B["ivl"], B["gap"], B["fsrc"] = score(B.pair, B.te, "bt")
    B["F8"] = B.F * 8 / B.ivl
    B.to_csv(fp, index=False)
    return B


# ------------------------------------------------------------------ maths (copied from THEORY6_EXH_ENTRY3, CONF = 95 two-sided)
def daily(net, day, d0, d1):
    days = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize(), freq="D")
    s = pd.Series(np.asarray(net, float) * X / 100).groupby(pd.to_datetime(np.asarray(day)).normalize()).sum()
    return s.reindex(days, fill_value=0.0)


def path(net, day, d0, d1):
    r = daily(net, day, d0, d1); eq = np.cumprod(1 + r.values)
    return dict(tot=float(np.sum(net)), dcr=(eq[-1] ** (1 / len(r)) - 1) * 100,
                dd=float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100), wd=float(r.min() * 100))


def boot_mean(v, day, conf=CONF):
    v = np.asarray(v, float); u, inv = np.unique(np.asarray(day), return_inverse=True)
    if len(u) < 2:
        return np.nan, np.nan
    s, n = np.bincount(inv, v), np.bincount(inv); rng = np.random.default_rng(SEED); m = []
    for _ in range(NB):
        k = rng.integers(0, len(u), len(u)); m.append(s[k].sum() / n[k].sum())
    a = (100 - conf) / 2
    return tuple(np.percentile(m, [a, 100 - a]))


def boot_diff(v, z, day, conf=CONF):
    v = np.asarray(v, float); z = np.asarray(z, bool); u, inv = np.unique(np.asarray(day), return_inverse=True)
    sz, nz = np.bincount(inv, v * z, len(u)), np.bincount(inv, z.astype(float), len(u))
    sr, nr = np.bincount(inv, v * ~z, len(u)), np.bincount(inv, (~z).astype(float), len(u))
    rng = np.random.default_rng(SEED); m = []
    for _ in range(NB):
        k = rng.integers(0, len(u), len(u))
        if nz[k].sum() and nr[k].sum():
            m.append(sz[k].sum() / nz[k].sum() - sr[k].sum() / nr[k].sum())
    a = (100 - conf) / 2
    return tuple(np.percentile(m, [a, 100 - a])) if len(m) > 50 else (np.nan, np.nan)


def be_wr(v):
    v = np.asarray(v, float); w, l = v[v > 0], v[v <= 0]
    return abs(l.mean()) / (w.mean() + abs(l.mean())) * 100 if len(w) and len(l) else np.nan


def s3(q):
    return f"{len(q)} · {(q.net > 0).mean() * 100:.0f}% · {q.net.mean():+.2f}" if len(q) else "0"


def conc(q):
    L = q[q.net < 0]
    if not len(L):
        return 0.0, 0.0
    tl = -L.net.sum()
    return float((-L.groupby("eday").net.sum()).max() / tl * 100), float((-L.groupby("pair").net.sum()).max() / tl * 100)


def judge(g, z, bew, d0, d1, decide):
    z = np.asarray(z, bool); zq, rq = g[z], g[~z]
    lo, hi = boot_mean(zq.net, zq.eday) if len(zq) else (np.nan, np.nan)
    dlo, dhi = boot_diff(g.net, z, g.eday) if len(zq) and len(rq) else (np.nan, np.nan)
    cd, cp = conc(zq)
    b, a = path(g.net, g.xday, d0, d1), path(rq.net, rq.xday, d0, d1)
    rec = dict(N=len(zq), zone=s3(zq), rest=s3(rq), days=zq.eday.nunique(), eps=zq.ep.nunique(), ci=(lo, hi), dci=(dlo, dhi),
               cday=cd, cpair=cp, before=b, after=a, zavg=zq.net.mean() if len(zq) else np.nan, ravg=rq.net.mean() if len(rq) else np.nan,
               zwr=(zq.net > 0).mean() * 100 if len(zq) else np.nan)
    if decide:
        dz = [g[(g.dh == h) & z].net.mean() if ((g.dh == h) & z).any() else np.nan for h in ("DESIGN", "HOLDOUT")]
        rec["dh"] = dz
        hh = []
        for h, gg in g.groupby("hl"):
            zz = gg[z[g.hl.values == h]]
            if len(zz) >= 10:
                hh.append((h, zz.net.mean() < gg[~z[g.hl.values == h]].net.mean()))
        rec["hh"] = hh
        legs = {"① WR < BE": rec["zwr"] < bew, "② avg < 0 @95 %": hi < 0, "③ ≥ 8 days · no day/pair ≥ 50 %": rec["days"] >= 8 and cd < 50 and cp < 50,
                "④ N ≥ 15": len(zq) >= 15, "DESIGN & HOLDOUT avg < 0": all(x == x for x in dz) and all(x < 0 for x in dz),
                "worse ≥ 2/3 half-years (≥ 10 zone)": len(hh) > 0 and sum(x for _, x in hh) >= np.ceil(2 / 3 * len(hh))}
        rec["legs"] = legs; rec["pass"] = all(legs.values())
    return rec


def row(name, r):
    b, a = r["before"], r["after"]
    f = lambda v: "n/a" if v != v else f"{v:+.2f}"
    return (f"| {name} | {r['zone']} | {r['rest']} | {r['days']} | {r['eps']} | [{f(r['ci'][0])}, {f(r['ci'][1])}] | [{f(r['dci'][0])}, {f(r['dci'][1])}] | "
            f"{b['tot']:+.1f} → {a['tot']:+.1f} | {b['dcr']:+.3f} → {a['dcr']:+.3f} | {b['dd']:.1f} → {a['dd']:.1f} | {b['wd']:.1f} → {a['wd']:.1f} |")


HDR = ("| zone (blocked) | zone N · WR · avg % | rest N · WR · avg % | days | episodes | zone avg 95 % CI | zone − rest 95 % CI | total % before → after | "
       "DCR %/day before → after | max DD % | worst day % |\n|---|---|---|---|---|---|---|---|---|---|---|")
DOSE = [("> 0", lambda f: f > 0), ("0 … −0.03", lambda f: (f <= 0) & (f > -0.03)), ("−0.03 … −0.10", lambda f: (f <= -0.03) & (f > -0.10)),
        ("−0.10 … −0.25", lambda f: (f <= -0.10) & (f > -0.25)), ("≤ −0.25", lambda f: f <= -0.25)]


def dose(g, col):
    say(f"| {col} bucket (%) | N · WR · avg % | days | episodes | 95 % CI of avg | total % |\n|---|---|---|---|---|---|")
    for k, fn in DOSE:
        q = g[fn(g[col]).fillna(False).values]
        lo, hi = boot_mean(q.net, q.eday) if len(q) > 1 else (np.nan, np.nan)
        ci = f"[{lo:+.2f}, {hi:+.2f}]" if lo == lo else "n/a"
        say(f"| {k} | {s3(q)} | {q.eday.nunique()} | {q.ep.nunique()} | {ci} | {q.net.sum():+.1f} |")
    q = g[g[col].isna()]
    if len(q):
        say(f"| unscored | {s3(q)} | {q.eday.nunique()} | {q.ep.nunique()} | — | {q.net.sum():+.1f} |")


def main():
    # ================= ① batch
    e, n_open, smax = real_fills()
    g = e[e.kept].copy()
    say("## ① CURRENT BATCH — real EXH fills on today's stack (IN-SAMPLE)\n")
    n_after = int((~e.in_stack_file).sum())
    say(f"Export {os.path.basename(EXPORT)}: {len(e)} closed EXH fills 11-18 → 12-14 ({n_open} open). Today's stack: {len(g)} kept "
        f"({int((~e.kept).sum())} blocked today per B30 today_stack, last row {smax}; {n_after} later fill(s) not in that file = traded on today's stack, as booked). "
        f"Booked %, exit-day DCR 11-18 → 12-14 at X = {X}. Episodes = pair × UTC day.\n")
    cov = g.F.notna()
    say(f"Coverage: F scored on {int(cov.sum())} / {len(g)} kept fills ({cov.mean() * 100:.0f} %; source "
        f"{', '.join(f'{k} {v}' for k, v in g.fsrc.value_counts().items())}); settlement interval "
        f"{', '.join(f'{int(k)} h: {v}' for k, v in g.ivl.value_counts().sort_index().items())}; median gap last settlement → signal {g.gap.median():.1f} h.")
    st = g.stamp.notna() & cov
    if st.any():
        agree = ((g.F[st] <= -0.10) == (g.stamp[st] <= -0.10)).mean() * 100
        say(f"F vs the entry_funding_rate stamp (premiumIndex ESTIMATE at entry), {int(st.sum())} fills with both: median F {g.F[st].median():+.4f} % vs stamp "
            f"{g.stamp[st].median():+.4f} % · Spearman {g.F[st].rank().corr(g.stamp[st].rank()):.2f} · zone ≤ −0.10 % by F {int((g.F[st] <= -0.10).sum())} / by stamp "
            f"{int((g.stamp[st] <= -0.10).sum())} · same zone side {agree:.0f} %. F decides.\n")
    bew_b = be_wr(g.net)
    say(f"Batch kept: {s3(g)} · breakeven WR {bew_b:.0f}% · F min {g.F.min():+.3f} % · stamp min {g.stamp.min():+.3f} %\n")
    say(HDR)
    Zb = {"⑮ F ≤ −0.10 % (main)": g.F <= -0.10, "⑮s F ≤ −0.25 % (sens.)": g.F <= -0.25,
          "F8 ≤ −0.10 % (per-8 h, reported)": g.F8 <= -0.10, "F8 ≤ −0.25 % (per-8 h, reported)": g.F8 <= -0.25,
          "stamp ≤ −0.10 % (estimate, shown)": g.stamp <= -0.10}
    for k, z in Zb.items():
        say(row(k, judge(g, z.fillna(False).values, bew_b, B0, B1, False)))
    say("\nBatch dose (F, kept fills):\n"); dose(g, "F")
    m = e[e.insample_mira]
    say("\nMIRA 12-14 (IN-SAMPLE, motivating, never deciding): " + "; ".join(
        f"#{r.id} {r.o:%H:%M} F {r.F:+.3f} % ({'' if r.ivl != r.ivl else int(r.ivl)} h) · stamp {r.stamp:+.3f} % · kept {bool(r.kept)} → {r.net:+.2f} %" for r in m.itertuples()))
    gx = g[~g.insample_mira]
    say(f"Batch without the MIRA 12-14 pair: zone ≤ −0.10 % {s3(gx[(gx.F <= -0.10).values])} vs rest {s3(gx[~(gx.F <= -0.10).values])}.")
    e.drop(columns=["o", "c"]).to_csv(os.path.join(OUT, "batch_exh_funding.csv"), index=False)

    # ================= ③ backtest
    B = bt_fills()
    B["net"] = B.ref; B["xday"] = pd.to_datetime(B.x0, unit="ms").dt.normalize(); B["eday"] = pd.to_datetime(B.te, unit="ms").dt.normalize()
    B["dh"] = np.where(pd.to_datetime(B.te, unit="ms") < "2025-07-01", "DESIGN", "HOLDOUT")
    d0, d1 = B.eday.min(), B.xday.max()
    bew = be_wr(B.net)
    say("\n## ③ BACKTEST — the 1,672 kept EXH fills, today's exit (w7) — DECIDES\n")
    cv = B.F.notna()
    say(f"Kept {s3(B)} · {B.eday.nunique()} days · {B.ep.nunique()} episodes · breakeven WR {bew:.1f}% · calendar {d0:%Y-%m-%d} → {d1:%Y-%m-%d}. "
        f"Coverage: F scored on {int(cv.sum())} / {len(B)} ({cv.mean() * 100:.1f} %; source {', '.join(f'{k} {v}' for k, v in B.fsrc.value_counts().items())}); "
        f"interval {', '.join(f'{int(k)} h: {v}' for k, v in B.ivl.value_counts().sort_index().items())}. Unscored fills count as REST "
        f"(listed in the dose table). F quantiles: 1 % {B.F.quantile(.01):+.3f} · 5 % {B.F.quantile(.05):+.3f} · median {B.F.median():+.4f} %.\n")
    Z = {"⑮ F ≤ −0.10 % (main)": B.F <= -0.10}
    S = {"⑮s F ≤ −0.25 % (sens.)": B.F <= -0.25, "F8 ≤ −0.10 % (per-8 h)": B.F8 <= -0.10, "F8 ≤ −0.25 % (per-8 h)": B.F8 <= -0.25}
    say(HDR)
    R_ = {}
    for k, z in Z.items():
        R_[k] = judge(B, z.fillna(False).values, bew, d0, d1, True); say(row(k, R_[k]))
    say("\n### Sensitivity and the per-8 h normalised version (reported, not decisive)\n"); say(HDR)
    RS = {}
    for k, z in S.items():
        RS[k] = judge(B, z.fillna(False).values, bew, d0, d1, True); say(row(k, RS[k]))
    say("\n### DESIGN / HOLDOUT and half-years (zone N · WR · avg vs rest avg)\n")
    hs = sorted(B.hl.unique())
    say("| zone | " + " | ".join(["DESIGN", "HOLDOUT"] + hs) + " |\n|" + "---|" * (3 + len(hs)))
    for k, z in {**Z, **S}.items():
        z = z.fillna(False).values; cells = []
        for col, keys in (("dh", ["DESIGN", "HOLDOUT"]), ("hl", hs)):
            for h in keys:
                mm = (B[col] == h).values
                cells.append(f"{s3(B[mm & z])} vs {B[mm & ~z].net.mean():+.2f}")
        say(f"| {k} | " + " | ".join(cells) + " |")
    say("\n### Expectancy-bar legs on the BLOCKED cohort (1×, backtest)\n")
    legs = list(next(iter(R_.values()))["legs"])
    say("| zone | " + " | ".join(legs) + " | PASS |\n|" + "---|" * (len(legs) + 2))
    for k, r in {**R_, **RS}.items():
        say(f"| {k}{'' if k in R_ else ' (not decisive)'} | " + " | ".join(("✓" if v else "✗") for v in r["legs"].values()) + f" | {'✓' if r['pass'] else '✗'} |")
    for k, r in {**R_, **RS}.items():
        say(f"- {k}: zone WR {r['zwr']:.0f}% vs BE {bew:.0f}% · zone avg CI [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] · days {r['days']} · top day {r['cday']:.0f}% / pair {r['cpair']:.0f}% of the zone gross loss · "
            f"DESIGN / HOLDOUT avg {r['dh'][0]:+.2f} / {r['dh'][1]:+.2f} · half-years ≥ 10 zone fills worse: {', '.join(f'{h} {'✓' if x else '✗'}' for h, x in r['hh']) or 'none'}")
    say("\n### Dose table — F (last settled, per settlement)\n"); dose(B, "F")
    say("\n### Dose table — F8 (per-8 h normalised, reported)\n"); dose(B, "F8")
    nz = B[B.F <= -0.10]
    say(f"\nZone ≤ −0.10 % composition: {nz.pair.nunique()} pairs · interval {', '.join(f'{int(k)} h: {v}' for k, v in nz.ivl.value_counts().sort_index().items())} · "
        f"exits {', '.join(f'{k} {v}' for k, v in nz.why0.value_counts().items())} (rest: {', '.join(f'{k} {v}' for k, v in B[~(B.F <= -0.10).fillna(False)].why0.value_counts().items())})")
    B.to_csv(os.path.join(OUT, "bt_exh_zones.csv.gz"), index=False)
    json.dump({k: dict(pass_=bool(r["pass"]), legs={a: bool(b) for a, b in r["legs"].items()}, N=r["N"], zavg=r["zavg"], ravg=r["ravg"],
                       ci=list(map(float, r["ci"])), dci=list(map(float, r["dci"])), before=r["before"], after=r["after"]) for k, r in {**R_, **RS}.items()},
              open(os.path.join(OUT, "verdict.json"), "w"), indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "log_report.txt"), "w") as fh:
        fh.write("\n".join(LINES))


if __name__ == "__main__":
    main()
