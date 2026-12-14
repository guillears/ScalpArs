#!/usr/bin/env python3
"""THEORY6 Addendum 4 — ⑫ LATE SIGNAL · ⑬ MOVE ALREADY TAKEN · ⑭ STOP INSIDE THE NOISE (EXHAUSTION_SHORT entry), run EXACTLY as
pre-registered in reports/THEORY6_ADDENDUM4_EXH_LATE_TAKEN_WILD_2026-12-14_PREREG.md with the common rules of
reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md §1. Research only — no bot / config change. Futures prices only.

Zones (frozen): ⑫ signal 15m bar return ≤ −15 % OR entry ≤ −25 % under the 24 h high (sens. −10 % / −20 %) · ⑬ EXH signal ≤ 60 min after a
DIST or EXH TAKE PROFIT on the same pair (sens. 120 min) · ⑭ stop % ÷ 15m ATR % < 0.75 (sens. < 1.0). Bonferroni 3 → two-sided 98.33 % day-block CI.

Cohorts: ① CURRENT BATCH = real EXH fills 11-18 → latest export (exports_archive/scalpars_orders_paper_2026-12-14_16-09-59.csv), today's stack per
reports/B30_TODAY_STACK_2026-12-14_data/today_stack.csv (blk = blocked today; fills after that file = traded on today's stack) — IN-SAMPLE.
③ BACKTEST = the 1,672 kept EXH fills (reports/THEORY6_ADD1_2026-12-14_data/bt_exh.csv.gz, ref = w7 = today's TP-7 exit, x0 = exit time) with
sl / atrp / ep / blk from reports/BATCH28_REVIEW_2026-12-09_data/exh_crowded_2d.pkl; DIST TP times from bt_dist.csv.gz (why0 == TP, x0).
Signal bar = the 15m bar closing at the entry (backtest: te; real: opened_at floored to 15 min); 24 h high = max high of the closed bars in
[signal − 24 h, signal) (backtest: local futures 1m = the 288 5m bars; real: fapi 5m, cached in the data folder).
Usage: venv/bin/python -I scripts/THEORY6_EXH_ENTRY3_2026-12-14.py
"""
import importlib.util
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
TAG = "THEORY6_EXH_ENTRY3_2026-12-14"
OUT = os.path.join(R, "reports", TAG + "_data"); os.makedirs(OUT, exist_ok=True)
KC = os.path.join(OUT, "k5m"); os.makedirs(KC, exist_ok=True)
EXPORT = os.path.join(R, "exports_archive", "scalpars_orders_paper_2026-12-14_16-09-59.csv")
STACK = os.path.join(R, "reports", "B30_TODAY_STACK_2026-12-14_data", "today_stack.csv")
A1 = os.path.join(R, "reports", "THEORY6_ADD1_2026-12-14_data")
KP = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data", "exh_crowded_2d.pkl")
MIN, M5, M15, H1, DAY = 60_000, 300_000, 900_000, 3_600_000, 86_400_000
X = 0.609375                     # one size = invest 0.5 × 0.24375 × lev 5 (today_stack X)
NB, SEED, CONF = 4000, 14, 98.33
B0, B1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-14")
NOW = int(time.time() * 1000)
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); LINES.append(s)


# ------------------------------------------------------------------ Binance public fapi (≤ 1,000 used weight / min, header read)
_W = {"used": 0}


def _get(url):
    if _W["used"] >= 1000:
        time.sleep(61 - time.time() % 60); _W["used"] = 0
    time.sleep(0.15)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=20) as r:
            _W["used"] = int(r.headers.get("X-MBX-USED-WEIGHT-1M") or _W["used"])
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        if e.code in (418, 429, 403):
            raise SystemExit(f"Binance HTTP {e.code} — stopped")
        return None


def k5m_before(sym, sig):
    """the 288 closed 5m futures bars with open in [sig − 24 h, sig): array [t, o, h, l, c]."""
    f = os.path.join(KC, f"{sym}_{sig}.json")
    if os.path.exists(f):
        with open(f) as fh:
            rows = json.load(fh)
    else:
        rows = _get(f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval=5m&startTime={sig - DAY}&endTime={sig - 1}&limit=300") or []
        rows = [[int(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4])] for x in rows if int(x[0]) + M5 <= sig]
        if rows:
            with open(f, "w") as fh:
                json.dump(rows, fh)
    a = np.array(rows, float).reshape(-1, 5)
    return a[(a[:, 0] >= sig - DAY) & (a[:, 0] < sig)]


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


# ------------------------------------------------------------------ features
def bt_features():
    fp = os.path.join(OUT, "bt_exh_features.csv.gz")
    if os.path.exists(fp):
        return pd.read_csv(fp)
    C = _load("sec", "STATE_EXIT_2026-11-21_common.py")
    B = pd.read_csv(os.path.join(A1, "bt_exh.csv.gz"))
    Kp = pd.read_pickle(KP); Kp = Kp[~(Kp.btc_fund < 0)].drop_duplicates(["pair", "entry_ms"])
    B = B.merge(Kp[["pair", "entry_ms", "sl", "atrp", "ep", "blk"]], left_on=["pair", "te"], right_on=["pair", "entry_ms"], how="left")
    bar, hi24, n1m = [], [], []
    for r in B.itertuples():
        a = C.k1m(r.pair, int(r.te) - DAY, int(r.te))
        if a is None or not len(a["t"]):
            bar.append(np.nan); hi24.append(np.nan); n1m.append(0); continue
        t = a["t"]; m15 = t >= r.te - M15
        bar.append((a["c"][m15][-1] / a["o"][m15][0] - 1) * 100 if m15.sum() >= 12 else np.nan)
        hi24.append(float(a["h"].max()) if len(t) >= 1200 else np.nan); n1m.append(len(t))
    B["bar_ret"], B["hi24"], B["n1m"] = bar, hi24, n1m
    B["off_hi"] = (B.E / B.hi24 - 1) * 100
    B.to_csv(fp, index=False)
    return B


def real_fills():
    a = pd.read_csv(EXPORT, low_memory=False)
    a["o"] = pd.to_datetime(a.opened_at); a["c"] = pd.to_datetime(a.closed_at, format="mixed")
    tps = a[a.entry_strategy.isin(["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT"]) & (a.status == "CLOSED") & a.close_reason.eq("FRENZY_TP")]
    e = a[(a.entry_strategy == "EXHAUSTION_SHORT")].copy()
    n_open = int((e.status != "CLOSED").sum()); e = e[e.status == "CLOSED"].copy()
    S = pd.read_csv(STACK); S = S[S.s == "EXHAUSTION_SHORT"]
    blk = {(r.pair, str(r.o)[:16]) for r in S.itertuples() if str(r.blk) not in ("", "nan")}
    e["kept"] = [(p, str(o)[:16]) not in blk for p, o in zip(e.pair, e.o)]
    e["sig"] = [int((o.floor("15min") - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)) for o in e.o]
    bar, hi = [], []
    for r in e.itertuples():
        k = k5m_before(r.pair, r.sig)
        s15 = k[k[:, 0] >= r.sig - M15]
        bar.append((s15[-1, 4] / s15[0, 1] - 1) * 100 if len(s15) == 3 else np.nan)
        hi.append(float(k[:, 2].max()) if len(k) >= 240 else np.nan)
    e["bar_ret"], e["hi24"] = bar, hi
    e["off_hi"] = (e.entry_price / e.hi24 - 1) * 100
    e["ratio"] = e.entry_exh_sl_pct / e.entry_exh_atr_pct
    tpt = tps[["pair", "c", "entry_strategy"]]
    for w in (60, 120):
        z, src = [], []
        for r in e.itertuples():
            sg = pd.Timestamp(r.sig, unit="ms")
            q = tpt[(tpt.pair == r.pair) & (tpt.c <= sg) & (tpt.c >= sg - pd.Timedelta(minutes=w))]
            z.append(len(q) > 0); src.append(",".join(sorted(set(q.entry_strategy.str[:4]))))
        e[f"tp{w}"], e[f"tp{w}_src"] = z, src
    e["net"] = e.pnl_percentage; e["xday"] = e.c.dt.normalize(); e["eday"] = e.o.dt.normalize()
    e["ep"] = e.pair + ":" + e.o.dt.strftime("%Y-%m-%d")
    e["insample_mira"] = (e.pair == "MIRAUSDT") & (e.o.dt.strftime("%Y-%m-%d") == "2026-12-14")
    return e, n_open, len(tps)


def bt_taken(B):
    D = pd.read_csv(os.path.join(A1, "bt_dist.csv.gz"))
    T = pd.concat([D[D.why0 == "TP"][["pair", "x0"]].assign(s="DIST"), B[B.why0 == "TP"][["pair", "x0"]].assign(s="EXH")])
    T = T.sort_values("x0"); by = {p: g for p, g in T.groupby("pair")}
    for w in (60, 120):
        z, src = [], []
        for r in B.itertuples():
            g = by.get(r.pair)
            if g is None:
                z.append(False); src.append(""); continue
            q = g[(g.x0 <= r.te) & (g.x0 >= r.te - w * MIN)]
            z.append(len(q) > 0); src.append(",".join(sorted(set(q.s))))
        B[f"tp{w}"], B[f"tp{w}_src"] = z, src
    return B, (D.why0 == "TP").sum(), len(D)


# ------------------------------------------------------------------ maths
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
    """largest single day / pair share of the cohort's gross loss (Σ losing fills)."""
    L = q[q.net < 0]
    if not len(L):
        return 0.0, 0.0
    tl = -L.net.sum()
    return float((-L.groupby("eday").net.sum()).max() / tl * 100), float((-L.groupby("pair").net.sum()).max() / tl * 100)


def judge(g, z, bew, d0, d1, decide):
    """zone vs rest + expectancy-bar legs + before → after (block the zone)."""
    z = np.asarray(z, bool); zq, rq = g[z], g[~z]
    lo, hi = boot_mean(zq.net, zq.eday) if len(zq) else (np.nan, np.nan)
    dlo, dhi = boot_diff(g.net, z, g.eday) if len(zq) and len(rq) else (np.nan, np.nan)
    cd, cp = conc(zq)
    b, a = path(g.net, g.xday, d0, d1), path(rq.net, rq.xday, d0, d1)
    rec = dict(N=len(zq), zone=s3(zq), rest=s3(rq), days=zq.eday.nunique(), eps=zq.ep.nunique(), ci=(lo, hi), dci=(dlo, dhi),
               cday=cd, cpair=cp, before=b, after=a, zavg=zq.net.mean() if len(zq) else np.nan, ravg=rq.net.mean() if len(rq) else np.nan,
               zwr=(zq.net > 0).mean() * 100 if len(zq) else np.nan)
    if decide:
        dz = [g[(g.dh == h) & z].net.mean() for h in ("DESIGN", "HOLDOUT")]
        rec["dh"] = dz
        hh = []
        for h, gg in g.groupby("hl"):
            zz = gg[z[g.hl.values == h]]
            if len(zz) >= 10:
                hh.append((h, zz.net.mean() < gg[~z[g.hl.values == h]].net.mean()))
        rec["hh"] = hh
        legs = {"① WR < BE": rec["zwr"] < bew, "② avg < 0 @98.33 %": hi < 0, "③ ≥ 8 days · no day/pair ≥ 50 %": rec["days"] >= 8 and cd < 50 and cp < 50,
                "④ N ≥ 15": len(zq) >= 15, "DESIGN & HOLDOUT avg < 0": all(x < 0 for x in dz if x == x) and all(x == x for x in dz),
                "worse ≥ 2/3 half-years (≥ 10 zone)": len(hh) > 0 and sum(x for _, x in hh) >= np.ceil(2 / 3 * len(hh))}
        rec["legs"] = legs; rec["pass"] = all(legs.values())
    return rec


def row(name, r):
    b, a = r["before"], r["after"]
    return (f"| {name} | {r['zone']} | {r['rest']} | {r['days']} | {r['eps']} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | [{r['dci'][0]:+.2f}, {r['dci'][1]:+.2f}] | "
            f"{b['tot']:+.1f} → {a['tot']:+.1f} | {b['dcr']:+.3f} → {a['dcr']:+.3f} | {b['dd']:.1f} → {a['dd']:.1f} | {b['wd']:.1f} → {a['wd']:.1f} |")


HDR = ("| zone | zone N · WR · avg | rest N · WR · avg | days | episodes | zone avg 98.33 % CI | zone − rest 98.33 % CI | total % before → after | "
       "DCR %/day before → after | max DD % | worst day % |\n|---|---|---|---|---|---|---|---|---|---|---|")


def main():
    # ---------------- batch
    e, n_open, n_tp = real_fills()
    g = e[e.kept].copy()
    say(f"## ① CURRENT BATCH — real EXH fills on today's stack (IN-SAMPLE)\n")
    say(f"Export {os.path.basename(EXPORT)}: {len(e)} closed EXH fills 11-18 → 12-14 ({n_open} open in the export; the MIRA 12-14 16:15 EXH "
        f"opened after this export and is NOT in it — excluded). Today's stack: {len(g)} kept ({int((~e.kept).sum())} blocked today, B30 today_stack). "
        f"Real DIST/EXH TP closes used for ⑬: {n_tp}. 24 h high scored on {int(g.hi24.notna().sum())} / {len(g)}, signal bar on {int(g.bar_ret.notna().sum())} / {len(g)}. "
        f"Booked %, exit-day DCR 11-18 → 12-14 at X = {X}. Episodes = pair × UTC day (proxy).\n")
    Zb = {"⑫ LATE (bar ≤ −15 % OR ≤ −25 % under 24 h high)": (g.bar_ret <= -15) | (g.off_hi <= -25),
          "⑫s bar ≤ −10 % OR ≤ −20 % (sens.)": (g.bar_ret <= -10) | (g.off_hi <= -20),
          "⑬ TAKEN (DIST/EXH TP ≤ 60 min before)": g.tp60, "⑬s 120 min (sens.)": g.tp120,
          "⑭ NOISE (stop ÷ ATR < 0.75)": g.ratio < 0.75, "⑭s < 1.0 (sens.)": g.ratio < 1.0}
    Zb["UNION ⑫ ∪ ⑬ ∪ ⑭"] = Zb["⑫ LATE (bar ≤ −15 % OR ≤ −25 % under 24 h high)"] | Zb["⑬ TAKEN (DIST/EXH TP ≤ 60 min before)"] | Zb["⑭ NOISE (stop ÷ ATR < 0.75)"]
    say(f"Batch kept: {s3(g)} · breakeven WR {be_wr(g.net):.0f}%\n"); say(HDR)
    for k, z in Zb.items():
        say(row(k, judge(g, z.fillna(False).values, be_wr(g.net), B0, B1, False)))
    m = g[g.insample_mira]
    say(f"\nMIRA 12-14 (IN-SAMPLE, shown, never deciding): " + "; ".join(
        f"{r.o:%H:%M} bar {r.bar_ret:+.1f}% · {r.off_hi:+.1f}% vs 24 h high · TP≤60 {bool(r.tp60)} · stop/ATR {r.ratio:.2f} → {r.net:+.2f}" for r in m.itertuples()))
    say(f"Batch zone fills by the prereg cut: ⑫ {int(Zb[list(Zb)[0]].sum())} · ⑬ {int(g.tp60.sum())} · ⑭ {int((g.ratio < 0.75).sum())}; "
        f"bar_ret min {g.bar_ret.min():+.1f}% · off_hi min {g.off_hi.min():+.1f}% · stop/ATR min {g.ratio.min():.2f}")
    e.drop(columns=["o", "c"]).to_csv(os.path.join(OUT, "batch_exh_fills.csv"), index=False)

    # ---------------- backtest
    B = bt_features()
    B, ndtp, nd = bt_taken(B)
    B["net"] = B.ref; B["xday"] = pd.to_datetime(B.x0, unit="ms").dt.normalize(); B["eday"] = pd.to_datetime(B.te, unit="ms").dt.normalize()
    B["dh"] = np.where(pd.to_datetime(B.te, unit="ms") < "2025-07-01", "DESIGN", "HOLDOUT")
    B["ratio"] = B.sl / B.atrp
    d0, d1 = B.eday.min(), B.xday.max()
    bew = be_wr(B.net)
    say(f"\n## ③ BACKTEST — the 1,672 kept EXH fills, today's exit (w7) — DECIDES\n")
    say(f"Kept {s3(B)} · {B.eday.nunique()} days · {B.ep.nunique()} episodes · breakeven WR {bew:.1f}% · calendar {d0:%Y-%m-%d} → {d1:%Y-%m-%d}. "
        f"Coverage: signal bar scored {int(B.bar_ret.notna().sum())} / {len(B)}, 24 h high {int(B.hi24.notna().sum())} / {len(B)}, stop/ATR {int(B.ratio.notna().sum())} / {len(B)}; "
        f"⑬ TP sources: DIST {ndtp} TPs of {nd} kept + EXH {int((B.why0 == 'TP').sum())} TPs. Unscored fills count as REST (n/a when 0).\n")
    Z = {"⑫ LATE": (B.bar_ret <= -15) | (B.off_hi <= -25), "⑬ TAKEN 60 min": B.tp60, "⑭ NOISE < 0.75": B.ratio < 0.75}
    S = {"⑫s bar ≤ −10 % OR ≤ −20 %": (B.bar_ret <= -10) | (B.off_hi <= -20), "⑫ leg bar ≤ −15 % only": B.bar_ret <= -15,
         "⑫ leg ≤ −25 % under high only": B.off_hi <= -25, "⑬s 120 min": B.tp120,
         "⑬ via DIST TP only (60)": B.tp60 & B.tp60_src.str.contains("DIST"), "⑬ via EXH TP only (60)": B.tp60 & B.tp60_src.str.contains("EXH"),
         "⑭s < 1.0": B.ratio < 1.0}
    U = Z["⑫ LATE"] | Z["⑬ TAKEN 60 min"] | Z["⑭ NOISE < 0.75"]
    say(HDR)
    R_ = {}
    for k, z in Z.items():
        R_[k] = judge(B, z.fillna(False).values, bew, d0, d1, True); say(row(k, R_[k]))
    say(row("UNION ⑫ ∪ ⑬ ∪ ⑭ (counted once)", judge(B, U.fillna(False).values, bew, d0, d1, False)))
    nz = (Z["⑫ LATE"].astype(int) + Z["⑬ TAKEN 60 min"].astype(int) + Z["⑭ NOISE < 0.75"].astype(int))
    say(f"\nOverlap: fills in ≥ 2 zones {int((nz >= 2).sum())} · ⑫∩⑬ {int((Z['⑫ LATE'] & Z['⑬ TAKEN 60 min']).sum())} · ⑫∩⑭ {int((Z['⑫ LATE'] & Z['⑭ NOISE < 0.75']).sum())} · ⑬∩⑭ {int((Z['⑬ TAKEN 60 min'] & Z['⑭ NOISE < 0.75']).sum())}")
    say("\n### Sensitivities (reported, not decisive)\n"); say(HDR)
    for k, z in S.items():
        say(row(k, judge(B, z.fillna(False).values, bew, d0, d1, False)))
    say("\n### DESIGN / HOLDOUT and half-years (zone vs rest, N · WR · avg)\n")
    hs = sorted(B.hl.unique())
    say("| zone | " + " | ".join(["DESIGN", "HOLDOUT"] + hs) + " |\n|" + "---|" * (3 + len(hs)))
    for k, z in Z.items():
        z = z.fillna(False).values; cells = []
        for col, keys in (("dh", ["DESIGN", "HOLDOUT"]), ("hl", hs)):
            for h in keys:
                mm = (B[col] == h).values
                cells.append(f"{s3(B[mm & z])} vs {B[mm & ~z].net.mean():+.2f}")
        say(f"| {k} | " + " | ".join(cells) + " |")
    say("\n### Expectancy-bar legs on the BLOCKED cohort (1×, backtest)\n")
    legs = list(next(iter(R_.values()))["legs"])
    say("| zone | " + " | ".join(legs) + " | PASS |\n|" + "---|" * (len(legs) + 2))
    for k, r in R_.items():
        say(f"| {k} | " + " | ".join(("✓" if v else "✗") for v in r["legs"].values()) + f" | {'✓' if r['pass'] else '✗'} |")
    for k, r in R_.items():
        say(f"- {k}: zone WR {r['zwr']:.0f}% vs BE {bew:.0f}% · zone avg CI [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] · days {r['days']} · top day {r['cday']:.0f}% / pair {r['cpair']:.0f}% of the zone gross loss · "
            f"DESIGN / HOLDOUT avg {r['dh'][0]:+.2f} / {r['dh'][1]:+.2f} · half-years ≥ 10 zone fills worse: {', '.join(f'{h} {'✓' if x else '✗'}' for h, x in r['hh']) or 'none'}")
    B.to_csv(os.path.join(OUT, "bt_exh_zones.csv.gz"), index=False)
    json.dump({k: dict(pass_=bool(r["pass"]), legs={a: bool(b) for a, b in r["legs"].items()}, N=r["N"], zavg=r["zavg"], ravg=r["ravg"],
                       ci=list(map(float, r["ci"])), dci=list(map(float, r["dci"]))) for k, r in R_.items()},
              open(os.path.join(OUT, "verdict.json"), "w"), indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "log_report.txt"), "w") as fh:
        fh.write("\n".join(LINES))


if __name__ == "__main__":
    main()
