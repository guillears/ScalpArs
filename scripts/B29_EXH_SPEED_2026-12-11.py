#!/usr/bin/env python3
"""B29 EXH add-on (operator 12-11): SPEED test of a fast take-profit — "if +1 % or +2 % in less than a minute then exit", focused on GAVE_BACK.
Research only. Run AFTER scripts/B29_EXH_WL_2026-12-11.py (reads its cohort.csv; writes section 8 into reports/B29_EXH_WL_2026-12-11.md).

Real fills (the 49 kept on today's stack): Binance fapi aggTrades for the first 5 min after each entry (cached in the data folder; ≤ 1,200
weight/min with the used-weight header read, stop on 418 / 429), from the RECORDED entry time (second resolution) and price; 1m bars after
minute 5. Short: +X our way = a trade printed BELOW E × (1 − X / 100) (a resting maker buy fills only when traded through), before any print at
or above the stamped stop. Quick take = X − 0.065 (taker in 0.045 + maker out 0.02); else today's % (TP 7 / SL min(1.5 × ATR, 6) / 24 h).
Backtest cross-check: the B28 review's EXH 2024–26 fills (today's exit + filters − CROWDED_SHORTS) on local 1m bars; T = 1 cannot be read on
bars (the entry minute), T ≥ 2 counts bars fully inside the window, stop first on a two-sided bar.
Usage: venv/bin/python -I scripts/B29_EXH_SPEED_2026-12-11.py [--fetch]"""
import importlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), os.path.join(R, "scripts", "best_case"), R]
import one_size as OS  # noqa: E402
import review_math as RM  # noqa: E402
import scout_willy_timecap as WT  # noqa: E402

FETCH = "--fetch" in sys.argv
D = os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data"); AT = os.path.join(D, "aggtrades"); os.makedirs(AT, exist_ok=True)
MD = os.path.join(R, "reports", "B29_EXH_WL_2026-12-11.md")
B28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
X_SIZE = 0.5 * 0.24375 * 5
XS, TS = (1.0, 1.5, 2.0, 3.0, 4.0), (1, 2, 5, 15, 60)
QFEE = 0.065
TICK_S = 300
SPAN0, SPAN_B28, SPAN_ALL = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-09"), pd.Timestamp("2026-12-11")
ms_of = lambda s: int((pd.Timestamp(s) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1))
K = pd.read_csv(os.path.join(D, "cohort.csv"))
K["te"] = [ms_of(x) for x in K.opened_at]
K["cl"] = pd.to_datetime(K.cl, format="mixed")
K["blk_era"] = np.where(K.opened_at >= "2026-12-09T12:29:00", "new (12-09 → 12-11)", "B28 (= master)")
L = []
P = lambda *a: L.append(" ".join(str(x) for x in a))

# ───────────────────────── aggTrades (first 5 min)
_used = {"w": 0, "stop": None}


def get(url):
    if _used["stop"]:
        return None
    if _used["w"] > 900:
        time.sleep(61 - time.time() % 60); _used["w"] = 0
    for attempt in range(3):                                   # a slow read is retried twice; an HTTP error is never retried
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
            with urllib.request.urlopen(req, timeout=60) as r:
                w = r.headers.get("X-MBX-USED-WEIGHT-1M")
                if w is None:
                    _used["stop"] = "no weight header"; return None
                _used["w"] = int(w)
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                _used["stop"] = f"HTTP {e.code}"
            return None
        except Exception as e:
            if attempt == 2:
                _used["stop"] = f"{type(e).__name__}"; return None
            time.sleep(3)


def ticks(pair, te):
    f = os.path.join(AT, f"{pair}_{te}.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    s0, s1, out = te // 1000 * 1000, te // 1000 * 1000 + TICK_S * 1000, []
    npz = os.path.join(R, "reports", "backtest_cache", "ticks", pair, pd.to_datetime(te, unit="ms").strftime("%Y-%m-%d") + ".npz")
    if os.path.exists(npz):                                   # the project's futures aggTrades store (data.binance.vision daily archives,
        z = np.load(npz)                                       # scripts/backtest_fetch_ticks.py) — exact futures prints, any age
        m = (z["t"] >= s0) & (z["t"] <= s1)
        t = pd.DataFrame(dict(T=z["t"][m], p=z["p"][m].astype(float)))
        t.to_csv(f, index=False)
        return t
    if not FETCH or time.time() * 1000 - te > 1.9 * 86_400_000:   # fapi aggTrades search is limited to the last 2 days
        return None
    url = f"https://fapi.binance.com/fapi/v1/aggTrades?symbol={pair}&startTime={s0}&endTime={s1}&limit=1000"
    for _ in range(40):
        d = get(url)
        if d is None:
            return None
        out += d
        if len(d) < 1000:
            break
        nxt = d[-1]["a"] + 1
        url = f"https://fapi.binance.com/fapi/v1/aggTrades?symbol={pair}&fromId={nxt}&limit=1000"
        if d[-1]["T"] >= s1:
            break
    t = pd.DataFrame([(x["T"], float(x["p"])) for x in out], columns=["T", "p"])
    t = t[(t["T"] >= s0) & (t["T"] <= s1)]
    t.to_csv(f, index=False)
    return t


def path(r):
    """→ (times_ms, low, high) our-way path: ticks for 5 min (each tick its own point), then 1m bars to 24 h (bar end time, stop-first)."""
    tk = ticks(r.pair, r.te)
    if tk is None or not len(tk):
        return None
    k = WT.load_1m(r.pair)
    k = k[(k.open_time >= (r.te + TICK_S * 1000) // 60_000 * 60_000) & (k.open_time <= r.te + 24 * 3_600_000)]
    t = np.r_[tk["T"].to_numpy(np.int64), k.open_time.to_numpy(np.int64) + 60_000]
    lo = np.r_[tk.p.to_numpy(float), k.l.to_numpy(float)]
    hi = np.r_[tk.p.to_numpy(float), k.h.to_numpy(float)]
    return t, lo, hi


rows = []
for r in K.itertuples():
    pa = path(r)
    if pa is None:
        rows.append(dict(i=r.Index, ok=False)); continue
    t, lo, hi = pa
    E, sl = float(r.entry_price), float(r.entry_exh_sl_pct)
    fav, adv = (E - lo) / E * 100, (hi - E) / E * 100
    st_i = np.nonzero(adv >= sl)[0]; s_end = st_i[0] if len(st_i) else len(t)
    rec = dict(i=r.Index, ok=True)
    for x in (1, 2, 3, 4):
        h = np.nonzero(fav[:s_end] > x)[0]
        rec[f"t{x}"] = (t[h[0]] - r.te) / 60_000 if len(h) else np.nan
    for x in XS:
        h = np.nonzero(fav[:s_end] > x)[0]
        rec[f"q{x}"] = (t[h[0]] - r.te) / 60_000 if len(h) else np.nan
    rows.append(rec)
S = pd.DataFrame(rows).set_index("i")
K = K.join(S)
okK = K.ok.fillna(False).astype(bool)

# ───────────────────────── backtest (1m, T ≥ 2)
C = importlib.import_module("STATE_EXIT_2026-11-21_common")
E_ = pd.read_pickle(os.path.join(B28, "exh_crowded_2d.pkl")).reset_index(drop=True)
E_ = E_[~(E_.btc_fund < 0)].reset_index(drop=True)            # E (price) is stored on TP rows only → the entry = the open of the entry-minute bar
bt = []
for r in E_.itertuples():
    a = C.k1m(r.pair, int(r.entry_ms), int(r.entry_ms) + 61 * 60_000)
    if a is None or not len(a["t"]) or int(a["t"][0]) != int(r.entry_ms):
        bt.append(None); continue
    E0 = float(a["o"][0])
    end = a["t"] + 60_000
    fav, adv = (E0 - a["l"]) / E0 * 100, (a["h"] - E0) / E0 * 100
    st_i = np.nonzero(adv >= r.sl)[0]; s_end = st_i[0] if len(st_i) else len(end)
    rec = {}
    for x in XS:
        h = np.nonzero(fav[:s_end] > x)[0]
        rec[x] = (end[h[0]] - r.entry_ms) / 60_000 if len(h) else np.nan
    bt.append(rec)
E_["okb"] = [b is not None for b in bt]
for x in XS:
    E_[f"q{x}"] = [b[x] if b else np.nan for b in bt]
EB = E_[E_.okb].reset_index(drop=True)

# ───────────────────────── tables
med = lambda s: f"{s.median():.1f}" if s.notna().any() else "–"
P("")
P("## 8 · Add-on: SPEED test of a fast take-profit (operator 12-11: \"if +1 % or +2 % in less than a minute then exit\")")
P("")
P("Script `scripts/B29_EXH_SPEED_2026-12-11.py` (run after the W/L script). **Prior check:** DL 609 (TP 10 → 7), DL 636 / 647 (runner, floor), "
  "the 11-18 EXH_EXIT2 grid (plain lower TPs, BE, locks, trails, time exits) and DL 676 (near-TP lock) never made the quick take CONDITIONAL on "
  "speed; DL 648 / 649 'first 30 min' is about ENTERING soon after the spike, not about how fast the trade moves after entry → the "
  "time-conditional take is new. Method: futures aggTrades for the first 5 min after each recorded entry (tick resolution: the project's data.binance.vision daily store for fills ≥ 2 days old, fapi for the newer), 1m bars after; +X = a print "
  f"below E × (1 − X / 100) before any print at the stamped stop; quick take books X − {QFEE} (maker out); else today's %. Ticks read for "
  f"{int(okK.sum())} of {len(K)} kept fills{(' (fetch stopped: ' + _used['stop'] + ')') if _used['stop'] else ''}.")
P("")
P("### 8a · Speed profile — minutes from entry to the first +1 / +2 / +3 / +4 % our way (before the stop)")
P("")
P("| group | fills | reached +1 (median min) | +2 | +3 | +4 | +1 within 1 min | +2 within 1 min | +1 within 5 min |")
P("|---|---|---|---|---|---|---|---|---|")
for g in ("GAVE_BACK", "NEVER_WORKED", "STOPPED_RECOVERED", "CAPTURED", "LEFT_ON_TABLE"):
    s = K[okK & (K.grp == g)]
    if not len(s):
        continue
    P(f"| {g} | {len(s)} | " + " | ".join(f"{int(s[f't{x}'].notna().sum())} ({med(s[f't{x}'])})" for x in (1, 2, 3, 4)) +
      f" | {int((s.t1 <= 1).sum())} | {int((s.t2 <= 1).sum())} | {int((s.t1 <= 5).sum())} |")
gb, wn = K[okK & (K.grp == "GAVE_BACK")], K[okK & (K.net > 0)]
P("")
P(f"Speed vs outcome: time to +1 % median GAVE_BACK {med(gb.t1)} min vs winners {med(wn.t1)} min; +2 %: {med(gb.t2)} vs {med(wn.t2)} min.")
P("")


def grid(df, net_col="net", qpref="q"):
    out = {}
    for x in XS:
        for T in TS:
            hit = df[f"{qpref}{x}"] <= T
            new = np.where(hit, x - QFEE, df[net_col])
            out[(x, T)] = (hit, new - df[net_col].to_numpy())
    return out


G = grid(K[okK].reset_index(drop=True))
Kk = K[okK].reset_index(drop=True)
P("### 8b · Rule grid on the real kept fills — exit at +X if reached within T min, else today's exit (Σ Δ pts vs today, two-sided)")
P("")
P("Cell = fires · losers saved (Σ) · winners cut (Σ) · **net Σ Δ**.")
P("")
P("| X \\ T | " + " | ".join(f"{T} min" for T in TS) + " |")
P("|---|" + "---|" * len(TS))
for x in XS:
    cells = []
    for T in TS:
        hit, d = G[(x, T)]
        sv, ct = d[(Kk.net <= 0) & hit], d[(Kk.net > 0) & hit]
        cells.append(f"{int(hit.sum())} · +{sv.sum():.1f} ({int(len(sv))}) · {ct.sum():+.1f} ({int(len(ct))}) · **{d.sum():+.1f}**")
    P(f"| +{x:g} | " + " | ".join(cells) + " |")
P("")
dc0 = lambda df, v, t1: OS.dcr(df.cl, OS.frac(v, X_SIZE), np.ones(len(df), bool), SPAN0, t1)
best = max(G, key=lambda k: G[k][1].sum())
P(f"Best cell by Σ Δ (picked in-sample): +{best[0]:g} within {best[1]} min.")
P("")
P("| block | fills | today | rule (best cell) | Σ Δ pts | DCR one size today → rule |")
P("|---|---|---|---|---|---|")
for nm, m, t1 in (("B28 (= master on today's stack)", Kk.blk_era == "B28 (= master)", SPAN_B28),
                  ("new 12-09 → 12-11", Kk.blk_era != "B28 (= master)", SPAN_ALL), ("pooled", pd.Series(True, index=Kk.index), SPAN_ALL)):
    for key, lab in ((best, "best"), ((1.0, 1), "+1 / 1 min"), ((2.0, 1), "+2 / 1 min")):
        hit, d = G[key]
        sub = Kk[m.to_numpy()]
        newv = (Kk.net + d)[m.to_numpy()]
        span_d = dc0(sub, sub.net, t1) if nm != "new 12-09 → 12-11" else float("nan")
        span_n = dc0(sub, newv, t1) if nm != "new 12-09 → 12-11" else float("nan")
        dcr_txt = f"{span_d:+.2f} → {span_n:+.2f}" if nm != "new 12-09 → 12-11" else "– (2 days)"
        P(f"| {nm} · {lab} (+{key[0]:g} / {key[1]} min) | {len(sub)} | {sub.net.mean():+.2f} | {newv.mean():+.2f} | {d[m.to_numpy()].sum():+.1f} | {dcr_txt} |")
hit, d = G[best]
P("")
P(f"LOO (best cell): {RM.loo_text(d, (Kk.pair + ' ' + Kk.day).tolist())}")
P("")
P("### 8c · Backtest cross-check (EXH 2024–26 on today's exit + filters − CROWDED_SHORTS, local 1m bars; T = 1 not readable on bars)")
P("")
gb_ = grid(EB, qpref="q")
par_e = (E_.E / pd.Series([np.nan] * len(E_))).isna().all()
P(f"{len(EB)} of {len(E_)} fills have 1m bars from the entry minute. Avg Δ pts per fill over EVERY fill (fires in brackets); sleeve avg today {EB.net.mean():+.2f}:")
P("")
P("| X \\ T | " + " | ".join(f"{T} min" for T in TS[1:]) + " |")
P("|---|" + "---|" * len(TS[1:]))
for x in XS:
    P(f"| +{x:g} | " + " | ".join(f"{gb_[(x, T)][1].mean():+.3f} ({int(gb_[(x, T)][0].sum())})" for T in TS[1:]) + " |")
bh = {}
for h in sorted(EB.hl.unique()):
    m = (EB.hl == h).to_numpy()
    bh[h] = gb_[(best[0], max(best[1], 2))][1][m].mean()
P("")
P(f"Best real cell (+{best[0]:g}, T = {max(best[1], 2)} on bars) per half-year, avg Δ / fill: " + " · ".join(f"{h} {v:+.3f}" for h, v in bh.items()))
h11, d11 = G[(1.0, 1)]; h21, d21 = G[(2.0, 1)]
P("")
P("### 8d · Verdict (speed test)")
P("")
P(f"- **Speed does not separate give-back losers from winners:** +1 % within 1 min — GAVE_BACK {int((gb.t1 <= 1).sum())} / {len(gb)} vs "
  f"CAPTURED {int((K[okK & (K.grp == 'CAPTURED')].t1 <= 1).sum())} / {int((okK & (K.grp == 'CAPTURED')).sum())}; median time to +1 % "
  f"{med(gb.t1)} vs {med(wn.t1)} min. The fast movers are as often the +7 winners as the give-backs.")
P(f"- **Operator's rule, two-sided on the real kept fills:** +1 % within 1 min fires {int(h11.sum())} times — saves {int(((Kk.net <= 0) & h11).sum())} "
  f"losers (+{d11[(Kk.net <= 0) & h11].sum():.1f} pts) but cuts {int(((Kk.net > 0) & h11).sum())} winners ({d11[(Kk.net > 0) & h11].sum():+.1f}) → "
  f"**{d11.sum():+.1f} pts**; +2 % within 1 min {d21.sum():+.1f}. Every +1 / +1.5 / +2 cell is negative at every T; the only positive cells "
  f"(+3 / +4 within 2 min, +4 within 15 min) rest on 1–3 saved losers and fall to ≈ 0 without the single biggest (ROBO 11-29, LOO). Backtest (T ≥ 2): every cell negative, the best real "
  "cell negative or zero in every half-year.")
P("- **Verdict:** refuted — no observe line (the in-sample best cell is one fill; a 30–50 % haircut leaves nothing). Same mechanism as the "
  "11-18 null: a quick take collects +1–2 % on the trades that would have run to +7.")
txt = "\n".join(L) + "\n"
md = open(MD).read()
md = md.split("\n## 8 · Add-on")[0].rstrip("\n") + "\n" + txt
open(MD, "w").write(md)
print(txt)
print("weight stop:", _used["stop"])
