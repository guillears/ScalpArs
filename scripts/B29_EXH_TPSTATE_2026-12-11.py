#!/usr/bin/env python3
"""B29 EXH add-on 2 (operator 12-11, on the era split): "what if here the TP should be lower?" — TP 3 / 4 / 5 / 6 / 7 (today) with today's stop,
① per era (hindsight: A 11-18 → 12-02, B 12-03 → 12-11) and ② CONDITIONAL on a market state known at entry, three states fixed BEFORE reading
the result: (a) BTC ≥ 20 % below its 30-day high (services.distribution.btc_dd30, last closed 1d) · (b) the B28 crash state
(crash_multi_state.pkl, last closed hour; the live entry_mkt_crash stamp for fills after the pickle) · (c) BTC last closed 1d close < its 1d
EMA50. ③ the same on the EXH backtest (B28 review exh_crowded_2d.pkl, today's exit + filters − CROWDED_SHORTS) on local 1m bars.
Walker: short; +X = a print below E × (1 − X / 100) before a print at the stamped stop (real: ticks for 5 min then 1m bars; backtest: 1m bars,
stop first on a two-sided bar); TP books X − 0.065 (taker in, maker out); stop −SL − 0.19; else the 24 h close − 0.19; no funding. Every
variant is compared with the SAME walker at TP 7 (like-for-like Δ). Research only. Run after B29_EXH_WL and B29_EXH_SPEED (writes section 9).
Usage: venv/bin/python -I scripts/B29_EXH_TPSTATE_2026-12-11.py"""
import importlib
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(R, "scripts"), os.path.join(R, "scripts", "best_case"), R]
import one_size as OS  # noqa: E402
import review_math as RM  # noqa: E402
import scout_willy_timecap as WT  # noqa: E402
from services import distribution as DI  # noqa: E402

D = os.path.join(R, "reports", "B29_EXH_WL_2026-12-11_data"); AT = os.path.join(D, "aggtrades")
B28 = os.path.join(R, "reports", "BATCH28_REVIEW_2026-12-09_data")
MD = os.path.join(R, "reports", "B29_EXH_WL_2026-12-11.md")
X = 0.5 * 0.24375 * 5
TPS = (3.0, 4.0, 5.0, 6.0, 7.0)
QFEE, SFEE = 0.065, 0.19
DAY, HR = 86_400_000, 3_600_000
SPAN0, SPAN_ALL = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-11")
rng = np.random.default_rng(1212)
ms_of = lambda s: int((pd.Timestamp(s) - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1))
L = []
P = lambda *a: L.append(" ".join(str(x) for x in a))

# ───────────────────────── BTC 1d (one fapi request, weight 10) → dd30 and close < EMA50 on the last CLOSED day
f1d = os.path.join(D, "btc_1d.json")
if not os.path.exists(f1d):
    req = urllib.request.Request("https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1d&limit=1500", headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=60) as r:
        json.dump(json.loads(r.read()), open(f1d, "w"))
D1 = [[int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4])] for k in json.load(open(f1d))]
d1t = np.array([k[0] for k in D1]); d1c = np.array([k[4] for k in D1])
ema50 = pd.Series(d1c).ewm(span=50, adjust=False).mean().to_numpy()


def below_ema50(t):
    i = np.searchsorted(d1t + DAY, t, side="right") - 1          # last day whose close time ≤ t
    return bool(d1c[i] < ema50[i]) if i >= 50 else None


def dd30(t):
    v = DI.btc_dd30(D1, t)
    return None if v is None else v <= -20


CR = pd.read_pickle(os.path.join(B28, "crash_multi_state.pkl"))
crt = CR.index.values.astype(np.int64); crv = CR.crash.values.astype(bool)


def crash(t, stamp=None):
    h = (t // HR) * HR - HR
    if h > crt[-1]:
        return None if stamp is None or stamp != stamp else bool(stamp)
    if h < crt[0]:
        return None
    return bool(crv[np.searchsorted(crt, h, side="right") - 1])


# ───────────────────────── walker
def walk(t, lo, hi, E, sl, tp):
    fav, adv = (E - lo) / E * 100, (hi - E) / E * 100
    s = np.nonzero(adv >= sl)[0]; s = s[0] if len(s) else len(t)
    h = np.nonzero(fav[:s] > tp)[0]
    if len(h):
        return tp - QFEE
    if s < len(t):
        return -sl - SFEE
    return (E - (lo[-1] + hi[-1]) / 2) / E * 100 - SFEE


K = pd.read_csv(os.path.join(D, "cohort.csv"))
K["te"] = [ms_of(x) for x in K.opened_at]
K["cl"] = pd.to_datetime(K.cl, format="mixed")
paths = []
for r in K.itertuples():
    tk = pd.read_csv(os.path.join(AT, f"{r.pair}_{r.te}.csv"))
    k = WT.load_1m(r.pair)
    k = k[(k.open_time >= (r.te + 300_000) // 60_000 * 60_000) & (k.open_time + 60_000 <= r.te + DAY)]
    t = np.r_[tk["T"].to_numpy(np.int64), k.open_time.to_numpy(np.int64) + 60_000]
    lo = np.r_[tk.p.to_numpy(float), k.l.to_numpy(float)]
    hi = np.r_[tk.p.to_numpy(float), k.h.to_numpy(float)]
    paths.append((t, lo, hi))
for tp in TPS:
    K[f"w{tp:g}"] = [walk(t, lo, hi, float(r.entry_price), float(r.entry_exh_sl_pct), tp) for (t, lo, hi), r in zip(paths, K.itertuples())]
K["sA"] = [dd30(t) for t in K.te]
K["sB"] = [crash(t, s) for t, s in zip(K.te, K.get("entry_mkt_crash", pd.Series([np.nan] * len(K))))]
K["sC"] = [below_ema50(t) for t in K.te]
par = ((K.w7 > 0) == (K.net > 0)).mean()
STATES = {"(a) BTC ≥ 20 % under 30d high": "sA", "(b) B28 crash state": "sB", "(c) BTC 1d close < EMA50": "sC"}


def dcr_real(v, m=None):
    m = np.ones(len(K), bool) if m is None else m
    return OS.dcr(K.cl, OS.frac(v, X), m, SPAN0, SPAN_ALL)


def cellrow(mask, tp):
    d = (K[f"w{tp:g}"] - K.w7)[mask]
    sv = d[(K.w7[mask] <= 0)]; ct = d[(K.w7[mask] > 0)]
    return d, sv, ct


P("")
P("## 9 · Add-on: a LOWER TP in the bad market? (operator 12-11: \"what if here the TP should be lower?\")")
P("")
P("Script `scripts/B29_EXH_TPSTATE_2026-12-11.py` (run after sections 1–8). **Prior check:** DL 603 (EXH / DIST / FB TP grids, 11-20), DL 609 "
  "(TP 10 → 7) and the 11-18 small-TP refutation priced TP levels on ALL fills; none made the TP conditional on market state (DL grep: no EXH "
  "TP × crash / regime entry) → new. Walker as section 8 (ticks 5 min, then 1m), TP = X − 0.065 (maker), stop = stamped SL (min(1.5 × ATR, 6)), "
  f"no funding; every Δ vs the same walker at TP 7 (sign parity with today's %: {par:.0%}).")
P("")
P("### 9a · Hindsight: TP grid per era (Σ Δ pts vs TP 7 · losers saved (Σ) · winners cut (Σ))")
P("")
P("| block | fills · days | TP 7 avg (walker) | TP 6 | TP 5 | TP 4 | TP 3 |")
P("|---|---|---|---|---|---|---|")
EA = (K.opened_at < "2026-12-03").to_numpy()
for nm, m in (("era A 11-18 → 12-02", EA), ("era B 12-03 → 12-11", ~EA), ("all", np.ones(len(K), bool))):
    cells = []
    for tp in (6.0, 5.0, 4.0, 3.0):
        d, sv, ct = cellrow(m, tp)
        cells.append(f"**{d.sum():+.1f}** · +{sv.sum():.1f} ({len(sv[sv != 0])}) · {ct.sum():+.1f} ({len(ct[ct != 0])})")
    P(f"| {nm} | {int(m.sum())} · {K.day[m].nunique()} | {K.w7[m].mean():+.2f} | " + " | ".join(cells) + " |")
P("")
best_b = min((6.0, 5.0, 4.0, 3.0), key=lambda tp: -(K[f"w{tp:g}"] - K.w7)[~EA].sum())
vB = np.where(~EA, K[f"w{best_b:g}"], K.w7)
dB = (vB - K.w7.to_numpy())
P(f"Hindsight best in era B: TP {best_b:g} → DCR one size (whole span) {dcr_real(K.w7):+.2f} → {dcr_real(vB):+.2f} %/day · LOO: "
  f"{RM.loo_text(dB[~EA], (K.pair + ' ' + K.day)[~EA].tolist())}")
P("")
P("### 9b · Tradable: TP lowered ONLY in a state known at entry (states fixed before the read)")
P("")
P("| state | real fills in state · days · windows of era B covered | in-state TP 7 avg | Σ Δ TP 6 / 5 / 4 / 3 (in state) | DCR one size TP 7 → best in-state TP |")
P("|---|---|---|---|---|")
STR = {}
for nm, c in STATES.items():
    m = (K[c] == True).to_numpy()  # noqa: E712
    unk = int(K[c].isna().sum())
    if not m.any():
        P(f"| {nm} | 0 (unread {unk}) | – | – | – |")
        STR[nm] = None
        continue
    sums = {tp: (K[f"w{tp:g}"] - K.w7)[m].sum() for tp in (6.0, 5.0, 4.0, 3.0)}
    bt = max(sums, key=sums.get)
    v = np.where(m, K[f"w{bt:g}"], K.w7)
    eb = int((m & ~EA).sum())
    P(f"| {nm} | {int(m.sum())} · {K.day[m].nunique()} days · era-B fills in it {eb} / {int((~EA).sum())} (unread {unk}) | {K.w7[m].mean():+.2f} | "
      + " / ".join(f"{sums[tp]:+.1f}" for tp in (6.0, 5.0, 4.0, 3.0)) + f" | {dcr_real(K.w7):+.2f} → {dcr_real(v):+.2f} (TP {bt:g}) |")
    STR[nm] = (m, bt)
P("")

# ───────────────────────── backtest
C = importlib.import_module("STATE_EXIT_2026-11-21_common")
E = pd.read_pickle(os.path.join(B28, "exh_crowded_2d.pkl")).reset_index(drop=True)
E = E[~(E.btc_fund < 0)].reset_index(drop=True)
rows = []
for r in E.itertuples():
    a = C.k1m(r.pair, int(r.entry_ms), int(r.entry_ms) + DAY)
    if a is None or not len(a["t"]) or int(a["t"][0]) != int(r.entry_ms) or len(a["t"]) < 600:
        rows.append(None); continue
    t = a["t"] + 60_000; E0 = float(a["o"][0])
    rows.append({tp: walk(t, a["l"], a["h"], E0, float(r.sl), tp) for tp in TPS})
E["ok"] = [x is not None for x in rows]
for tp in TPS:
    E[f"w{tp:g}"] = [x[tp] if x else np.nan for x in rows]
B = E[E.ok].reset_index(drop=True)
B["sA"] = [dd30(int(t)) for t in B.entry_ms]
B["sB"] = [crash(int(t)) for t in B.entry_ms]
B["sC"] = [below_ema50(int(t)) for t in B.entry_ms]
parb = ((B.w7 > 0) == (B.net > 0)).mean()
DAYS = np.arange(B.day.min(), B.xday.max() + 1)


def dcrB(v):
    r_ = (pd.Series(v) * X / 100).groupby(B.xday.values).sum().reindex(DAYS).fillna(0); e_ = np.r_[1, (1 + r_).cumprod()]
    return (e_[-1] ** (1 / len(DAYS)) - 1) * 100, (e_ / np.maximum.accumulate(e_) - 1).min() * 100


def ciB(d, m, n=1500):
    days = np.unique(B.day[m]); ix = {x: np.where((B.day.values == x) & m)[0] for x in days}; out = []
    for _ in range(n):
        s = np.concatenate([ix[x] for x in rng.choice(days, len(days))]); out.append(d[s].mean())
    return np.percentile(out, [5, 95])


P(f"### 9c · Backtest cross-check — EXH 2024–26 (today's exit + filters − CROWDED_SHORTS), 1m bars, {len(B)} of {len(E)} fills with a full 24 h path "
  f"(walker sign parity with the backtest's own net: {parb:.0%}; the crash-state pickle starts 2024-11-01 → earlier fills unread for (b))")
P("")
P("| state | fills in state · days | TP 7 avg in state | Δ avg / fill in state TP 6 / 5 / 4 / 3 | best: 90 % day CI · half-years better | DCR one size / max DD: TP 7 → best in-state TP |")
P("|---|---|---|---|---|---|")
base_d, base_dd = dcrB(B.w7)
for nm, c in STATES.items():
    m = (B[c] == True).to_numpy()  # noqa: E712
    dl = {tp: (B[f"w{tp:g}"] - B.w7).to_numpy() for tp in (6.0, 5.0, 4.0, 3.0)}
    bt = max(dl, key=lambda tp: dl[tp][m].mean())
    lo, hi = ciB(dl[bt], m)
    hb = [h for h in sorted(B.hl.unique()) if (m & (B.hl == h).to_numpy()).sum() >= 5]
    better = sum(1 for h in hb if dl[bt][m & (B.hl == h).to_numpy()].mean() > 0)
    v = np.where(m, B[f"w{bt:g}"], B.w7)
    dd_, ddd = dcrB(v)
    P(f"| {nm} | {int(m.sum())} · {B.day[m].nunique()} (unread {int(B[c].isna().sum())}) | {B.w7[m].mean():+.2f} | "
      + " / ".join(f"{dl[tp][m].mean():+.2f}" for tp in (6.0, 5.0, 4.0, 3.0))
      + f" | TP {bt:g}: {lo:+.2f} … {hi:+.2f} · {better} / {len(hb)} | {base_d:+.3f} / {base_dd:.1f} → {dd_:+.3f} / {ddd:.1f} |")
    hrow = " · ".join(f"{h} {int((m & (B.hl == h).to_numpy()).sum())} {dl[bt][m & (B.hl == h).to_numpy()].mean():+.2f}" for h in hb)
    P(f"| ↳ per half-year (N, Δ TP {bt:g}) | {hrow} | | | | |")
P("")
dl_all = {tp: (B[f"w{tp:g}"] - B.w7).mean() for tp in (6.0, 5.0, 4.0, 3.0)}
P("Reference, TP lowered on EVERY backtest fill (Δ avg / fill): " + " · ".join(f"TP {tp:g} {v:+.2f}" for tp, v in dl_all.items()))
B[["pair", "entry_ms", "hl", "day", "net", "sA", "sB", "sC"] + [f"w{tp:g}" for tp in TPS]].to_csv(os.path.join(D, "bt_tp_state.csv"), index=False)
K[["pair", "opened_at", "day", "net", "sA", "sB", "sC"] + [f"w{tp:g}" for tp in TPS]].to_csv(os.path.join(D, "real_tp_state.csv"), index=False)
P("")
P("### 9d · Verdict (lower TP in the bad market)")
P("")
P(f"- **Hindsight (era B known in advance):** the best lower TP in era B (TP {best_b:g}) is {dB[~EA].sum():+.1f} pts on {int((~EA).sum())} fills / "
  f"{K.day[~EA].nunique()} days — and it rests on one fill (LOO above); TP 6 and TP 5 are negative in era B too, and every lower TP is clearly "
  "negative in era A. Era B is a date range chosen AFTER seeing it (rule DL 561: never refit around the trades that broke it) → even the hindsight "
  "answer is ≈ 0.")
P("- **Tradable states:** (a) BTC ≥ 20 % under its 30-day high and (c) BTC below its 1d EMA50 were true for ALL 49 real fills (both eras) — "
  "they cannot pick out era B; lowering the TP inside them = lowering it everywhere (negative on real fills and on the backtest). (b) The crash "
  "state holds 11 real fills on 6 days that did WELL at TP 7, and every lower TP loses there. Backtest: no state × TP cell is positive with a "
  "CI above 0; (a) 0 / 4 half-years better, (c) 1 / 6, (b) 11 fills only.")
P("- **Verdict: nothing — no ship, no observe line.** The era-B damage is shorter follow-through on trades that still worked, but a lower TP "
  "gives up more on the +7 winners (9 of 19 era-B fills still reached TP 7) than it saves on the give-backs, in-sample and in the backtest. "
  "The in-sample 30–50 % haircut has nothing left to cut.")
txt = "\n".join(L) + "\n"
md = open(MD).read()
md = md.split("\n## 9 · Add-on")[0].rstrip("\n") + "\n" + txt
open(MD, "w").write(md)
print(txt)
