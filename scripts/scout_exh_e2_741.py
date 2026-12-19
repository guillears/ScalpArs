#!/usr/bin/env python3
"""🕯 Scout — EXH_E2 watch line: an EXH short that rolled over WITHOUT a fresh push, below an OLD 24 h high (registered 2026-12-12,
DECISION_LOG 741; OBSERVE ONLY — never changes config, no bot API; public Binance futures 1m klines, budgeted + cached).

WHY        operator 12-12 "register E2 as watch line" after the theory-first EXH study (DL 739, reports/EXH_LOWRUNUP_THEORY_2026-12-12.csv)
           and its before → after (reports/EXH_E2_BEFORE_AFTER_2026-12-12.csv). Theory: EXH shorts a futures-led pump when the 15m RSI
           rolls back under 70. A SMALL 3 h run-up means the roll-over came without a fresh push; if the 24 h high is also OLD the coin is
           drifting under a stale top — a pause that can re-break up (bull flag) rather than a fresh top rolling over.
           Evidence (never counted; ROUND cuts, DL 745 — the first version's 7.09 % run-up cut was this batch's own tercile, withdrawn):
           backtest 2024–26 (1,672 EXH fills with 24 h of 1m): zone 39 · 33 % · −0.86 (DESIGN 11 · −1.00, HOLDOUT 28 · −0.80) vs rest +1.20 —
           blocking: total +1,946 → +1,979, DCR +1.19 → +1.21 %/day, max DD −41.3 → −36.5 %; locked bar: WR 33 % < 48.1 % ✓, 38 days ✓, top
           pair / day 7 % / 5 % of the loss ✓, P(mean < 0) 0.83 ✗ (needs 0.95). Neighbouring round cells agree (24 h high > 1 h with run-up
           ≤ 7.5 / 10 %, or > 2 h). Batch 11-18 → 12-12 (in-sample): zone 2 · −5.10 (ME, PORTAL 11-27) → total +41.2 → +51.4.
           ⚠ The EXH backtest had no same-day live parity when this was registered (DL 740 running).
LINE       zone = the coin rose ≤ 5 % over the 3 h before entry (close of the last 1m bar before the entry minute ÷ open of the first bar
           ≥ entry − 3 h) AND its 24 h high (max 1m high over [entry − 24 h, entry)) was set > 1 h before the entry minute — both cuts
           FROZEN round numbers (DL 745), never refit. rest = every other scored fill. Fewer than 1,200 bars in the 24 h or 150 in
           the 3 h → UNSCORED, never counted.
COHORT     CLOSED EXHAUSTION_SHORT fills, both universes (scout_exh_wide_585.load: dedup, CLOSED wins, operator-closed out; NOSPOT_SHORT is
           its own sleeve, not read), opened ≥ the DECISION_LOG 741 commit + 10 min (forward only — the batch that motivated it is never
           counted). Booked pnl_percentage.
FROZEN BAR read ONCE at the first prefix (open-time order) where the ZONE reaches N ≥ 15 on ≥ 8 UTC days, frozen only once a later EXH
           fill opened ≥ the crossing fill + 24 h (every counted fill has closed); if KEEP OBSERVING, ONE more read at N ≥ 30 on ≥ 10 days:
           zone avg ≥ 0 or ≥ the rest avg → RETIRED · FILTER CANDIDATE (operator decides; never automatic) iff zone WR < 48.1 % (EXH's
           breakeven on the B29 kept cohort, FROZEN) ∧ day-bootstrap P(zone mean < 0) ≥ 0.95 ∧ zone avg < rest avg ∧ no day / pair ≥ 50 %
           of the zone's gross loss · else KEEP OBSERVING. Shown beside every read, never deciding (operator: "no breakeven bot"): total %,
           one-size DCR and max drawdown before → after blocking the zone.
STATE      reports/SCOUT_EXH_E2_741_rb793.json (gitignored).
ARMED      🔒 ARMED as an entry block since DECISION_LOG 747 (2026-12-12, declared override): new zone fills ≈ 0 — the verdict now lives in the
           revert alert (scripts/scout_exh_e2_747.py); this line keeps showing the fills the block let through (unreadable / WIDE) and pre-arm.
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (the later of the line's own
           commit and the re-base commit; either not in git → NOT EVALUABLE) · fresh state file (the old verdict file is kept, never read).
Usage: venv/bin/python -I scripts/scout_exh_e2_741.py"""
import math
import os
import sys
import time

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_gatekit as _GK                     # noqa: E402
import scout_b1h_negflank as NF                 # noqa: E402  (p_mean_neg, gross_loss_share, state load / save)
import scout_exh_wide_585 as _W                 # noqa: E402  (the shared EXH orders loader)
import scout_dist_tp_shadow as _DT              # noqa: E402  (fetch_bars: budgeted, cached futures 1m)
import scout_long_stop4 as LS                   # noqa: E402
from services.exhaustion import EXHAUSTION_SHORT   # noqa: E402

DL = 741
LINE = "EXH_E2"
RUNUP_MAX, HIGH_AGE_MIN_H = 5.0, 1.0           # FROZEN round cuts (DL 745: the first 7.09 % / 0.672 h were batch-fitted / odd quantiles — replaced)
BE_WR = 0.481                                   # FROZEN EXH breakeven (B29_EXH_WL kept cohort: 5.82 ÷ (6.28 + 5.82))
READS = ((15, 8), (30, 10))
P_MIN, SHARE_MAX, BOOT_N, BOOT_SEED = 0.95, 0.50, 4000, 741
HOLD_MIN = 24 * 60
X = 0.5 * 0.24375 * 5                           # one size (account % per 1 % of fill move)
MIN1, H1 = 60_000, 3_600_000
CANDIDATE = "FILTER CANDIDATE (operator decides; never automatic)"
COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason")
STATE = os.path.join(_R, "reports", "SCOUT_EXH_E2_741_rb793.json")
REBASE_DL = 793   # 🔁 (DECISION_LOG 794) EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (fresh _rb793 state file)


def features(bars, te):
    """1m bars [[open ms, o, h, l, c], …] + entry ms → (run-up 3 h %, hours since the 24 h high) or (None, None). Bars used: open in
    [entry minute − 24 h, entry minute). PURE."""
    t0 = int(te) // MIN1 * MIN1
    b = [q for q in (bars or []) if t0 - 24 * H1 <= int(q[0]) < t0]
    b3 = [q for q in b if int(q[0]) >= t0 - 3 * H1]
    if len(b) < 1200 or len(b3) < 150:
        return None, None
    run = (float(b[-1][4]) / float(b3[0][1]) - 1) * 100
    i = max(range(len(b)), key=lambda k: float(b[k][2]))
    return run, (t0 - int(b[i][0])) / H1


def zone_of(run, age):
    """zone · rest · unscored. PURE."""
    if run is None or age is None or not (math.isfinite(run) and math.isfinite(age)):
        return "unscored"
    return "zone" if (run <= RUNUP_MAX and age > HIGH_AGE_MIN_H) else "rest"


def risk(g, blocked):
    """total %, one-size DCR and max DD before → after removing `blocked` (bool per row), calendar days of the cohort, close day. PURE."""
    if not len(g):
        return ""
    c = pd.to_datetime(g.closed_at, format="mixed", errors="coerce").dt.normalize()
    if c.isna().any():                                           # (review) a close time missing → no path read (never a crash)
        return "risk read n/a (a fill has no close time)"
    days = pd.date_range(c.min(), c.max())
    def path(m):
        r = (g.pct[m] * X / 100).groupby(c[m]).sum().reindex(days, fill_value=0.0).values
        eq = np.cumprod(1 + r)
        return (eq[-1] ** (1 / len(days)) - 1) * 100, (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100
    keep = ~np.asarray(blocked, bool)
    (d0, m0), (d1, m1) = path(np.ones(len(g), bool)), path(keep)
    return (f"total {g.pct.sum():+.1f} → {g.pct[keep].sum():+.1f} % · DCR {d0:+.3f} → {d1:+.3f} %/day · max DD {m0:.1f} → {m1:.1f} % "
            f"(one size, close days over the cohort span)")


def verdict(zone, rest, n_min=READS[0][0], days_min=READS[0][1]):
    """the frozen bar. PURE."""
    n, nd = len(zone), (zone.day.nunique() if len(zone) else 0)
    if n < n_min or nd < days_min:
        return "COLLECTING", f"zone N {n}/{n_min} · {nd}/{days_min} days"
    if not len(rest):
        return "KEEP OBSERVING", f"zone N {n} · {nd} d · no rest fills to compare"
    mz, mr = float(zone.pct.mean()), float(rest.pct.mean())
    wr = float((zone.pct > 0).mean())
    p = NF.p_mean_neg(zone.pct.values, zone.day.values, BOOT_N, BOOT_SEED)
    sd, sp = NF.gross_loss_share(zone.pct.values, zone.day.values), NF.gross_loss_share(zone.pct.values, zone.pair.values)
    det = (f"zone N {n} · {nd} d · WR {wr:.0%} (breakeven {BE_WR:.1%}) · avg {mz:+.3f} % vs rest {mr:+.3f} % (N {len(rest)}) · "
           f"P(mean<0) {(p if p is not None else float('nan')):.2f} · top day {sd:.0%} / top pair {sp:.0%} of the zone's gross loss")
    if mz >= 0 or mz >= mr:
        return "RETIRED", det
    if wr < BE_WR and p is not None and p >= P_MIN and sd < SHARE_MAX and sp < SHARE_MAX:
        return CANDIDATE, det
    return "KEEP OBSERVING", det


def crossing_prefix(sc, n_min, days_min):
    seen, nz = set(), 0
    for k, (g, d) in enumerate(zip(sc.z.values, sc.day.values), 1):
        if g != "zone":
            continue
        nz += 1
        seen.add(d)
        if nz >= n_min and len(seen) >= days_min:
            return sc.iloc[:k]
    return None


def _row(lab, g):
    if not len(g):
        return f"| {lab} | 0 | – | – | – |"
    return f"| {lab} | {len(g)} | {g.day.nunique()} | {(g.pct > 0).mean():.0%} | {g.pct.mean():+.3f} % |"


def _key(i):
    return LINE if i == 0 else f"{LINE}@{READS[i][0]}"


def _valid(rec):
    return isinstance(rec, dict) and {"state", "detail", "at", "run_at"} <= set(rec)


def load(paths=None, bars_fn=None, now_ms=None, since_ms=None):
    a = _W.load(paths, sleeve=EXHAUSTION_SHORT, cols=COLS) if paths is not None else _W.load(sleeve=EXHAUSTION_SHORT, cols=COLS)
    if not len(a):
        return a.assign(pct=[], day=[], z=[], run=[], age=[], stopped=[])
    a = a.copy()
    a["pct"] = pd.to_numeric(a.pnl_percentage, errors="coerce")
    a = a[a.pct.notna()].sort_values("o").reset_index(drop=True)
    a["day"] = a.o.dt.strftime("%Y-%m-%d")
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    bud, runs, ages, stopped = LS.Budget(), [], [], False
    for r in a.itertuples():
        te = int((r.o - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1))
        if since_ms is not None and te < int(since_ms):         # (review) never fetch for fills outside the counted window
            runs.append(None); ages.append(None); continue
        bars = bars_fn(r.pair, te, now_ms) if bars_fn else _DT.fetch_bars(r.pair, te // MIN1 * MIN1 - 24 * H1, now_ms, bud)
        stopped |= bars is None
        u, g = features(bars, te) if bars else (None, None)
        runs.append(u); ages.append(g)
    a["run"], a["age"] = runs, ages
    a["z"] = [zone_of(u, g) for u, g in zip(runs, ages)]
    a.attrs["stopped"] = stopped
    return a


def run(now_ms=None, paths=None, state_path=STATE, since_ms=None, bars_fn=None):
    """→ markdown lines. since_ms None → the DECISION_LOG 741 commit + 10 min (not in git → NOT EVALUABLE). state_path None → no write."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 🕯 {LINE} — EXH shorts after a small 3 h run-up (≤ {RUNUP_MAX:g} %) under a 24 h high older than {HIGH_AGE_MIN_H:g} h "
         f"(registered 2026-12-12, DECISION_LOG {DL}, OBSERVE only)", ""]
    given = since_ms
    if since_ms is None:
        since_ms = _GK.rebased_floor_ms(_GK.dl_deploy_ms(DL, lag_min=10, label=f"{LINE} (DL {DL})"), REBASE_DL)   # 🔁 (794) the later of both
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} / {REBASE_DL} commit is not in git yet; nothing is counted.", ""]
    since = pd.Timestamp(int(since_ms), unit="ms")
    a = load(paths, bars_fn, now_ms, since_ms)
    newest = a.o.max() if len(a) else None
    s = a[a.o >= since] if len(a) else a
    # a stopped kline fetch leaves fills UNSCORED for this run → never freeze on a partial scoring
    stopped = bool(a.attrs.get("stopped")) and bool(len(s)) and bool((s.z == "unscored").any())
    sc = s[s.z != "unscored"] if len(s) else s
    zone = sc[sc.z == "zone"] if len(sc) else sc
    rest = sc[sc.z == "rest"] if len(sc) else sc
    uns = s[s.z == "unscored"] if len(s) else s
    L += [f"Cohort: CLOSED EXHAUSTION_SHORT fills (both universes), opened ≥ {since:%Y-%m-%d %H:%M} UTC "
          f"({'DL ' + str(DL) + ' commit + 10 min' if given is None else 'floor given'}) · booked P&L % · features from futures 1m.", "",
          "| Group | N | days | WR | avg % |", "|---|---|---|---|---|",
          _row("zone (small run-up under an old 24 h high)", zone), _row("rest", rest), _row("UNSCORED (no 24 h of 1m) — never counted", uns), ""]
    if len(sc):
        L.append("Risk if the zone were blocked (information only, never deciding): " + risk(sc, (sc.z == "zone").values))
        L.append("")
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    recs, bad = [], []
    for i, (n_min, d_min) in enumerate(READS):
        rec = st.get(_key(i)) if ok else None
        if rec is not None and not _valid(rec):
            bad.append(_key(i))
            rec = None
            break
        if rec is None and ok and not stopped and len(sc) and (i == 0 or (recs and recs[-1] and recs[-1]["state"] == "KEEP OBSERVING")):
            pre = crossing_prefix(sc, n_min, d_min)
            if pre is not None:
                last = pre.o.max()
                if newest is not None and newest >= last + pd.Timedelta(minutes=HOLD_MIN):
                    state, det = verdict(pre[pre.z == "zone"], pre[pre.z == "rest"], n_min, d_min)
                    det += " · " + risk(pre, (pre.z == "zone").values)
                    rec = dict(state=state, detail=det, at=f"{last:%Y-%m-%d %H:%M} UTC",
                               run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
                    if state_path:
                        st[_key(i)] = rec
                        NF.du_save_state(st, state_path)
        recs.append(rec)
        if not rec:
            break
    frozen = [r for r in recs if r]
    if not frozen:
        bar = READS[0]
    elif frozen[-1]["state"] == "KEEP OBSERVING" and len(frozen) < len(READS):
        bar = READS[len(frozen)]
    else:
        bar = READS[len(frozen) - 1]
    live_state, live_det = verdict(zone, rest, *bar)
    shown = False
    for i, rec in enumerate(recs):
        if rec and state_path:
            L.append(f"Frozen verdict @ {READS[i][0]} fills (crossing {rec['at']}, frozen {rec['run_at']}): **{rec['state']}** ({rec['detail']})")
            shown = True
    L += ([f"Live (information only): {live_state} — {live_det}", ""] if shown else [f"Now: ⏳ {live_state} ({live_det}).", ""])
    if stopped:
        L.append("⏸ a kline fetch stopped this run — fills left UNSCORED; freezing deferred to the next run.")
    if not ok:
        L.append(f"⚠ frozen state corrupt — operator restore needed ({os.path.basename(state_path)}.*.bad); freezing skipped this run.")
    if bad:
        L.append(f"⚠ frozen record(s) {', '.join(bad)} malformed in {os.path.basename(state_path)} — operator restore needed; no further read this run.")
    L += [f"FROZEN: zone = 3 h run-up ≤ {RUNUP_MAX:g} % ∧ 24 h high older than {HIGH_AGE_MIN_H:g} h · read once at zone N ≥ {READS[0][0]} on "
          f"≥ {READS[0][1]} days, a second read at {READS[1][0]} on ≥ {READS[1][1]} days only after KEEP OBSERVING (RETIRED / {CANDIDATE} / "
          f"KEEP OBSERVING) · breakeven {BE_WR:.1%}. Prior (never counted, round cuts DL 745): batch 2 · −5.10 (in-sample); backtest 39 · −0.86 vs "
          "+1.20, total +1,946 → +1,979, DCR +1.19 → +1.21, max DD −41.3 → −36.5 (reports/EXH_E2_GRID_2026-12-12.csv).", ""]
    return L


def main():
    print("\n".join(run()))


if __name__ == "__main__":
    main()
