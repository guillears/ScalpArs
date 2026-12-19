#!/usr/bin/env python3
"""📉 Scout — EXH_BTC_DD30 watch line: EXH shorts taken while BTC is ≥ 30 % under its 30-day high (registered 2026-12-14, DECISION_LOG 759;
OBSERVE ONLY — never changes config, no bot API, no network: reads the entry stamp).

WHY        operator 12-14 "think better about the theory of this trade" → "yes do both, theory first". Theory (reports/EXH_PUMP_MARKET_2026-12-14_PREREG.md):
           EXH bets that no new buyer rescues a tired, futures-led pump; after a capitulation (BTC far under its high) the RELIEF phase brings
           dip buyers and crowded shorts back → tired pumps re-pump (MIRA 12-14) → EXH loses. In B30 (11-18 → 12-14, today's stack, IN-SAMPLE,
           never counted): BTC ≤ −30 % under its 30-day high 24 · 42 % · −0.42 (10 days) vs 31 · 65 % · +2.18 (13 days); ≤ −35 % 17 · −1.10 vs
           38 · +2.00. The 2-year EXH backtest holds ONE fill at ≤ −30 % — the regime is outside the history, only forward fills can decide.
LINE       zone = the fill's `entry_btc_off30d_high_pct` stamp (BTC vs its 30-day high at entry, %) ≤ −30 (FROZEN round cut; −35 shown as a
           sensitivity, never deciding) · rest = every other stamped fill · no stamp → UNSCORED, never counted.
COHORT     CLOSED EXHAUSTION_SHORT fills, both universes (scout_exh_wide_585.load), opened ≥ the DECISION_LOG 759 commit + 10 min. Booked P&L %.
UNITS      market-wide state → WINDOW units: zone DAYS and EPISODES (zone days merged over gaps ≤ 3 days) are counted beside fills.
FROZEN BAR read ONCE at the first prefix (open-time order) where the zone has N ≥ 15 fills on ≥ 8 UTC days in ≥ 2 episodes, frozen only once a
           later EXH fill opened ≥ the crossing fill + 24 h: zone avg ≥ rest avg → RETIRED · HALF-SIZE CANDIDATE (operator decides; never
           automatic) iff zone avg < 0 ∧ zone avg < rest avg ∧ the day-block one-sided 90 % upper bound of (zone − rest) < 0 · else KEEP OBSERVING.
           A half-size switch, never a block: EXH stays profitable overall in every backtest regime.
⚠ OVERLAP  shipped with the DL 760 EXH_DD_BTCRSI block (BTC ≤ −20 % ∧ BTC 5m RSI ≥ 60 → no entry): every forward zone fill here is one taken
           while BTC 5m RSI < 60 — this line reads the RESIDUAL zone. A RETIRED read can be the block's own effect (the bad half removed), not
           proof the drawdown is harmless; read it beside the DL 760 revert scout before acting.
STATE      reports/SCOUT_EXH_BTC_DD30_759_rb793.json (gitignored).
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (the later of the line's own
           commit and the re-base commit; either not in git → NOT EVALUABLE) · fresh state file (the old verdict file is kept, never read).
Usage: venv/bin/python -I scripts/scout_exh_btc_dd30_759.py"""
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
import scout_b1h_negflank as NF                 # noqa: E402  (state load / save)
import scout_exh_wide_585 as _W                 # noqa: E402  (the shared EXH orders loader)
from services.exhaustion import EXHAUSTION_SHORT   # noqa: E402

DL = 759
LINE = "EXH_BTC_DD30"
CUT, CUT_SENS = -30.0, -35.0                    # FROZEN round cuts (% under BTC's 30-day high)
N_MIN, DAYS_MIN, EP_MIN, EP_GAP_D = 15, 8, 2, 3
BOOT_N, BOOT_SEED, UB = 4000, 759, 90.0
HOLD_MIN = 24 * 60
CANDIDATE = "HALF-SIZE CANDIDATE (operator decides; never automatic)"
STAMP = "entry_btc_off30d_high_pct"
COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", STAMP)
STATE = os.path.join(_R, "reports", "SCOUT_EXH_BTC_DD30_759_rb793.json")
REBASE_DL = 793   # 🔁 (DECISION_LOG 794) EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (fresh _rb793 state file)


def zone_of(v, cut=CUT):
    """zone · rest · unscored. PURE."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "unscored"
    if not math.isfinite(v):
        return "unscored"
    return "zone" if v <= cut else "rest"


def episodes(days):
    """number of zone episodes: distinct zone days merged over gaps ≤ EP_GAP_D days. PURE."""
    ds = sorted({pd.Timestamp(d) for d in days})
    n, last = 0, None
    for d in ds:
        if last is None or (d - last).days > EP_GAP_D:
            n += 1
        last = d
    return n


def diff_ub(zone, rest, B=BOOT_N, seed=BOOT_SEED, q=UB):
    """one-sided q % upper bound of mean(zone) − mean(rest), day-block bootstrap over all days. PURE (seeded)."""
    df = pd.concat([zone.assign(_z=1), rest.assign(_z=0)])
    g = df.groupby(["day", "_z"]).pct.agg(["sum", "size"]).unstack(fill_value=0)
    S = g["sum"].reindex(columns=[0, 1], fill_value=0).values
    N = g["size"].reindex(columns=[0, 1], fill_value=0).values
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        i = rng.integers(0, len(S), len(S))
        s, n = S[i].sum(0), N[i].sum(0)
        if n[0] and n[1]:
            out.append(s[1] / n[1] - s[0] / n[0])
    return float(np.percentile(out, q)) if out else None


def verdict(zone, rest):
    """the frozen bar. PURE."""
    n, nd = len(zone), (zone.day.nunique() if len(zone) else 0)
    ne = episodes(zone.day) if len(zone) else 0
    if n < N_MIN or nd < DAYS_MIN or ne < EP_MIN:
        return "COLLECTING", f"zone N {n}/{N_MIN} · {nd}/{DAYS_MIN} days · {ne}/{EP_MIN} episodes"
    if not len(rest):
        return "KEEP OBSERVING", f"zone N {n} · {nd} d · {ne} ep · no rest fills to compare"
    mz, mr = float(zone.pct.mean()), float(rest.pct.mean())
    ub = diff_ub(zone, rest)
    det = (f"zone N {n} · {nd} d · {ne} ep · WR {(zone.pct > 0).mean():.0%} · avg {mz:+.3f} % vs rest {mr:+.3f} % (N {len(rest)}) · "
           f"zone − rest one-sided {UB:g} % upper bound {(ub if ub is not None else float('nan')):+.3f}")
    if mz >= mr:
        return "RETIRED", det
    if mz < 0 and ub is not None and ub < 0:
        return CANDIDATE, det
    return "KEEP OBSERVING", det


def crossing_prefix(sc):
    """the first open-time prefix where the zone meets N / days / episodes. PURE."""
    zd, nz = [], 0
    for k, (g, d) in enumerate(zip(sc.z.values, sc.day.values), 1):
        if g != "zone":
            continue
        nz += 1
        zd.append(d)
        if nz >= N_MIN and len(set(zd)) >= DAYS_MIN and episodes(zd) >= EP_MIN:
            return sc.iloc[:k]
    return None


def _row(lab, g):
    if not len(g):
        return f"| {lab} | 0 | – | – | – |"
    return f"| {lab} | {len(g)} | {g.day.nunique()} | {(g.pct > 0).mean():.0%} | {g.pct.mean():+.3f} % |"


def load(paths=None):
    a = _W.load(paths, sleeve=EXHAUSTION_SHORT, cols=COLS) if paths is not None else _W.load(sleeve=EXHAUSTION_SHORT, cols=COLS)
    if not len(a):
        return a.assign(pct=[], day=[], z=[], zs=[])
    a = a.copy()
    a["pct"] = pd.to_numeric(a.pnl_percentage, errors="coerce")
    a = a[a.pct.notna()].sort_values("o").reset_index(drop=True)
    a["day"] = a.o.dt.strftime("%Y-%m-%d")
    a["z"] = [zone_of(v) for v in a.get(STAMP, pd.Series([None] * len(a)))]
    a["zs"] = [zone_of(v, CUT_SENS) for v in a.get(STAMP, pd.Series([None] * len(a)))]
    return a


def run(now_ms=None, paths=None, state_path=STATE, since_ms=None):
    """→ markdown lines. since_ms None → the DECISION_LOG 759 commit + 10 min (not in git → NOT EVALUABLE). state_path None → no write."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 📉 {LINE} — EXH shorts while BTC is ≤ {CUT:g} % under its 30-day high (registered 2026-12-14, DECISION_LOG {DL}, OBSERVE only)", ""]
    given = since_ms
    if since_ms is None:
        since_ms = _GK.rebased_floor_ms(_GK.dl_deploy_ms(DL, lag_min=10, label=f"{LINE} (DL {DL})"), REBASE_DL)   # 🔁 (794) the later of both
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} / {REBASE_DL} commit is not in git yet; nothing is counted.", ""]
    since = pd.Timestamp(int(since_ms), unit="ms")
    a = load(paths)
    newest = a.o.max() if len(a) else None
    s = a[a.o >= since] if len(a) else a
    sc = s[s.z != "unscored"] if len(s) else s
    zone = sc[sc.z == "zone"] if len(sc) else sc
    rest = sc[sc.z == "rest"] if len(sc) else sc
    uns = s[s.z == "unscored"] if len(s) else s
    zs = sc[sc.zs == "zone"] if len(sc) else sc
    L += [f"Cohort: CLOSED EXHAUSTION_SHORT fills (both universes), opened ≥ {since:%Y-%m-%d %H:%M} UTC "
          f"({'DL ' + str(DL) + ' commit + 10 min' if given is None else 'floor given'}) · booked P&L % · BTC vs its 30-day high from the entry stamp.", "",
          "| Group | N | days | WR | avg % |", "|---|---|---|---|---|",
          _row(f"zone (BTC ≤ {CUT:g} % under its 30-day high)", zone), _row("rest", rest),
          _row(f"sensitivity — BTC ≤ {CUT_SENS:g} % (information, never deciding)", zs),
          _row("UNSCORED (no stamp) — never counted", uns), "",
          f"Zone episodes (zone days merged over gaps ≤ {EP_GAP_D} d): {episodes(zone.day) if len(zone) else 0}", ""]
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    rec = st.get(LINE) if ok else None
    if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "at", "run_at"} <= set(rec)):
        L.append(f"⚠ frozen record malformed in {os.path.basename(state_path)} — operator restore needed; no read this run.")
        return L + [""]
    if rec is None and ok and len(sc):
        pre = crossing_prefix(sc)
        if pre is not None:
            last = pre.o.max()
            if newest is not None and newest >= last + pd.Timedelta(minutes=HOLD_MIN):
                state, det = verdict(pre[pre.z == "zone"], pre[pre.z == "rest"])
                rec = dict(state=state, detail=det, at=f"{last:%Y-%m-%d %H:%M} UTC",
                           run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
                if state_path:
                    st[LINE] = rec
                    NF.du_save_state(st, state_path)
    live_state, live_det = verdict(zone, rest)
    if rec and state_path:
        L += [f"Frozen verdict (crossing {rec['at']}, frozen {rec['run_at']}): **{rec['state']}** ({rec['detail']})",
              f"Live (information only): {live_state} — {live_det}", ""]
    else:
        L += [f"Now: ⏳ {live_state} ({live_det}).", ""]
    if not ok:
        L.append(f"⚠ frozen state corrupt — operator restore needed ({os.path.basename(state_path)}.*.bad); freezing skipped this run.")
    L += [f"FROZEN: zone = BTC ≤ {CUT:g} % under its 30-day high at entry · read once at zone N ≥ {N_MIN} on ≥ {DAYS_MIN} days in ≥ {EP_MIN} "
          f"episodes (RETIRED / {CANDIDATE} / KEEP OBSERVING). Registration evidence (B30, in-sample, never counted): ≤ −30 % 24 · 42 % · −0.42 vs "
          "31 · 65 % · +2.18; the 2-year backtest holds 1 fill at ≤ −30 % (regime outside the history). reports/EXH_PUMP_MARKET_2026-12-14_PREREG.md.",
          "⚠ Since DL 760 (EXH_DD_BTCRSI) blocks this zone's BTC-RSI ≥ 60 half, it reads the RESIDUAL zone — a RETIRED read may be the block's "
          "own effect; read it beside the DL 760 revert scout.", ""]
    return L


def main():
    print("\n".join(run()))


if __name__ == "__main__":
    main()
