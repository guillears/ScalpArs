#!/usr/bin/env python3
"""🐋 Scout — EXH_TOPPOS_CUT watch line: EXH shorts taken while top traders were CUTTING longs in the 30 min before the signal
(registered 2026-12-17, DECISION_LOG 771; OBSERVE ONLY — never changes config, no bot API; reads the Route B recorder summaries, S3 read-only).

WHY        the pre-registered Route B order-flow study (reports/EXH_ROUTEB_FLOW_2026-12-17{_PREREG,}.md) found NOTHING on its four mechanisms;
           one feature came out REVERSED to its pre-registered sign: top-trader long/short POSITION ratio change T−30 → T−1 ≤ −0.0076 (the
           median) 45 · +2.06 vs 45 · −0.92 (t 2.34) on a raw read; under the Route B lag rule (deep review) 45 · +1.82 vs 45 · −0.67 (t 2.21 <
           the 2.70 family bar) and on REAL fills alone only +0.04 vs −0.80 (t 0.67). Post-hoc and weak → this line only reads it forward.
           Theory (stated after the fact): big accounts leaving the long side before the signal = the pump's fuel already going → the fade works.
LINE       zone = Route B `top_ls_pos` change over ~30 min under the Route B POSITIONING LAG RULE (scripts/route_b_signals/state.py: a 5-min
           ratio row is usable only if ratio_ts + 10 min ≤ T and its row minute ≤ the state minute − 1, de-duplicated per ratio_ts): the newest
           usable row (ratio_ts ≥ T − 30 min) minus the usable row whose ratio_ts is nearest 30 min earlier (± 10 min) ≤ CUT (FROZEN, re-derived
           under this rule before any forward fill — deep review) · rest = every other scored fill · no usable rows → UNSCORED · a failed S3 /
           aws read → READ_FAIL (never counted, blocks the freeze, shown). T = the fill's open minute (the engine decides seconds after the
           15m close; the study anchored blocked signals on the journal's signal time).
COHORT     CLOSED EXHAUSTION_SHORT fills, both universes, opened ≥ the DECISION_LOG 771 commit + 10 min. Booked P&L %.
FROZEN BAR read ONCE at the first prefix (open-time order) where zone AND rest each have N ≥ 15 on ≥ 8 UTC days, frozen only once a later EXH
           fill opened ≥ the crossing fill + 24 h: zone avg ≤ rest avg → RETIRED · CANDIDATE (operator decides; never automatic — a size tilt or a
           rest-side study, NOT an armed filter from this line alone) iff the day-block one-sided 90 % LOWER bound of (zone − rest) > 0 ·
           else KEEP OBSERVING.
⛔ RETIRED 2026-12-26 (DECISION_LOG 840, operator "yes, remove it"): unhooked, no verdict is read; kept because past studies import toppos_chg.
STATE      reports/SCOUT_EXH_TOPPOS_771_rb793.json (gitignored).
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (the later of the line's own
           commit and the re-base commit; either not in git → NOT EVALUABLE) · fresh state file (the old verdict file is kept, never read).
Usage: venv/bin/python -I scripts/scout_exh_toppos_771.py"""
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

DL = 771
LINE = "EXH_TOPPOS_CUT"
CUT = -0.01                                     # FROZEN round cut (DL 745 rule): the study median under the lag rule is −0.0109 (raw rule −0.0076, withdrawn) — never re-fit
N_MIN, DAYS_MIN = 15, 8
BOOT_N, BOOT_SEED, LB = 4000, 771, 10.0
HOLD_MIN = 24 * 60
MIN_MS, CHG_MIN, LAG_MIN, MAX_AGE_MIN, TOL_MIN = 60_000, 30, 10, 30, 10
READ_FAIL = "READ_FAIL"
_RB = os.path.join(_D, "route_b_signals")
_FAILED = {"aws": False}
CANDIDATE = "CANDIDATE (operator decides; never automatic)"
COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason")
STATE = os.path.join(_R, "reports", "SCOUT_EXH_TOPPOS_771_rb793.json")
REBASE_DL = 793   # 🔁 (DECISION_LOG 794) EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (fresh _rb793 state file)


def toppos_chg(rows, t_ms):
    """top_ls_pos change under the Route B positioning lag rule (rows: minute, ratio_ts, top_ls_pos, all ms): usable = ratio_ts + 10 min ≤ T
    ∧ row minute ≤ state minute − 1 (state minute = T's minute − 1), one row per ratio_ts (first seen); newest usable at most 30 min old
    (T − ratio_ts) minus the usable row whose ratio_ts is nearest 30 min earlier (± 10 min). None when not computable. PURE."""
    if rows is None or not len(rows):
        return None
    t = int(t_ms)
    s_min = (t // MIN_MS) * MIN_MS - MIN_MS
    r = rows.dropna(subset=["top_ls_pos", "ratio_ts"])
    r = r[(r.ratio_ts + LAG_MIN * MIN_MS <= t) & (r.minute <= s_min - MIN_MS)]
    if not len(r):
        return None
    r = r.sort_values("minute").drop_duplicates("ratio_ts", keep="first").reset_index(drop=True)   # concatenated hours repeat index labels
    new = r.loc[r.ratio_ts.idxmax()]
    if t - new.ratio_ts > MAX_AGE_MIN * MIN_MS:
        return None
    tgt = new.ratio_ts - CHG_MIN * MIN_MS
    c = r[(r.ratio_ts - tgt).abs() <= TOL_MIN * MIN_MS]
    if not len(c):
        return None
    old = c.loc[(c.ratio_ts - tgt).abs().idxmin()]
    v = float(new.top_ls_pos) - float(old.top_ls_pos)
    return v if math.isfinite(v) else None


def zone_of(v):
    """zone · rest · unscored · read_fail. PURE."""
    if isinstance(v, str) and v == READ_FAIL:
        return "read_fail"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "unscored"
    if not math.isfinite(v):
        return "unscored"
    return "zone" if v <= CUT else "rest"


def recorder_feature(pair, t_ms):
    """the Route B read for one fill (S3 read-only via scripts/route_b_signals/sources.py, cached per hour). None = no usable rows (UNSCORED);
    READ_FAIL = the S3 / aws read failed (after the first failure this run no further S3 call is made — deep review: no 300 s timeout per fill)."""
    if _FAILED["aws"]:
        return READ_FAIL
    try:
        _RB in sys.path or sys.path.append(_RB)
        import sources as S
        t = pd.Timestamp(int(t_ms), unit="ms", tz="UTC")
        parts = []
        for h in (t.floor("h") - pd.Timedelta(hours=2), t.floor("h") - pd.Timedelta(hours=1), t.floor("h")):
            p = S.compact_hour(f"features/{h:%Y-%m-%d}/{h:%H}.csv.gz")
            if p is None:
                if t.floor("h") - h <= pd.Timedelta(hours=1):   # the two hours the change needs; the earliest is only a margin
                    _FAILED["aws"] = True
                    return READ_FAIL
                continue
            x = p["pos"]
            parts.append(x[x.sym == pair][["minute", "ratio_ts", "top_ls_pos"]])
        return toppos_chg(pd.concat(parts) if parts else None, int(t_ms))
    except Exception:
        _FAILED["aws"] = True
        return READ_FAIL


def diff_lb(zone, rest, B=BOOT_N, seed=BOOT_SEED, q=LB):
    """one-sided lower bound (q-th percentile) of mean(zone) − mean(rest), day-block bootstrap over all days. PURE (seeded)."""
    df = pd.concat([zone.assign(_z=1), rest.assign(_z=0)])
    g = df.groupby(["day", "_z"]).pct.agg(["sum", "size"]).unstack(fill_value=0)
    S_ = g["sum"].reindex(columns=[0, 1], fill_value=0).values
    N_ = g["size"].reindex(columns=[0, 1], fill_value=0).values
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        i = rng.integers(0, len(S_), len(S_))
        s, n = S_[i].sum(0), N_[i].sum(0)
        if n[0] and n[1]:
            out.append(s[1] / n[1] - s[0] / n[0])
    return float(np.percentile(out, q)) if out else None


def verdict(zone, rest):
    """the frozen bar. PURE."""
    nz, nr = len(zone), len(rest)
    dz = zone.day.nunique() if nz else 0
    dr = rest.day.nunique() if nr else 0
    if nz < N_MIN or nr < N_MIN or dz < DAYS_MIN or dr < DAYS_MIN:
        return "COLLECTING", f"zone N {nz}/{N_MIN} · {dz}/{DAYS_MIN} days · rest N {nr}/{N_MIN} · {dr}/{DAYS_MIN} days"
    mz, mr = float(zone.pct.mean()), float(rest.pct.mean())
    lb = diff_lb(zone, rest)
    det = (f"zone N {nz} · {dz} d · WR {(zone.pct > 0).mean():.0%} · avg {mz:+.3f} % vs rest N {nr} · {dr} d · avg {mr:+.3f} % · "
           f"zone − rest one-sided 90 % lower bound {(lb if lb is not None else float('nan')):+.3f}")
    if mz <= mr:
        return "RETIRED", det
    if lb is not None and lb > 0:
        return CANDIDATE, det
    return "KEEP OBSERVING", det


def crossing_prefix(sc):
    """the first open-time prefix where zone and rest both meet N / days. PURE."""
    for k in range(1, len(sc) + 1):
        p = sc.iloc[:k]
        z, r = p[p.z == "zone"], p[p.z == "rest"]
        if len(z) >= N_MIN and len(r) >= N_MIN and z.day.nunique() >= DAYS_MIN and r.day.nunique() >= DAYS_MIN:
            return p
    return None


def _row(lab, g):
    if not len(g):
        return f"| {lab} | 0 | – | – | – |"
    return f"| {lab} | {len(g)} | {g.day.nunique()} | {(g.pct > 0).mean():.0%} | {g.pct.mean():+.3f} % |"


def load(paths=None, since=None, feature=recorder_feature):
    a = _W.load(paths, sleeve=EXHAUSTION_SHORT, cols=COLS) if paths is not None else _W.load(sleeve=EXHAUSTION_SHORT, cols=COLS)
    if not len(a):
        return a.assign(pct=[], day=[], z=[], f=[])
    a = a.copy()
    a["pct"] = pd.to_numeric(a.pnl_percentage, errors="coerce")
    a = a[a.pct.notna()].sort_values("o").reset_index(drop=True)
    if since is not None:
        a = a[a.o >= since].reset_index(drop=True)
    a["day"] = a.o.dt.strftime("%Y-%m-%d")
    a["f"] = [feature(p, int(pd.Timestamp(o).floor("min").value // 1_000_000)) for p, o in zip(a.pair, a.o)]
    a["z"] = [zone_of(v) for v in a.f]
    return a


def run(now_ms=None, paths=None, state_path=STATE, since_ms=None, feature=recorder_feature):
    """→ markdown lines. since_ms None → the DECISION_LOG 771 commit + 10 min (not in git → NOT EVALUABLE). state_path None → no write."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 🐋 {LINE} — EXH shorts while top traders cut longs in the 30 min before (registered 2026-12-17, DECISION_LOG {DL}, OBSERVE only)", ""]
    given = since_ms
    if since_ms is None:
        since_ms = _GK.rebased_floor_ms(_GK.dl_deploy_ms(DL, lag_min=10, label=f"{LINE} (DL {DL})"), REBASE_DL)   # 🔁 (794) the later of both
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} / {REBASE_DL} commit is not in git yet; nothing is counted.", ""]
    since = pd.Timestamp(int(since_ms), unit="ms")
    s = load(paths, since=since, feature=feature)
    newest = s.o.max() if len(s) else None
    sc = s[s.z.isin(["zone", "rest"])] if len(s) else s
    zone = sc[sc.z == "zone"] if len(sc) else sc
    rest = sc[sc.z == "rest"] if len(sc) else sc
    uns = s[s.z == "unscored"] if len(s) else s
    rf = s[s.z == "read_fail"] if len(s) else s
    L += [f"Cohort: CLOSED EXHAUSTION_SHORT fills (both universes), opened ≥ {since:%Y-%m-%d %H:%M} UTC "
          f"({'DL ' + str(DL) + ' commit + 10 min' if given is None else 'floor given'}) · booked P&L % · Route B top-trader position change, 30 min.", "",
          "| Group | N | days | WR | avg % |", "|---|---|---|---|---|",
          _row(f"zone (top-trader L/S position Δ ≤ {CUT:g})", zone), _row("rest", rest),
          _row("UNSCORED (no usable recorder rows) — never counted", uns), ""]
    if len(rf):
        L += [f"⚠ Route B unreadable for {len(rf)} fill(s) (S3 / aws read failed) — not counted; no verdict can freeze this run.", ""]
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    rec = st.get(LINE) if ok else None
    if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "at", "run_at"} <= set(rec)):
        L.append(f"⚠ frozen record malformed in {os.path.basename(state_path)} — operator restore needed; no read this run.")
        return L + [""]
    if rec is None and ok and len(sc) and not len(rf):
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
    L += [f"FROZEN: zone = top-trader L/S position ratio change T−30 → T−1 ≤ {CUT:g} · read once when zone and rest each reach N ≥ {N_MIN} on "
          f"≥ {DAYS_MIN} days (RETIRED / {CANDIDATE} / KEEP OBSERVING). Registration evidence (in-sample, POST-HOC — reversed vs its "
          "pre-registered sign, lag rule, never counted): 45 · +1.82 vs 45 · −0.67, t 2.21 < family 2.70; real fills alone +0.04 vs −0.80 "
          "(reports/EXH_ROUTEB_FLOW_2026-12-17.md).", ""]
    return L


def main():
    print("\n".join(run()))


if __name__ == "__main__":
    main()
