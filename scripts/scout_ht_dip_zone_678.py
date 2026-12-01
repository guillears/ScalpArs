#!/usr/bin/env python3
"""🧱✂ Scout — HT DIP ZONE: the WILLY_HT fills the 0.7 cut admits (DECISION_LOG 678, operator 2026-12-01 "cut 0.7, do the adequate tracking of those trades now
admitted … the losers of HT first thing to look is at this now accepted zone"; declared override, PAPER). NEAR_HIGH now refuses only < 0.7 % below the spike high.

ZONE     FRENZY_WILLY_HT fills opened ≥ the DL 678 commit + 10 min whose decision was 0.7 ≤ dip < 1.4 % below the spike high (`entry_frenzy_willy_dip_pct`, the value the
         engine judged; else spike high vs fill price). REST = dip ≥ 1.4 (what traded before). Unreadable dip → UNREAD, listed, in neither group. Operator-closed fills out.
FIRST LOOK AT LOSERS  of all HT losing fills since the cut: how many, and how much of the lost %, sit in the zone — plus whether they ever worked (best < +1 %).
🔒 REVERT (alert only, frozen ONCE in reports/SCOUT_HT_DIP_ZONE_678.json, gitignored): the first 10 zone fills (open order; held while a zone / unread-dip fill opened before the 10th is still OPEN in the newest export — −4 stops book before +6 sales) → average ≤ 0 OR
         WR ≤ 40 % → REVERT CANDIDATE (frenzy_willy_ht_min_dip_pct back to 1.4, operator decides) · else KEEP 0.7. Tighter than HT's own 8–10-fill gates (declared override).
EVIDENCE two rebuilds 2025–26 union 100 · 38 % · −0.24 (90 % CI −1.07 … +0.63) vs ≥ 1.4 % 322 · 41 % · +0.09; 2021–24 19 · +0.19 / 116 · −0.29 (with unknown cap);
         < 0.7 % 31 · −2.3 / 32 · −2.0 (stays refused). Real by the engine's dip 6 · 67 % · +2.6. Earlier run: cut 0.7 DCR −0.05 → −0.12, DD −59 → −72.
Booked % = the bot's own (fees + funding). BEFORE → AFTER = HT without the zone fills vs with them, one size (today's 0.75 × 5× ≈ 0.914 of the account), same fills.
Usage: venv/bin/python -I scripts/scout_ht_dip_zone_678.py"""
import os
import sys
import time

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_gatekit as _GK                 # noqa: E402
import scout_exh_wide_585 as _W             # noqa: E402  (shared orders loader)
import scout_b1h_negflank as NF             # noqa: E402  (frozen-state load / save)
import export_glob as _EG                   # noqa: E402

DL, HT = 678, "FRENZY_WILLY_HT"
LO, HI = 0.7, 1.4                           # FROZEN zone
N_GATE, WR_MAX, SIZE = 10, 40.0, 0.9140625
STATE = os.path.join(_R, "reports", "SCOUT_HT_DIP_ZONE_678.json")
KEY = "ZONE@608"                            # HT's +6 / −4 exit era
COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "pnl", "close_reason", "entry_price", "peak_pnl",
        "entry_frenzy_willy_dip_pct", "entry_frenzy_willy_spike_high", "frenzy_willy_tp_target_pct")


def dip_of(r):
    d = pd.to_numeric(pd.Series([getattr(r, "entry_frenzy_willy_dip_pct", None), getattr(r, "entry_frenzy_willy_spike_high", None), getattr(r, "entry_price", None)]), errors="coerce")
    if np.isfinite(d[0]):
        return float(d[0])
    return float((d[1] - d[2]) / d[1] * 100) if np.isfinite(d[1]) and d[1] > 0 and np.isfinite(d[2]) else None


def group_of(dip):
    """ZONE · REST · CORE (< 0.7: the filter was off or could not read it) · UNREAD. Pure."""
    if dip is None or not np.isfinite(dip):
        return "UNREAD"
    return "REST" if dip >= HI else "ZONE" if dip >= LO else "CORE"


def txt(x):
    x = [float(v) for v in x]
    if not x:
        return "none yet"
    wo = (sum(x) - max(x)) / (len(x) - 1) if len(x) > 1 else float("nan")
    return f"{len(x)} · {np.mean([v > 0 for v in x]) * 100:.0f} % wins · avg {np.mean(x):+.2f} % · without best {wo:+.2f} · Σ {sum(x):+.1f}"


def gate(x):
    """x = the zone fills' booked % in open order → (state, text). Read once at N_GATE. Pure."""
    if len(x) < N_GATE:
        return "COLLECTING", f"⏳ {len(x)}/{N_GATE} zone fills" + (f" · so far {txt(x)}" if len(x) else "")
    y = [float(v) for v in x[:N_GATE]]
    bad = float(np.mean(y)) <= 0 or np.mean([v > 0 for v in y]) * 100 <= WR_MAX + 1e-9
    return ("REVERT CANDIDATE" if bad else "KEEP 0.7"), f"first {N_GATE} zone fills: {txt(y)} → " + ("set frenzy_willy_ht_min_dip_pct back to 1.4 (operator decides)" if bad else "keep the 0.7 cut")


def dcr(f, days):
    """one-size daily compound % over EVERY day of `days` (the same calendar for both sides; 0 on no-fill days) + max drawdown %. f has c (close), p (%)."""
    d = (f.p * SIZE / 100).groupby(f.c.dt.floor("D")).sum().reindex(days, fill_value=0.0)
    e = np.r_[1.0, (1 + d).cumprod()]
    return f"DCR {(max(e[-1], 1e-9) ** (1 / len(d)) - 1) * 100:+.2f} %/day · max DD {(e / np.maximum.accumulate(e) - 1).min() * 100:.0f} % ({len(d)} days)"


def open_fills(paths=None):
    """HT rows still OPEN (never seen CLOSED in a later export) → frame with o, dip. The orders exports, oldest first."""
    paths = paths if paths is not None else sorted({p for pat in _W.PATTERNS for p in _EG.glob_exports(pat)}, key=os.path.getmtime)
    fr = []
    for p in paths:
        try:
            fr.append(pd.read_csv(p, low_memory=False, usecols=lambda c: c in COLS))
        except Exception:
            continue
    if not fr:
        return pd.DataFrame(columns=["o", "dip"])
    a = pd.concat(fr, ignore_index=True).reindex(columns=list(COLS))
    a = a.assign(_c=(a.status.astype(str) == "CLOSED").astype(int), _i=range(len(a))).sort_values(["_c", "_i"]).drop_duplicates(["opened_at", "pair", "direction"], keep="last")
    a = a[(a.status.astype(str) == "OPEN") & (a.entry_strategy.astype(str) == HT)].copy()
    a["o"] = pd.to_datetime(a.opened_at.astype(str).str[:19], errors="coerce")
    a["dip"] = [dip_of(r) for r in a.itertuples()]
    return a[a.o.notna()]


def report(frame=None, open_frame=None, since_ms=None, state_path=STATE, now_ms=None, freeze=True):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 🧱✂ HT DIP ZONE — the fills the 0.7 cut admits (DECISION_LOG {DL}, declared override; FIRST thing to read when HT loses)", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL, lag_min=10, label="HT dip zone")
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted.", ""]
    f = (_W.load(sleeve=HT, cols=COLS) if frame is None else frame).copy()
    f = f[f.o >= pd.Timestamp(int(since_ms), unit="ms")] if len(f) else f
    f["p"] = pd.to_numeric(f.pnl_percentage, errors="coerce") if len(f) else []
    f = f[f.p.notna()]
    f["dip"] = [dip_of(r) for r in f.itertuples()]
    f["grp"] = [group_of(d) for d in f.dip]
    f["c"] = pd.to_datetime(f.closed_at.astype(str).str[:19], errors="coerce")
    f = f.sort_values("o").reset_index(drop=True)
    z, r = f[f.grp == "ZONE"], f[f.grp == "REST"]
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    rec = st.get(KEY) if ok else None
    if rec is not None and not (isinstance(rec, dict) and rec.get("state")):
        L.append("  ⚠ frozen record malformed — operator restore needed; no read this run.")
        rec, ok = None, False
    s, t = gate(list(z.p))
    op = open_fills() if (open_frame is None and frame is None) else (open_frame if open_frame is not None else pd.DataFrame(columns=["o", "dip"]))
    wait = 0
    if s != "COLLECTING" and rec is None and len(op):
        edge = z.o.iloc[N_GATE - 1]
        wait = int(sum(1 for o_, d_ in zip(op.o, op.dip) if o_ >= pd.Timestamp(int(since_ms), unit="ms") and o_ <= edge and group_of(d_) in ("ZONE", "UNREAD")))
        if wait:
            t = f"⏸ {wait} zone fill(s) opened before the 10th still OPEN — the read waits · " + t
    if rec is None and ok and freeze and s != "COLLECTING" and not wait:
        rec = dict(state=s, detail=t, at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
        if state_path:
            st[KEY] = rec
            NF.du_save_state(st, state_path)
    L.append(f"  **FROZEN ({rec['at']}): {rec['state']}** — {rec['detail']}" if rec else f"  **{s}** — {t}")
    lo = f[f.p <= 0]
    if len(lo):
        lz = lo[lo.grp == "ZONE"]
        nw = pd.to_numeric(lz.peak_pnl, errors="coerce") < 1.0
        L.append(f"  🔎 FIRST LOOK — HT losers since the cut: {len(lo)} · in the zone **{len(lz)}** ({len(lz) / len(lo) * 100:.0f} %) · lost {lz.p.sum():+.1f} of {lo.p.sum():+.1f} points"
                 f" · zone share of all HT fills {len(z)}/{len(f)} · zone losers that never reached +1 %: {int(nw.sum())}")
    else:
        L.append(f"  🔎 FIRST LOOK — no HT loser since the cut ({len(f)} fills)")
    L += [f"     zone 0.7–1.4 % (newly admitted): {txt(z.p)}", f"     rest ≥ 1.4 %: {txt(r.p)}"]
    for g, nm in (("CORE", "< 0.7 % (should be refused — unreadable high or the filter off)"), ("UNREAD", "dip unreadable")):
        if (f.grp == g).any():
            L.append(f"     {nm}: {txt(f.p[f.grp == g])}")
    if len(f):
        days = pd.date_range(max(pd.Timestamp(int(since_ms), unit="ms"), f.o.min()).floor("D"), max(f.c.max(), f.o.max()).floor("D"))
        L.append(f"     HT without the zone: {dcr(f[f.grp != 'ZONE'], days)} → with it: {dcr(f, days)}")
    return L + [""]


if __name__ == "__main__":
    print("\n".join(report()))
