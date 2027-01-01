#!/usr/bin/env python3
"""💧 Scout — HT ON A THIN COIN (DECISION_LOG 873, operator 2026-12-31 "yes, add the HT volume item"; OBSERVE only, alert only: no trade is refused or changed).

THEORY   HT buys the dip under a spike: it needs new buyers to come back. A coin with little 24 h volume has fewer of them, and the spike itself was easier to make.
LINES    HT fills (FRENZY_WILLY_HT, operator-closed out) opened ≥ the DL 873 commit + 10 min, from the entry stamps (cuts FROZEN, never re-fit):
         VOLUME  entry_pair_volume_24h_usd < $130M (the volume ENCORE_LONG already asks for)
         BOTH    the same AND entry_ema50_slope < 1.5 (the 5m EMA50 rose less than 1.5 % over its last 12 bars)
         A missing stamp → UNREAD for that line: listed, never counted.
🔒 BAR   per line, read ONCE at the first 15 cases (and ≥ 8 UTC open days; the prefix grows until both hold), after every HT trade opened up to the last of them has
         had its 24 h (an HT closes within 24 h: winners close first): average < 0 AND below the other HT fills of the same window AND no coin or day ≥ 50 % of the
         lost points → FILTER CANDIDATE (operator decides; never automatic; it must still pass the expectancy filter bar of CLAUDE.md) · anything else → RETIRED. Frozen in reports/SCOUT_HT_LOW_VOLUME_873.json (gitignored).
EVIDENCE (reports/HT_WILLY_LEADS_2026-12-31.md) VOLUME: backtest 129 skipped · 40 % · −0.14, refused signals 427 · −0.87 vs 305 · +0.13 (p 0.002), but the real
         master fills it skips WON (22 · 59 % · +1.95). BOTH: backtest 51 · 25 % · −1.62, not confirmed on refused signals (p 0.34). The sides disagree → watch.
Usage: venv/bin/python -I scripts/scout_ht_low_volume_873.py"""
import os
import sys
import time

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
import scout_gatekit as _GK                 # noqa: E402
import scout_exh_wide_585 as _W             # noqa: E402  (shared orders loader)
import scout_b1h_negflank as NF             # noqa: E402  (frozen-state load / save)

DL, HT = 873, "FRENZY_WILLY_HT"
VOL_MAX, SLOPE_MAX = 130e6, 1.5             # FROZEN cuts
N_MIN, DAYS_MIN, SHARE_MAX, HOLD_H = 15, 8, 0.50, 24
LINES = ("VOLUME", "BOTH")
LABEL = {"VOLUME": "24 h volume < $130M", "BOTH": "… and EMA50 up < 1.5 % in the hour"}
COLS = ("opened_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", "entry_pair_volume_24h_usd", "entry_ema50_slope")
STATE = os.path.join(os.path.dirname(_D), "reports", "SCOUT_HT_LOW_VOLUME_873.json")


def zone_of(line, vol, slope):
    """zone · rest · unread. BOTH is decided by one leg alone when that leg already fails. Pure."""
    v = None if vol is None or not np.isfinite(vol) or vol <= 0 else vol < VOL_MAX
    if line == "VOLUME":
        return "unread" if v is None else "zone" if v else "rest"
    s = None if slope is None or not np.isfinite(slope) else slope < SLOPE_MAX
    if v is False or s is False:
        return "rest"
    return "unread" if v is None or s is None else "zone"


def txt(x):
    x = [float(v) for v in x]
    return f"{len(x)} · {np.mean([v > 0 for v in x]) * 100:.0f} % wins · avg {np.mean(x):+.2f} %" if x else "none yet"


def top_share(z, by):
    """largest share of the lost points held by one `by` value (0 when nothing was lost). Pure."""
    lo = z[z.p < 0]
    return float(lo.groupby(by).p.sum().min() / lo.p.sum()) if len(lo) else 0.0


def crossing(f, zcol):
    """the open-order prefix of f at which the line first has N_MIN zone fills on ≥ DAYS_MIN days; None = not yet. Pure."""
    n, days = 0, set()
    for k, (g, d) in enumerate(zip(f[zcol], f.day), 1):
        if g == "zone":
            n += 1
            days.add(d)
            if n >= N_MIN and len(days) >= DAYS_MIN:
                return f.iloc[:k]
    return None


def verdict(z, r):
    """the frozen bar on the zone / rest fills of the crossing prefix. No other HT fill to compare with → never a candidate. Pure."""
    mz = float(z.p.mean())
    sp, sd = top_share(z, "pair"), top_share(z, "day")
    det = f"zone {txt(z.p)} vs other HT {txt(r.p)} · top coin {sp:.0%} / top day {sd:.0%} of the lost points"
    bad = mz < 0 and len(r) > 0 and mz < float(r.p.mean()) and sp < SHARE_MAX and sd < SHARE_MAX
    return ("FILTER CANDIDATE (operator decides; still needs the expectancy filter bar)" if bad else "RETIRED"), det


def _newest(paths=None):
    """open time of the newest trade (any sleeve, any status) in the orders exports: how far the data reaches."""
    paths = paths if paths is not None else [p for pat in _W.PATTERNS for p in _W._EG.glob_exports(pat)]
    best = pd.Timestamp(0)
    for p in paths:
        try:
            m = pd.to_datetime(pd.read_csv(p, usecols=["opened_at"]).opened_at.astype(str).str[:19], errors="coerce").max()
        except Exception:
            continue
        best = m if pd.notna(m) and m > best else best
    return best


def run(now_ms=None, paths=None, state_path=STATE, since_ms=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    L = [f"## 💧 HT ON A THIN COIN — < $130M in 24 h (DECISION_LOG {DL}, OBSERVE only)", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL, lag_min=10, label="HT thin coin")
    if since_ms is None:
        return L + [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted.", ""]
    f = _W.load(paths, sleeve=HT, cols=COLS)
    f["o"] = pd.to_datetime(f.o)                # no readable export → an empty text column
    f = f[f.o >= pd.Timestamp(int(since_ms), unit="ms")].copy()
    f["p"] = pd.to_numeric(f.pnl_percentage, errors="coerce")
    f = f[f.p.notna()].reset_index(drop=True)
    f["day"] = f.o.dt.strftime("%Y-%m-%d")
    vol, slope = (pd.to_numeric(f[c], errors="coerce") for c in COLS[-2:])
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    for ln in LINES:
        f[ln] = [zone_of(ln, v, s) for v, s in zip(vol, slope)]
        z, r, u = (f[f[ln] == g] for g in ("zone", "rest", "unread"))
        L.append(f"  **{LABEL[ln]}**: {txt(z.p)} · other HT: {txt(r.p)}" + (f" · unread {len(u)}" if len(u) else ""))
        rec = st.get(ln) if ok else None
        if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "at"} <= set(rec)):
            L.append("     ⚠ frozen record malformed — operator restore needed; no read this run.")
            continue
        pre = crossing(f, ln) if rec is None else None
        if rec is None and pre is None:
            L.append(f"     ⏳ {len(z)}/{N_MIN} cases · {z.day.nunique()}/{DAYS_MIN} days")
            continue
        if rec is None and _newest(paths) < pre.o.max() + pd.Timedelta(hours=HOLD_H):
            L.append(f"     ⏸ {N_MIN} cases reached — the read waits for an export with trades {HOLD_H} h later")
            continue
        if rec is None:
            s, det = verdict(pre[pre[ln] == "zone"], pre[pre[ln] == "rest"])
            rec = dict(state=s, detail=det, at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
            if ok and state_path:
                st[ln] = rec
                NF.du_save_state(st, state_path)
        L.append(f"     **{'FROZEN' if ok and state_path else 'NOT FROZEN'} ({rec['at']}): {rec['state']}** — {rec['detail']}")
    if not ok:
        L.append(f"  ⚠ frozen state corrupt — operator restore needed ({os.path.basename(state_path)}.*.bad); nothing is frozen this run.")
    return L + [""]


if __name__ == "__main__":
    print("\n".join(run()))
