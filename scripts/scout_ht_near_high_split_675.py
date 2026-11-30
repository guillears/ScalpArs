#!/usr/bin/env python3
"""🧱✂ Scout — HT NEAR_HIGH split (registered 2026-11-30, DECISION_LOG 675; OBSERVE ONLY — never changes config; public Binance data through the blocked-trade pricer).

WHY        operator 11-30 ("maybe it's a wrong filter, and we are killing HT sleeve by not having trades" → "register the split, we will keep
           collecting data then we decide"). WILLY_HT_NEAR_HIGH (DL 594) refuses an HT entry whose decision price is < 1.4 % below the spike high.
           Study scripts/HT_NEAR_HIGH_REVIEW_2026-11-30.py (FAILED_SPIKE and BURST passed, TP +6 / SL −4 / 24 h):
             backtest dip 0–0.7 %: 31 · 19 % · −2.26 (CI −3.46 … −0.72) · 0.7–1.4 %: 82 · 37 % · −0.43 (−1.50 … +0.63; 2026-H2 31 · −1.14) ·
             ≥ 1.4 % (kept): 260 · −0.02; cut 0.7 instead of 1.4: DCR −0.05 → −0.12 %/day, max DD −59 → −72
             real (own stamps, rebuilt dip for old fills): 0.7–1.4 %: 6 · 67 % · +2.6 (3 fills before the filter 1 W / 2 L, 3 refusals 3 W) ·
             < 0.7 %: 3 · 0 W. Post-hoc slice → OBSERVE, the cut stays 1.4.
LINE       every FRENZY_WILLY_HT refusal whose ONLY line is WILLY_HT_NEAR_HIGH (FAILED_SPIKE refusals stay refused under a 0.7 cut). The engine never
           runs the BURST check on a refused setup, so "only NEAR_HIGH" = BURST not judged: this scout recomputes it (services.frenzy pre_vol15_vs60 /
           cloc15 on the 75 one-minute bars before the decision minute, watch_filters.ht_burst_state): "zone" → BURST, listed, never counted · "unread"
           → counted (the engine fails open). Split by the dip recomputed from the decision price and the spike high (unrounded; stamp as fallback):
           SLICE 0.7 ≤ dip < 1.4 · CORE dip < 0.7 · no dip → UNSCORED. SLICE, CORE and unscored rows shadow separately (a CORE refusal would never hold
           the coin); a refusal inside an earlier counted SLICE one is listed, not counted.
           🟠 Upper bound: FUNDING_GUARD, the depth guard, order-stage lateness / price moves, slots and later real fills on the coin are not modelled.
COHORT     the whole history since the filter was armed (DL 594, 2026-11-19) — refusals before the DL 675 commit + 10 min are in-sample (they motivated
           the line) and are shown apart.
PRICE      scripts/scout_blocked_filters.py (decision + 8 s, 0.10 % slip, HT's live exit, its store) — the same ruler as the NEAR_HIGH revert gate.
FROZEN BAR read ONCE at the first prefix (refusal order) with SLICE N ≥ 10 priced on ≥ 5 UTC days of which ≥ 5 fresh (no earlier SLICE refusal pending):
           SLICE avg > 0 AND the fresh SLICE avg > 0 → CUT 0.7 CANDIDATE (operator decides; never automatic) · else KEEP 1.4. Frozen per exit era (key
           SLICE@608) with the live cut and switches stored; a later cut or exit stops the line (registry pins the cut, the FAILED_SPIKE and BURST
           switches). Only a SLICE row not priced / not burst-read yet (or NOT_EVALUABLE < 48 h past its horizon) at or before the crossing holds it; a
           run without fetching never freezes. The DL 594 revert gate (15 refusals, absolute) is separate and unchanged.
STATE      reports/SCOUT_HT_NEAR_HIGH_SPLIT_675.json (gitignored).
Usage: venv/bin/python -I scripts/scout_ht_near_high_split_675.py"""
import math
import os
import sys
import time

import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_gatekit as _GK                     # noqa: E402
import scout_b1h_negflank as NF                 # noqa: E402
import scout_blocked_filters as SB              # noqa: E402  (the pricer, its store, its loader)
import scout_long_stop4 as LS                   # noqa: E402  (budgeted, cached public fapi klines)
from services.frenzy import cloc15, pre_vol15_vs60            # noqa: E402
from services.watch_filters import ht_burst_state             # noqa: E402

DL, LINE = 675, "WILLY_HT_NEAR_HIGH"
SLEEVE = "FRENZY_WILLY_HT"
CUT_LOW, CUT_NOW = 0.7, 1.4                     # FROZEN split: CORE < 0.7 ≤ SLICE < 1.4 (the armed cut)
N_MIN, DAYS_MIN, FRESH_MIN = 10, 5, 5
CANDIDATE = "CUT 0.7 CANDIDATE (operator decides; never automatic)"
SINCE = int(pd.Timestamp("2026-11-19").value // 10**6)       # the filter's arming day
STATE = os.path.join(_R, "reports", "SCOUT_HT_NEAR_HIGH_SPLIT_675.json")
KEY = "SLICE@608"
MIN, STALE_H = 60_000, 48
CFG_KEYS = ("frenzy_willy_ht_min_dip_pct", "watch_block_willy_ht_failed_spike", "frenzy_willy_ht_burst_rejection_enabled")


def dip_of(price, snap):
    """(H − price) ÷ H × 100 from the decision row, else the rounded stamp; None when unreadable. Pure."""
    h, p = SB._f((snap or {}).get("entry_frenzy_willy_spike_high")), SB._f(price)
    if h and h > 0 and p:
        return (h - p) / h * 100                      # unrounded, the value the engine judged
    return SB._f((snap or {}).get("entry_frenzy_willy_dip_pct"))


def group_of(dip):
    """'CORE' (< 0.7) · 'SLICE' (0.7 … < 1.4) · None (≥ 1.4 or unreadable: not this line's to judge). Pure."""
    if dip is None or not math.isfinite(dip) or dip >= CUT_NOW:
        return None
    return "SLICE" if dip >= CUT_LOW else "CORE"


def cohort(B):
    """the sole-NEAR_HIGH refusals with a group + whether the engine's dip was readable. Pure."""
    if not len(B):
        return B.assign(dip=[], grp=[])
    b = B[(B.sleeve == SLEEVE) & (B.lines.astype(str) == LINE)].copy()
    b["dip"] = [dip_of(p, s) for p, s in zip(b.price, b.snap)]
    b["grp"] = [group_of(x) for x in b.dip]
    return b.reset_index(drop=True)


def burst_of(pair, t_ms, bud, now_ms, fetch=True, klines=None):
    """the BURST check a 0.7-cut trade would meet: 'zone' / 'rest' / 'unread' / None (1m bars not read yet → retried, holds the freeze)."""
    m0 = int(t_ms) // MIN * MIN
    start = m0 - 75 * MIN
    rows = klines(pair, start) if klines else LS.fapi_klines(pair, "1m", start, 75, bud, LS.CACHE, now_ms, fetch=fetch)
    if rows is None or (len(rows) < 75 and now_ms < m0 + 48 * 3_600_000):
        return None
    return ht_burst_state(pre_vol15_vs60(rows, m0), cloc15(rows, m0))


def crossing(sl, since, now_ms=None, horizon_ms=SB.DAY + 2 * MIN, hold=()):
    """the first refusal-order prefix of counted PRICED SLICE rows (burst 'rest' / 'unread') with N ≥ 10 on ≥ 5 days and ≥ 5 fresh, and no earlier
    SLICE row still open to change (PENDING · burst not read · NOT_EVALUABLE < 48 h past its horizon). → DataFrame or None. Pure."""
    now_ms = 2**62 if now_ms is None else now_ms
    n = sl[(sl.status == "PRICED") & sl.counted]
    for k in range(N_MIN, len(n) + 1):
        q = n.iloc[:k]
        if q.day.nunique() >= DAYS_MIN and (q.t_ms >= since).sum() >= FRESH_MIN:
            before = sl[sl.te <= q.te.max()]
            late = (before.status == "NOT_EVALUABLE") & (now_ms < before.te + horizon_ms + STALE_H * 3_600_000)
            if ((before.status == "PENDING") | before.burst.isna() | late).any():
                return None
            return q
    return None


def verdict(q):
    fr = q[q.fresh]
    old = q[~q.fresh]
    ok = float(q.pct.mean()) > 0 and len(fr) > 0 and float(fr.pct.mean()) > 0
    return (CANDIDATE if ok else "KEEP 1.4",
            f"SLICE N {len(q)} on {q.day.nunique()} d · WR {(q.pct > 0).mean():.0%} · avg {q.pct.mean():+.2f} % · fresh {len(fr)} avg {fr.pct.mean() if len(fr) else float('nan'):+.2f} % · in-sample {len(old)} avg "
            f"{old.pct.mean() if len(old) else float('nan'):+.2f} %")


def _row(n, g):
    p = g[g.status == "PRICED"] if len(g) else g
    if not len(p):
        return f"| {n} | 0 | – | – | – | – |"
    return f"| {n} | {len(p)} | {p.day.nunique()} | {(p.pct > 0).mean():.0%} | {p.pct.mean():+.2f} % | {p.pct.sum():+.1f} |"


def _cfg():
    t = SB.th()
    return dict({k: t.get(k) for k in CFG_KEYS}, era=SB.era_of(SLEEVE, t))


def run(now_ms=None, dec_paths=None, state_path=STATE, store_path=SB.STORE, since_ms=None, fetch=True, price_fetch=None, freeze=None, klines=None, cfg=None):
    """freeze None → only when fetch is on (a run that cannot price never freezes); the opportunity scout passes price_fetch False
    (scout_blocked_filters just priced the same keys — a second fetch would spend its retry budget); the 1m BURST reads keep their own budget."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    freeze = fetch if freeze is None else freeze
    price_fetch = fetch if price_fetch is None else price_fetch
    cfg = _cfg() if cfg is None else cfg
    L = [f"## 🧱✂ HT NEAR_HIGH split — refusals 0.7–1.4 % under the spike high apart from < 0.7 % (registered 2026-11-30, DECISION_LOG {DL}, OBSERVE only)", ""]
    b = cohort(SB.load_blocked(dec_paths, SINCE))
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL, lag_min=10, label=f"HT NEAR_HIGH split (DL {DL})")
    since = int(since_ms) if since_ms is not None else 2**62
    if not len(b):
        return L + ["No sole NEAR_HIGH refusal in the decisions exports yet.", ""]
    b = SB.price_all(b, now_ms, fetch=price_fetch, store_path=store_path)
    bud = LS.Budget()
    b["burst"] = [burst_of(p, t, bud, now_ms, fetch, klines) for p, t in zip(b.pair, b.t_ms)]
    b["counted"] = b.burst.isin(["rest", "unread"])
    b["grp2"] = [("BURST" if x == "zone" else (g if g is not None and g == g else "NONE")) for x, g in zip(b.burst, b.grp)]
    b = pd.concat([SB.shadow_episodes(g) for _, g in b.groupby("grp2", sort=False)], ignore_index=True) if len(b) else b   # each group shadows itself only
    b["fresh"] = b.t_ms >= since
    b["pct"] = pd.to_numeric(b.pct, errors="coerce")
    b = b.sort_values("te").reset_index(drop=True)
    sl, core, bz, none = (b[b.grp2 == g] for g in ("SLICE", "CORE", "BURST", "NONE"))
    ne = b[b.status == "NOT_EVALUABLE"]
    L += [f"Sole-NEAR_HIGH refusals since 2026-11-19: {len(b)} · priced {int((b.status == 'PRICED').sum())} · pending {int((b.status == 'PENDING').sum())} · not evaluable {len(ne)} · shadowed "
          f"{int((b.status == 'SHADOWED').sum())} · " + ("🟠 refused before the DL 675 commit = in-sample" if since_ms is not None else "🟠 commit not in git yet: all in-sample"), "",
          "| Group | N priced | days | WR | avg % | Σ % |", "|---|---|---|---|---|---|", _row("SLICE (0.7 ≤ dip < 1.4) — what a 0.7 cut would add (upper bound)", sl),
          _row("…fresh only", sl[sl.fresh]), _row("CORE (dip < 0.7) — stays refused", core), _row("…fresh only", core[core.fresh])]
    if len(bz):
        L.append(_row("would meet BURST_REJECTION — never counted", bz))
    if len(none):
        L.append(_row("not scored (no dip / ≥ 1.4)", none))
    if len(ne):
        L.append("Not evaluable: " + " · ".join(f"{p} {pd.Timestamp(t, unit='ms'):%m-%d %H:%M}" for p, t in zip(ne.pair, ne.te)))
    drift = cfg.get("frenzy_willy_ht_min_dip_pct") not in (None, CUT_NOW)
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    rec = st.get(KEY) if ok else None
    if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "at"} <= set(rec)):
        L.append("⚠ frozen record malformed — operator restore needed; no read this run.")
        rec = None
    elif rec is None and ok and freeze and since_ms is not None and not drift:
        q = crossing(sl, since, now_ms)
        if q is not None:
            s, d = verdict(q)
            rec = dict(state=s, detail=d, at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"), cfg=cfg)
            if state_path:
                st[KEY] = rec
                NF.du_save_state(st, state_path)
    p = sl[(sl.status == "PRICED") & sl.counted]
    pend = int((sl.status == "PENDING").sum() + sl.burst.isna().sum())
    L += ["", (f"Frozen verdict: **{rec['state']}** ({rec['detail']}; {rec['at']})" if rec else
               f"Now: ⏳ COLLECTING — SLICE {len(p)}/{N_MIN} priced on {p.day.nunique() if len(p) else 0}/{DAYS_MIN} days · fresh {int(p.fresh.sum()) if len(p) else 0}/{FRESH_MIN}" + (f" · {pend} pending" if pend else ""))]
    if drift:
        L.append(f"⚠ the live cut is {cfg.get('frenzy_willy_ht_min_dip_pct')}, not {CUT_NOW:g}: CUT CHANGED, the line stops (operator re-registers it if wanted).")
    if rec and rec.get("cfg") not in (None, cfg):
        L.append("⚠ the HT exit or an HT filter switch changed since the frozen read — read it as history only.")
    if bud.stop:
        L.append(f"⚠ 1m reads stopped: {bud.why} (the BURST check of some refusals waits).")
    if not ok:
        L.append(f"⚠ frozen state corrupt — operator restore needed ({os.path.basename(state_path)}.*.bad); freezing skipped this run.")
    L += [f"FROZEN: CORE dip < {CUT_LOW:g} · SLICE {CUT_LOW:g} ≤ dip < {CUT_NOW:g} · BURST refusals out · read once at SLICE N ≥ {N_MIN} on ≥ {DAYS_MIN} days incl. ≥ {FRESH_MIN} fresh: avg > 0 and fresh avg > 0 → "
          f"{CANDIDATE} · else KEEP 1.4. Not modelled: funding guard, depth guard, late / price-moved refusals, slots (SLICE is an upper bound). Backtest prior (never counted): slice 82 · −0.43 (2026-H2 31 · "
          "−1.14) · core 31 · −2.26; real slice 6 · +2.6 (in-sample).", ""]
    return L


def main():
    print("\n".join(run(fetch="--no-fetch" not in sys.argv)))


if __name__ == "__main__":
    main()
