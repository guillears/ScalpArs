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
📉 ZONE × BTC 1 h — OBSERVE line (DECISION_LOG 799, operator 2026-12-20 "add the BTC 1h watch line for the HT zone"; evidence reports/HT_LOSERS_CROWD2D_2026-12-20.md §6, pre-registered
         Z4 in reports/HT_CROWD2D_2026-12-20_PREREG.md Addendum 1): zone fills opened ≥ the DL 799 commit + 10 min, split by BTC's return over the hour before the fill
         (close of the last 5m bar closed before the fill vs the close 12 bars earlier — the backtest's b_ret1h): DOWN = ≤ 0 · UP = > 0 · unreadable → UNREAD (never counted).
         Backtest zone DOWN 2025 13 · 31 % · −1.35 / 2026 25 · 28 % · −1.25 vs UP +1.26 / −0.38 — family-wise p 0.52 (fails confidence only → observe). Market-wide → DAY units.
         🔒 BAR (frozen once, key BTC1H@608 in the same state file; alert only): at ≥ 8 DOWN fills on ≥ 6 distinct UTC days → DOWN avg < 0 AND below the UP fills' avg of the
         same window AND no single day ≥ 50 % of the DOWN loss → FILTER CANDIDATE (operator decides; never automatic) · DOWN avg ≥ 0 → RETIRED · else KEEP OBSERVING (read once more
         at 15 DOWN fills, then retired). Never re-fit the 0 cut. Pace ≈ one zone fill / 4–6 days, half DOWN → months.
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
DL_B1H, KEY_B1H = 799, "BTC1H@608"          # 📉 (799) zone × BTC 1 h observe line
B1H_N, B1H_DAYS, B1H_N2 = 8, 6, 15
B1H_V3 = -0.20                                # 📉 (799) display-only sub-row: BTC fell > 0.20 % (DL 798 Addendum 3 V3, post-hoc)
M5 = 300_000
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


def btc_ret1h(o_ms, m5):
    """BTC % over the hour before a fill: close of the last 5m bar CLOSED before o_ms vs the close 12 bars earlier. m5 has open_time (ms), c. None = unreadable. Pure."""
    if m5 is None or not len(m5) or o_ms is None:
        return None
    b0 = (int(o_ms) // M5) * M5 - M5
    s = pd.Series(pd.to_numeric(m5.c, errors="coerce").values, index=pd.to_numeric(m5.open_time, errors="coerce").astype("int64").values)
    a, b = s.get(b0), s.get(b0 - 12 * M5)
    if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)) or b <= 0:
        return None
    return float((a / b - 1) * 100)


def b1h_bar(down, up, days, final=False):
    """down / up = booked % lists (DOWN / UP zone fills, same window); days = the DOWN fills' UTC OPEN dates (the signal day). No UP fill → never FILTER CANDIDATE. → (state, text). Pure."""
    nd = len(set(days))
    if len(down) < (B1H_N2 if final else B1H_N) or nd < B1H_DAYS:
        return "COLLECTING", f"⏳ DOWN {len(down)}/{B1H_N2 if final else B1H_N} fills · {nd}/{B1H_DAYS} days"
    dv, uv = float(np.mean(down)), (float(np.mean(up)) if len(up) else float("nan"))
    if dv >= 0:
        return "RETIRED", f"DOWN avg {dv:+.2f} ≥ 0 — BTC falling does not hurt the zone; line retired"
    loss = pd.Series([v for v in down if v < 0], index=[d for v, d in zip(down, days) if v < 0])
    top = float(loss.groupby(level=0).sum().min() / loss.sum()) if len(loss) else 0.0
    if np.isfinite(uv) and dv < uv and top < 0.5:   # (799 deep review) no UP fills = nothing to compare → never a candidate
        return "FILTER CANDIDATE", f"DOWN avg {dv:+.2f} < 0 and below UP {uv:+.2f}, top day {top:.0%} of the loss → refuse zone fills while BTC fell over the last hour (operator decides)"
    return ("RETIRED" if final else "KEEP OBSERVING"), f"DOWN avg {dv:+.2f} vs UP {uv:+.2f} · top day {top:.0%} of the loss — the bar is not met" + ("" if final else f"; one more read at {B1H_N2} DOWN fills")


def b1h_section(z, now_ms, st, ok, state_path, freeze=True, m5=None, since_ms=None):
    """📉 (799) the zone × BTC 1 h observe line. z = zone fills (o, p, c). Returns lines; may freeze KEY_B1H in st."""
    L = [f"  📉 ZONE × BTC 1 h (DECISION_LOG {DL_B1H}, OBSERVE — zone fills split by BTC's return over the hour before the fill; DOWN = ≤ 0):"]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL_B1H, lag_min=10, label="HT zone BTC 1h")
    if since_ms is None:
        return L + [f"     ⚠ NOT EVALUABLE — the DECISION_LOG {DL_B1H} commit is not in git yet; nothing is counted."]
    w = z[z.o >= pd.Timestamp(int(since_ms), unit="ms")].copy()
    notes = []
    if m5 is None and len(w):
        need = int(w.o.max().value // 10**6)
        try:
            m5, _d1, notes = NF.load_btc(need, now_ms, fetch=True, budget_s=15.0)
        except Exception as e:                         # display only — the line waits
            m5, notes = None, [f"BTC 5m read failed ({str(e)[:80]})"]
    w["b"] = [btc_ret1h(int(o.value // 10**6), m5) for o in w.o]
    dn, up, un = w[w.b.notna() & (w.b <= 0)], w[w.b.notna() & (w.b > 0)], w[w.b.isna()]
    v3 = w[w.b.notna() & (w.b < B1H_V3)]
    L += [f"     DOWN: {txt(dn.p)}", f"       of which BTC fell > {abs(B1H_V3):.2f} % (V3, DL 798 Add. 3 — post-hoc, display only, no bar): {txt(v3.p)}", f"     UP:   {txt(up.p)}"] + ([f"     UNREAD (BTC 1 h not readable, never counted): {len(un)}"] if len(un) else [])
    rec = st.get(KEY_B1H) if ok else None
    first = rec.get("first") if isinstance(rec, dict) else None
    final = isinstance(first, dict) and first.get("state") == "KEEP OBSERVING"
    s, t = b1h_bar(list(dn.p), list(up.p), list(dn.o.dt.strftime("%Y-%m-%d") if len(dn) else []), final=final)
    done = isinstance(rec, dict) and rec.get("state") in ("FILTER CANDIDATE", "RETIRED")
    if not done and ok and freeze and s != "COLLECTING" and not len(un):
        new = dict(state=s, detail=t, at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
        if s == "KEEP OBSERVING":
            new["first"] = dict(state=s, detail=t, at=new["at"])
        elif final:
            new["first"] = first
        rec = new
        if state_path:
            st[KEY_B1H] = rec
            NF.du_save_state(st, state_path)
    if isinstance(rec, dict) and rec.get("state") in ("FILTER CANDIDATE", "RETIRED"):
        L.append(f"     **FROZEN ({rec['at']}): {rec['state']}** — {rec['detail']}")
    else:
        L.append(f"     **{s}** — {t}" + (" · ⏸ an UNREAD fill holds the read" if s != "COLLECTING" and len(un) else "")
                 + (f" · first read ({first['at']}): {first['detail']}" if final else ""))
    return L + [f"     ({n})" for n in notes if "fetch" in n or "failed" in n or "stopped" in n]


def report(frame=None, open_frame=None, since_ms=None, state_path=STATE, now_ms=None, freeze=True, b1h_m5=None, b1h_since_ms=None):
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
    try:                                               # 📉 (799) display + its own frozen read; never breaks the DL 678 section
        L += b1h_section(z[["o", "p", "c"]], now_ms, st, ok, state_path, freeze=freeze, m5=b1h_m5, since_ms=b1h_since_ms)
    except Exception as e:
        L.append(f"  📉 ZONE × BTC 1 h (DECISION_LOG {DL_B1H}): unavailable this run ({str(e)[:100]})")
    return L + [""]


if __name__ == "__main__":
    print("\n".join(report()))
