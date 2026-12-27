#!/usr/bin/env python3
"""🔁💰 Scout — ENCORE_LONG booked fills (DECISION_LOG 677): the revert alert (services.encore.revert_gate: average ≤ 0 at 15 fills, or Σ ≤ −60 % earlier → operator
review, alert only), HT sold at +6 vs HT's filters refused, with / without the best fill; the setups tally from the decisions exports (why setups did not trade: volume,
CHURN, held, late …); ⏰ the PRESETTLE watch line (DL 789); and the 20 % trail as a SHADOW on the same fills (the watch line's walk, public 1m klines) beside what was booked — never deciding.
Booked % = the bot's own result (fees + funding). Operator-closed fills are out.
Usage: venv/bin/python -I scripts/scout_encore_long_677.py"""
import os
import sys
import time

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_exh_wide_585 as _W              # noqa: E402  (shared orders loader)
import scout_ht_encore130_677 as _L          # noqa: E402  (the 20 % trail walk)
import scout_ht_encore_668 as _E6            # noqa: E402
import scout_long_stop4 as LS                # noqa: E402
import scout_blocked_filters as _BF          # noqa: E402
import export_glob as _EG                    # noqa: E402
from services.encore import ENCORE_LONG, R_EMA, R_FADE, revert_gate, skips_reentry_wait     # noqa: E402

# 🫗 (DL 689) the exit changed 2026-12-03 (buyers-fade exit on top of the 5 × ATR trail): the revert alert counts fills opened from the deploy (re-based, DL 406);
# earlier fills are history (5 × ATR only). FADE gate: first 5 fade sales Σ (booked − today's trail walked on the same path) < 0, or one sale cutting > 30 points
# → operator review (alert only).
ERA_689_MS = 1796335200000               # 2026-12-03 22:00 UTC (the DL 689 deploy is after it; no ENCORE fill opened in between)
FADE_N, FADE_CUT = 5, -30.0
# 🕐 (DL 848) the hourly EMA exit (a losing trade whose 1h candle closed below its EMA20 is sold at market): each such sale is priced against the exit WITHOUT the rule
# (stop + trail + buyers fade) on its own 1m path. Same gate shape as the fade: first 5 Σ < 0, or one cutting > 30 points → operator review (alert only).
# ⏰ (DL 789) ENCORE_PRESETTLE watch line (reports/ENCORE_PRESETTLE_2026-12-18{_PREREG,}.md): a re-buy whose last SETTLED funding ≤ −0.3 % and that opened
# ≤ 30 min before the next settlement (frozen). Backtest 5 / 5 stops but NOT TESTABLE (0 in 2021-24); the OUSDT 12-18 23:55 fill (the idea) is excluded —
# fresh matches count from 2026-12-19 01:00 UTC. At 8 fresh matches: avg < 0 and below the other fresh fills → FILTER CANDIDATE (judged on the locked
# filter bar, operator decides) · else RETIRE. Alert only, never blocks a trade. Funding history from the public fapi (weight 1 per fill).
PS_FROM_MS = 1797642000000               # 2026-12-19 01:00 UTC
PS_N, PS_FUND, PS_MIN = 8, -0.3, 30.0
_H9 = 9 * 3_600_000
# ⏳ (DL 843) ENCORE buys without the 5-min re-entry wait when the coin's last bot trade was an HT sale at its target. These fills = opened < 5 min after such
# a sale (none can exist before the rule; a buy decided at 4.9 min that fills after 5:00 is not counted). First 5: Σ < 0 → TELL THE OPERATOR (alert only).
NOWAIT_N, NOWAIT_MIN = 5, 5.0
HT_COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", "frenzy_willy_tp_target_pct")

COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", "entry_price", "entry_enc_kind", "encore_oi_shadow_pnl")


def txt(x):
    x = [float(v) for v in x]
    if not x:
        return "none yet"
    wo = (sum(x) - max(x)) / (len(x) - 1) if len(x) > 1 else float("nan")
    return f"{len(x)} · {np.mean([v > 0 for v in x]) * 100:.0f} % wins · avg {np.mean(x):+.2f} % · without best {wo:+.2f} · Σ {sum(x):+.1f}"


def setups(paths=None):
    """e=ENCORE rows of the decisions exports → the last state of every setup."""
    fr = []
    for f in (paths if paths is not None else sorted(_EG.glob_exports(_BF.DEC_GLOB), key=lambda f: str(_EG.export_stamp(f) or ""))):
        try:
            d = pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("e", "pair", "enc_kind", "enc_setup_at", "enc_status", "enc_block"))
        except Exception:
            continue
        if "enc_status" in d and "e" in d:
            fr.append(d[d.e == "ENCORE"])
    return pd.concat(fr).drop_duplicates(["pair", "enc_kind", "enc_setup_at"], keep="last") if fr else pd.DataFrame(columns=["enc_kind", "enc_status", "enc_block"])


def shadow20(frame, now_ms, bars_fn=None):
    """the 20 % trail (−10 net stop, 5 days; ex funding) bought at each fill's own minute → list aligned to frame (None = path not finished / unreadable)."""
    bud = LS.Budget()
    out = []
    for r in frame.itertuples():
        t = int(r.o.value // 1_000_000) // _L.MIN1 * _L.MIN1
        b = None if now_ms < t + (_L.HOLD_H + 1) * _L.HOUR else (bars_fn or (lambda p, a, z: _E6._bars(p, a, z, now_ms, bud)))(r.pair, t, t + (_L.HOLD_H + 1) * _L.HOUR)
        w = _L.walk(_L.arrays(b), t, "pct", 20.0) if b else None
        out.append(None if w is None else w["net"])
    return out


def fade_vs_trail(frame, now_ms, bars_fn=None, fade=None):
    """each fade sale priced like-for-like on its own 1m path (689 deep review): the SAME entry (the fill minute's open + slip) and costs (_L.walk: slip + both
    fees, ex funding) for the fade sale (the open of the minute after closed_at) and for today's 5 × ATR(1h) trail without the fade (−10 net stop, 5 days)
    → list of (fade − trail) aligned to frame (None = the trail's path is not finished / unreadable). fade = the buyers-fade arm % (🕐 DL 848): the exit a sale
    is compared with also carries the buyers-fade exit (needs the volume columns)."""
    bud = LS.Budget()
    out = []
    for r in frame.itertuples():
        t = int(r.o.value // 1_000_000) // _L.MIN1 * _L.MIN1
        tc = int(pd.Timestamp(r.closed_at).value // 1_000_000) // _L.MIN1 * _L.MIN1 + _L.MIN1 if pd.notna(getattr(r, "closed_at", None)) else None
        b = None if (tc is None or now_ms < t + (_L.HOLD_H + 1) * _L.HOUR) else (bars_fn or (lambda p, a, z: _E6._bars(p, a, z, now_ms, bud, full=bool(fade))))(r.pair, t - 16 * _L.HOUR, t + (_L.HOLD_H + 1) * _L.HOUR)
        if not b:
            out.append(None)
            continue
        A = _L.arrays(b)
        w = _L.walk(A, t, "atr", 5.0, _L.atr1h(A), fade=fade)
        j = int(np.searchsorted(A["t"], tc))
        if w is None or j >= len(A["t"]) or int(A["t"][j]) != tc:
            out.append(None)
            continue
        px = float(A["o"][j]) * (1 - _E6.SLIP / 100)
        fade = (px / w["E"] - 1) * 100 - _E6.FEE - _E6.FEE * px / w["E"]
        out.append(fade - w["net"])
    return out


def fade_gate(deltas, nm="fade", ref="the trail", back="back to the trail alone"):
    """deltas = [fade − today's trail] of the fade sales in close order (None = pending). The first FADE_N are judged only once all of them are priced. → (state, text). Pure."""
    d = [x for x in deltas if x is not None]
    if any(x < FADE_CUT for x in d):
        return "REVIEW", f"⚠ {'an' if nm[0] in 'aeiouAEIOU' else 'a'} {nm} sale cut {min(d):+.1f} points vs {ref} (< {FADE_CUT:g}) → operator review (alert only)"
    first = list(deltas[:FADE_N])
    if len(first) == FADE_N and all(x is not None for x in first):
        s = sum(first)
        return ("KEEP" if s >= 0 else "REVIEW"), (f"{'✅' if s >= 0 else '⚠'} first {FADE_N} {nm} sales Σ vs {ref} {s:+.1f} points"
                                                  + ("" if s >= 0 else f" → operator review, {back} (alert only)"))
    return "COLLECTING", f"⏳ {len(d)}/{FADE_N} priced {nm} sales" + (f" · Σ vs {ref} {sum(d):+.1f}" if d else "") + (f" · {len(deltas) - len(d)} pending (path < 5 days)" if len(deltas) > len(d) else "")


def presettle_timing(pair, ent_ms, fund_fn=None):
    """(f_last %, minutes to the next settlement) at the entry; NaN when unreadable / the next settlement is not in the history yet.
    fund_fn(pair, start_ms, end_ms) → [(settle ms, rate as a fraction)] (default: public fapi)."""
    try:
        rows = (fund_fn or _fapi_funding)(pair, int(ent_ms) - 10 * 3_600_000, int(ent_ms) + 10 * 3_600_000)
        ft = np.array([int(t) for t, _ in rows], "int64") // 1000 * 1000      # Binance stamps can sit a few ms after the second
        fr = np.array([float(r) for _, r in rows])
        o = np.argsort(ft, kind="stable")
        ft, fr = ft[o], fr[o]
    except Exception:
        return float("nan"), float("nan")
    z = int(np.searchsorted(ft, int(ent_ms), "right")) - 1          # last settlement at or before the entry (an entry ON the stamp = after it)
    f_last = fr[z] * 100 if z >= 0 and int(ent_ms) - ft[z] < _H9 else float("nan")
    n = z + 1
    m_next = (ft[n] - int(ent_ms)) / 60_000 if n < len(ft) and ft[n] - int(ent_ms) <= _H9 else float("nan")
    return float(f_last), float(m_next)


def _fapi_funding(pair, a, b):
    import json
    import urllib.request
    u = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={pair}&startTime={int(a)}&endTime={int(b)}&limit=100"
    return [(int(x["fundingTime"]), float(x["fundingRate"])) for x in json.load(urllib.request.urlopen(u, timeout=20))]


def presettle_match(f_last, m_next):
    """the frozen DL 789 rule. Pure."""
    return bool(np.isfinite(f_last) and np.isfinite(m_next) and f_last <= PS_FUND and m_next <= PS_MIN)


def presettle_gate(match, rest):
    """match / rest = booked % of the fresh fills in open order, rest already cut at the 8th match's open → (state, text). Judged on the FIRST PS_N
    matches only, so the verdict never moves after the 8th (deep review). Pure; alert only."""
    match = list(match)[:PS_N]
    if len(match) < PS_N:
        return "COLLECTING", f"⏳ {len(match)}/{PS_N} fresh matches · {txt(match)} | other fresh fills {txt(rest)}"
    a = float(np.mean(match))
    b = float(np.mean(rest)) if len(rest) else float("nan")
    if a < 0 and (not np.isfinite(b) or a < b):
        return "FILTER_CANDIDATE", (f"⚠ {txt(match)} vs other fresh fills {txt(rest)} → judge on the locked filter bar (operator decides; nothing is blocked)")
    return "RETIRE", f"✅ {txt(match)} vs other fresh fills {txt(rest)} → no edge, retire the line"


_PS_CACHE = os.path.join(_R, "reports", ".encore_presettle_cache.json")


def _cache_load():
    try:
        import json
        return json.load(open(_PS_CACHE))
    except Exception:
        return {}


def _cache_save(c):
    try:
        import json
        json.dump(c, open(_PS_CACHE, "w"))
    except Exception:
        pass


def presettle_lines(frame, fund_fn=None, cache=None):
    """the ⏰ line on booked ENCORE fills opened from PS_FROM_MS (alert only). Resolved timings are cached (one fapi read per fill, ever);
    cache=None → the reports/ JSON (a dict passed in = used and not written)."""
    if not len(frame):
        return [f"  ⏰ PRESETTLE (DL 789): **COLLECTING** — ⏳ 0/{PS_N} fresh matches"]
    disk = cache is None
    C = _cache_load() if disk else cache
    F = frame.assign(ps_ms=pd.to_datetime(frame.o).map(lambda x: x.value // 1_000_000).values,
                     ps_p=pd.to_numeric(frame.pnl_percentage, errors="coerce").values).sort_values("ps_ms", kind="stable")
    match, rest, pend, cut = [], [], 0, None
    for r in F.itertuples():
        if r.ps_ms < PS_FROM_MS or not np.isfinite(r.ps_p) or (cut is not None and r.ps_ms > cut):
            continue
        k = f"{r.pair}|{int(r.ps_ms)}"
        if k in C:
            fl, mn = C[k]
        else:
            fl, mn = presettle_timing(r.pair, int(r.ps_ms), fund_fn)
            if np.isfinite(mn) or (np.isfinite(fl) and fl > PS_FUND):
                C[k] = [fl, mn]
        if np.isfinite(fl) and fl > PS_FUND:
            rest.append(float(r.ps_p))                  # out of the rule whatever the timing
        elif not np.isfinite(mn) or not np.isfinite(fl):
            pend += 1
        elif presettle_match(fl, mn):
            match.append(float(r.ps_p))
            if len(match) == PS_N:
                cut = r.ps_ms                           # the verdict is frozen at the 8th match: later fills are not read
        else:
            rest.append(float(r.ps_p))
    if disk:
        _cache_save(C)
    g = presettle_gate(match, rest)
    return [f"  ⏰ PRESETTLE (DL 789; last funding ≤ {PS_FUND:g} % ∧ ≤ {PS_MIN:g} min before the settlement): **{g[0]}** — {g[1]}"
            + (f" · {pend} pending / unreadable (next settlement not yet in the history, or the read failed)" if pend else "")]


def nowait_line(f, ht):
    """⏳ (843) f = ENCORE fills, ht = HT fills (both with `o`) → the fills bought < 5 min after an HT sale at its target."""
    got = []
    if len(f) and len(ht):
        s = ht[[skips_reentry_wait(a, b, c) for a, b, c in zip(ht.entry_strategy, ht.close_reason, ht.frenzy_willy_tp_target_pct)]]
        s = s.assign(_c=pd.to_datetime(s.closed_at.astype(str).str[:19], errors="coerce"))
        for r in f.sort_values("o").itertuples():
            gap = (r.o - s[s.pair == r.pair]._c).dt.total_seconds() / 60
            v = pd.to_numeric(r.pnl_percentage, errors="coerce")
            if ((gap >= 0) & (gap < NOWAIT_MIN)).any() and np.isfinite(v):
                got.append(float(v))
    x = got[:NOWAIT_N]
    st = "COLLECTING" if len(x) < NOWAIT_N else ("TELL THE OPERATOR" if sum(x) < 0 else "KEEP")
    return f"  ⏳ NO WAIT AFTER HT'S TARGET (DL 843): **{st}** — {len(x)}/{NOWAIT_N} · {txt(got)}"


def report(frame=None, dec=None, now_ms=None, bars_fn=None, fund_fn=None, ht=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    f = _W.load(sleeve=ENCORE_LONG, cols=COLS) if frame is None else frame
    L = ["## 🔁💰 DL 677 ENCORE_LONG — booked fills (paper, declared override; exit = 5 × ATR trail + 🫗 buyers-fade exit from +30, DL 689 + 🕐 hourly EMA20 while losing, DL 848; the alerts never switch anything)", ""]
    fa = f                                                                    # (689 deep) the shadow lines keep the whole history
    if len(f):
        _oms = pd.to_datetime(f.o).map(lambda x: x.value // 1_000_000)        # ms whatever the frame's unit
        old = f[(_oms < ERA_689_MS).values]
        if len(old):
            L.append(f"     history before the DL 689 exit (5 × ATR only, not counted): {txt(pd.to_numeric(old.pnl_percentage, errors='coerce').dropna())}")
        f = f[(_oms >= ERA_689_MS).values].reset_index(drop=True)
    p = pd.to_numeric(f.pnl_percentage, errors="coerce") if len(f) else pd.Series([], dtype=float)
    g = revert_gate(list(zip(f.o, p))) if len(f) else revert_gate([])
    L.append(f"  **{g[0]}** — {g[1]} (fills from the DL 689 exit)")
    fm = (f.close_reason.astype(str) == R_FADE).values if (len(f) and "close_reason" in f) else np.zeros(len(f), bool)
    if fm.any():
        ff = f[fm].sort_values("closed_at") if "closed_at" in f else f[fm]
        fg = fade_gate(fade_vs_trail(ff, now_ms, bars_fn))
    else:
        fg = fade_gate([])
    L.append(f"  🫗 FADE (DL 689): **{fg[0]}** — {fg[1]} · {int(fm.sum())} fade sales of {len(f)} fills")
    em = (f.close_reason.astype(str) == R_EMA).values if (len(f) and "close_reason" in f) else np.zeros(len(f), bool)
    ef = (f[em].sort_values("closed_at") if "closed_at" in f else f[em]) if em.any() else None
    eg = fade_gate(fade_vs_trail(ef, now_ms, bars_fn, fade=_L.FADE_GAIN) if ef is not None else [], "EMA", "the exit without the rule", "encore_ema_exit_hours back to 0")
    L.append(f"  🕐 HOURLY EMA EXIT (DL 848): **{eg[0]}** — {eg[1]} · {int(em.sum())} EMA sales of {len(f)} fills")
    for k, nm in (("REAL", "HT sold at +6"), ("REFUSED", "refused by HT's filters")):
        L.append(f"     {nm}: {txt(p[f.entry_enc_kind.astype(str) == k].dropna()) if len(f) else 'none yet'}")
    f, pa = fa, (pd.to_numeric(fa.pnl_percentage, errors="coerce") if len(fa) else pd.Series([], dtype=float))   # shadows: all fills (both exit eras)
    p = pa
    if len(f):
        sh = shadow20(f, now_ms, bars_fn)
        ok = [i for i, v in enumerate(sh) if v is not None and np.isfinite(p.iloc[i])]
        L.append(f"     shadow 20 % trail (never deciding, ex funding — the booked % carries it; all fills, both exit eras) on the {len(ok)} finished fills: {txt([sh[i] for i in ok])} | booked there: {txt([p.iloc[i] for i in ok])}")
        oi = pd.to_numeric(f.get("encore_oi_shadow_pnl"), errors="coerce") if "encore_oi_shadow_pnl" in f else pd.Series([np.nan] * len(f))
        m = oi.notna().values & p.notna().values
        L.append(f"     shadow open-interest exit (OFF; the study: unseen +0.57 per trade, 9 of 9 better; EVAA 11-29 +149 instead of riding): fired on {int(m.sum())} fills"
                 + (f": shadow {txt(oi[m])} | booked there {txt(p[m])} | fills it would have improved {int((oi[m].values > p[m].values).sum())}" if m.any() else ""))
    L += presettle_lines(fa, fund_fn)
    L.append(nowait_line(fa, ht if ht is not None else (_W.load(sleeve="FRENZY_WILLY_HT", cols=HT_COLS) if frame is None else fa[:0])))
    d = setups() if dec is None else dec
    if len(d):
        c = d.enc_block.fillna(d.enc_status).value_counts().to_dict()
        L.append("     setups: " + " · ".join(f"{k} {v}" for k, v in c.items()))
    return L + [""]


if __name__ == "__main__":
    print("\n".join(report()))
