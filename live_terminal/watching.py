"""WATCHING NOW (Live Terminal, DECISION_LOG 707): one row per coin a sleeve is following right now, with what each sleeve waits for and
until when — the control room's answer to "the bot is idle: what could fire next?".

Read-only, from the engine's own in-memory state (no DB, no network): the FRENZY flags (_frenzy_flags), the armed WILLY / WILLY_HT entries
(_fz_willy_pending), the EXHAUSTION / DISTRIBUTION 72 h episodes (_exh_eps, DIST reads the same episodes), the Flatbase episodes
(_fbs_eps: FLAT base waiting for its S4 4-hour close, or in its FB_CONFIRM wait). Only switched-on sleeves are listed; each window is the
sleeve's OWN configured length (exhaustion / distribution / flatbase params max_h); DIST reads FRENZY-universe episodes only; WIDE episodes
only while exhaustion_wide_enabled. ENCORE_LONG armed setups (database only) come from encore_armed() via /api/terminal/encore (DL 708).
watching() is pure (in-memory reads); encore_armed() reads the database; neither ever raises.

Row = {pair, spike_ms, run_pct, off_peak_pct, vs_vwap_pct, folded, chips: [{sleeve, state, until_ms, text[, rsi]}]}, sorted armed · hot ·
confirm · other chips · folded passive EXH / DIST windows · flagged-only (newest spike first inside each group). ≤ 2 × MAX_ROWS rows."""
from __future__ import annotations

import calendar
import time
from typing import Any, Dict, List, Optional

MAX_ROWS = 40
H_MS = 3_600_000


def _f(v) -> Optional[float]:
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def watching(th: Any, flags: Optional[dict], willy_pending: Optional[dict], exh_eps: Optional[dict], fbs_eps: Optional[dict],
             now_ms: int, exh_rsi: Optional[dict] = None, exh_vol24: Optional[dict] = None, spot_syms=None,
             open_pairs=None) -> List[Dict]:
    """exh_rsi = the engine's _exh_rsi_last {pair: (15m close ms, RSI)} — the last 15m RSI EXHAUSTION read per tracked coin (memory only).
    (DL 709) ONE EXH / DIST chip per coin (its episodes merged, the latest deadline, "n episodes"); a coin whose last 15m RSI is ABOVE the
    level (read ≤ 20 min ago — the close right before the next one) is HOT — a close back below it fires EXH; a row whose only chips are passive EXH / DIST windows is marked
    folded=True (the browser lists those on one line).
    (DL 710) HOT also needs EXH's STANDING checks, read from memory: 24 h volume ≥ the universe floor (exh_vol24 = the engine's
    _exh_vol24_last {pair: (ms, the pass's 24 h ticker quote volume)}, ≤ 2 h old), a Binance spot market (spot_syms = the engine's cached
    spot list, None = unknown → not judged), no position already open on the coin (open_pairs). A coin whose RSI is hot but fails one is
    "hot_blocked": it stays folded, marked ✗ with the reason (it cannot trade on that close)."""
    try:
        on = lambda name: getattr(th, name, False) is True
        rows: Dict[str, Dict] = {}

        def row(pair: str, spike_ms=None) -> Dict:
            r = rows.get(pair)
            if r is None:
                r = rows[pair] = {"pair": pair, "spike_ms": int(spike_ms) if spike_ms else None, "run_pct": None, "off_peak_pct": None,
                                  "vs_vwap_pct": None, "chips": []}
            elif spike_ms and not r["spike_ms"]:
                r["spike_ms"] = int(spike_ms)
            return r

        # FRENZY-flagged coins (the universe every FRENZY-born sleeve starts from)
        for pair, f in list((flags or {}).items()):
            if not isinstance(f, dict):
                continue
            r = row(pair, f.get("spike_ts"))
            r["run_pct"], r["off_peak_pct"], r["vs_vwap_pct"] = _f(f.get("run_pct")), _f(f.get("off_peak_pct")), _f(f.get("vs_vwap_pct"))

        # 🎲 WILLY / WILLY_HT armed: waiting for the first red 5m candle until exp
        if on("frenzy_willy_enabled"):
            for pair, w in list((willy_pending or {}).items()):
                if not isinstance(w, dict):
                    continue
                exp = w.get("exp")
                if exp and int(exp) < now_ms:
                    continue
                r = row(pair)
                r["chips"].append({"sleeve": "WILLY/HT", "state": "blocked" if w.get("blocked") else "armed", "until_ms": int(exp) if exp else None,
                                   "text": ("armed — red bar seen but held back (hold / slots / pair held), still pending" if w.get("blocked")
                                            else "armed — waiting for the first red 5m candle")})

        # 🪫 EXHAUSTION (and 📉 DISTRIBUTION, same episodes): the 72 h window after the spike
        exh_on, dist_on, wide_on = on("exhaustion_short_enabled"), on("distribution_short_enabled"), on("exhaustion_wide_enabled")
        if exh_on or dist_on:
            from services.exhaustion import exhaustion_params
            from services.distribution import distribution_params
            exh_h, dist_h = float(exhaustion_params(th)["max_h"]), float(distribution_params(th)["max_h"])
            rsi_lvl = float(exhaustion_params(th).get("rsi_level", 70.0))
            per: Dict[str, Dict] = {}                              # pair → merged EXH / DIST legs over all its live episodes
            for key, rec in list((exh_eps or {}).items()):
                if not isinstance(rec, dict) or rec.get("status") != "TRACKING" or not isinstance(key, tuple) or len(key) < 2:
                    continue
                pair, spike = key[0], int(key[1])
                univ = str(rec.get("universe") or "FRENZY").upper()
                if univ != "FRENZY" and not wide_on:
                    continue                                       # the engine does not read WIDE episodes while WIDE is off
                m = per.setdefault(pair, {"spike": 0, "n": 0, "exh": None, "dist": None, "wide": False, "frenzy": False, "fspike": 0})
                live = False
                if exh_on and spike + exh_h * H_MS >= now_ms:
                    m["exh"] = max(m["exh"] or 0, int(spike + exh_h * H_MS)); live = True
                    if univ == "FRENZY":                           # EXH judges a FRENZY episode first (pick_episode) — its floor, its age
                        m["frenzy"] = True
                        m["fspike"] = max(m["fspike"], spike)
                if dist_on and univ == "FRENZY" and spike + dist_h * H_MS >= now_ms:     # DIST follows FRENZY-universe episodes only
                    m["dist"] = max(m["dist"] or 0, int(spike + dist_h * H_MS)); live = True
                if live:
                    m["n"] += 1
                    m["spike"] = max(m["spike"], spike)
                    m["wide"] = m["wide"] or univ != "FRENZY"
            for pair, m in per.items():
                if not m["n"]:
                    continue
                legs = [n for n, k in (("EXH", "exh"), ("DIST", "dist")) if m[k]]
                end = max(m[k] for k in ("exh", "dist") if m[k])
                rr = (exh_rsi or {}).get(pair)
                rsi = None
                if isinstance(rr, (tuple, list)) and len(rr) >= 2 and now_ms - int(rr[0]) <= 20 * 60_000:
                    rsi = _f(rr[1])
                hot = bool(m["exh"]) and rsi is not None and rsi > rsi_lvl
                why_not = []                                       # (710) EXH's standing checks — a hot coin that fails one cannot trade
                if hot:
                    from services import exhaustion as _ex
                    vv = (exh_vol24 or {}).get(pair)
                    v = _f(vv[1]) if isinstance(vv, (tuple, list)) and len(vv) >= 2 and now_ms - int(vv[0]) <= 2 * H_MS else None
                    if v is not None and v > 0:                    # 0 = the ticker's missing-value placeholder → unknown, never a block
                        floor = float(_ex.universe_min_vol(_ex.UNIV_FRENZY if m["frenzy"] else _ex.UNIV_WIDE, th))
                        # the ticker's rolling 24 h vs the engine's 288 closed 5m bars can differ by a few % → a 5 % band
                        if v < 0.95 * floor:
                            why_not.append(f"24 h volume ${v / 1e6:.1f}M < ${floor / 1e6:.0f}M")
                    if m["frenzy"] and _ex.early_spike_enabled(th):   # EXH_EARLY_SPIKE (armed): no FRENZY signal < min_h_spike after the spike
                        nxt = (now_ms // (15 * 60_000) + 1) * 15 * 60_000
                        ok_at = m["fspike"] + float(_ex.exhaustion_params(th)["min_h_spike"]) * H_MS
                        if nxt < ok_at:
                            why_not.append("too soon after the spike (EXH_EARLY_SPIKE) — judged from the close after "
                                           + time.strftime("%H:%M UTC", time.gmtime(ok_at / 1000)))
                    if spot_syms is not None and _ex.spot_symbol_for(pair, spot_syms)[0] is None:
                        why_not.append("no Binance spot market")
                    if open_pairs and pair in open_pairs:
                        why_not.append("a position is already open on the coin")
                txt = ("short window open" + (f" ({m['n']} episodes)" if m["n"] > 1 else "") + " — "
                       + " · ".join(t for t in (("EXH: a 15m close with RSI back below " + f"{rsi_lvl:g}") if m["exh"] else None,
                                                "DIST: a red 15m candle on ≥ 5× volume" if m["dist"] else None) if t)
                       + (f" · last 15m RSI {rsi:.1f}" if rsi is not None
                          else (" · 15m RSI not read yet (after a restart / a new episode) — it could still fire on the next close"
                                if m["exh"] else "")) + (" (WIDE)" if m["wide"] else ""))
                r = row(pair, m["spike"])
                n_tag = f" ×{m['n']}" if m["n"] > 1 else ""
                st = ("hot_blocked" if why_not else "hot") if hot else "window"
                label = ((("EXH hot ✗ " + "; ".join(why_not)) if why_not else "EXH hot") + (" · DIST window" if m["dist"] else "") + n_tag
                         if hot else " + ".join(legs) + " window" + n_tag)
                if why_not:
                    txt += " · would be refused: " + "; ".join(why_not)
                r["chips"].append({"sleeve": " + ".join(legs) + n_tag, "label": label,
                                   "state": st, "until_ms": int(end), "text": txt,
                                   **({"rsi": round(rsi, 1)} if rsi is not None else ({"rsi_unread": True} if m["exh"] else {}))})

        # 🩳 Flatbase: FLAT base waiting for the S4 4-hour close (or its FB_CONFIRM wait)
        _pxg = lambda v: (f"{float(v):g}" if _f(v) is not None else str(v))   # (802 review) 0.02856, never a float repr tail
        if on("flatbase_short_enabled"):
            from services.flatbase import flatbase_params
            fbp = flatbase_params(th)
            for key, rec in list((fbs_eps or {}).items()):
                if not isinstance(rec, dict) or rec.get("status") != "TRACKING" or not isinstance(key, tuple) or len(key) < 2:
                    continue
                pair, spike = key[0], int(key[1])
                r = row(pair, spike)
                flat = _f(rec.get("flat"))
                cf = rec.get("confirm")
                if isinstance(cf, dict) and cf.get("close_ms"):
                    until = int(cf["close_ms"] + float(cf.get("hours") or 0) * 3_600_000)
                    # 💬 (operator 12-20: "flatbase confirm, but not flatbase open order is confusing") the chip names the condition, not "confirm"
                    r["chips"].append({"sleeve": "Flatbase", "state": "confirm", "until_ms": until,
                                       "fb_level": _f(cf.get("px")),   # 💲 (DECISION_LOG 805) the trigger level — the browser adds "now P (± %)" beside it
                                       "label": f"Flatbase signal · may short on a 4 h close < {_pxg(cf.get('px'))}",
                                       "text": f"S4 signal seen — NO order yet: Flatbase shorts only if a 4-hour candle closes below {_pxg(cf.get('px'))} "
                                               f"before the time shown (FB_CONFIRM, DECISION_LOG 428) and the entry filters still pass; else no trade"})
                else:
                    rng = (f"base range {flat * 100:.0f} %" + (" (above the flat cut — will end NOT_FLAT)" if flat > float(fbp["flat_max"]) else "")
                           + " — ") if flat is not None else ""
                    r["chips"].append({"sleeve": "Flatbase", "state": "waiting", "until_ms": int(spike + float(fbp["max_h"]) * H_MS),
                                       "text": rng + "waiting for a 4 h close below the spike VWAP"})

        out = list(rows.values())
        for r in out:   # (709) only passive EXH / DIST windows → folded onto one line by the browser
            r["folded"] = bool(r["chips"]) and all(c["state"] in ("window", "hot_blocked") for c in r["chips"])
        rank = {"armed": 0, "hot": 1, "confirm": 2}
        out.sort(key=lambda r: ((min(rank.get(c["state"], 3) for c in r["chips"]) if not r["folded"] else 4) if r["chips"] else 5,
                                -(r["spike_ms"] or 0)))   # a cut drops flagged-only coins before open windows
        return out[:MAX_ROWS * 2]
    except Exception:
        return []


async def encore_armed(db, is_paper: bool, th: Any, now_ms: int) -> List[Dict]:
    """🔁💰 (DECISION_LOG 708) ENCORE_LONG setups that can BUY now: status WAIT_UP (HT's +6 proven) — ENCORE opens on the first 5m close
    ≥ +up % over HT's entry, until touch + 24 h (services.encore.WAIT_MAX_MS). WAIT_TOUCH is left out on purpose (it repeats the HT row for
    24 h and cannot fire). These rows live in the database only (encore_setups), so the browser reads this every 30 s while the terminal
    is on screen. Current paper / live mode; [] when ENCORE is off. Never raises."""
    try:
        from sqlalchemy import and_, select
        from models import EncoreSetup
        from services import encore as enc
        if not enc.encore_enabled(th):
            return []
        res = await db.execute(select(EncoreSetup.pair, EncoreSetup.kind, EncoreSetup.entry_price, EncoreSetup.touch_at).where(and_(
            EncoreSetup.is_paper == is_paper, EncoreSetup.status == enc.WAIT_UP)))
        out = []
        for pair, kind, entry, touch_at in res.all():
            if entry is None or touch_at is None:
                continue
            t_ms = int(calendar.timegm(touch_at.timetuple()) // 60 * 60 * 1000)   # the engine's t0 = the touch minute (walk_up)
            until = t_ms + int(enc.WAIT_MAX_MS)
            if until < now_ms:
                continue                                           # the engine ends it at its next pass (NO_UP10)
            level = float(enc.up_pct_level(float(entry), th))
            out.append({"pair": pair, "until_ms": until, "level": level, "kind": kind,
                        "text": f"armed — buys on the first 5m close ≥ {level:.6g} (+{enc.encore_params(th)['up']:g} % over HT's entry"
                                + (", HT itself refused" if kind == "REFUSED" else "") + ")"})
        out.sort(key=lambda r: r["until_ms"])
        return out[:MAX_ROWS]
    except Exception:
        return []


async def encore_short_armed(db, is_paper: bool, th: Any, now_ms: int) -> List[Dict]:
    """🔁🩳 (DECISION_LOG 870) ENCORE_SHORT setups that can sell now: EXHAUSTION closed at its target, waiting ≤ 24 h for a 5m close ≥ down % below its entry.
    Same row shape as encore_armed + side SHORT. [] when the sleeve is off. Never raises."""
    try:
        from sqlalchemy import and_, select
        from models import EncoreShortSetup
        from services import encore_short as ens
        if not ens.encore_short_enabled(th):
            return []
        out = []
        for pair, entry, at in (await db.execute(select(EncoreShortSetup.pair, EncoreShortSetup.entry_price, EncoreShortSetup.setup_at).where(and_(
                EncoreShortSetup.is_paper == is_paper, EncoreShortSetup.status == ens.WAIT_DOWN)))).all():
            until = int(calendar.timegm(at.timetuple()) * 1000) + int(ens.WAIT_MAX_MS)
            if not entry or until < now_ms:
                continue
            level = float(ens.down_level(float(entry), th))
            out.append({"pair": pair, "until_ms": until, "level": level, "kind": "REAL", "side": "SHORT",
                        "text": f"armed — shorts on the first 5m close ≤ {level:.6g} ({ens.encore_short_params(th)['down']:g} % below EXHAUSTION's entry), if it pumped off a flat base and BTC is not up"})
        return sorted(out, key=lambda r: r["until_ms"])[:MAX_ROWS]
    except Exception:
        return []
