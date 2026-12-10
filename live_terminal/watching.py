"""WATCHING NOW (Live Terminal, DECISION_LOG 707): one row per coin a sleeve is following right now, with what each sleeve waits for and
until when — the control room's answer to "the bot is idle: what could fire next?".

Read-only, from the engine's own in-memory state (no DB, no network): the FRENZY flags (_frenzy_flags), the armed WILLY / WILLY_HT entries
(_fz_willy_pending), the EXHAUSTION / DISTRIBUTION 72 h episodes (_exh_eps, DIST reads the same episodes), the Flatbase episodes
(_fbs_eps: FLAT base waiting for its S4 4-hour close, or in its FB_CONFIRM wait). Only switched-on sleeves are listed; each window is the
sleeve's OWN configured length (exhaustion / distribution / flatbase params max_h); DIST reads FRENZY-universe episodes only; WIDE episodes
only while exhaustion_wide_enabled. ENCORE_LONG armed setups (database only) come from encore_armed() via /api/terminal/encore (DL 708).
watching() is pure (in-memory reads); encore_armed() reads the database; neither ever raises.

Row = {pair, spike_ms, run_pct, off_peak_pct, vs_vwap_pct, chips: [{sleeve, state, until_ms, text}]}, sorted: an armed entry first,
then the newest spike. ≤ MAX_ROWS rows."""
from __future__ import annotations

import calendar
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
             now_ms: int) -> List[Dict]:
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
            for key, rec in list((exh_eps or {}).items()):
                if not isinstance(rec, dict) or rec.get("status") != "TRACKING" or not isinstance(key, tuple) or len(key) < 2:
                    continue
                pair, spike = key[0], int(key[1])
                univ = str(rec.get("universe") or "FRENZY").upper()
                if univ != "FRENZY" and not wide_on:
                    continue                                       # the engine does not read WIDE episodes while WIDE is off
                legs = []                                          # DIST follows FRENZY-universe episodes only
                if exh_on and spike + exh_h * H_MS >= now_ms:
                    legs.append(("EXH", spike + exh_h * H_MS, "15m RSI cross below 70"))
                if dist_on and univ == "FRENZY" and spike + dist_h * H_MS >= now_ms:
                    legs.append(("DIST", spike + dist_h * H_MS, "red 15m candle on ≥ 5× volume"))
                if not legs:
                    continue
                r = row(pair, spike)
                end = int(max(e for _, e, _ in legs))
                r["chips"].append({"sleeve": " + ".join(n for n, _, _ in legs), "state": "window", "until_ms": end,
                                   "text": "short window open — " + " · ".join(f"{n}: {t}" for n, _, t in legs)
                                           + ("" if univ == "FRENZY" else f" ({univ})")})

        # 🩳 Flatbase: FLAT base waiting for the S4 4-hour close (or its FB_CONFIRM wait)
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
                    r["chips"].append({"sleeve": "Flatbase", "state": "confirm", "until_ms": until,
                                       "text": f"S4 seen — waiting for a 4 h close below {cf.get('px')}"})
                else:
                    rng = (f"base range {flat * 100:.0f} %" + (" (above the flat cut — will end NOT_FLAT)" if flat > float(fbp["flat_max"]) else "")
                           + " — ") if flat is not None else ""
                    r["chips"].append({"sleeve": "Flatbase", "state": "waiting", "until_ms": int(spike + float(fbp["max_h"]) * H_MS),
                                       "text": rng + "waiting for a 4 h close below the spike VWAP"})

        out = list(rows.values())
        out.sort(key=lambda r: (0 if any(c["state"] == "armed" for c in r["chips"]) else 1 if r["chips"] else 2,
                                -(r["spike_ms"] or 0)))
        return out[:MAX_ROWS]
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
