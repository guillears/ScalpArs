#!/usr/bin/env python3
"""💸 Scout — FLATBASE net take profit revert gate (DECISION_LOG 653, 2026-11-27, operator "yes build the net take profit"; ALERT-only).

RULE (engine)   flatbase_tp_counts_funding: the take profit moves out by the funding PAID (resting limit at fill × (1 − (tp + paid) %), re-priced
                by the resting-TP sweep after each settlement; received funding never moves it). Stop: +10 % counting funding paid (DL 607).
EVIDENCE        backtest 545 +1.155 → +1.224 %/fill (156 better / 5 worse) · real kept fills 6 changed, all better (DL 653).
COHORT          closed FLATBASE_SHORT fills opened ≥ the DL 653 commit + 10 min (orders exports), dedup (opened_at, pair).
PRICING         each fill re-walked on its own 5m path from its fill price with REAL Binance funding settlements, under BOTH exits with the
                DL 616 walker (scripts/FUNDING_STUDY_ALL_2026-11-21_bt.walk_all): base = the old PRICE TP (−5 %) · NTP = the net TP (today).
                Δ = NTP − base per fill. "touched the price TP then stopped" = base TP and NTP not TP (STOP or TIME). A fill is priced only
                once its full 72 h path is published (else "path not ready" — the counted fills stay a prefix).
GATE (frozen)   at the first 20 priced fills: Σ Δ < 0, or ≥ 3 touched-then-stopped fills → REVERT (tight: the expected Σ over 20 is
                ≈ +1.4 pts, so ONE TP → STOP (≈ −14) flips it) (flag: switch flatbase_tp_counts_funding off —
                operator decides) · else KEEP. State reports/SCOUT_FB_NET_TP_653.json (gitignored).
Usage: venv/bin/python scripts/scout_fb_net_tp_653.py"""
import importlib.util
import json
import os
import sys
import time

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)

DL = 653
GATE_N, MAX_TOUCH_STOP = 20, 3
STATE = os.path.join(_R, "reports", "SCOUT_FB_NET_TP_653.json")
HR, BAR = 3_600_000, 300_000
CFG = os.path.join(_R, "trading_config.json")


def live_stop_counts_funding(cfg_path=None):
    """💸 (DECISION_LOG 685) the LIVE flatbase_stop_counts_funding switch (trading_config.json thresholds; unreadable / missing → False, the
    config.py default). DL 607 armed it 2026-11-21; DL 685 reverted it 2026-12-02 (its frozen gate: first 4 funding-fired stops Σ Δ −21.8,
    2 cut winners) → every Flatbase line that prices TODAY's exit reads the walk key that matches the live switch, never a fixed one."""
    try:
        with open(cfg_path or CFG) as f:
            return (json.load(f).get("thresholds") or {}).get("flatbase_stop_counts_funding") is True
    except Exception:
        return False


def today(w, field="net", cfg_path=None):
    """💸 (685) TODAY's Flatbase exit from a walk dict: net TP (653) + the live stop — NTP_* (stop counts funding, DL 607 era) or NTP_PSL_*
    (price-only stop, since DL 685). field = net · why · hold. A walk without the key raises KeyError (never a silent fallback)."""
    return w[("NTP" if live_stop_counts_funding(cfg_path) else "NTP_PSL") + "_" + field]


def old_tp(w, field="net", cfg_path=None):
    """💸 (685) the OLD price take profit under the SAME live stop (the DL 653 gate's comparator): base_* (stop counts funding) or PSL_*."""
    return w[("base" if live_stop_counts_funding(cfg_path) else "PSL") + "_" + field]


def exit_txt(cfg_path=None):
    """the live stop in words, for the line headers."""
    return ("stop +10 counting the funding paid (DL 607)" if live_stop_counts_funding(cfg_path)
            else "stop +10 on price only (DL 685 reverted DL 607's funding-counted stop)")


_MODS = {}


def _imp(name, fn):
    """load a study module ONCE (cached) without leaking its sys.argv rewrite into the scout process (review)."""
    if name in _MODS:
        return _MODS[name]
    argv = list(sys.argv)
    try:
        sp = importlib.util.spec_from_file_location(name, os.path.join(_D, fn)); m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
    finally:
        sys.argv[:] = argv
    _MODS[name] = m
    return m


def gate(rows):
    """rows = [(delta, touched_then_stopped)] in open-time order → (verdict, text, n). Pure."""
    if len(rows) < GATE_N:
        s = sum(d for d, _ in rows)
        return "COLLECTING", f"⏳ {len(rows)}/{GATE_N} priced · Σ Δ so far {s:+.2f} pts · touched-then-stopped {sum(1 for _, t in rows if t)}", None
    cut = rows[:GATE_N]
    s = sum(d for d, _ in cut); ts = sum(1 for _, t in cut if t)
    info = f"first {GATE_N} Flatbase fills: Σ (net TP − price TP) {s:+.2f} pts · touched the price TP then stopped {ts}"
    if s < 0 or ts >= MAX_TOUCH_STOP:
        return "REVERT", f"🔴 {info} → flag: switch flatbase_tp_counts_funding off (operator decides)", GATE_N
    return "KEEP", f"🟢 {info} → keep the net take profit", GATE_N


_STOP = {"why": None}   # (656 review) set on a 418 / 429 / 403 — every later walk_fill of the run raises without fetching
_PATHS = {}   # (pair, first bar ms) → (t, o, h, l, c, funding times, funding rates) — one fetch per path per run, shared by every caller
FUND_CACHE = os.path.join(_R, "reports", "backtest_cache", "fb_net_walk")   # closed windows' funding (gitignored cache dir)


def _funding(RR, pair, a, b):
    """the funding settlements in [a, b] — from the disk cache when this closed window was read before, else fetched and cached (a 72 h
    window that has ended never changes). A fetch error raises (never cached)."""
    import numpy as np
    p = os.path.join(FUND_CACHE, f"{pair}_{int(a)}_{int(b)}.json")
    try:
        with open(p) as f:
            d = json.load(f)
        return np.array(d["t"], dtype="int64"), np.array(d["r"], dtype=float)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    ft, fr = RR.fetch_funding(pair, int(a), int(b))
    try:
        os.makedirs(FUND_CACHE, exist_ok=True)
        tmp = f"{p}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(dict(t=[int(x) for x in ft], r=[float(x) for x in fr]), f)
        os.replace(tmp, p)
    except OSError:
        pass
    return ft, fr


def walk_arrays(t, o, h, l, c, i0, E, t_fill, fs_t, fs_r, tp, sl, end_t):
    """🔁 (DECISION_LOG 656) the ONE pricer of today's FLATBASE exit for every Flatbase observe line: a short at E from bar i0 on 5m arrays,
    with the REAL Binance funding settlements after t_fill, walked by the DL 616 walker (FUNDING_STUDY_ALL_2026-11-21_bt.walk_all,
    paid_stop True): stop first on a bar touching both, a resting TP needs a 0.05 % trade-through, 0.10 % slip on taker exits, entry 0.05,
    taker 0.05, maker 0.02, 72 h. → the walk dict or None (no bars from i0). Keys: NTP_* = net TP 653 + funding stop 607 (today
    only while flatbase_stop_counts_funding is ON — read today's exit through today(), DL 685) ·
    NTP_PSL_* = net TP + price-only stop · base_* = price TP + funding stop · PSL_* = price TP + price-only stop (net, why, hold). PURE."""
    import numpy as np
    BT = _imp("fsb", "FUNDING_STUDY_ALL_2026-11-21_bt.py")
    if not len(t) or i0 >= len(t) or not (E and E > 0):
        return None
    F = BT.C.settle_on_bars(t, o, E, t_fill, fs_t, fs_r, 5, markscale=True)
    return BT.walk_all(t, o, h, l, c, i0, E, float(tp), float(sl), min(int(end_t), int(t[-1]) + BAR), F, 0.10, 0.05, 0.05, 0.02, True, time_cells=False)


def walk_fill(pair, te, E=None, tp=5.0, sl=10.0, now_ms=None, entry="fill"):
    """🔁 (656) one Flatbase short priced under today's exit machinery from public Binance 5m klines + funding (fetched once per path).
    entry="fill": a REAL fill at te (ms) and price E — the path starts at the bar AFTER te's bar (its pre-fill high / low never fire).
    entry="open": a shadow short at the 5m open at te (on the grid; a refused setup) — E = that open, the path starts AT that bar.
    → walk dict (walk_arrays) · None (the 72 h path is not published yet) · "NO_DATA" (no bars). A fetch error RAISES (RuntimeError —
    the caller holds the read: transient, never dropped)."""
    import numpy as np
    now = (int(time.time() * 1000) if now_ms is None else int(now_ms)) // BAR * BAR - BAR
    te = int(te)
    b0 = te // BAR * BAR if entry == "open" else te // BAR * BAR + BAR
    if now < b0 + 72 * HR:
        return None                                   # both walks need the full 72 h path — a younger fill waits
    key = (str(pair), b0)
    need_end = (te if entry == "fill" else b0) + 72 * HR          # the walk's last bar must exist (a truncated path is never priced)
    if key not in _PATHS:
        if _STOP["why"]:                                          # (656 review) after a 418 / 429 nothing more is fetched this run
            raise RuntimeError(f"Binance fetch stopped earlier this run ({_STOP['why']})")
        RR = _imp("fbfr", "FLATBASE_FUNDING_RERUN_2026-11-27.py")
        try:
            try:
                t, o, h, l, c, _ = RR.ET.real_arrays(str(pair), te - 2 * HR, b0 + 73 * HR)
            except (IndexError, KeyError, ValueError):            # (656 review) no rows at all (delisted / invalid symbol): arrays_from on
                t = np.array([], "int64"); o = h = l = c = np.array([])   # an empty frame raises → NO_DATA, never a permanent hold
            if len(t) and int(t[-1]) < need_end - BAR:            # (656 review) the study cache skips a refetch at ≥ 98 % coverage → the tail
                ex = RR.ET.fetch(str(pair), int(t[-1]) + BAR, b0 + 73 * HR)   # may be missing: fetch it, never price a cut path as TIME
                if len(ex):
                    import pandas as pd
                    base = pd.DataFrame(dict(open_time=t, o=o, h=h, l=l, c=c, vol=np.zeros(len(t))))
                    t, o, h, l, c, _ = RR.ET.arrays_from(pd.concat([base, ex[["open_time", "o", "h", "l", "c", "vol"]]]))
            fs_t, fs_r = _funding(RR, str(pair), te - 3 * 86_400_000, b0 + 73 * HR) if len(t) else (np.array([], "int64"), np.array([]))
        except SystemExit as e:                       # the study fetcher stops on 418 / 429 with SystemExit — never kill the scout
            _STOP["why"] = str(e)[:80]
            raise RuntimeError(f"Binance fetch stopped ({e})")
        except Exception as e:
            code = getattr(e, "code", None)
            if code in (418, 429, 403):               # (656 review) fundingRate's urllib HTTPError: stop every fetch for the rest of the run
                _STOP["why"] = f"HTTP {code} on fundingRate"
            raise RuntimeError(f"fetch failed ({type(e).__name__}: {str(e)[:60]})")
        _PATHS[key] = (np.asarray(t, "int64"), o, h, l, c, fs_t, fs_r)
    t, o, h, l, c, fs_t, fs_r = _PATHS[key]
    i0 = int(np.searchsorted(t, b0))
    if not len(t) or i0 >= len(t) or (entry == "open" and int(t[i0]) != b0):   # a shadow needs its entry bar's open; a fill only a path
        return "NO_DATA"
    E = float(o[i0]) if entry == "open" else float(E)
    if int(t[-1]) < need_end - BAR:
        if now < need_end + 24 * HR:
            return None                               # the tail is not published / fetched yet — wait (a later run re-reads it)
        return "NO_DATA"                              # a day later and still cut short → the data does not exist (out, never TIME)
    w = walk_arrays(t, o, h, l, c, i0, E, te + 10_000, fs_t, fs_r, tp, sl, end_t=need_end)
    return "NO_DATA" if w is None else w


def price_fill(pair, te, E):
    """→ (price-TP net, net-TP net, price-TP why, net-TP why) for one closed fill, both under the LIVE stop (💸 685), "NO_DATA" (never
    priceable → out) or None (data not ready / unreadable)."""
    w = walk_fill(pair, te, E)
    if w == "NO_DATA":                                # (671 review) the data does not exist (delisted / cut short) → out of the read, never a permanent hold
        return "NO_DATA"
    if not isinstance(w, dict):
        return None
    return old_tp(w), today(w), old_tp(w, "why"), today(w, "why")


def report(frame=None, state_path=STATE, floor_ms="auto", pricer=None):
    import pandas as pd
    out = [f"## 💸 FLATBASE net take profit (DECISION_LOG {DL}) — revert gate (alert only)",
           "net TP = the take profit moves out by the funding paid · evidence: backtest +1.155 → +1.224 %/fill (156 better / 5 worse)"]
    if floor_ms == "auto":
        import scout_gatekit as GK
        floor_ms = GK.dl_deploy_ms(DL, lag_min=10, label=f"FLATBASE net TP (DECISION_LOG {DL})")
    if floor_ms is None:
        out.append(f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted.")
        return "\n".join(out)
    if frame is None:
        import export_glob as EG
        fs = sorted(EG.glob_exports(os.path.expanduser("~/Downloads/scalpars_orders_*.csv")), key=os.path.getmtime)
        parts = []
        for f in fs:
            try:
                x = pd.read_csv(f, low_memory=False, usecols=lambda c: c in ("opened_at", "pair", "direction", "status", "entry_strategy", "entry_price"))
                parts.append(x[(x.entry_strategy == "FLATBASE_SHORT") & (x.status == "CLOSED")])
            except Exception:
                continue
        frame = pd.concat(parts).drop_duplicates(["opened_at", "pair", "direction"], keep="last") if parts else pd.DataFrame()
    pricer = pricer or price_fill
    rows, lines = [], []
    if len(frame):
        frame = frame.assign(tms=[int(pd.Timestamp(str(v)[:19]).value // 10**6) for v in frame.opened_at])
        for r in frame[frame.tms >= floor_ms].sort_values("tms").itertuples():
            try:
                p = pricer(r.pair, r.tms // BAR * BAR, float(r.entry_price))
            except Exception as e:
                lines.append(f"  ⏸ {r.pair} {str(r.opened_at)[:16]}: not priced ({type(e).__name__}) — later fills wait")
                break
            if p == "NO_DATA":
                lines.append(f"  ✖ {r.pair} {str(r.opened_at)[:16]}: no price data — out of the read")
                continue
            if p is None:
                lines.append(f"  ⏸ {r.pair} {str(r.opened_at)[:16]}: path not ready — later fills wait")
                break
            touched = p[2] == "TP" and p[3] != "TP"            # (review) the price TP hit, the net TP did not (STOP or TIME)
            rows.append((p[1] - p[0], touched))
            lines.append(f"  {r.pair} {str(r.opened_at)[:16]}: price TP {p[0]:+.2f} ({p[2]}) → net TP {p[1]:+.2f} ({p[3]}) · Δ {p[1] - p[0]:+.2f}"
                         + (" · ⚠ touched the price TP then stopped" if touched else ""))
    v, txt, n = gate(rows)
    st = None
    if state_path:
        try:
            st = json.load(open(state_path))
        except FileNotFoundError:
            st = {}
        except Exception:
            st = None
        if st is not None and "verdict" not in st and n is not None:
            st = dict(verdict=v, detail=txt, run_at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
            try:
                json.dump(st, open(state_path, "w"))
            except Exception:
                st = {}
                out.append("  ⚠ state not saved — not frozen, re-read next run")
    if st and st.get("verdict"):
        out.append(f"FROZEN ({st.get('run_at')}): {st['verdict']} — {st.get('detail')}")
    else:
        out.append(f"now: {v} — {txt}")
    out.extend(lines[-25:])
    return "\n".join(out)


def run():
    return [report(), ""]


if __name__ == "__main__":
    print(report())
