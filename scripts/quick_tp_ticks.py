#!/usr/bin/env python3
"""⚡ Quick take-profit watch lines — shared tick reader + pure rule / gate core (DECISION_LOG 721, operator 2026-12-11 "yes register both
watch lines"; OBSERVE only — alert-only, never changes config; public Binance data only).

Used by scripts/scout_fb_quick_tp_721.py (FB_QUICK_TP: +1.5 % within 2 min) and scripts/scout_dist_quick_tp_721.py (DIST_QUICK_TP: +4 %
within 5 min). Each line reads every CLOSED real fill of its sleeve opened ≥ its deploy floor, finds the first TRADE through +X % our way
(short: price < entry × (1 − (X + thru) %)) on ticks from the recorded entry (opened_at, entry_price), and prices a SHADOW exit:
  fired  (hit ≤ T min after entry, before the booked close, X below the fill's own TP) → X − 0.07 (taker in 0.05 + resting maker out 0.02)
  else   → the booked pnl_percentage.
Δ = shadow − booked per fill (two-sided: a give-back loser saved is +, a winner cut short is −).

TICKS   window(pair, te) = aggTrades in [te, te + 5 min]: fapi /fapi/v1/aggTrades (startTime / endTime, weight 20, paced, the used-weight header
        read, ≥ 900 → wait for the next minute) while the fill is < 1.9 days old (the API refuses older time searches), else the public
        data.binance.vision daily archive (futures / um / daily / aggTrades zip for each pair-day the window touches; parsed as plain CSV,
        window cut, zip deleted). The cut window is cached as a small CSV under reports/backtest_cache/quick_tp_ticks/ (gitignored).
        → ("OK", [(ms, price)…]) · ("PENDING", why) — not published / transient / stopped: this and LATER fills wait (the counted fills stay a
        prefix) · ("UNPRICED", why) — never readable (fapi 400; an archive 404 / 403 / unreadable zip once the day ended ≥ 3 days ago):
        listed, never counted. 418 / 429 → the shared scout cooldown is armed and nothing more is fetched this run; 403 stops the run too.
        Every request runs under a HARD wall-clock limit (daemon thread: fapi 30 s, archive 300 s — a DNS stall cannot hang the scout);
        an archive pair-day is downloaded once per run (two fills on one pair-day share it).
PREFIX  fills in open-time order; a still-OPEN fill (or PENDING ticks) ends the priced prefix, so the first N can never change membership.
GATE    first N priced fills: CANDIDATE iff Σ Δ > 0 ∧ Σ Δ without the top > 0 ∧ saved ≥ cut, else RETIRE (0 fires in the first N → Σ 0 →
        RETIRE). Written ONCE to reports/.<key>_gate.json and never re-read or rewritten after (frozen).
"""
import csv
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)

MIN, HOUR, DAY = 60_000, 3_600_000, 86_400_000
WIN_MS = 5 * MIN
FEE_QUICK = 0.07                         # taker entry 0.05 + resting maker exit 0.02
FAPI_MAX_AGE_MS = int(1.9 * DAY)         # fapi aggTrades time search: last ~2 days only (code -4166 beyond)
ARCH_PENDING_MS = 3 * DAY                # an archive day missing < 3 days after it ended = not published yet (PENDING)
ARCH_MAX_BYTES = 600 * 1024 * 1024
WEIGHT_WAIT, PACE_S = 900, 0.25
FAPI_WALL_S, ARCH_WALL_S = 30.0, 300.0     # hard wall-clock limits per request (DNS included)
CACHE = os.path.join(_R, "reports", "backtest_cache", "quick_tp_ticks")
FAPI_AGG = "https://fapi.binance.com/fapi/v1/aggTrades?symbol={s}&startTime={a}&endTime={b}&limit=1000"
FAPI_AGG_ID = "https://fapi.binance.com/fapi/v1/aggTrades?symbol={s}&fromId={i}&limit=1000"
ARCHIVE_URL = "https://data.binance.vision/data/futures/um/daily/aggTrades/{p}/{p}-aggTrades-{d}.zip"
UA = {"User-Agent": "research-client/1.0"}

_RUN = {"stop": None, "used": 0, "days": {}}   # per-run fetch state (a 418 / 429 / 403 stops every later fetch of the run; "days" = the
                                               # parsed archive (pair, day) → (t, p), so two fills on one pair-day download it once)


# ─────────────────────────────────────────── pure rule / gate core ───────────────────────────────────────────
def first_through_ms(ticks, te, E, X, thru=0.0):
    """→ ms of the first trade at or after te with price < E × (1 − (X + thru) %) (a short's +X % our way, trade-through), else None. PURE."""
    if not (E and E > 0):
        return None
    lv = float(E) * (1 - (float(X) + float(thru)) / 100.0)
    for t, p in ticks or ():
        if int(t) >= int(te) and float(p) < lv:
            return int(t)
    return None


def shadow_fill(booked, te, hit_ms, X, T_min, close_ms=None, own_tp=None, fee=FEE_QUICK):
    """→ dict(fired, t_min, shadow, delta, exit_ms). Fires iff hit within T_min of te (inclusive), not after the booked close (the booked
    stop / TP came first otherwise) and X below the fill's own TP (a quick TP at or above its own TP is no change). PURE."""
    booked = float(booked)
    t_min = None if hit_ms is None else (int(hit_ms) - int(te)) / MIN
    fired = (t_min is not None and 0 <= t_min <= float(T_min) + 1e-12
             and (close_ms is None or int(hit_ms) <= int(close_ms))
             and (own_tp is None or not np.isfinite(own_tp) or float(X) < float(own_tp)))
    sh = float(X) - float(fee) if fired else booked
    return dict(fired=bool(fired), t_min=t_min, shadow=sh, delta=sh - booked, exit_ms=(int(hit_ms) if fired else close_ms))


def tally(rows):
    """rows = [dict(delta, booked, fired, label)] → two-sided summary. saved = booked loser the rule improves · cut = booked winner it
    worsens · other = the rest of the fires (a small winner improved / a loser worsened). PURE."""
    import review_math as RM
    d = np.array([float(r["delta"]) for r in rows], float) if rows else np.array([], float)
    b = np.array([float(r["booked"]) for r in rows], float) if rows else np.array([], float)
    f = np.array([bool(r["fired"]) for r in rows], bool) if rows else np.array([], bool)
    sv = f & (b < 0) & (d > 0)
    ct = f & (b >= 0) & (d < 0)
    lo = RM.loo(list(d), [r.get("label", str(i)) for i, r in enumerate(rows)]) if rows else dict(total=0.0, without_top=0.0)
    return dict(n=len(rows), fires=int(f.sum()), saved_n=int(sv.sum()), saved_sum=float(d[sv].sum()), cut_n=int(ct.sum()),
                cut_sum=float(d[ct].sum()), other_n=int((f & ~sv & ~ct).sum()), other_sum=float(d[f & ~sv & ~ct].sum()),
                sum=float(d.sum()), without_top=float(lo["without_top"]))


def gate(rows, n_gate):
    """🔒 frozen gate on the FIRST n_gate priced fills (open-time order): CANDIDATE iff Σ Δ > 0 ∧ Σ Δ without the top fill > 0 ∧ losers saved
    count ≥ winners cut count; else RETIRE (0 fires → Σ 0 → RETIRE). Fewer → COLLECTING n/N. → (verdict, summary dict or None). PURE."""
    if len(rows) < n_gate:
        return "COLLECTING", None
    s = tally(rows[:n_gate])
    ok = s["sum"] > 0 and s["without_top"] > 0 and s["saved_n"] >= s["cut_n"]
    return ("CANDIDATE" if ok else "RETIRE"), s


def dcr_pair(rows, one_size, t0, t1):
    """daily compound at ONE size (DL 503) booked vs shadow over [t0, t1] (each fill on its own close day; a fired shadow closes at the
    hit). → (before, after) %/day."""
    from best_case import one_size as OS
    if not rows:
        return float("nan"), float("nan")
    cb = pd.to_datetime([int(r["close_ms"]) for r in rows], unit="ms")
    ca = pd.to_datetime([int(r["exit_ms"] if r["exit_ms"] is not None else r["close_ms"]) for r in rows], unit="ms")
    m = np.ones(len(rows), bool)
    return (OS.dcr(cb, OS.frac([r["booked"] for r in rows], one_size), m, t0, t1),
            OS.dcr(ca, OS.frac([r["shadow"] for r in rows], one_size), m, t0, t1))


# ─────────────────────────────────────────── tick reader ───────────────────────────────────────────
def _cache_path(pair, te, win):
    return os.path.join(CACHE, f"{pair}_{int(te)}_{int(win)}.csv")


def _read_cache(p):
    with open(p) as f:
        r = csv.reader(f)
        next(r, None)
        return [(int(a), float(b)) for a, b in r]


def _write_cache(p, rows):
    os.makedirs(CACHE, exist_ok=True)
    tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["T", "p"])
        w.writerows(rows)
    os.replace(tmp, p)


def _cooling(now):
    try:
        import binance_cooldown as BC
        import scout_b1h_negflank as NF
        return max(BC.read_until_ms(), NF._cooldown_until()) > now
    except Exception:
        return False


def _arm(code, retry_after, now):
    try:
        import scout_b1h_negflank as NF
        NF._arm_cooldown(code, retry_after, now)
    except Exception:
        pass


def _wall(fn, timeout_s):
    """run fn() in a daemon thread joined with a HARD wall-clock timeout (DNS stalls included — the scout_b1h_negflank._fetch pattern);
    → fn's result · its exception re-raised · TimeoutError."""
    box = {}

    def _go():
        try:
            box["ok"] = fn()
        except BaseException as e:                          # handed back to the caller thread
            box["err"] = e
    th = threading.Thread(target=_go, daemon=True)
    th.start()
    th.join(timeout_s)
    if th.is_alive():
        raise TimeoutError(f"exceeded {timeout_s:.0f} s wall clock")
    if "err" in box:
        raise box["err"]
    return box["ok"]


def _urlopen_read(url, timeout_s):
    """→ (headers dict, body bytes) — the whole request under the wall clock."""
    def _go():
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=max(1.0, timeout_s)) as r:
            return dict(r.headers.items()), r.read()
    return _wall(_go, timeout_s)


def _fapi_get(url, now):
    if _RUN["used"] >= WEIGHT_WAIT:                         # ≤ 1,200 weight / min: wait for the next minute's budget
        time.sleep(61 - time.time() % 60)
        _RUN["used"] = 0
    time.sleep(PACE_S)
    h, body = _urlopen_read(url, FAPI_WALL_S)
    _RUN["used"] = int({k.lower(): v for k, v in h.items()}.get("x-mbx-used-weight-1m") or _RUN["used"])
    return json.loads(body.decode())


def _fapi_window(pair, a, b, now):
    out, url = {}, FAPI_AGG.format(s=urllib.parse.quote(pair), a=int(a), b=int(b))
    for _ in range(200):
        js = _fapi_get(url, now)
        for z in js:
            if a <= int(z["T"]) <= b:
                out[int(z["a"])] = (int(z["T"]), float(z["p"]))
        if len(js) < 1000 or int(js[-1]["T"]) >= b:
            break
        url = FAPI_AGG_ID.format(s=urllib.parse.quote(pair), i=int(js[-1]["a"]) + 1)
    return sorted(out.values())


def _archive_day(pair, day, now):
    """one archive pair-day → (t, p) arrays, or a ("PENDING" | "UNPRICED", why) tuple. Cached per run. A 404 / 403 / unreadable zip is
    PENDING while the day ended < ARCH_PENDING_MS ago, then UNPRICED (a corrupt / refused archive never blocks later fills for good)."""
    import scout_long_stop4 as LS                           # shared, plain-CSV aggTrades zip parser (untrusted download)
    k = (pair, day)
    if k in _RUN["days"]:
        return _RUN["days"][k]
    old = now - (int(pd.Timestamp(day).value // 1_000_000) + DAY) >= ARCH_PENDING_MS
    tdir = os.path.join(CACHE, "_zip")
    os.makedirs(tdir, exist_ok=True)
    tmp = os.path.join(tdir, f"{pair}_{day}.{os.getpid()}.zip")

    def _dl():
        with urllib.request.urlopen(urllib.request.Request(ARCHIVE_URL.format(p=pair, d=day), headers=UA), timeout=60) as r:
            size = int(r.headers.get("Content-Length") or 0)
            if size > ARCH_MAX_BYTES:
                return size
            with open(tmp, "wb") as fo:
                while True:
                    blk = r.read(1 << 20)
                    if not blk:
                        break
                    fo.write(blk)
        return 0
    try:
        try:
            big = _wall(_dl, ARCH_WALL_S)
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                _arm(e.code, (e.headers or {}).get("Retry-After"), now)
                _RUN["stop"] = f"archive HTTP {e.code}"
                return ("PENDING", _RUN["stop"])
            if e.code == 403:
                _RUN["stop"] = "archive HTTP 403"
            if e.code in (403, 404):
                return ("UNPRICED", f"archive {day} HTTP {e.code} (≥ 3 days after the day)") if old else ("PENDING", f"archive {day} HTTP {e.code}")
            return ("PENDING", f"archive {day} HTTP {e.code}")
        except Exception as e:                              # timeout / network → transient
            return ("PENDING", f"archive {day} fetch failed ({type(e).__name__})")
        if big:
            out = ("UNPRICED", f"archive {day} too big ({big >> 20} MB)")
        else:
            try:
                t, p = LS.parse_agg_zip(tmp)
                if len(t) and int(t.max()) > 10 ** 14:       # µs timestamps → ms
                    t = t // 1000
                out = (t, p)
            except Exception as e:
                return ("UNPRICED", f"archive {day} unreadable ({type(e).__name__})") if old else ("PENDING", f"archive {day} unreadable ({type(e).__name__})")
        _RUN["days"][k] = out
        return out
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _archive_window(pair, a, b, now):
    """→ rows in [a, b] or a ("PENDING" | "UNPRICED", why) tuple; a window crossing midnight reads both pair-days."""
    rows = []
    for day in sorted({pd.Timestamp(int(x), unit="ms").strftime("%Y-%m-%d") for x in (a, b)}):
        r = _archive_day(pair, day, now)
        if isinstance(r[0], str):
            return r
        t, p = r
        m = (t >= a) & (t <= b)
        rows += list(zip(t[m].tolist(), p[m].tolist()))
    return sorted(rows)


def window(pair, te, win=WIN_MS, now_ms=None, fetch=True):
    """aggTrades (ms, price) in [te, te + win] for one fill → ("OK", rows) · ("PENDING", why) · ("UNPRICED", why). Never raises."""
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    pair, te, win = str(pair), int(te), int(win)
    p = _cache_path(pair, te, win)
    if os.path.exists(p):
        try:
            return "OK", _read_cache(p)
        except Exception:
            pass
    if now < te + win + MIN:
        return "PENDING", "window not over"
    if not fetch:
        return "PENDING", "no fetch"
    if _RUN["stop"]:
        return "PENDING", f"fetching stopped this run ({_RUN['stop']})"
    if _cooling(now):
        _RUN["stop"] = "shared Binance cooldown active"
        return "PENDING", _RUN["stop"]
    a, b = te, te + win
    try:
        if now - te < FAPI_MAX_AGE_MS:
            rows = _fapi_window(pair, a, b, now)
        else:
            rows = _archive_window(pair, a, b, now)
            if isinstance(rows, tuple):
                return rows
    except urllib.error.HTTPError as e:
        if e.code in (418, 429):
            _arm(e.code, (e.headers or {}).get("Retry-After"), now)
            _RUN["stop"] = f"fapi HTTP {e.code}"
            return "PENDING", _RUN["stop"]
        if e.code == 403:
            _RUN["stop"] = "fapi HTTP 403"
            return "PENDING", _RUN["stop"]
        if e.code == 400:
            return "UNPRICED", "fapi HTTP 400 (symbol / range refused)"
        return "PENDING", f"fapi HTTP {e.code}"
    except Exception as e:
        return "PENDING", f"fetch failed ({type(e).__name__})"
    try:
        _write_cache(p, rows)
    except OSError:
        pass
    return "OK", rows


# ─────────────────────────────────────────── orders + report (shared by both lines) ───────────────────────────────────────────
COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "entry_price", "pnl_percentage", "close_reason",
        "entry_dist_tp_pct", "distribution_trail_k")   # 🔁 (794) cfg require_col: DIST reads only its trail rows
NEVER_FILLED = {"CANCELLED", "CANCELED", "FAILED", "REJECTED", "EXPIRED"}
EXPORT_GLOB = os.path.expanduser("~/Downloads/scalpars_orders_paper_*.csv")


def _ms(v):
    """ISO time → ms (sub-second kept when the export has it; a tz-aware stamp → naive UTC)."""
    t = pd.Timestamp(str(v).strip().replace(" ", "T"))
    if t.tzinfo is not None:
        t = t.tz_convert(None)
    return int(t.value // 1_000_000)


def load(strategy, paths=None):
    """SHORT fills of one sleeve from every orders export (paper + live), dedup (opened_at[:19], pair, direction) — a CLOSED row wins, then
    the newest export; CLOSED + still-OPEN rows kept in open-time order (`open` flag: an open fill ends the priced prefix, so a later-opened
    fill that closed first can never slip into the first N); never-filled rows (cancelled / failed / rejected / expired) out; operator-closed
    out (scout_gatekit). → (kept frame, operator-closed frame)."""
    import export_glob as EG
    import scout_gatekit as GK
    paths = paths if paths is not None else sorted(EG.glob_exports(EXPORT_GLOB), key=os.path.getmtime)
    fr = []
    for k, f in enumerate(paths):
        try:
            x = pd.read_csv(f, low_memory=False, usecols=lambda c: c in COLS)
        except Exception:
            continue
        for c in COLS:
            if c not in x:
                x[c] = None
        fr.append(x[(x.entry_strategy.astype(str) == strategy) & (x.direction.astype(str).str.upper() == "SHORT")].assign(_m=k))
    if not fr:
        e = pd.DataFrame(columns=list(COLS))
        return e, e
    a = pd.concat(fr, ignore_index=True)
    a["_k"] = a.opened_at.astype(str).str.replace(" ", "T").str[:19]
    a["_c"] = (a.status.astype(str).str.upper() == "CLOSED").astype(int)
    a = a.sort_values(["_c", "_m"], kind="stable").drop_duplicates(["_k", "pair", "direction"], keep="last")
    stt = a.status.astype(str).str.upper()
    a = a[~stt.isin(NEVER_FILLED)].copy()
    a["open"] = a.status.astype(str).str.upper() != "CLOSED"
    a["booked"] = pd.to_numeric(a.pnl_percentage, errors="coerce")
    a["E"] = pd.to_numeric(a.entry_price, errors="coerce")
    a = a[a.E.notna() & (a.E > 0) & (a.open | a.booked.notna())]
    a["te"] = [_ms(v) for v in a.opened_at]
    a["tc"] = [(_ms(v) if isinstance(v, str) and v.strip() else None) for v in a.closed_at]
    a = a.sort_values("te").reset_index(drop=True)
    return GK.split_operator_closed(a) if len(a) else (a, a.iloc[0:0])


def price_rows(frame, cfg, floor_ms, now_ms=None, fetch_fn=None):
    """→ (priced rows in open order — a prefix, stopping at the first still-OPEN fill or PENDING ticks —, unpriced list, pending note or None)."""
    fetch_fn = fetch_fn or window
    rows, unpriced, pend = [], [], None
    sub = frame[frame.te >= int(floor_ms)] if len(frame) else frame
    req = cfg.get("require_col")                     # 🔁 (DECISION_LOG 794) a line re-based on an exit stored per row (DIST trail: distribution_trail_k)
    if req and len(sub):                             # reads only the rows that ran it (> 0); a frame without the column → none
        sub = sub[(pd.to_numeric(sub[req], errors="coerce") > 0).values] if req in sub.columns else sub.iloc[0:0]
    for r in sub.itertuples():
        lab = f"{r.pair} {str(r.opened_at)[5:16]}"
        if bool(getattr(r, "open", False)):
            pend = f"{lab}: still open — this and later fills wait"
            break
        st, tk = fetch_fn(r.pair, int(r.te), win=WIN_MS, now_ms=now_ms)
        if st == "UNPRICED":
            unpriced.append(f"{lab} ({tk})")
            continue
        if st != "OK":
            pend = f"{lab}: {tk} — this and later fills wait"
            break
        own = getattr(r, "entry_dist_tp_pct", None) if cfg.get("own_tp_col") else None
        try:
            own = float(own) if own is not None else None
        except (TypeError, ValueError):
            own = None
        tc = int(r.tc) if r.tc is not None and pd.notna(r.tc) else None
        hit = first_through_ms(tk, int(r.te), float(r.E), cfg["X"], cfg.get("thru", 0.0))
        s = shadow_fill(float(r.booked), int(r.te), hit, cfg["X"], cfg["T"], tc, own)
        rows.append(dict(s, booked=float(r.booked), label=lab, close_ms=tc if tc is not None else int(r.te), n_ticks=len(tk)))
    return rows, unpriced, pend


def state_file(cfg):
    """the line's frozen-verdict file (reports/.<key>_gate.json, the other scouts' gate-JSON pattern)."""
    return os.path.join(_R, "reports", f".{cfg['key'].lower()}_gate.json")


def gate_lines(cfg, rows, state_path):
    """🔒 the frozen gate: a verdict already in the state file is shown and NEVER re-read / rewritten; else read on the first N priced fills
    and, once decided (CANDIDATE / RETIRE), written once. A state file that cannot be read → nothing is frozen this run (shown)."""
    key = f"{cfg['key']}@{cfg['dl']}"
    st = {}
    if state_path and os.path.exists(state_path):
        try:
            with open(state_path) as f:
                st = json.load(f) or {}
        except Exception:
            return [f"🔒 gate: ⚠ state file unreadable ({os.path.basename(state_path)}) — not read this run"]
    if isinstance(st.get(key), dict) and st[key].get("verdict"):
        z = st[key]
        return [f"🔒 FROZEN ({z.get('at')}): **{z['verdict']}** — {z.get('text')}"]
    v, g = gate(rows, cfg["n_gate"])
    if v == "COLLECTING":
        return [f"🔒 gate (frozen, alert only): ⏳ COLLECTING {len(rows)}/{cfg['n_gate']}"]
    txt = (f"first {cfg['n_gate']}: Σ Δ {g['sum']:+.2f} · without the top {g['without_top']:+.2f} · saved {g['saved_n']} vs cut {g['cut_n']} · "
           f"fires {g['fires']}" + (" → candidate for a ship decision (operator decides)" if v == "CANDIDATE" else " → retire the line"))
    out = [f"🔒 gate on the first {cfg['n_gate']} (frozen, alert only): **{v}** — {txt}"]
    if state_path:
        try:
            st[key] = dict(verdict=v, text=txt, at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
            tmp = f"{state_path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(st, f, indent=1)
            os.replace(tmp, state_path)
        except OSError:
            out.append("  ⚠ verdict not saved — not frozen, re-read next run")
    return out


def report(cfg, floor_ms, paths=None, now_ms=None, fetch_fn=None, dry_run=False, state_path=None):
    """→ printed lines for one quick-TP line. Never raises."""
    head = [f"## ⚡👁 {cfg['key']} — +{cfg['X']:g} % within {cfg['T']:g} min vs the booked exit ({cfg['sleeve']}, DECISION_LOG {cfg['dl']}; OBSERVE, alert only)",
            f"rule: the first trade through +{cfg['X']:g} %" + (f" (+{cfg['thru']:g} % trade-through)" if cfg.get("thru") else "")
            + f" our way ≤ {cfg['T']:g} min after the recorded entry, before the booked close → exit +{cfg['X']:g} − {FEE_QUICK:g} fees "
            f"(resting maker); else the booked % · live exit: {cfg['exit_txt']}",
            f"registration evidence (in-sample, NEVER counted): {cfg['evidence']}"]
    try:
        if floor_ms is None:
            return head + [f"⚠ NOT EVALUABLE — DEPLOY_UTC is not set and the DECISION_LOG {cfg['dl']} commit is not in git yet; nothing is counted.", ""]
        kept, ox = load(cfg["strategy"], paths)
        rows, unp, pend = price_rows(kept, cfg, floor_ms, now_ms, fetch_fn)
        since = pd.Timestamp(int(floor_ms), unit="ms")
        L = head + [(f"🧪 DRY-RUN (cohort from {since:%Y-%m-%d %H:%M} UTC — in-sample, the frozen gate is NOT read)" if dry_run else
                     f"cohort: CLOSED {cfg['strategy']} fills opened ≥ {since:%Y-%m-%d %H:%M} UTC" + (" (DEPLOY_UTC)" if cfg.get("deploy_set") else
                                                                                                        f" (the later of the DL {cfg['dl']} commit and its re-base commit + 10 min — set DEPLOY_UTC)"))
                    + f" · priced {len(rows)} · unpriced {len(unp)} · operator-closed out {len(ox)}"
                    + (f" · only rows with {cfg['require_col']} > 0 (🔁 {cfg.get('rebase_note', 're-based')})" if cfg.get("require_col") else "")]
        s = tally(rows)
        t1 = max([r["close_ms"] for r in rows] + [r["exit_ms"] or 0 for r in rows] + [int(floor_ms)])
        b0, b1 = dcr_pair(rows, cfg["one_size"], since.normalize(), pd.Timestamp(t1, unit="ms").normalize())
        if rows:
            import review_math as RM
            L.append(f"fires {s['fires']} of {s['n']} · losers saved {s['saved_n']} (Σ {s['saved_sum']:+.2f}) · winners cut {s['cut_n']} "
                     f"(Σ {s['cut_sum']:+.2f}) · other fires {s['other_n']} (Σ {s['other_sum']:+.2f}) · Σ Δ {s['sum']:+.2f} pts")
            L.append("LOO: " + RM.loo_text([r["delta"] for r in rows], [r["label"] for r in rows]))
            L.append(f"daily compound at one size {cfg['one_size']:.4f} ({since:%m-%d} → {pd.Timestamp(t1, unit='ms'):%m-%d}): booked {b0:+.3f} → shadow {b1:+.3f} %/day")
            tf = [r["t_min"] for r in rows if r["fired"]]
            if tf:
                L.append(f"fire time after entry: median {float(np.median(tf)):.2f} min (range {min(tf):.2f} … {max(tf):.2f}) · "
                         f"booked % of the fired fills: {sum(1 for r in rows if r['fired'] and r['booked'] < 0)} losers / "
                         f"{sum(1 for r in rows if r['fired'] and r['booked'] >= 0)} winners")
        else:
            L.append("no priced fill yet")
        if unp:
            L.append("unpriced (never counted): " + " · ".join(unp[:10]))
        if pend:
            L.append(f"⏸ {pend}")
        if not dry_run:
            L += gate_lines(cfg, rows, state_path if state_path is not None else state_file(cfg))
        return L + [""]
    except Exception as e:
        return head + [f"unreadable ({type(e).__name__}: {str(e)[:100]})", ""]


def main(cfg, deploy_ms_fn, argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=None, help="DRY-RUN cohort start (in-sample sanity check; the gate is not read)")
    ap.add_argument("paths", nargs="*")
    a = ap.parse_args(argv)
    if a.since:
        floor, dry = _ms(pd.Timestamp(a.since).isoformat()), True
    else:
        floor, dry = deploy_ms_fn(), False
    print("\n".join(report(cfg, floor, paths=(a.paths or None), dry_run=dry)))
