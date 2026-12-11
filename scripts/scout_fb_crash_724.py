#!/usr/bin/env python3
"""👁🌋 Scout — FB_BEAR_CRASH: FLATBASE_SHORT fills entered while BTC is in the bear-crash state (DECISION_LOG 724, operator 2026-12-11;
OBSERVE only — tagged fills keep trading; alert-only, never changes config).

ORIGIN     reports/B29_SHORT_CRASH_PAUSE_2026-12-11.md: a Flatbase pause in the crash cell fails 3 of 4 legs of the expectancy bar and the
           DL 652 rejection reason still holds (the pre-batch cell is FB's best) → the study's proposed observe line, frozen now.
COHORT     every CLOSED real FLATBASE_SHORT fill opened ≥ DEPLOY_UTC (None → the DL 724 commit + 10 min from git, else NOT EVALUABLE),
           orders exports (scout_flatbase_short.load_orders: paper + live, dedup (opened_at, pair, direction), CLOSED wins), operator-closed
           out, ON TODAY'S STACK (scripts/today_stack_723.fb_today_stack: FUNDING_ABOVE_BASE judged live, HH re-admits / the pinned master
           NOT used here — real fills only; net = re-walked on today's exit (net TP +5 / price stop +10 / 72 h) or, for a fill that already
           ran it and is not walkable yet, its booked net; an older-exit fill without a walk is pending → out, listed).
TAG        the DIST_THIN_CRASH crash state (scripts/scout_dist_thin_crash_724: BTC last closed 1d EMA50 < EMA200 ∧ ≤ −20 % below its 30-day
           high, closed days) at the fill's open. Unreadable → UNREAD (listed, never counted). Untagged = outside the crash state.
EPISODE    crash-state runs merged over gaps of ≤ 3 days (as B29_SHORT_CRASH_PAUSE); "new" = its first day's 00:00 UTC ≥ the deploy floor. Counted per episode that holds
           ≥ 1 tagged fill.
🔒 GATE    (frozen 2026-12-11, alert only, never auto). Counted = closed fills in open order up to the first still-OPEN Flatbase fill, or the
           first fill whose value is not final yet (booked, 72 h path not re-walkable yet · pending re-walk) — so a later re-walk can never flip
           an earlier read; an OPEN row > 7 days old is listed "stale open — check", not blocking. At the
           first prefix with ≥ 3 NEW crash episodes holding tagged fills AND ≥ 15 tagged fills → read, written once (PAUSE CANDIDATE / RETIRE only) to
           reports/.fb_bear_crash_gate.json (key FB_BEAR_CRASH@724):
             PAUSE CANDIDATE (operator decides) iff tagged pooled avg < 0 ∧ ≥ 2 of the FIRST 3 new episodes have a negative tagged avg ∧
               the one-size DCR (DL 503, X = invest 0.2 × 0.24375 × 5, floor day → last close) WITHOUT the tagged fills > the DCR WITH them;
             else RETIRE iff tagged avg ≥ the untagged (outside-crash) avg of the same prefix (the study's kept-outside avg was +1.06);
             else KEEP OBSERVING — not a verdict: its text (numbers + time) is written once under `read1` (shown, never re-computed) → read
               again ONCE at the first prefix with ≥ 6 new episodes ∧ ≥ 30 tagged fills (same rules; whatever it reads is frozen).
           Before: COLLECTING episodes n/3 · fills n/15.
Usage      venv/bin/python -I scripts/scout_fb_crash_724.py [--since ISO (DRY-RUN, in-sample, the gate is not read)] [export.csv …]"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_dist_thin_crash_724 as C   # noqa: E402  (shared crash state, episodes, BTC rows, stats)

DL = 724
KEY = "FB_BEAR_CRASH"
# ⚠ PLACEHOLDER — set to the DECISION_LOG 724 deploy (push time, UTC). None = the DL 724 commit + 10 min from git.
DEPLOY_UTC = None
SLEEVE = "FLATBASE_SHORT"
EP_GATE, N_GATE, NEG_EPS = 3, 15, 2
EP_SECOND, N_SECOND = 6, 30      # the one re-read after a KEEP (operator 12-11)
DAY = C.DAY
STATE = os.path.join(_R, "reports", ".fb_bear_crash_gate.json")
NEVER_FILLED = C.NEVER_FILLED
EVIDENCE = ("backtest crash cell 67 · 73 % · +0.66 (episode CI −0.88 … +2.10) · before this batch 46 · 78 % · +1.53 (FB's best cell — "
            "the DL 652 rejection reason still holds) · this batch 20 · 65 % · −0.69 · whole-history DCR +0.158 → +0.147 %/day if paused · "
            "switch ON 77 of 1,261 days in 7 episodes, never during B1–B27 (B29_SHORT_CRASH_PAUSE_2026-12-11)")


# ═══════════════════════════ pure core ═══════════════════════════
def retag(rows):
    """C.build_rows rows (built with no volume) → tag CRASH (crash state) · OUTSIDE · UNREAD. PURE."""
    m = {"THIN": "CRASH", "THICK": "CRASH", "UNSCORED": "CRASH", "NONCRASH": "OUTSIDE", "UNREAD": "UNREAD"}
    return [dict(r, tag=m[r["tag"]]) for r in rows]


def build_rows(frame, open_o, floor_ms, states, holds=(), now_ms=None):
    """frame: o, pair, net, tc → (rows tagged CRASH / OUTSIDE / UNREAD in open order, pause note, stale opens); holds end the prefix
    (C.build_rows). PURE given now_ms."""
    f = frame.assign(vol=None, stamp_dd=None) if len(frame) else frame
    rows, note, stale = C.build_rows(f, open_o, floor_ms, states, holds=holds, now_ms=now_ms)
    return retag(rows), note, stale


def new_episodes(tagged):
    """new episodes holding tagged fills → [(episode start, [nets])] in start order. PURE."""
    eps = {}
    for r in tagged:
        if r["ep_new"]:
            eps.setdefault(r["ep"], []).append(r["net"])
    return sorted(eps.items())


def dcr_with_without(rows, X, d0, d1):
    import today_stack_723 as TS
    f = lambda g: TS.dcr([r["net"] for r in g], [r["tc"] for r in g], d0, d1, X) if g else 0.0
    return f(rows), f([r for r in rows if r["tag"] != "CRASH"])


def judge(rows, X, floor_ms):
    """the frozen rules on one prefix → (verdict, text). PURE."""
    t = [r for r in rows if r["tag"] == "CRASH"]
    u = [r for r in rows if r["tag"] == "OUTSIDE"]
    ta = float(np.mean([r["net"] for r in t])) if t else float("nan")
    ua = float(np.mean([r["net"] for r in u])) if u else None
    e3 = new_episodes(t)[:EP_GATE]
    neg = sum(1 for _, x in e3 if np.mean(x) < 0)
    d0 = pd.Timestamp(int(floor_ms), unit="ms").normalize()
    d1 = pd.Timestamp(max(r["tc"] for r in rows), unit="ms").normalize()
    w, wo = dcr_with_without(rows, X, d0, d1)
    txt = (f"tagged {C.fmt(C.stats(t))} vs outside {C.fmt(C.stats(u))} · first {len(e3)} new episodes: "
           + " / ".join(f"{np.mean(x):+.2f} ({len(x)})" for _, x in e3)
           + f" → {neg} negative · DCR with {w:+.3f} → without {wo:+.3f} %/day")
    if ta < 0 and neg >= NEG_EPS and wo > w:
        return "PAUSE_CANDIDATE", f"{txt} → PAUSE CANDIDATE (operator decides)"
    if ua is not None and ta >= ua:
        return "RETIRE", f"{txt} → tagged avg ≥ outside avg → retire the line"
    return "KEEP_OBSERVING", f"{txt} → neither bar met" + ("" if u else " (no outside fill to compare)")


def gate(rows, X, floor_ms, read1_frozen=False):
    """→ (frozen verdict | None, text, live KEEP text | None). Read 1 at the first prefix with ≥ 3 new episodes holding tagged fills ∧ ≥ 15
    tagged: PAUSE_CANDIDATE / RETIRE → frozen; KEEP_OBSERVING is NOT frozen (live text) → read 2 at the first prefix with ≥ 6 new episodes
    ∧ ≥ 30 tagged, which freezes whatever it reads (same rules). read1_frozen = a read-1 KEEP is already stored → only read 2. PURE."""
    tagged, keep = [], ("stored" if read1_frozen else None)
    for k, r in enumerate(rows):
        if r["tag"] != "CRASH":
            continue
        tagged.append(r)
        ne = len(new_episodes(tagged))
        if keep is None and len(tagged) >= N_GATE and ne >= EP_GATE:
            v, txt = judge(rows[:k + 1], X, floor_ms)
            if v != "KEEP_OBSERVING":
                return v, f"read at {len(tagged)} tagged / {ne} episodes: {txt}", None
            keep = f"read at {len(tagged)} tagged / {ne} episodes: {txt}"
        elif keep is not None and len(tagged) >= N_SECOND and ne >= EP_SECOND:
            v, txt = judge(rows[:k + 1], X, floor_ms)
            return v, f"read again at {len(tagged)} tagged / {ne} episodes (final): {txt}", keep
    ne = len(new_episodes(tagged))
    if keep is not None:
        return None, f"KEEP OBSERVING (not frozen) — read again at ≥ {EP_SECOND} new episodes ∧ ≥ {N_SECOND} tagged (now {ne} · {len(tagged)})", keep
    return None, f"COLLECTING episodes {ne}/{EP_GATE} · fills {len(tagged)}/{N_GATE}", None


def gate_lines(rows, X, floor_ms, state_path, now_ms=None):
    """🔒 the one read, written ONCE; a frozen verdict is shown and never re-read."""
    key = f"{KEY}@{DL}"
    st = {}
    if state_path and os.path.exists(state_path):
        try:
            with open(state_path) as f:
                st = json.load(f) or {}
        except Exception:
            return [f"🔒 gate: ⚠ state file unreadable ({os.path.basename(state_path)}) — not read this run"]
    z = dict(st.get(key)) if isinstance(st.get(key), dict) else {}
    if z.get("verdict"):
        return [f"🔒 FROZEN ({z.get('at')}): **{z['verdict']}** — {z.get('text')}"]
    r1 = z.get("read1") if isinstance(z.get("read1"), dict) else None
    v, txt, keep = gate(rows, X, floor_ms, read1_frozen=bool(r1))
    at = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime((now_ms or time.time() * 1000) / 1000))
    L, dirty = [], False
    if r1:
        L.append(f"  read 1 (stored {r1.get('at')}, not a verdict): KEEP_OBSERVING — {r1.get('text')}")
    elif keep:
        z["read1"] = dict(verdict="KEEP_OBSERVING", text=keep, at=at)
        dirty = True
        L.append(f"  read 1 (stored now, not a verdict): KEEP_OBSERVING — {keep}")
    if v is None:
        L.append(f"🔒 gate (frozen, alert only): ⏳ {txt}")
    else:
        z.update(verdict=v, text=txt, at=at)
        dirty = True
        L.append(f"🔒 gate (frozen, alert only): **{v}** — {txt}")
    if dirty and state_path:
        try:
            st[key] = z
            tmp = f"{state_path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(st, f, indent=1)
            os.replace(tmp, state_path)
        except OSError:
            L.append("  ⚠ verdict not saved — not frozen, re-read next run")
    return L


# ═══════════════════════════ loaders ═══════════════════════════
def load(paths=None):
    """→ (closed real fills frame for fb_today_stack, open open-times, operator-closed n)."""
    import scout_flatbase_short as FS
    import scout_gatekit as GK
    a = FS.load_orders(paths)
    if not len(a):
        return a, [], 0
    a = a[(a.es == SLEEVE) & (a.direction.astype(str).str.upper() == "SHORT")]
    st = a.status.astype(str).str.upper()
    a = a[~st.isin(NEVER_FILLED)]
    opn = list(a[a.status.astype(str).str.upper() != "CLOSED"].o)
    c = a[a.status.astype(str).str.upper() == "CLOSED"]
    real, ox = GK.split_operator_closed(c) if len(c) else (c, c)
    return real.sort_values("o"), opn, len(ox)


def today_stack(real, walk_fn=None, today_exit_ms="git"):
    """→ (frame o, pair, net, tc of REAL fills on today's stack, info) — pinned master / HH shadow rows dropped."""
    import today_stack_723 as TS
    T, info = TS.fb_today_stack(real, walk_fn=walk_fn, today_exit_ms=today_exit_ms)
    T = T[(T.block == "batch") & (T.kind == "real fill")]
    holds = [(o, f"{p.replace('USDT', '')} booked, 72 h path not re-walkable yet") for o, p, h in zip(T.o, T.pair, T.how) if str(h).startswith("booked")]
    holds += [(o, f"{p.replace('USDT', '')} pending re-walk") for p, o, _ in info.get("pending", [])]
    return pd.DataFrame(dict(o=T.o.values, pair=T.pair.values, net=T.net.astype(float).values, tc=T.tx.astype("int64").values)), info, holds


def deploy_ms():
    if DEPLOY_UTC:
        return int(pd.Timestamp(DEPLOY_UTC).value // 1_000_000)
    import scout_gatekit as GK
    return GK.dl_deploy_ms(DL, lag_min=10, label="FB_BEAR_CRASH_724")


def report(floor_ms, paths=None, now_ms=None, btc=None, dry_run=False, state_path=None, fetch=True, walk_fn=None, today_exit_ms="git"):
    """→ printed lines. Never raises."""
    import today_stack_723 as TS
    head = [f"## 👁🌋 DL {DL} FB_BEAR_CRASH — Flatbase shorts entered in the BTC bear crash (OBSERVE, tagged fills keep trading, alert only)",
            f"tag: BTC last closed 1d EMA50 < EMA200 ∧ BTC ≤ {C.DD_CUT:g} % below its 30-day high (closed days; same read as DIST_THIN_CRASH) · "
            "cohort = real fills on today's stack (FUNDING_ABOVE_BASE live, net TP +5 / price stop +10 / 72 h)",
            f"registration evidence (in-sample, NEVER counted): {EVIDENCE}"]
    try:
        if floor_ms is None:
            return head + [f"⚠ NOT EVALUABLE — DEPLOY_UTC is not set and the DECISION_LOG {DL} commit is not in git yet; nothing is counted.", ""]
        real, opn, n_ox = load(paths)
        fl = pd.Timestamp(int(floor_ms), unit="ms")
        real = real[real.o >= fl] if len(real) else real
        btc = btc if btc is not None else C.btc_rows(now_ms, fetch=fetch)
        states = C.day_states(btc)
        k, info, holds = today_stack(real, walk_fn=walk_fn, today_exit_ms=today_exit_ms)
        rows, note, stale = build_rows(k, opn, floor_ms, states, holds=holds, now_ms=now_ms)
        X = TS.one_size_x("flatbase_invest_mult", 0.2)
        L = head + [(f"🧪 DRY-RUN (cohort from {fl:%Y-%m-%d %H:%M} UTC — in-sample, the frozen gate is NOT read)" if dry_run else
                     f"cohort: CLOSED {SLEEVE} fills opened ≥ {fl:%Y-%m-%d %H:%M} UTC" + (" (DEPLOY_UTC)" if DEPLOY_UTC else f" (DL {DL} commit + 10 min — set DEPLOY_UTC)"))
                    + f" · counted {len(rows)} · out by today's filters {len(info.get('blocked', []))} · pending {len(info.get('pending', []))}"
                    f" · operator-closed out {n_ox}"]
        t = [r for r in rows if r["tag"] == "CRASH"]
        u = [r for r in rows if r["tag"] == "OUTSIDE"]
        L.append(f"  in the crash state (tagged): {C.fmt(C.stats(t))}")
        L.append(f"  outside the crash state: {C.fmt(C.stats(u))}")
        eps = new_episodes(t)
        if eps:
            L.append("  new episodes with tagged fills: " + " · ".join(
                f"{pd.Timestamp(e * DAY, unit='ms'):%m-%d} {len(x)} · {np.mean(x):+.2f}" for e, x in eps))
        if rows:
            d1 = pd.Timestamp(max(r["tc"] for r in rows), unit="ms").normalize()
            w, wo = dcr_with_without(rows, X, fl.normalize(), d1)
            L.append(f"  daily compound at one size X {X:.4f} ({fl:%m-%d} → {d1:%m-%d}): with the tagged {w:+.3f} → without {wo:+.3f} %/day")
        ur = [r for r in rows if r["tag"] == "UNREAD"]
        if ur:
            L.append("  UNREAD (crash state unreadable, never counted): " + ", ".join(f"{r['pair'].replace('USDT', '')} {pd.Timestamp(r['o']):%m-%d}" for r in ur[:12]))
        if info.get("blocked"):
            L.append("  out by today's filters: " + ", ".join(f"{p.replace('USDT', '')} {pd.Timestamp(o):%m-%d} {w_}" for p, o, w_ in info["blocked"][:10]))
        if info.get("pending"):
            L.append("  pending (out): " + ", ".join(f"{p.replace('USDT', '')} {pd.Timestamp(o):%m-%d}" for p, o, _ in info["pending"][:10]))
        if note:
            L.append(f"  ⏸ {note}")
        if stale:
            L.append("  stale open — check (open > 7 days in the exports, not blocking): " + ", ".join(f"{pd.Timestamp(o):%m-%d %H:%M}" for o in stale[:8]))
        if not dry_run:
            L += gate_lines(rows, X, floor_ms, state_path if state_path is not None else STATE, now_ms)
        return L + [""]
    except Exception as e:
        return head + [f"unreadable ({type(e).__name__}: {str(e)[:100]})", ""]


def run(now_ms=None, paths=None, floor_ms=None):
    return report(floor_ms if floor_ms is not None else deploy_ms(), paths=paths, now_ms=now_ms)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=None, help="DRY-RUN cohort start (in-sample sanity check; the gate is not read)")
    ap.add_argument("paths", nargs="*")
    ar = ap.parse_args()
    if ar.since:
        print("\n".join(report(int(pd.Timestamp(ar.since).value // 1_000_000), paths=(ar.paths or None), dry_run=True)))
    else:
        print("\n".join(run(paths=(ar.paths or None))))
