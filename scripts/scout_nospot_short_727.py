#!/usr/bin/env python3
"""🚫🔭 Scout — NOSPOT_SHORT booked fills (DECISION_LOG 727, 2026-12-11, operator "yes build it"; size 0.5 inv × 0.25 lev, same as EXH, its own fields; 0.2 × 0.25 since DL 770).
OBSERVE / ALERT only: never changes config, never calls the bot API; writes only reports/SCOUT_NOSPOT_SHORT_727_rb793.json (the frozen verdicts).

COHORT   NOSPOT_SHORT fills from the orders exports, OPEN and CLOSED (dedup (opened_at, pair, direction), CLOSED wins, operator-closed out), opened-
         time order. Each fill's NET % = booked % (fees + funding) re-priced with the modelled slippage exactly like EXH's gate (scout_exh_wide_585.
         net_of: entry_exh_model_slip_pct, else from notional ÷ Q5; the depth-walk entry leg). The COUNTED PREFIX ends at the first OPEN or unpriced
         fill (DL 724 rule — a later fill never jumps an open one). The sleeve's frozen definition (services/nospot.py) and its exit (EXHAUSTION's,
         pinned in observe_registry → ⚠ STALE on a change) start with this build — a filter / entry / exit change restarts the count (go-live ①).
SHOWN    on the counted prefix: N · WR · avg net % · Σ · UTC days · coins · the top coin's share of the profit · without the best fill · DCR at ONE
         size (DL 503: X = ONE_SIZE_X of the account per fill) · per coin · the decisions tally (e=NOSPOT rows) · how many fills wait behind the prefix.
GATES    pre-committed 2026-12-11, ALERT ONLY, each written ONCE to the state file:
  REVERT     at the first 20 counted fills: WR ≤ 45 % or avg ≤ 0 → "REVERT ALERT — operator review" · else KEEP (services.nospot.revert_gate).
  GO-LIVE    at the first prefix with ≥ 30 counted fills on ≥ 8 UTC days: avg > 0 ∧ the one-sided 80 % day-block bootstrap LOWER bound of the mean
  READ       (whole UTC days resampled, seed 727) > 0 ∧ the mean without the best fill > 0 ∧ no coin > 30 % of the net profit → "PASS — bring to the
             operator" · else FAIL. Before the prefix: NOT YET. A PASS is a read for the operator, never a switch (live decisions are his).
IN MEMORY the NOSPOT queue lives in memory between EXH's EXH_NO_SPOT row and NOSPOT's judgement (end of the same pass): a restart / pass failure in
         between loses the signal — the read lists those as "unjudged" (EXH_NO_SPOT rows since NOSPOT's first row with no NOSPOT row).
LAG      the read is also split by the crowd-read lag (entry_nospot_gla_ts_lag_s 0 = the T row, as the study · > 0 = an earlier row) — information only.
BLIND SPOT the NOSPOT journal (e=NOSPOT) only holds signals that reached NOSPOT: an EXH_NO_SPOT signal EXH returned on earlier — EXH_PAIR_HELD (EXH checks the
         held coin BEFORE the spot list), a Binance ban / EXH budget refusal or an unreadable spot-market list (EXH_NO_DATA) — has NO NospotSignal row.
         Research reading EXH fills by entry_exh_* columns must filter entry_strategy == EXHAUSTION_SHORT (NOSPOT fills carry the same stamps).
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): EXH TP cap 7 → 6 (DL 793 — NOSPOT runs EXHAUSTION's exit) → an exit change restarts the count (go-live ①):
         only fills opened ≥ the DL 793 commit + 10 min are counted (not in git → NOT EVALUABLE, nothing counted) · fresh state file
         reports/SCOUT_NOSPOT_SHORT_727_rb793.json (the old verdicts are kept, never read).
Usage: venv/bin/python -I scripts/scout_nospot_short_727.py"""
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_exh_wide_585 as _W              # noqa: E402  (shared orders loader)
import scout_blocked_filters as _BF          # noqa: E402
import export_glob as _EG                    # noqa: E402
from services.nospot import (NOSPOT_SHORT, revert_gate, gate_prefix, REVERT_N, GOLIVE_N, GOLIVE_DAYS, GOLIVE_COIN_MAX)   # noqa: E402

DL = 727
STATE = os.path.join(_R, "reports", "SCOUT_NOSPOT_SHORT_727_rb793.json")
REBASE_DL = 793   # 🔁 (DECISION_LOG 794) EXH TP cap 7 → 6 → fresh count from the DL 793 deploy + 10 min (fresh _rb793 state file)
LB_Q, BOOT_N, BOOT_SEED = 0.80, 2000, 727
ONE_SIZE_X = 0.244     # notional ÷ equity of one fill at today's size (0.2 × 5× since DL 770 = 0.2 × 0.24375 × 5; was 0.61 at 0.5 × 5×); shown, never deciding
COLS = ("opened_at", "closed_at", "pair", "direction", "status", "entry_strategy", "pnl_percentage", "close_reason", "entry_nospot_gla_chg1h",
        "entry_exh_vol_decay", "entry_exh_model_slip_pct", "entry_exh_q5_usd", "notional_value", "entry_depth_mode", "entry_depth_walk_pct", "entry_nospot_gla_ts_lag_s")


def _fin(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def lower_bound(rows, q=LB_Q, n_boot=BOOT_N, seed=BOOT_SEED):
    """one-sided q LOWER bound of the mean by a day-block bootstrap (whole UTC days resampled, deterministic seed). rows = [(day, %)]. Pure."""
    by = {}
    for d, x in rows:
        by.setdefault(d, []).append(x)
    days = list(by.values())
    if not days:
        return float("nan")
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        pick = [days[rng.randrange(len(days))] for _ in range(len(days))]
        means.append(sum(sum(v) for v in pick) / sum(len(v) for v in pick))
    means.sort()
    return means[max(0, int(round((1 - q) * len(means))) - 1)]


def coin_share(rows):
    """the largest coin's share of the NET profit (Σ of its fills ÷ Σ of all fills, when the total is > 0); None when the total ≤ 0. Pure."""
    tot = sum(x for _c, x in rows)
    if tot <= 0:
        return None
    by = {}
    for c, x in rows:
        by[c] = by.get(c, 0.0) + x
    return max(by.values()) / tot


def golive_gate(fills):
    """fills = [(utc day, coin, net %)] in opened order → (verdict, text). The first prefix with ≥ GOLIVE_N fills on ≥ GOLIVE_DAYS days decides. Pure."""
    fills = [(d, c, x) for d, c, x in fills if _fin(x) is not None]
    rule = (f"go-live read: the first {GOLIVE_N}+ closed fills on ≥ {GOLIVE_DAYS} UTC days → avg > 0 ∧ one-sided {LB_Q:.0%} day-block lower bound > 0 ∧ "
            f"without the best fill > 0 ∧ no coin > {GOLIVE_COIN_MAX:.0%} of the profit")
    for n in range(GOLIVE_N, len(fills) + 1):
        pre = fills[:n]
        if len({d for d, _c, _x in pre}) < GOLIVE_DAYS:
            continue
        xs = [x for _d, _c, x in pre]
        avg = sum(xs) / n
        lb = lower_bound([(d, x) for d, _c, x in pre])
        wo = (sum(xs) - max(xs)) / (n - 1)
        sh = coin_share([(c, x) for _d, c, x in pre])
        ok = avg > 0 and lb > 0 and wo > 0 and sh is not None and sh <= GOLIVE_COIN_MAX
        det = (f"first {n} fills on {len({d for d, _c, _x in pre})} days: avg {avg:+.2f} % · 80 % LB {lb:+.2f} · without best {wo:+.2f} · top coin "
               f"{('n/a (no profit)' if sh is None else f'{sh:.0%}')} of the profit")
        return ("PASS", f"🟢 PASS — bring to the operator ({det})") if ok else ("FAIL", f"🔴 FAIL ({det}) — {rule}")
    return "NOT YET", f"⏳ NOT YET — {len(fills)} closed fills on {len({d for d, _c, _x in fills})} days · {rule}"


def _state(path):
    try:
        with open(path) as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else None
    except FileNotFoundError:
        return {}
    except Exception:
        return None                                   # unreadable → never overwritten


def freeze(path, key, verdict, text, pending, now_ms):
    """write the verdict of `key` ONCE (the first run where it is not `pending`); → the frozen record or None. Never raises."""
    st = _state(path)
    if st is None:
        return None
    if key not in st and verdict not in pending:
        st[key] = dict(verdict=verdict, detail=text, run_at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(now_ms / 1000)))
        try:
            tmp = path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(st, fh, indent=1)
            os.replace(tmp, path)
        except Exception:
            pass
    return st.get(key)


def one_size_dcr(closed_at, pct, x=ONE_SIZE_X):
    """DCR %/day at one size over every calendar day from the first to the last close (0 on no-fill days). Pure."""
    c = pd.to_datetime(pd.Series(closed_at).astype(str).str[:19], errors="coerce")
    p = pd.to_numeric(pd.Series(pct), errors="coerce")
    m = c.notna().values & p.notna().values
    if not m.any():
        return float("nan")
    r = (p[m] * x / 100.0).groupby(c[m].dt.normalize().values).sum()
    days = pd.date_range(c[m].min().normalize(), c[m].max().normalize(), freq="D")
    r = r.reindex(days).fillna(0.0)
    return float(((1.0 + r).prod() ** (1.0 / len(days)) - 1.0) * 100.0)


DEC_COLS = ("e", "t", "pair", "strategy", "closed", "exh_block", "exh_signal_at", "nsp_signal_at", "nsp_status", "nsp_block")


def decisions(paths=None):
    """the decisions exports (oldest → newest export) → their e=NOSPOT / EXHAUSTION / POSITION rows, `_k` = the export's order (newest wins)."""
    fr = []
    for k, f in enumerate(paths if paths is not None else sorted(_EG.glob_exports(_BF.DEC_GLOB), key=lambda f: str(_EG.export_stamp(f) or ""))):
        try:
            d = pd.read_csv(f, low_memory=False, usecols=lambda c: c in DEC_COLS)
        except Exception:
            continue
        if "e" in d:
            fr.append(d[d.e.isin(["NOSPOT", "EXHAUSTION", "POSITION"])].assign(_k=k))
    return pd.concat(fr, ignore_index=True).reindex(columns=list(DEC_COLS) + ["_k"]) if fr else pd.DataFrame(columns=list(DEC_COLS) + ["_k"])


def _col(d, c):
    return d[c] if (d is not None and c in d) else pd.Series([None] * (0 if d is None else len(d)), dtype=object)


def nsp_rows(d):
    """e=NOSPOT journal rows (dedup pair + signal time, newest export wins)."""
    if d is None or not len(d) or "e" not in d:
        return pd.DataFrame(columns=["pair", "nsp_signal_at", "nsp_status", "nsp_block"])
    n = d[d.e.astype(str) == "NOSPOT"]
    return n.drop_duplicates(["pair", "nsp_signal_at"], keep="last") if len(n) else n


def open_positions(d):
    """NOSPOT_SHORT positions OPEN in the newest export that lists them: e=POSITION, strategy NOSPOT_SHORT, empty `closed` → [(pair, open ts)]. The
    orders export holds only CLOSED rows, so this is where an open fill is seen (it ends the counted prefix)."""
    if d is None or not len(d) or "e" not in d:
        return []
    p = d[(d.e.astype(str) == "POSITION") & (_col(d, "strategy").astype(str) == NOSPOT_SHORT)]
    if not len(p):
        return []
    p = p.sort_values("_k").drop_duplicates(["pair", "t"], keep="last")
    c = _col(p, "closed")
    p = p[c.isna() | (c.astype(str).str.strip() == "")]
    return [(str(a), pd.Timestamp(str(b)[:19])) for a, b in zip(p.pair, p.t) if pd.notna(pd.to_datetime(str(b)[:19], errors="coerce"))]


def unjudged(d):
    """EXH_NO_SPOT journal rows (e=EXHAUSTION) since NOSPOT's first journal row that have NO NOSPOT row — the in-memory queue lost them (a restart
    between EXH's row and NOSPOT's judgement, or a pass failure). → list of (pair, signal time), signal order."""
    n = nsp_rows(d)
    if not len(n) or d is None or "e" not in d:
        return []
    floor = pd.to_datetime(n.nsp_signal_at.astype(str).str[:19], errors="coerce").min()
    have = {(str(a), str(b)[:19]) for a, b in zip(n.pair, n.nsp_signal_at)}
    x = d[(d.e.astype(str) == "EXHAUSTION") & (_col(d, "exh_block").astype(str) == "EXH_NO_SPOT")]
    out = set()
    for a, b in zip(x.pair, x.exh_signal_at):
        t = pd.to_datetime(str(b)[:19], errors="coerce")
        if pd.notna(t) and t >= floor and (str(a), str(b)[:19]) not in have:
            out.add((str(a), t))
    return sorted(out, key=lambda r: (r[1], r[0]))


def with_open(frame, opens):
    """the orders-export fills + the decisions export's OPEN NOSPOT positions (status OPEN) not already closed there, opened order."""
    if not opens:
        return frame
    have = set() if frame is None or not len(frame) else {(str(a), str(b)[:19]) for a, b in zip(frame.pair, frame.opened_at)}
    add = [dict(opened_at=t.strftime("%Y-%m-%d %H:%M:%S"), pair=p, direction="SHORT", status="OPEN", entry_strategy=NOSPOT_SHORT, o=t)
           for p, t in opens if (p, t.strftime("%Y-%m-%d %H:%M:%S")) not in have and (p, t.strftime("%Y-%m-%dT%H:%M:%S")) not in have]
    if not add:
        return frame
    base = frame if (frame is not None and len(frame)) else pd.DataFrame(columns=list(COLS) + ["o"])
    return pd.concat([base, pd.DataFrame(add)], ignore_index=True).sort_values("o", kind="stable").reset_index(drop=True)


def load(paths=None):
    """OPEN + CLOSED NOSPOT_SHORT fills of the orders exports (dedup, CLOSED wins, operator-closed out), with `o` = open time, opened order."""
    paths = paths if paths is not None else sorted({p for pat in _W.PATTERNS for p in _EG.glob_exports(pat)}, key=os.path.getmtime)
    fr = []
    for f in paths:
        try:
            fr.append(pd.read_csv(f, low_memory=False, usecols=lambda c: c in COLS))
        except Exception:
            continue
    if not fr:
        return pd.DataFrame(columns=list(COLS) + ["o"])
    a = pd.concat(fr, ignore_index=True).reindex(columns=list(COLS))
    a = a.assign(_c=(a.status.astype(str) == "CLOSED").astype(int), _i=range(len(a))).sort_values(["_c", "_i"])
    a = a.drop_duplicates(["opened_at", "pair", "direction"], keep="last")
    a = a[a.status.astype(str).isin(["OPEN", "CLOSED"]) & (a.entry_strategy.astype(str) == NOSPOT_SHORT)]
    a = a[~a.apply(lambda r: _W._GK.is_operator_closed(r.entry_strategy, r.close_reason), axis=1).astype(bool)] if len(a) else a
    a["o"] = pd.to_datetime(a.opened_at.astype(str).str[:19], errors="coerce")
    return a[a.o.notna()].sort_values("o").reset_index(drop=True)


def counted(frame):
    """→ (prefix frame, its net % Series, n waiting behind it): net = the booked % re-priced with the modelled slippage (EXH's net_of); the
    prefix ends at the first OPEN / unpriced fill. Pure over the frame."""
    if frame is None or not len(frame):
        return frame, pd.Series([], dtype=float), 0
    nets = [(_W.net_of(r) if str(r.status) == "CLOSED" else None) for r in frame.itertuples()]
    pre = gate_prefix(list(zip(frame.status.astype(str), nets)))
    k = len(pre)
    return frame.iloc[:k].reset_index(drop=True), pd.Series(pre, dtype=float), len(frame) - k


def report(frame=None, dec=None, now_ms=None, state_path=STATE, since_ms="auto"):
    """since_ms "auto" → the DL 793 commit + 10 min (🔁 794 re-base; not in git → NOT EVALUABLE) · a number = the cut given · None → no cut."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    if isinstance(since_ms, str) and since_ms == "auto":
        since_ms = _W._GK.dl_deploy_ms(REBASE_DL, lag_min=10, label=f"NOSPOT_SHORT (DL {DL}, re-based on DL {REBASE_DL})")
        if since_ms is None:
            return [f"## 🚫🔭 DL {DL} NOSPOT_SHORT", "", f"  ⚠ NOT EVALUABLE — the DECISION_LOG {REBASE_DL} commit is not in git yet; nothing is counted.", ""]
    f = load() if frame is None else frame
    d = decisions() if dec is None else dec
    f = with_open(f, open_positions(d))   # the open fills live only in the decisions export → they end the counted prefix (never a frozen read past them)
    if since_ms is not None and f is not None and len(f):   # 🔁 (794) the TP-6 exit era only
        f = f[pd.to_datetime(f.o) >= pd.Timestamp(int(since_ms), unit="ms")].reset_index(drop=True)
    L = [f"## 🚫🔭 DL {DL} NOSPOT_SHORT — fills NET of the modelled slippage (paper; EXH signal on a no-spot coin · vol_decay ≥ 0.9685 · crowd adding "
         f"longs · EXHAUSTION's exit (TP cap 6, DL 793 — counted from that deploy); the alerts never switch anything)", ""]
    g, x, wait = counted(f)
    if wait:
        L.append(f"  {wait} fill(s) wait behind the counted prefix (the first is OPEN or unpriced)")
    if len(g):
        days = pd.to_datetime(g.o).dt.strftime("%Y-%m-%d")
        n = len(x)
        wo = (x.sum() - x.max()) / (n - 1) if n > 1 else float("nan")
        sh = coin_share(list(zip(g.pair.astype(str), x)))
        by = x.groupby(g.pair.astype(str).values).sum().sort_values(ascending=False)
        L.append(f"  N {n} · WR {(x > 0).mean() * 100:.0f} % · avg {x.mean():+.2f} % · Σ {x.sum():+.1f} % · {days.nunique()} UTC days · {g.pair.nunique()} coins · "
                 f"without best {wo:+.2f} · top coin {by.index[0]} {by.iloc[0]:+.1f} ({'n/a' if sh is None else f'{sh:.0%}'} of the profit)")
        L.append(f"  DCR at one size (X {ONE_SIZE_X:g} of the account per fill, DL 503): {one_size_dcr(g.closed_at, x):+.3f} %/day")
        L.append("  per coin: " + " · ".join(f"{k} {v:+.1f}" for k, v in by.head(8).items()) + (" …" if len(by) > 8 else ""))
        lag = pd.to_numeric(_col(g, "entry_nospot_gla_ts_lag_s"), errors="coerce").reset_index(drop=True)
        for nm, m in (("crowd read on the T row (lag 0)", lag == 0), ("crowd read on an earlier row (lag > 0)", lag > 0), ("lag not stamped", lag.isna())):
            xs = x[m.values]
            if len(xs):
                L.append(f"     {nm}: N {len(xs)} · WR {(xs > 0).mean() * 100:.0f} % · avg {xs.mean():+.2f} % (information only)")
        rv = revert_gate(list(x))
        gl = golive_gate(list(zip(days, g.pair.astype(str), x)))
    else:
        L.append("  none yet")
        rv = revert_gate([])
        gl = golive_gate([])
    fr = freeze(state_path, "revert", rv[0], rv[1], ("PENDING",), now_ms)
    fg = freeze(state_path, "golive", gl[0], gl[1], ("NOT YET",), now_ms)
    L.append(f"  🔒 REVERT (first {REVERT_N}): **{(fr or {}).get('verdict', rv[0])}** — {(fr or {}).get('detail', rv[1])}" + (f" (frozen {fr['run_at']})" if fr else ""))
    L.append(f"  🔒 GO-LIVE READ: **{(fg or {}).get('verdict', gl[0])}** — {(fg or {}).get('detail', gl[1])}" + (f" (frozen {fg['run_at']})" if fg else ""))
    n = nsp_rows(d)
    if len(n):
        c = n.nsp_block.fillna(n.nsp_status).value_counts().to_dict()
        L.append("  decisions: " + " · ".join(f"{k} {v}" for k, v in c.items()))
    u = unjudged(d)
    if u:
        L.append(f"  ⚠ unjudged (restart / pass failure): {len(u)} EXH_NO_SPOT signal(s) since NOSPOT's first row have no NOSPOT row — "
                 + ", ".join(f"{p} {t:%m-%d %H:%M}" for p, t in u[:5]) + (" …" if len(u) > 5 else ""))
    return L + [""]


if __name__ == "__main__":
    print("\n".join(report()))
