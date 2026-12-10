#!/usr/bin/env python3
"""📈🔒 Scout — WILLY / WILLY_HT size 0.5 → 0.75 revert gates (DECISION_LOG 669, operator 2026-11-29 "HT to 0.75 now" · "Willy to 0.75 too",
DECLARED OVERRIDE, PAPER; ALERT-only, never changes config, no network).

CHANGE     frenzy_willy_invest_mult 0.5 → 0.75 (HT = frenzy_willy_ht_size_frac 1.0 × WILLY's margin → HT 0.75 too), 5× unchanged: a −4 stop ≈
           2.5 % → 3.7 % of the account. Size only: the % results do not change, so the gates read booked % (size-free).
           🎚 Since DECISION_LOG 717 (2026-12-10) HT runs at its OWN 8× (frenzy_willy_ht_lev_mult 0.4; HT stop ≈ 6.1 % of the account): these
           gates still read booked % and their reverts move MARGIN only (HT's leverage has its own gate, scripts/scout_ht_lev8_717.py).
           💰 Since DECISION_LOG 718 HT may have its OWN invest mult (frenzy_willy_ht_invest_mult > 0; 0.75 at deploy = the same margin): then
           HT's size no longer follows WILLY's and the frac revert below becomes frenzy_willy_ht_invest_mult 0.75 → 0.5.
COHORT     per sleeve, CLOSED fills opened ≥ the DECISION_LOG 669 commit + 10 min (orders exports, dedup, CLOSED wins, operator-closed out).
🔒 GATES   each sleeve's FIRST 8 fills in open-time order, frozen ONCE (reports/SCOUT_WILLY_SIZE_669.json, gitignored):
             HT     Σ ≤ 0  or  WR ≤ 40 % (breakeven of +6 / −4.1)  → REVERT (frenzy_willy_ht_size_frac 1.0 → 0.67 ≈ 0.5 of a slot, WILLY untouched —
                    only while WILLY is at 0.75; after a WILLY revert HT is already at 0.5)
             WILLY  Σ ≤ 0  or  WR < 66 % (breakeven 65.8 % on 27 real fills) → REVERT (frenzy_willy_invest_mult 0.75 → 0.5 AND
                    frenzy_willy_ht_size_frac 1.0, so HT = 0.5; an HT kept at 0.75 would need a fraction > 1, which the engine refuses) —
                    💰 while frenzy_willy_ht_invest_mult > 0 (DL 718) HT is INDEPENDENT: a WILLY revert does not move HT; HT follows only with its
                    own change (frenzy_willy_ht_invest_mult 0.75 → 0.5)
           else KEEP. P(REVERT) on 8 fills (binomial, the sleeve's own win / loss sizes) — HT true WR 67 % ≈ 9 % · 50 % ≈ 36 % · 40 % ≈ 59 %;
           WILLY true WR 93 % ≈ 1 % · 80 % ≈ 20 % · 66 % ≈ 55 %. Weak by nature.
           Fills count by deploy time (commit + 10 min), not by the size they opened at; paper and live fills pool (the rule is on %). With +6 / −4.1
           HT's WR leg adds nothing to Σ ≤ 0 at 8 fills (3 wins already lose).
           Freezing waits until the newest row of the exports is ≥ the 8th fill's open + 24 h (an earlier fill could still be open).
Usage      venv/bin/python -I scripts/scout_willy_size_669.py"""
import json
import os
import sys

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_gatekit as _GK                     # noqa: E402
import scout_willy_hold_off as _HO              # noqa: E402  (the shared export loader: dedup, CLOSED wins, paper + live)

DL = 669
N = 8
WAIT_H = 24
STATE = os.path.join(_R, "reports", "SCOUT_WILLY_SIZE_669.json")
# sleeve → (WR bar, the bar is inclusive, the revert text)
GATES = {"FRENZY_WILLY_HT": (0.40, True, "frenzy_willy_ht_size_frac 1.0 → 0.67 (HT ≈ 0.5 of a slot, WILLY untouched) — ONLY while WILLY is at 0.75; with WILLY back at 0.5 HT is already at 0.5, change nothing "
                             "(margin only — HT's own 8× leverage, DL 717, is judged by scout_ht_lev8_717.py; with HT's own invest mult > 0 (DL 718) "
                             "the size fraction is unused → set frenzy_willy_ht_invest_mult 0.75 → 0.5 instead)"),
         "FRENZY_WILLY": (0.66, False, "frenzy_willy_invest_mult 0.75 → 0.5 AND frenzy_willy_ht_size_frac = 1.0 (HT = 0.5), plus a new boundary in scout_willy_ht (STEP669) — "
                          "💰 while frenzy_willy_ht_invest_mult > 0 (DL 718) HT is independent of WILLY and stays where it is: to follow, set "
                          "frenzy_willy_ht_invest_mult 0.75 → 0.5 too")}


def verdict(pcts, wr_bar, inclusive):
    """the frozen rule on a sleeve's first 8 booked %: Σ ≤ 0, or WR at / under its bar → REVERT. Pure."""
    p = np.asarray(pcts, float)
    wr = float((p > 0).mean())
    bad = float(p.sum()) <= 0 or (wr <= wr_bar + 1e-12 if inclusive else wr < wr_bar - 1e-12)
    return "REVERT" if bad else "KEEP"


def _read_state(path):
    try:
        with open(path) as fh:
            s = json.load(fh)
        return s if isinstance(s, dict) else None
    except FileNotFoundError:
        return {}
    except Exception:
        return None     # unreadable → never overwritten


def lines(a, floor_ms, state_path=STATE, write=True):
    """→ printed lines. a = the shared loader frame. Never raises."""
    try:
        if floor_ms is None:
            return [f"⚠ NOT EVALUABLE — the DECISION_LOG {DL} commit is not in git yet; nothing is counted."]
        if a is None or not len(a) or "o" not in a:
            return ["no exports"]
        st = _read_state(state_path)
        if st is None:
            return [f"⚠ {os.path.basename(state_path)} is unreadable — no verdict (fix or delete it by hand)"]
        since = pd.Timestamp(int(floor_ms), unit="ms")
        newest = pd.concat([a.o, a.c]).max()
        out = []
        for sl, (bar, inc, what) in GATES.items():
            c = a[(a.status.astype(str) == "CLOSED") & (a.es == sl) & (a.o >= since) & np.isfinite(pd.to_numeric(a.pct, errors="coerce"))]
            c, ox = _GK.split_operator_closed(c) if len(c) else (c, c)
            f = c.sort_values("o").iloc[:N]
            head = f"- {sl}: {len(f)}/{N}" + (f" · WR {(f.pct > 0).mean():.0%} · avg {f.pct.mean():+.2f} % · Σ {f.pct.sum():+.1f}" if len(f) else "") + \
                   (f" · operator-closed out {len(ox)}" if len(ox) else "")
            fz = st.get(sl)
            if fz:
                out.append(f"{head} → frozen {fz['verdict']} (WR {fz['wr']:.0%} · Σ {fz['sum']:+.1f} on {fz['n']})"
                           + (f": {what} — operator decides" if fz["verdict"] == "REVERT" else ": keep at 0.75 (unless the other sleeve's revert already moved it)"))
                continue
            if len(f) < N:
                out.append(head + " · ⏳ collecting")
                continue
            if pd.isna(newest) or newest < f.o.iloc[-1] + pd.Timedelta(hours=WAIT_H):
                out.append(head + f" · ⏳ waiting for an export ≥ the 8th fill + {WAIT_H} h")
                continue
            v = verdict(f.pct, bar, inc)
            st[sl] = dict(verdict=v, n=N, wr=float((f.pct > 0).mean()), sum=float(f.pct.sum()), last=str(f.o.iloc[-1]),
                          keys=[f"{r.o:%Y-%m-%dT%H:%M:%S} {getattr(r, 'pair', '?')}" for r in f.itertuples()])
            if write:
                try:     # atomic: a reader never sees half a file; a failed write never hides the lines
                    tmp = f"{state_path}.{os.getpid()}.tmp"
                    with open(tmp, "w") as fh:
                        json.dump(st, fh, indent=1)
                    os.replace(tmp, state_path)
                except OSError as e:
                    out.append(f"  ⚠ state not saved ({str(e)[:60]}) — the verdict is recomputed next run")
            out.append(head + (f" → 🛑 REVERT (frozen): {what} — operator decides" if v == "REVERT" else " → ✅ KEEP 0.75 (frozen)"))
        return out
    except Exception as e:
        return [f"unreadable ({str(e)[:100]})"]


def run(now_ms=None, paths=None, floor_ms=None, state_path=STATE, write=True):
    if floor_ms is None:
        floor_ms = _GK.dl_deploy_ms(DL, lag_min=10, label="WILLY_SIZE_669")
    return [f"## 📈🔒 WILLY / WILLY_HT at 0.75 — revert gates (DECISION_LOG {DL}, first {N} fills each; alert only)", ""] \
        + lines(_HO.load(paths), floor_ms, state_path, write) + [""]


if __name__ == "__main__":
    print("\n".join(run()))
