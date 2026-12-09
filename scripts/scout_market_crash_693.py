#!/usr/bin/env python3
"""🌋 Scout — MARKET_CRASH long guard (DECISION_LOG 693, operator 2026-12-09 "yes build it"; declared override, PAPER; ALERT-only — never changes config).

WHAT       services/market_crash.py blocks every NEW FRENZY_WILLY / FRENZY_WILLY_HT / ENCORE_LONG entry while BTC is in a crash (① ≥ 5 % under its 24 h high ∧
           ② below its 1h EMA50 ∧ ③ daily EMA50 < EMA200 ∧ (④ vol ≥ 2 × its 30-day median ∨ ⑤ ETH ≥ 5 % under its 24 h high)).
PRICE      WILLY / HT refusals (blocked_signals rows with the MARKET_CRASH line) priced by scripts/scout_blocked_filters.py (decision + 8 s, 0.10 % slip, each
           sleeve's live exit, its store). ENCORE refusals (journal e=ENCORE, gate ENC_MARKET_CRASH) are COUNTED only (its trail exit has no pricer here).
WINDOWS    a crash window = blocked refusals closer than 6 h to each other (one market moment = ONE observation, the window-units rule).
🔒 ALERT   at the first 8 windows with ≥ 1 priced WILLY / HT refusal (read once, frozen in reports/SCOUT_MARKET_CRASH_693.json, gitignored): Σ of the
           windows' priced % > 0 AND more than half the windows positive → REVIEW (the guard cost money in crashes — operator decides) · else KEEP.
           A risk guard, not an edge filter: a REVIEW is weighed against the drawdown it avoided (the B28 crash: ≈ −42 % of the account on 16 longs).
Usage: venv/bin/python -I scripts/scout_market_crash_693.py [--no-fetch]"""
import os
import sys
import time

import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_gatekit as _GK                     # noqa: E402
import scout_b1h_negflank as NF                 # noqa: E402  (frozen-state load / save helpers)
import scout_blocked_filters as SB              # noqa: E402  (the pricer, its store, its loader)

DL, LINE = 693, "MARKET_CRASH"
SLEEVES = ("FRENZY_WILLY", "FRENZY_WILLY_HT")
GAP_MS, N_WIN = 6 * 3_600_000, 8
STATE = os.path.join(_R, "reports", "SCOUT_MARKET_CRASH_693.json")
KEY = "WINDOWS@693"


def windows(t_ms) -> list:
    """window id per refusal (sorted by time; a gap > 6 h starts a new window). Pure."""
    out, w, last = [], -1, None
    for t in t_ms:
        if last is None or int(t) - last > GAP_MS:
            w += 1
        out.append(w)
        last = int(t)
    return out


def verdict(win_sums) -> tuple:
    """(state, detail) for the first N_WIN window sums (list of floats, time order). Pure."""
    s = list(win_sums)[:N_WIN]
    if len(s) < N_WIN:
        return "COLLECTING", f"{len(s)}/{N_WIN} windows priced"
    tot, pos = sum(s), sum(1 for x in s if x > 0)
    if tot > 0 and pos > N_WIN / 2:
        return "REVIEW", f"{N_WIN} windows · Σ {tot:+.1f} % · {pos} positive → the guard blocked profitable longs (operator review; weigh the drawdown avoided)"
    return "KEEP", f"{N_WIN} windows · Σ {tot:+.1f} % · {pos} positive"


def encore_counts(dec_paths=None, since_ms=None) -> int:
    """distinct ENCORE refusals with the crash code (pair, minute) in the decisions exports from since_ms (count only; overlapping exports deduped). Never raises."""
    try:
        seen = set()
        for p in (SB._EG.glob_exports(SB.DEC_GLOB) if dec_paths is None else dec_paths):
            d = pd.read_csv(p, low_memory=False, usecols=lambda c: c in ("e", "gate", "enc_block", "pair", "t"))
            m = (d.get("enc_block", pd.Series("", index=d.index)).astype(str) == "ENC_" + LINE) | (d.get("gate", pd.Series("", index=d.index)).astype(str) == "ENC_" + LINE)
            for pr, t in zip(d.pair[m], d.t[m]):
                ms = int(pd.Timestamp(str(t)[:19]).value // 10**6)
                if since_ms is None or ms >= since_ms:
                    seen.add((str(pr), ms // 60_000))
        return len(seen)
    except Exception:
        return 0


def run(now_ms=None, dec_paths=None, state_path=STATE, store_path=SB.STORE, fetch=True, freeze=None):
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    freeze = fetch if freeze is None else freeze
    L = [f"## 🌋 MARKET_CRASH long guard — blocked WILLY / WILLY_HT / ENCORE entries (DECISION_LOG {DL}, declared override, ALERT only)", ""]
    since = _GK.dl_deploy_ms(DL, lag_min=10, label=f"MARKET_CRASH (DL {DL})")
    b = SB.load_blocked(dec_paths, since if since is not None else 2**62)
    if len(b):
        b = b[b.sleeve.isin(SLEEVES) & b.lines.astype(str).str.split("+").map(lambda x: LINE in x)]
    enc = encore_counts(dec_paths, since)
    if not len(b):
        return L + [f"No WILLY / WILLY_HT refusal by the crash guard yet · ENCORE refusals {enc} (count only).", ""]
    b = SB.price_all(b, now_ms, fetch=fetch, store_path=store_path).sort_values("t_ms").reset_index(drop=True)
    b["w"] = windows(b.t_ms)
    b["pct"] = pd.to_numeric(b.pct, errors="coerce")
    p = b[b.status == "PRICED"]
    g = p.groupby("w").agg(n=("pct", "size"), s=("pct", "sum"), a=("t_ms", "min"))
    L += [f"Blocked WILLY / WILLY_HT refusals: {len(b)} in {b.w.nunique()} crash windows · priced {len(p)} · pending {int((b.status == 'PENDING').sum())} · "
          f"ENCORE refusals {enc} (count only)", "",
          "| Sleeve | N priced | WR | avg % | Σ % |", "|---|---|---|---|---|"]
    for s in SLEEVES:
        q = p[p.sleeve == s]
        L.append(f"| {s} | {len(q)} | {(q.pct > 0).mean():.0%} | {q.pct.mean():+.2f} | {q.pct.sum():+.1f} |" if len(q) else f"| {s} | 0 | – | – | – |")
    L += ["", "Windows: " + (" · ".join(f"{pd.Timestamp(r.a, unit='ms'):%m-%d %H:%M} {int(r.n)} · {r.s:+.1f}" for r in g.itertuples()) or "none priced"), ""]
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    rec = st.get(KEY) if ok else None
    if rec is None and ok and freeze and since is not None:
        v, d = verdict(list(g.s.values))
        if v != "COLLECTING":
            rec = dict(state=v, detail=d, at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"))
            if state_path:
                st[KEY] = rec
                NF.du_save_state(st, state_path)
    v, d = (rec["state"], rec["detail"]) if rec else verdict(list(g.s.values))
    L += [f"{'Frozen verdict' if rec else 'Now'}: **{v}** — {d}" + (f" ({rec['at']})" if rec else ""),
          f"FROZEN: at the first {N_WIN} windows with a priced refusal — Σ > 0 ∧ > half positive → REVIEW, else KEEP (alert only; a risk guard: weigh the drawdown avoided).", ""]
    return L


def main():
    print("\n".join(run(fetch="--no-fetch" not in sys.argv)))


if __name__ == "__main__":
    main()
