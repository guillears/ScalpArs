#!/usr/bin/env python3
"""🧊₿ Scout — two OBSERVE lines on HT's FAILED SPIKE refusals (DECISION_LOG 833, operator 2026-12-24 "Leave it in observation in current state for batch review" ·
"yes" to the second rule). HT refuses a spike whose signal bar closed at / below the spike VWAP (WILLY_FAILED_SPIKE, DL 527). Would one of these exceptions pay?

BTC_UP   the mean of BTC's 48 h, 72 h and 96 h returns > 3 % (last CLOSED 1h bar before the entry vs the closes 48 / 72 / 96 bars earlier).
COOLED   on the 72 five-minute bars closed before the entry: the high ÷ the open 6 bars before the high's bar − 1 > 6.11342 % (a big push in the ~30 min
         into the high) AND the high's bar is ≥ 3 bars before the last closed one (the high is ≥ 15 minutes old). First bar wins a tied high.
COHORT   every FRENZY_WILLY_HT refusal whose ONLY line is WILLY_FAILED_SPIKE. The engine never runs BURST or PREMIUM_GAP on a refused setup, so both are
         recomputed here with the engine's own functions: "zone" → another filter refuses it, listed, never counted · unreadable → counted (the engine fails
         open). 🟠 Upper bound: MARKET_CRASH, funding / depth guards, lateness, slots and real HT fills on the coin are not modelled;
         BURST is recomputed on final candles, so a borderline case can differ from what the engine saw.
PRICE    scripts/scout_blocked_filters.py (decision + 8 s, 0.10 % slip, HT's live exit, its store). One shadow per coin at a time, per line. Funding is not in the price.
EVIDENCE (in-sample, never counted; rebuilt cohort, only-FAILED_SPIKE 93 real · −0.89 / 421 backtest 2025-01 → 2026-10 · −0.23):
         BTC_UP real 7 · 57 % · +1.71 (3 days) · backtest 85 · 49 % · +0.91 | COOLED real 24 · 58 % · +1.83 (20 days) · backtest 83 · 48 % · +0.83 (> 0 in 4 / 4 half-years).
         Both picked after the results; ~92,000 rules tried, luck p 0.53 → observe only.
🔒 BAR   per line, frozen ONCE: the first 15 counted refusals AFTER the DL 833 commit + 10 min (refusal order, ≥ 5 UTC days; an earlier one not priced / not read yet
         holds it; one that still has no price 10 days on is left out): avg > 0 AND avg without the best > 0 → CANDIDATE (operator decides; never automatic) · else REFUTED. Never re-fit the cuts.
STATE    reports/SCOUT_HT_FS_LINES_833.json (gitignored).
Usage: venv/bin/python -I scripts/scout_ht_fs_lines_833.py"""
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_gatekit as _GK                     # noqa: E402
import scout_b1h_negflank as NF                 # noqa: E402  (frozen state, shared cooldown)
import scout_blocked_filters as SB              # noqa: E402  (the pricer, its store, its loader)
import scout_long_stop4 as LS                   # noqa: E402  (budgeted, cached public fapi klines)
from services.frenzy import cloc15, pre_vol15_vs60                          # noqa: E402
from services.watch_filters import ht_burst_state, ht_premium_gap_state     # noqa: E402

DL, SLEEVE, LINE = 833, "FRENZY_WILLY_HT", "WILLY_FAILED_SPIKE"
BTC_HOURS, BTC_MIN = (48, 72, 96), 3.0                      # FROZEN
SPIKE_MIN, AGE_MIN, BARS, BACK = 6.11342, 3, 72, 6          # FROZEN (5m bars)
N_MIN, DAYS_MIN = 15, 5
LINES = {"BTC_UP": "BTC up > 3 % (mean of its 2, 3 and 4-day changes)", "COOLED": "big spike that cooled (> 6.1 % push, high ≥ 15 min old)"}
SINCE = int(pd.Timestamp("2026-11-11").value // 10**6)      # the filter's arming day
STATE = os.path.join(_R, "reports", "SCOUT_HT_FS_LINES_833.json")
MIN, M5, H1 = 60_000, 300_000, 3_600_000
NE_HOLD = 10 * 24 * H1                                      # an unpriced refusal (a failed download?) holds the frozen read this long
YOUNG = 48 * H1                                             # an incomplete read younger than this is retried, not final
PREM_URL = "https://fapi.binance.com/fapi/v1/premiumIndexKlines?symbol={s}&interval=5m&startTime={a}&limit=3"


# ─────────────────────────── the two rules (pure) ───────────────────────────
def btc_up(rows, te):
    """rows = BTC 1h [open_ms, o, h, l, c, …] → True / False, None when a needed close is missing. Pure."""
    c = {int(r[0]): float(r[4]) for r in rows or []}
    last = int(te) // H1 * H1 - H1
    v = [c.get(last)] + [c.get(last - h * H1) for h in BTC_HOURS]
    if any(x is None or not math.isfinite(x) or x <= 0 for x in v):
        return None
    return sum(v[0] / x - 1 for x in v[1:]) / len(BTC_HOURS) * 100 > BTC_MIN


def cooled(rows, te):
    """rows = the coin's 5m [open_ms, o, h, l, c, …] → True / False, None when the 72 closed bars before te are not all there. Pure."""
    e = int(te) // M5 * M5
    by = {int(r[0]): r for r in rows or []}
    b = [by.get(e - k * M5) for k in range(BARS, 0, -1)]
    if any(x is None for x in b):
        return None
    hi = [float(x[2]) for x in b]
    pk = hi.index(max(hi))
    o = float(b[max(0, pk - BACK)][1])
    if not (o > 0 and math.isfinite(hi[pk])):
        return None
    return (hi[pk] / o - 1) * 100 > SPIKE_MIN and BARS - 1 - pk >= AGE_MIN


# ─────────────────────────── reads (None = not read yet, retried) ───────────────────────────
def _k(pair, itv, start, n, bud, now_ms, fetch, klines):
    if klines:
        return klines(pair, itv, start, n)
    e0 = bud.errors
    r = LS.fapi_klines(pair, itv, start, n, bud, LS.CACHE, now_ms, fetch=fetch)
    return None if bud.errors > e0 else r                   # a failed request ([]) is "not read yet", never "no data"


def premium_rows(pair, m0, bud, now_ms, fetch=True):
    """the 3 premium-index 5m bars that end before minute m0 → rows · [] = no data · None = stopped / a failed request (retried). Cached once complete."""
    start = m0 // M5 * M5 - 3 * M5
    p = os.path.join(LS.CACHE, "klines", f"{pair}_prem5m_{start}.json")
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            pass
    if bud.stop or not fetch:
        return None
    if LS._cooling(now_ms):
        bud.halt("shared Binance cooldown active")
        return None
    if bud.used >= LS.WEIGHT_STOP:
        bud.halt(f"weight {bud.used} ≥ {LS.WEIGHT_STOP}")
        return None
    time.sleep(LS.PACE_S)
    bud.requests += 1
    try:
        with urllib.request.urlopen(PREM_URL.format(s=urllib.parse.quote(pair), a=start), timeout=15) as r:
            rows = [[int(x[0])] + [float(v) for v in x[1:5]] for x in json.loads(r.read().decode())]
            bud.used = int(r.headers.get("X-MBX-USED-WEIGHT-1M") or bud.used)
    except urllib.error.HTTPError as e:
        if e.code in (418, 429):
            NF._arm_cooldown(e.code, (e.headers or {}).get("Retry-After"), now_ms)
        if e.code in (403, 418, 429):
            bud.halt(f"HTTP {e.code} — reads stopped")
            return None
        bud.errors += e.code != 400
        return [] if e.code == 400 else None                # 400 = no such symbol
    except Exception:
        bud.errors += 1
        return None
    rows = [x for x in rows if x[0] + M5 <= m0]
    if len(rows) == 3:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            json.dump(rows, f)
    return rows


def other_filter(pair, t_ms, bud, now_ms, fetch=True, klines=None, premium=None):
    """what the two filters the engine never ran would say: 'BURST' / 'PREMIUM' (refused anyway) · '' (free) · None (not read yet)."""
    m0 = int(t_ms) // MIN * MIN
    young = now_ms < m0 + YOUNG
    r = _k(pair, "1m", m0 - 75 * MIN, 75, bud, now_ms, fetch, klines)
    if r is None or (len(r) < 75 and young):
        return None
    if ht_burst_state(pre_vol15_vs60(r, m0), cloc15(r, m0)) == "zone":
        return "BURST"
    q = premium(pair, m0) if premium else premium_rows(pair, m0, bud, now_ms, fetch)
    if q is None:
        return None
    q = [x for x in q if int(x[0]) + M5 <= m0]
    if young and not any(int(x[0]) == m0 // M5 * M5 - M5 for x in q):
        return None                                         # the newest closed bar is not served yet → retried
    return "PREMIUM" if ht_premium_gap_state(float(max(q, key=lambda x: x[0])[4]) * 100 if q else None) == "zone" else ""


def flags_of(pair, t_ms, bud, now_ms, fetch=True, klines=None):
    """→ {line: True / False / None (not read yet) / 'NA' (read, unscorable for good)}"""
    te = int(t_ms)
    e5, e1 = te // M5 * M5, te // H1 * H1
    n1 = max(BTC_HOURS) + 1
    a = _k("BTCUSDT", "1h", e1 - n1 * H1, n1, bud, now_ms, fetch, klines)
    b = _k(pair, "5m", e5 - BARS * M5, BARS, bud, now_ms, fetch, klines)
    out = {}
    for name, rows, fn in (("BTC_UP", a, btc_up), ("COOLED", b, cooled)):
        v = None if rows is None else fn(rows, te)
        out[name] = "NA" if (v is None and rows is not None and now_ms >= te + YOUNG) else v
    return out


# ─────────────────────────── the frozen read ───────────────────────────
def first_read(b, line, since_ms, now_ms):
    """the first 15 counted refusals of `line` at / after since_ms on ≥ 5 days, with nothing earlier still open to change → frame or None. Pure.
    b carries st_<line> (PRICED · PENDING · SHADOWED · NOT_EVALUABLE · OUT = not in the line · WAIT = a read is missing)."""
    d = b[b.t_ms >= since_ms].sort_values(["te", "pair"])
    st = d[f"st_{line}"]
    n = d[st == "PRICED"]
    for k in range(N_MIN, len(n) + 1):
        q = n.iloc[:k]
        if q.day.nunique() < DAYS_MIN:
            continue
        early = d[d.te <= q.te.iloc[-1]]
        s = early[f"st_{line}"]
        hold = s.isin(["PENDING", "WAIT"]) | ((s == "NOT_EVALUABLE") & (now_ms < early.te + NE_HOLD))
        return None if hold.any() else q
    return None


def verdict(q):
    x = [float(v) for v in q.pct]
    wo = (sum(x) - max(x)) / (len(x) - 1)
    ok = sum(x) > 0 and wo > 0
    return ("CANDIDATE (operator decides; never automatic)" if ok else "REFUTED — the filter stays as it is"), txt(x) + f" on {q.day.nunique()} days"


def txt(x):
    x = [float(v) for v in x]
    if not x:
        return "none yet"
    wo = f" · without best {(sum(x) - max(x)) / (len(x) - 1):+.2f}" if len(x) > 1 else ""
    return f"{len(x)} · {sum(v > 0 for v in x) / len(x):.0%} wins · avg {sum(x) / len(x):+.2f} %{wo}"


def _shadow(g):
    return SB.shadow_episodes(g).status if len(g) else g.status


def run(now_ms=None, dec_paths=None, state_path=STATE, store_path=SB.STORE, since_ms=None, fetch=True, price_fetch=None, freeze=None, klines=None, premium=None, blocked=None):
    """price_fetch False = scout_blocked_filters just priced the same keys (the opportunity scout); a run that cannot fetch never freezes."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    freeze = fetch if freeze is None else freeze
    L = [f"## 🧊₿ HT FAILED SPIKE — two exceptions on watch (DECISION_LOG {DL}, OBSERVE only; the bot still refuses all of them)", ""]
    newest = None
    b = SB.load_blocked(dec_paths, SINCE) if blocked is None else blocked
    newest = pd.Timestamp(int(b.t_ms.max()), unit="ms") if len(b) else newest
    b = SB.near_high_today(b, SB.th().get("frenzy_willy_ht_min_dip_pct")) if len(b) else b
    b = b[(b.sleeve == SLEEVE) & (b.lines.astype(str) == LINE)].copy() if len(b) else b
    if not len(b):
        return L + ["No refusal by this filter alone in the decisions exports yet.", ""]
    if since_ms is None:
        since_ms = _GK.dl_deploy_ms(DL, lag_min=10, label="HT failed-spike lines")
    since = 2**62 if since_ms is None else int(since_ms)
    b = SB.price_all(b, now_ms, fetch=fetch if price_fetch is None else price_fetch, store_path=store_path).sort_values(["te", "pair"]).reset_index(drop=True)
    b["pct"] = pd.to_numeric(b.pct, errors="coerce")
    bud = LS.Budget()
    b["other"] = pd.Series([other_filter(p, t, bud, now_ms, fetch, klines, premium) for p, t in zip(b.pair, b.t_ms)], index=b.index, dtype=object)
    fl = [flags_of(p, t, bud, now_ms, fetch, klines) for p, t in zip(b.pair, b.t_ms)]      # the decision moment, as the engine: no bar that closed after it
    free = b.other == ""
    for ln in LINES:
        f = pd.Series([x[ln] for x in fl], index=b.index, dtype=object)
        b[f"f_{ln}"] = f
        inn = free & f.map(lambda v: v is True)
        wait = (b.other.isna() & f.map(lambda v: v is not False and v != "NA")) | (free & f.isna())
        b[f"st_{ln}"] = "OUT"
        b.loc[wait, f"st_{ln}"] = "WAIT"
        b.loc[inn, f"st_{ln}"] = _shadow(b[inn])            # a refusal inside an earlier counted one of the same line is listed, never counted
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    new = b.t_ms >= since
    L += [f"Refused by this filter alone since 2026-11-11: {len(b)} ({int(new.sum())} new) · another HT filter would refuse {int(b.other.isin(['BURST', 'PREMIUM']).sum())} · "
          + ("new = after the DL 833 commit" if since_ms is not None else "🟠 the DL 833 commit is not in git yet: everything is in-sample")
          + f" · newest blocked signal in the exports {newest:%m-%d %H:%M} UTC", "",
          "| Exception | Before (in-sample) | New, let through | New, still refused | Read |", "|---|---|---|---|---|"]
    era = SB.era_of(SLEEVE, SB.th())
    for ln, name in LINES.items():
        s, key = b[f"st_{ln}"], f"{ln}@608"
        pr = s == "PRICED"
        rest = free & b[f"f_{ln}"].map(lambda v: v is False) & (b.status == "PRICED") & new
        rest = b[rest & (_shadow(b[rest]).reindex(b.index) == "PRICED")]
        rec = st.get(key) if ok else None
        if rec is not None and not (isinstance(rec, dict) and {"state", "detail", "at"} <= set(rec)):
            now = "⚠ frozen record malformed — operator restore needed"
        else:
            q = first_read(b, ln, since, now_ms) if (rec is None and ok and freeze and since_ms is not None) else None
            if q is not None:
                v, d = verdict(q)
                rec = dict(state=v, detail=d, at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"), era=era)
                if state_path:
                    st[key] = rec
                    NF.du_save_state(st, state_path)
            c = b[pr & new]
            now = (f"**{rec['state']}** ({rec['detail']}; {rec['at']})" + (" ⚠ HT's exit changed since: history only" if rec.get("era") not in (None, era) else "") if rec
                   else f"⏳ {len(c)}/{N_MIN} · {c.day.nunique()}/{DAYS_MIN} days" + (f" · waiting {w}" if (w := int((new & s.isin(["PENDING", "WAIT"])).sum())) else ""))
        L.append(f"| {ln}: {name} | {txt(b.pct[pr & ~new])} | {txt(b.pct[pr & new])} | {txt(rest.pct)} | {now} |")
    na = {ln: int((free & b[f"f_{ln}"].map(lambda v: v == "NA")).sum()) for ln in LINES}
    if any(na.values()):
        L.append("Not scorable (missing candles), in neither group: " + " · ".join(f"{k} {v}" for k, v in na.items() if v))
    if bud.stop:
        L.append(f"⚠ reads stopped: {bud.why} (some refusals wait for the next run).")
    if not ok:
        L.append(f"⚠ frozen state corrupt — operator restore needed ({os.path.basename(state_path)}.*.bad); freezing skipped this run.")
    L += ["", f"FROZEN: read once per line at the first {N_MIN} new cases on ≥ {DAYS_MIN} days: avg > 0, also without the best → CANDIDATE, else REFUTED. Backtest (never counted): BTC_UP 85 · 49 % · "
          "+0.91, COOLED 83 · 48 % · +0.83. Upper bound: market-crash, funding and depth guards, slots and funding cost are not modelled. If one is ever switched on: warn when its first 5 trades lose overall.", ""]
    return L


def main():
    print("\n".join(run(fetch="--no-fetch" not in sys.argv)))


if __name__ == "__main__":
    main()
