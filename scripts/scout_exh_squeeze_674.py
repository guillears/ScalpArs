#!/usr/bin/env python3
"""🧨 Scout — EXH_SQUEEZE watch lines (registered 2026-11-30, DECISION_LOG 674; OBSERVE ONLY — never changes config, no bot API; public Binance data).

WHY        operator 11-30 (EULUSDT, two EXH shorts in one squeeze): "do this: register two observe lines … EXH_SQUEEZE_RISING … EXH_SQUEEZE_4of5 … not
           forward only, whole batch with current filters applied". Study scripts/EXH_SQUEEZE_CELLS_2026-11-30.py (2,826 EXH backtest fills,
           2023-07 → 2026-11, today's exit and filters), inside funding ≤ −1.5 % ∧ OI ÷ 24 h volume ≤ 0.075 (85 fills, +0.30):
             coin up in the last hour 40 · 42 % · −0.86 (CI −2.65 … +0.85; DCR 0.889 → 0.908, max DD −54 → −58: worse; 2026-H1 +2.1, 2026-H2 −4.6)
             ≥ 4 of 5 squeeze signs   12 · 17 % · −3.68 (CI −6.05 … −0.61; DESIGN −3.95 · HOLDOUT −3.13; family p 0.038 over the cells searched)
           Post-hoc (the score was built after all five signs leaned one way), non-monotonic just below −1.5 % (−1.5 … −1: +1.22) → OBSERVE only.
           🟠 the backtest pool keeps fills without a breadth stamp (524 of 2,826, mostly before 2024-07): known-breadth only, zone 69 · +0.57, RISING
           31 · −0.98, 4of5 9 · −3.15; 90 fills without a funding rate count as "not deep". p 0.038 is a LOWER bound (cells searched outside it).
LINES      Both need the last SETTLED funding rate at the signal (the study's variable, public fundingRate; NOT the bot's entry_funding_rate estimate, which
           runs ahead of it: KERNEL stamp −2.00 vs settled −0.92) ≤ −1.5 % ∧ entry_exh_oi_vol ≤ 0.075 (stamp). FROZEN cuts, never refit.
           EXH_SQUEEZE_RISING  entry_exh_ret_1h_pct > 0.
           EXH_SQUEEZE_4of5    ≥ 4 of: ① coin 1 h return > 0 ② open interest up over 1 h ③ the signal 15m bar's quote volume > 2.046 × the mean of the
                               20 bars before it ④ BTC 1 h return > 0 ⑤ entry_frenzy_hours < 4.
           ①⑤ = bot stamps; ② = openInterestHist 5m (newest row ≤ T − 5 min vs the newest ≤ that − 1 h); ③ = 15m klines; ④ = BTC 5m closes. T = the
           signal 15m close. Each sign is cached once read; a missing one is retried until T + 29 days (Binance keeps OI 30 days), then UNKNOWN for good.
           ≥ 4 known signs true → zone · known true + unknown < 4 → rest · else UNSCORED (never counted). One known failed base condition → rest.
COHORT     every CLOSED EXHAUSTION_SHORT fill (FRENZY universe, operator-closed out) opened ≥ 2026-11-18 (the batch start: whole batch, operator
           11-30) that TODAY's filters keep (EXH_BEAR80 · EXH_EARLY_SPIKE · EXH_SSC_OIVOL, config values and switches; a missing stamp → kept).
           Result = booked % when the row ran today's exit (🔁 DL 794: a TP-7-era stamp ≤ today's cap 6 — booked_today), else the 1m walk at today's levels
           (min(20 × ATR, 6) / min(1.5 × ATR, 6); no ATR stamp → the TP cap and the row's stop), real funding (settled rate × mark ÷ entry) and the row's modelled slip (scout_dist_tp_shadow.walk_x; a walked
           stop pays ≥ 0.10 exit slip, ≈ 0.1 pessimistic vs booked). A path still unpriced 48 h after the open → NOT_EVALUABLE. Funding is in every figure.
           🟠 in-sample: fills opened before the later of the DL 674 / DL 793 commits + 10 min (🔁 794). Both the whole batch and the fresh part are printed.
FROZEN BAR per line, read ONCE at the first prefix (open order, whole batch) with ZONE N ≥ 15 on ≥ 8 UTC days of which ≥ 5 are fresh (the motivating
           fills cannot decide alone); only after KEEP OBSERVING one more read at 30 / 10 days: zone avg ≥ 0 or ≥ rest → RETIRED · FILTER CANDIDATE
           (operator decides; never automatic) iff WR < 43.3 % (the sleeve's frozen TP-7 breakeven) ∧ mean < 0 at day-bootstrap P ≥ 0.95 ∧ zone < rest ∧
           no day / pair ≥ 50 % of the loss ∧ the fresh zone fills average < 0 · else KEEP OBSERVING. Only a fill at or before the crossing prefix that is
           not read / priced yet holds the freeze. A later read whose filter or exit config differs from the first read's is refused. Also printed, never
           judged: blocking the zone before → after DCR / max DD (one size, same calendar days).
STATE      reports/SCOUT_EXH_SQUEEZE_674_rb793.json (verdicts) · reports/SCOUT_EXH_SQUEEZE_674_CACHE.json (market features) — both gitignored.
🔁 RE-BASED 2026-12-19 (DECISION_LOG 794): EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (the later of the line's own
           commit and the re-base commit; either not in git → NOT EVALUABLE) · fresh state file (the old verdict file is kept, never read).
Usage: venv/bin/python -I scripts/scout_exh_squeeze_674.py"""
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)
import scout_gatekit as _GK                     # noqa: E402
import scout_b1h_negflank as NF                 # noqa: E402
import scout_exhaustion_short as XS             # noqa: E402  (the EXH fill loader — one definition)
import scout_exh_early_spike_648 as ES          # noqa: E402  (crossing_prefix, _row, _valid — the same frozen machinery)
import scout_long_stop4 as LS                   # noqa: E402  (budgeted, cached public fapi klines)
import scout_dist_tp_shadow as DT               # noqa: E402  (walk_x, fetch_bars, thresholds)
from services.exhaustion import entry_leg_slip, exit_era_609, exit_levels, row_levels   # noqa: E402

DL = 674
FUND_MAX, OIVOL_MAX = -0.015, 0.075             # FROZEN zone base: last settled rate (decimals: −1.5 %) and the OI ÷ volume stamp
VMULT_MIN, HRS_MAX, SCORE_MIN = 2.0463586, 4.0, 4   # FROZEN (the backtest median of vmult15 / the hour cut / 4 of 5)
BE_WR = ES.BE_WR                                # FROZEN sleeve breakeven at TP 7 (43.3 %) — pre-committed, kept at the 794 re-base (a TP-6 breakeven is higher → leans KEEP OBSERVING)
READS = ES.READS                                # ((15, 8), (30, 10))
FRESH_MIN = 5                                   # a CANDIDATE needs ≥ 5 fills opened after the commit that average < 0
BATCH0 = pd.Timestamp("2026-11-18")
LINES = ("EXH_SQUEEZE_RISING", "EXH_SQUEEZE_4of5")
STATE = os.path.join(_R, "reports", "SCOUT_EXH_SQUEEZE_674_rb793.json")
REBASE_DL = 793   # 🔁 (DECISION_LOG 794) EXH TP cap 7 → 6 (DL 793) → fresh count from the DL 793 deploy + 10 min (fresh _rb793 state file)
CACHE = os.path.join(_R, "reports", "SCOUT_EXH_SQUEEZE_674_CACHE.json")
COLS = ("entry_exh_oi_vol", "entry_exh_ret_1h_pct", "entry_frenzy_hours", "entry_bear_pct", "entry_exh_spot_share_chg",
        "entry_exh_tp_pct", "entry_exh_sl_pct", "entry_exh_atr_pct", "entry_exh_model_slip_pct", "entry_depth_mode", "entry_depth_walk_pct",
        "entry_price", "funding_fee_usd", "quantity", "partial_closed_qty")
M5, M15, H1 = 300_000, 900_000, 3_600_000
F = "https://fapi.binance.com"
STALE_H = 48
_f = ES._f


def kept(r, th):
    """TODAY's EXH filters on one row (config switches and values); a missing stamp never blocks. Pure."""
    b, h, s, o = (_f(r.get(k)) for k in ("entry_bear_pct", "entry_frenzy_hours", "entry_exh_spot_share_chg", "entry_exh_oi_vol"))
    if getattr(th, "exhaustion_bear80_block_enabled", False) and b is not None and b > th.exhaustion_bear_pct_max:
        return False
    if getattr(th, "exhaustion_early_spike_block_enabled", False) and h is not None and 0 <= h < th.exhaustion_min_hours_after_spike:
        return False
    if getattr(th, "exhaustion_ssc_oivol_block_enabled", False) and s is not None and o is not None and \
            s > th.exhaustion_ssc_oivol_ssc_min and o > th.exhaustion_ssc_oivol_oivol_min:
        return False
    return True


def base_zone(r, feat=None):
    """True / False / None (unknown) for the two shared conditions: settled funding (feat) and the OI ÷ volume stamp. Pure."""
    f, o = _f((feat or {}).get("fund")), _f(r.get("entry_exh_oi_vol"))
    if (f is not None and f > FUND_MAX) or (o is not None and o > OIVOL_MAX):
        return False
    return True if f is not None and o is not None else None


def signs(r, feat):
    """the five squeeze signs → [bool or None]. feat = {'oi', 'vmult', 'btc'} (missing = unknown). Pure."""
    x, h = _f(r.get("entry_exh_ret_1h_pct")), _f(r.get("entry_frenzy_hours"))
    g = lambda k: _f((feat or {}).get(k))
    oi, vm, bt = g("oi"), g("vmult"), g("btc")
    return [None if x is None else x > 0, None if oi is None else oi > 0, None if vm is None else vm > VMULT_MIN,
            None if bt is None else bt > 0, None if h is None or h < 0 else h < HRS_MAX]


def zones(r, feat):
    """→ (RISING zone, 4of5 zone), each zone / rest / unscored. Pure."""
    b = base_zone(r, feat)
    if b is False:
        return "rest", "rest"
    s = signs(r, feat)
    yes, unk = sum(v is True for v in s), sum(v is None for v in s)
    four = "zone" if yes >= SCORE_MIN else ("rest" if yes + unk < SCORE_MIN else "unscored")
    ris = "unscored" if s[0] is None else ("zone" if s[0] else "rest")
    if b is None:                                   # a base condition is unknown: only a certain "rest" is certain
        return ("rest" if ris == "rest" else "unscored"), ("rest" if four == "rest" else "unscored")
    return ris, four


def vmult_of(bars15):
    """[[open, quote vol], …] 15m bars ending with the signal bar → its volume ÷ mean of the 20 before it. Pure."""
    v = [float(x) for x in bars15][-21:]
    if len(v) < 21 or sum(v[:-1]) <= 0:
        return None
    return v[-1] / (sum(v[:-1]) / 20.0)


def oi_change(rows, T):
    """openInterestHist rows [(timestamp ms, OI usd)] ascending → 1 h change % at the signal close T (the study's freshness rules). Pure."""
    a = [(t, v) for t, v in rows if t <= T - M5]
    if not a or T - a[-1][0] > 30 * 60_000:
        return None
    t1, v1 = a[-1]
    b = [(t, v) for t, v in a if t <= t1 - H1]
    if not b or t1 - b[-1][0] > H1 + 15 * 60_000 or b[-1][1] <= 0:
        return None
    return (v1 / b[-1][1] - 1) * 100


class Net:
    """one request path for the run: the shared Binance cooldown, the weight stop, the pace; 418 / 429 arm the shared cooldown; 403 stops."""
    def __init__(self, bud, on=True):
        self.bud, self.on, self.mem = bud, on, {}

    def get(self, u):
        """JSON · [] on a 400 · None on a stop / failure (retried next run)."""
        if u in self.mem:
            return self.mem[u]
        if not self.on or self.bud.stop:
            return None
        if LS._cooling(int(time.time() * 1000)):
            self.bud.halt("shared Binance cooldown active")
            return None
        if self.bud.used >= LS.WEIGHT_STOP:
            self.bud.halt(f"weight {self.bud.used} ≥ {LS.WEIGHT_STOP}")
            return None
        time.sleep(LS.PACE_S)
        try:
            with urllib.request.urlopen(urllib.request.Request(F + u, headers={"User-Agent": "research"}), timeout=20) as q:
                self.bud.used = int(q.headers.get("X-MBX-USED-WEIGHT-1M") or self.bud.used)
                out = json.load(q)
        except urllib.error.HTTPError as e:
            if e.code in (418, 429):
                NF._arm_cooldown(e.code, (e.headers or {}).get("Retry-After"), int(time.time() * 1000))
                self.bud.halt(f"HTTP {e.code} — shared cooldown armed")
                return None
            if e.code == 403:
                self.bud.halt("HTTP 403 — run stopped")
                return None
            out = [] if e.code == 400 else None
        except Exception:
            out = None
        if out is not None:
            self.mem[u] = out
        return out


KEYS = ("fund", "oi", "vmult", "btc")


def fetch_feats(pair, T, get, want=KEYS):
    """→ {key: value} for the wanted features at the signal close T that could be read NOW (None / missing = not read; retried)."""
    out = {}
    if "fund" in want:
        q = get(f"/fapi/v1/fundingRate?symbol={pair}&endTime={T + 1000}&limit=1")      # a settlement stamped T + a few ms is settled AT T (the study truncates to the second)
        if q and int(q[-1]["fundingTime"]) <= T + 1000 and T - int(q[-1]["fundingTime"]) <= 9 * H1:
            out["fund"] = float(q[-1]["fundingRate"])
    if "oi" in want:
        o = get(f"/futures/data/openInterestHist?symbol={pair}&period=5m&endTime={T}&limit=30&startTime={T - 2 * H1}")
        out["oi"] = oi_change(sorted((int(x["timestamp"]), float(x["sumOpenInterestValue"])) for x in o), T) if o else None
    if "vmult" in want:
        k = get(f"/fapi/v1/klines?symbol={pair}&interval=15m&endTime={T - 1}&limit=21")
        out["vmult"] = vmult_of([x[7] for x in k]) if k and len(k) == 21 and int(k[-1][0]) == T - M15 else None
    if "btc" in want:
        b = get(f"/fapi/v1/klines?symbol=BTCUSDT&interval=5m&endTime={T - 1}&limit=13")
        out["btc"] = (float(b[-1][4]) / float(b[0][4]) - 1) * 100 if b and len(b) == 13 and int(b[-1][0]) == T - M5 else None
    return out


def signal_close(o):
    """the fill follows its signal 15m close by seconds → T = the open time floored to 15 min (ms). Pure."""
    return int(o.value // 10**6) // M15 * M15


def booked_today(r, th):
    """🔁 (DECISION_LOG 794) True when the row's BOOKED % is today's exit: a TP-7-era stamp (exit_era_609) at or under today's cap
    (exhaustion_tp_cap_pct, 6 since DL 793). A TP-7-era stamp ≤ 6 is 20 × ATR — the level TP 6 gives too (same exit); a stamp above the cap
    (TP 7 hit range, rows open at the DL 793 deploy) is re-walked at today's levels. Pure."""
    if not exit_era_609(r.get("entry_exh_tp_pct"), r.get("entry_exh_atr_pct"), r.get("o")):
        return False
    tp, cap = _f(r.get("entry_exh_tp_pct")), _f(getattr(th, "exhaustion_tp_cap_pct", None))
    return tp is not None and cap is not None and tp <= cap + 1e-4


def levels(r, th):
    """today's (TP, SL) for a fill not booked on today's exit (booked_today False). Pure."""
    tp, sl = exit_levels(r.get("entry_exh_atr_pct"), th)      # today's levels from the fill's own ATR; no ATR stamp → TP cap and the row's stop
    if tp is None:
        tp, sl = th.exhaustion_tp_cap_pct, row_levels(SimpleNamespace(**r), th)[1]
    return tp, sl


def price_row(r, th, bars, funding):
    """today's-exit result of a row not booked on today's exit: the walk net + the settled funding paid in (entry, exit]. funding = [(ms, rate × mark)] that must reach past
    the exit. → (pct, why) or (None, why). Pure. A short pays a negative rate: pct += rate × mark ÷ entry."""
    E, slip = _f(r.get("entry_price")), _f(r.get("entry_exh_model_slip_pct")) or 0.0
    tp, sl = levels(r, th)
    te = int(r["o"].value // 10**6)
    es = entry_leg_slip(slip, r.get("entry_depth_mode"), _f(r.get("entry_depth_walk_pct")))
    why, net, x = DT.walk_x(bars, E, te, tp, sl, slip, es) if bars else ("UNPRICED", math.nan, None)
    if x is None or net != net or funding is None:
        return None, why
    if not any(t > x for t, _ in funding):
        return None, "FUNDING NOT KNOWN"                        # a settlement after the exit always exists within 8 h → the list is cut short
    hi = x if why == "TIME" else x + 60_000                      # inside the exit minute: the settlement sits at its open
    return net + 100 * sum(a for t, a in funding if te < t < hi or (why == "TIME" and t == x)) / E, why


def load(paths=None, th=None, cache=None, fetch=True, now_ms=None, bars_fn=None, feat_fn=None, fund_fn=None):
    """→ (scored frame: o, pair, pct (today's exit), z0 (RISING), z1 (4of5), base, day) · notes · the rows that could still change [open times]."""
    th = th if th is not None else SimpleNamespace(**DT._thresholds())
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    cache = cache if cache is not None else {}
    a = XS.load_fills(paths, extra=COLS)
    notes, pend = [], []
    if not len(a):
        return a.assign(pct=[], day=[], z0=[], z1=[], base=[]), notes, pend
    a = a[a.o >= BATCH0]
    rows, bud = [], LS.Budget()
    net = Net(bud, fetch)
    for d in a.to_dict("records"):
        if not kept(d, th):
            continue
        bars = None
        T, te = signal_close(d["o"]), int(d["o"].value // 10**6)
        if booked_today(d, th):
            pct, how = _f(d.get("pnl_percentage")), "booked"
        else:                                       # earlier exit era (TP 10 · 🔁 794: a TP-7 stamp above today's cap) → today's exit on the 1m path
            tp, sl = levels(d, th)
            key = f"px|{d['pair']}|{d['o']:%Y-%m-%dT%H:%M:%S}|{tp:g}|{sl:g}"
            hit = cache.get(key)
            if hit is None:
                bars = bars_fn(d["pair"], te, now_ms) if bars_fn else (DT.fetch_bars(d["pair"], te, now_ms, bud) if fetch and not bud.stop else None)
                fr = (fund_fn(d["pair"], te) if fund_fn else net.get(f"/fapi/v1/fundingRate?symbol={d['pair']}&startTime={te}&limit=100")) if bars else None
                fr = [(int(x["fundingTime"]), float(x["fundingRate"]) * float(x.get("markPrice") or d.get("entry_price") or 0)) for x in fr] if fr else None
                p, how = price_row(d, th, bars, fr)
                hit = [p, how]
                if p is not None:
                    cache[key] = hit
            pct, how = hit[0], hit[1]
        if pct is None:
            if bars is not None and now_ms > te + STALE_H * H1:
                notes.append(f"NOT_EVALUABLE {d['pair']} {d['o']:%m-%d %H:%M} ({how}) — out of the read")
            else:
                pend.append(d["o"])
                notes.append(f"pending {d['pair']} {d['o']:%m-%d %H:%M} ({how})")
            continue
        o = _f(d.get("entry_exh_oi_vol"))
        feat = {}
        if o is None or o <= OIVOL_MAX:                        # the settled funding is needed only when the stamp does not already settle it
            key = f"ft|{d['pair']}|{T}"
            feat = dict(cache.get(key) or {})
            final = now_ms >= T + 29 * 86_400_000              # Binance drops OI after 30 days → what is missing now stays missing
            miss = [k for k in KEYS if feat.get(k) is None]
            if miss and not final:
                want = ("fund",) if "fund" in miss else miss
                feat.update({k: v for k, v in (feat_fn(d["pair"], T, want) if feat_fn else fetch_feats(d["pair"], T, net.get, want)).items() if v is not None})
                if base_zone(d, feat) is not False and feat.get("fund") is not None:
                    miss2 = [k for k in KEYS if feat.get(k) is None]
                    if miss2:
                        feat.update({k: v for k, v in (feat_fn(d["pair"], T, tuple(miss2)) if feat_fn else fetch_feats(d["pair"], T, net.get, tuple(miss2))).items() if v is not None})
                if feat and feat != cache.get(key):
                    cache[key] = feat
                if base_zone(d, feat) is not False and any(feat.get(k) is None for k in KEYS):
                    pend.append(d["o"])                         # a sign is not read yet: the row could still change zone
        z0, z1 = zones(d, feat)
        rows.append(dict(o=d["o"], pair=d["pair"], pct=pct, how=how, day=f"{d['o']:%Y-%m-%d}", z0=z0, z1=z1, base=base_zone(d, feat) is True))
    if bud.stop:
        notes.append(f"fetching stopped: {bud.why}")
    return pd.DataFrame(rows), notes, pend


def verdict(zone, rest, fresh_zone, n_min=READS[0][0], days_min=READS[0][1]):
    """ES.verdict's bar + the fresh fills must average < 0 (≥ 5 exist at the read). Pure."""
    st, det = ES.verdict(zone, rest, n_min, days_min)
    if st == ES.CANDIDATE:
        ok = len(fresh_zone) >= FRESH_MIN and float(fresh_zone.pct.mean()) < 0
        det += f" · fresh zone fills {len(fresh_zone)}/{FRESH_MIN}" + (f" avg {fresh_zone.pct.mean():+.2f}" if len(fresh_zone) else "")
        if not ok:
            return "KEEP OBSERVING", det + " (too few fresh fills, or not negative)"
    return st, det


def crossing(sc, n_min, days_min, since):
    """the first open-order prefix with N ≥ n_min on ≥ days_min days AND ≥ FRESH_MIN fresh zone fills, or None. Pure."""
    pre = ES.crossing_prefix(sc, n_min, days_min)
    if pre is None:
        return None
    for k in range(len(pre), len(sc) + 1):
        q = sc.iloc[:k]
        if ((q.z == "zone") & (q.o >= since)).sum() >= FRESH_MIN:
            return q
    return None


def dcr_dd(a, size=0.609375, n_days=None):
    """one size (0.5 × 5× ≈ 0.61 × equity), every calendar day in the batch (n_days, else first → last fill). → (DCR %/day, max DD %). Pure."""
    if not len(a):
        return 0.0, 0.0
    s = a.groupby("day").pct.sum() * size / 100
    D = n_days or (pd.Timestamp(a.day.max()) - pd.Timestamp(a.day.min())).days + 1
    e = (1 + s).cumprod()
    if (e <= 0).any():
        return -100.0, -100.0
    peak = e.cummax().clip(lower=1.0)
    return ((1 + s).prod() ** (1 / D) - 1) * 100, float((e / peak - 1).min() * 100)


def block_line(a, z):
    D = (pd.Timestamp(a.day.max()) - pd.Timestamp(a.day.min())).days + 1        # the SAME days before and after
    full, left = dcr_dd(a, n_days=D), dcr_dd(a[a[z] != "zone"], n_days=D)
    return f"blocking it (whole batch, one size, in-sample): DCR {full[0]:+.2f} → {left[0]:+.2f} %/day · max DD {full[1]:.0f} → {left[1]:.0f} %"


CFG_KEYS = ("exhaustion_bear80_block_enabled", "exhaustion_bear_pct_max", "exhaustion_early_spike_block_enabled", "exhaustion_min_hours_after_spike",
            "exhaustion_ssc_oivol_block_enabled", "exhaustion_ssc_oivol_ssc_min", "exhaustion_ssc_oivol_oivol_min", "exhaustion_tp_atr_mult",
            "exhaustion_tp_cap_pct", "exhaustion_sl_atr_mult", "exhaustion_sl_cap_pct", "exhaustion_max_hold_hours")


def cfg_snapshot(th):
    return {k: getattr(th, k, None) for k in CFG_KEYS}


def _load_cache(path):
    """→ (dict, ok). A corrupt cache is moved to .bad (never silently overwritten) and holds the freeze: the OI signs may be unreadable later."""
    try:
        with open(path) as fh:
            c = json.load(fh)
        if isinstance(c, dict):
            return c, not any(os.path.exists(x) and os.path.getmtime(x) > os.path.getmtime(path) for x in (path + ".bad",))
    except FileNotFoundError:
        return {}, not os.path.exists(path + ".bad")
    except (OSError, ValueError):
        pass
    try:
        os.replace(path, path + ".bad")
    except OSError:
        pass
    return {}, False


def run(now_ms=None, paths=None, state_path=STATE, cache_path=CACHE, since_ms=None, fetch=True, th=None, **kw):
    """→ markdown lines. since_ms None → the DECISION_LOG 674 commit + 10 min = the in-sample / fresh split (no commit yet → nothing is fresh, no read)."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    th = th if th is not None else SimpleNamespace(**DT._thresholds())
    cfg = cfg_snapshot(th)
    L = [f"## 🧨 EXH_SQUEEZE watch lines (registered 2026-11-30, DECISION_LOG {DL}, OBSERVE only) — deep settled funding ∧ low OI ÷ volume, whole batch, today's filters, today's exit (TP cap 6, DL 793)", "",
         "✅ EXH_SQUEEZE_RISING is ARMED as the filter EXH_SQUEEZE since 2026-12-26 (DECISION_LOG 838): the bot skips these signals, so this line gets no new "
         "zone fills — read scripts/scout_exh_squeeze_838.py instead. 4of5 keeps only what the filter lets through.", ""]
    cache, cok = _load_cache(cache_path) if cache_path else ({}, True)
    n0 = json.dumps(cache, sort_keys=True)
    a, notes, pend = load(paths, th=th, cache=cache, fetch=fetch, now_ms=now_ms, **kw)
    if cache_path and json.dumps(cache, sort_keys=True) != n0:
        try:
            tmp = f"{cache_path}.{os.getpid()}.tmp"
            with open(tmp, "w") as fh:
                json.dump(cache, fh)
            os.replace(tmp, cache_path)
        except OSError as e:
            notes.append(f"cache not written: {e}")
    if since_ms is None:
        since_ms = _GK.rebased_floor_ms(_GK.dl_deploy_ms(DL, lag_min=10, label=f"EXH_SQUEEZE (DL {DL})"), REBASE_DL)   # 🔁 (794) the later of both
    since = pd.Timestamp(int(since_ms), unit="ms") if since_ms is not None else pd.Timestamp.max
    if not len(a):
        return L + ["No closed EXHAUSTION fill kept by today's filters could be priced.", *(["Notes: " + " · ".join(sorted(set(notes))[:8])] if notes else []), ""]
    L.append(f"Cohort: {len(a)} fills priced" + (f" ({len(pend)} not read / priced yet)" if pend else "") + f", kept by today's filters since {BATCH0:%Y-%m-%d} "
             "(booked % when the row ran today's TP-6 exit, else re-priced at today's levels with settled funding). "
             + ("🟠 fills before the DL 674 / 793 commits are in-sample (🔁 794 re-base)." if since_ms is not None else "🟠 commit not in git yet: everything is in-sample."))
    b = a[a.base]
    L += [f"Shared zone (settled funding ≤ −1.5 % ∧ OI ÷ volume ≤ 0.075): {len(b)} · {(b.pct > 0).mean():.0%} · {b.pct.mean():+.2f}" if len(b) else "Shared zone: no fill yet.", ""]
    st, ok = NF.du_load_state(state_path, now_ms) if state_path else ({}, True)
    newest = a.o.max()
    for line, z in zip(LINES, ("z0", "z1")):
        g = a.rename(columns={z: "z"}).reset_index(drop=True)
        sc = g[g.z != "unscored"]
        zn, rs, un = sc[sc.z == "zone"], sc[sc.z == "rest"], g[g.z == "unscored"]
        fz = zn[zn.o >= since]
        L += [f"### {line}", "", "| Group | N | days | WR | avg % |", "|---|---|---|---|---|", ES._row("zone (whole batch, today's filters)", zn), ES._row("rest", rs),
              ES._row("zone, fresh (after the DL 674 / 793 commits)", fz), ES._row("UNSCORED — never counted", un), "", block_line(a, z) if len(zn) else "no zone fill yet", ""]
        recs, bad, drift = [], [], False
        for i, (n_min, d_min) in enumerate(READS):
            key = line if i == 0 else f"{line}@{n_min}"
            rec = st.get(key) if ok else None
            if rec is not None and not ES._valid(rec):
                bad.append(key)
                break
            if rec is None and ok and cok and (i == 0 or recs[-1]["state"] == "KEEP OBSERVING"):
                if i and recs[-1].get("cfg") != cfg:
                    drift = True
                    break
                pre = crossing(sc, n_min, d_min, since)
                if pre is not None and newest >= pre.o.max() + pd.Timedelta(minutes=ES.HOLD_MIN) and not any(x <= pre.o.max() for x in pend):
                    zp = pre[pre.z == "zone"]
                    s_, d_ = verdict(zp, pre[pre.z == "rest"], zp[zp.o >= since], n_min, d_min)
                    rec = dict(state=s_, detail=d_, at=f"{pre.o.max():%Y-%m-%d %H:%M} UTC", run_at=pd.Timestamp(now_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC"), cfg=cfg, n=int(len(zp)))
                    if state_path:
                        st[key] = rec
                        NF.du_save_state(st, state_path)
            if not rec:
                break
            recs.append(rec)
        s_, d_ = verdict(zn, rs, fz, *READS[min(len(recs), len(READS) - 1)])
        for i, rec in enumerate(recs):
            L.append(f"Frozen verdict @ {READS[i][0]} fills (crossing {rec['at']}, frozen {rec['run_at']}): **{rec['state']}** ({rec['detail']})")
        L += [(f"Live (information only): {s_} — {d_}" if recs else f"Now: ⏳ {s_} ({d_})."), ""]
        if drift:
            L.append("⚠ the EXH filter / exit config changed since the frozen read — no further read of this line (operator decision).")
        if bad:
            L.append(f"⚠ frozen record(s) {', '.join(bad)} malformed in {os.path.basename(state_path)} — operator restore needed; no further read this run.")
    if not ok:
        L.append(f"⚠ frozen state corrupt — operator restore needed ({os.path.basename(state_path)}.*.bad); freezing skipped this run.")
    if not cok:
        L.append(f"⚠ feature cache damaged or a .bad copy is waiting ({os.path.basename(cache_path)}.bad): some OI signs may be gone; no freeze until the operator restores it.")
    if pend:
        L.append(f"⏳ {len(pend)} fill(s) not read / priced yet — a read whose prefix holds one of them waits.")
    if notes:
        L.append("Notes: " + " · ".join(sorted(set(notes))[:8]))
    L += [f"FROZEN: last settled funding ≤ {FUND_MAX:.1%} ∧ OI ÷ 24 h volume ≤ {OIVOL_MAX:g}; RISING = coin 1 h > 0; 4of5 = ≥ {SCORE_MIN} of coin 1 h up · OI 1 h up · 15m volume > "
          f"{VMULT_MIN:.2f}× · BTC 1 h up · < {HRS_MAX:g} h after the spike · reads at {READS[0][0]} / {READS[1][0]} zone fills (≥ {FRESH_MIN} fresh) · breakeven {BE_WR:.1%}. Backtest prior "
          "(never counted): both 85 · +0.30; rising 40 · −0.86; 4of5 12 · −3.68 (p ≥ 0.038, post-hoc).", ""]
    return L


def main():
    print("\n".join(run()))


if __name__ == "__main__":
    main()
