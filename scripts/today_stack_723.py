#!/usr/bin/env python3
"""🔧 TODAY'S-STACK cohorts for four scout lines (DECISION_LOG 723, 2026-12-11, operator "yes fix the four scouts"; scout-only, no bot change).

WHY        Four scout lines printed AS-BOOKED results — fills today's filters block, fills that ran an older exit — and read worse than the
           sleeve runs today (reports/B29_FB_DIST_ROUTEB_2026-12-11.md §8): the FLATBASE sleeve gate (DL 348), BANK-TYPE (DL 429), the M1
           shadow (DL 539) and the DISTRIBUTION gate (DL 586). This module builds the cohort each of them reads ON TODAY'S STACK; the scouts
           print it beside the as-booked line (kept as history).

FLATBASE   master (B24–B27, closed history) = the DL 704 / B29 today's-stack cohort, PINNED (reports/B29_FB_WL_2026-12-11_data/cohort.csv
           src = master: 17 fills at the modelled FB_CONFIRM entry + the 3 higher-high refusals re-admitted since DL 692 — the confirm entry
           and the HH re-admits cannot be rebuilt from an orders export). current batch (fills opened ≥ FB_BATCH_FROM) = built at RUN TIME
           from the orders exports: FUNDING_ABOVE_BASE (DL 601) judged on the entry_funding_rate stamp with the LIVE cut
           (trading_config.json flatbase_funding_above_base_block / flatbase_max_entry_funding_rate, services.flatbase.funding_above_read)
           → blocked fills OUT; every kept fill re-walked on TODAY's exit (scout_fb_net_tp_653.walk_fill → today(): net TP +5 / stop +10 on
           the live funding switch / 72 h, one model for every fill as DL 704) — a fill that already ran today's exit (opened ≥ the DL 685
           deploy) and is not walkable yet keeps its booked %; an OLDER-exit fill without a walk is PENDING (out, counted). The HH refusals
           of the batch (ZKC / FLOCK / STABLE, priced at the 5m open by DL 704) come from the pin while flatbase_higher_high_block is off
           (DL 692); the block back on → every HH re-admit (master and batch) drops out. The pin assumes today's Flatbase filters: the
           registry (scripts/observe_registry.py) pins those keys, a change marks the lines ⚠ STALE → re-pin.
DIST       closed DISTRIBUTION_SHORT fills (the scout's cohort, its re-priced net); RSI1h (DL 586) and DIST_CRASH_FUNDING (DL 651) judged with
           the LIVE config through services.distribution.rsi1h_block / crash_funding_block — BTC 30-day drawdown from the local BTC 5m cache
           (reports/backtest_cache/k5m_full/BTCUSDT.csv) resampled to 1d (+ public fapi 1d klines when the cache ends before a fill and
           fetch is allowed), funding = entry_funding_rate. An unreadable input keeps the fill (the engine fails OPEN on DL 651). Exit B has
           not changed since DL 586 → no re-price.
ONE SIZE   DCR per block (DL 503): X = invest (trading_config.json) × 0.24375 × 5, r_d = Σ fill % × X ÷ 100 per close day, 0 on no-fill days.
Fills arrive deduplicated on (opened_at, pair, direction) by the scouts' own loaders (scout_flatbase_short.load_orders,
scout_flatbase_confirm_watch.load, scout_exh_wide_585.load) — this module never dedups again.
Pure helpers + small loaders; every network / walk is injectable (tests run offline)."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

_D = os.path.dirname(os.path.abspath(__file__))
_D in sys.path or sys.path.insert(0, _D)
_R = os.path.dirname(_D)
_R in sys.path or sys.path.insert(0, _R)

DL = 723
CFG = os.path.join(_R, "trading_config.json")
FB_PIN = os.path.join(_R, "reports", "TODAY_STACK_723_FB_MASTER_PIN.csv")   # committed: the DL 704 / B29 cohort's master + HH re-admit rows
# (built once from reports/B29_FB_WL_2026-12-11_data/cohort.csv — columns src, era, pair, te, real_te, tx, net, kind; 23 rows)
FB_PIN_TXT = "DL 704 / B29 today's-stack cohort, pinned 2026-12-11"
FB_BATCH_FROM = pd.Timestamp("2026-11-18")      # the B28 reset: fills opened from here on are rebuilt from the exports at run time
FB_EXIT_DLS = (653, 685)                       # today's Flatbase exit = net TP (653) + price-only stop (685): a fill opened ≥ the later deploy ran it
MASTER_POOL = os.path.join(_R, "reports", "MASTER_POOL_stacked.csv")
BTC_5M = os.path.join(_R, "reports", "backtest_cache", "k5m_full", "BTCUSDT.csv")
TICKET, LEV = 0.24375, 5.0                     # one-size X = invest × TICKET × LEV (B29 / BATCH28 convention)
DAY = 86_400_000
HH_KIND = "HH re-admitted"


def thresholds(cfg_path=None):
    """trading_config.json thresholds as a namespace (unreadable → empty: every services helper then uses its own default)."""
    try:
        with open(cfg_path or CFG) as f:
            return SimpleNamespace(**(json.load(f).get("thresholds") or {}))
    except Exception:
        return SimpleNamespace()


def one_size_x(invest_key, default, cfg_path=None):
    v = getattr(thresholds(cfg_path), invest_key, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = default
    return v * TICKET * LEV


def dcr(net, close_ms, d0, d1, X):
    """daily compound return %/day over EVERY calendar day d0 … d1 (DL 503 one size). PURE."""
    Dd = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize())
    if not len(Dd):
        return float("nan")
    cl = pd.to_datetime(pd.Series(np.asarray(close_ms, dtype="int64")), unit="ms").dt.normalize()
    r = pd.Series(np.asarray(net, float) * X / 100, index=cl.values).groupby(level=0).sum().reindex(Dd).fillna(0)
    eq = (1 + r.values).prod()
    return (eq ** (1 / len(Dd)) - 1) * 100


def line(g, col="net"):
    """N · WR · avg % (the B29 table format)."""
    return f"{len(g)} · {(g[col] > 0).mean():.0%} · {g[col].mean():+.2f}" if len(g) else "0"


# ═══════════════════════════ FLATBASE ═══════════════════════════
def fb_filters(cfg_path=None):
    th = thresholds(cfg_path)
    return dict(fa_block=getattr(th, "flatbase_funding_above_base_block", False) is True,
                fa_max=getattr(th, "flatbase_max_entry_funding_rate", 0.00005),
                hh_block=getattr(th, "flatbase_higher_high_block", False) is True)


def fb_blocked(funding, flt):
    """the reason today's live filters refuse this fill (stamp-judgeable ones) or None. PURE."""
    from services.flatbase import funding_above_read, FA_TAG
    if flt.get("fa_block") and funding_above_read(funding, flt.get("fa_max")) is True:
        return FA_TAG
    return None


def fb_today_exit_ms():
    import scout_gatekit as GK
    v = [GK.dl_deploy_ms(d, lag_min=10, label=f"FLATBASE exit DL {d}") for d in FB_EXIT_DLS]
    return None if any(x is None for x in v) else max(v)


def _default_walk(pair, te, E):
    import scout_fb_net_tp_653 as FBN
    return FBN.walk_fill(pair, te, E)


def fb_today_stack(fills, walk_fn=None, cfg_path=None, pin_path=FB_PIN, today_exit_ms="git", pin=None):
    """→ (frame, info). fills = CLOSED FLATBASE_SHORT real fills (operator-closed out) with o (open datetime), pair, entry_price | E,
    pnl_percentage | pct, closed_at, entry_funding_rate (+ any stamp, carried). frame columns: block (master / batch), era, pair, o (the
    cohort's entry time), ro (the real fill's open; NaT for an HH shadow), net (today's stack %), W, kind, tx (close ms), how.
    info: blocked [(pair, o, reason)], pending [(pair, o, why)], hh_dropped, flt. walk_fn(pair, te_ms, E) → walk dict / None / "NO_DATA"
    (default scout_fb_net_tp_653.walk_fill); a RuntimeError holds that fill as pending."""
    import scout_fb_net_tp_653 as FBN
    flt = fb_filters(cfg_path)
    walk_fn = walk_fn or _default_walk
    if today_exit_ms == "git":
        today_exit_ms = fb_today_exit_ms()
    info = dict(blocked=[], pending=[], hh_dropped=0, flt=flt)
    P = pin if pin is not None else pd.read_csv(pin_path, low_memory=False)
    rows = []
    for r in P.itertuples():
        hh = str(r.kind).startswith(HH_KIND)
        if hh and flt["hh_block"]:
            info["hh_dropped"] += 1
            continue
        if r.src != "master" and not hh:
            continue                                   # the pin's batch REAL fills are rebuilt from the exports below
        shadow = "shadow" in str(r.kind)
        rows.append(dict(block="master" if r.src == "master" else "batch", era=r.era, pair=r.pair,
                         o=pd.Timestamp(int(r.te), unit="ms"), ro=pd.NaT if shadow else pd.Timestamp(int(r.real_te), unit="ms"),
                         net=float(r.net), kind=f"{r.kind} (pin)", tx=int(r.tx), how="pinned"))
    f = fills.copy() if fills is not None and len(fills) else pd.DataFrame(columns=["o", "pair"])
    if len(f):
        f = f[f.o >= FB_BATCH_FROM].sort_values(["o", "pair"])
    for r in f.itertuples():
        te = int(pd.Timestamp(r.o).value // 10**6)
        E = getattr(r, "E", None)
        E = float(E) if E is not None and E == E else float(getattr(r, "entry_price"))
        booked = None                                  # net of funding when the loader carries it (scout_flatbase_short: net), else pct;
        for col in ("net", "pct", "pnl_percentage"):    # paper / live fills fold funding into pnl % since DL 539 → the same convention
            v = _fin(getattr(r, col, None))            # as the walked rows (real funding inside the walk)
            if v is not None:
                booked = v
                break
        why = fb_blocked(getattr(r, "entry_funding_rate", None), flt)
        if why:
            info["blocked"].append((r.pair, r.o, why))
            continue
        try:
            w = walk_fn(r.pair, te, E)
        except RuntimeError as e:
            w = f"fetch: {str(e)[:40]}"
        ran_today = today_exit_ms is not None and te >= int(today_exit_ms)
        if isinstance(w, dict):
            net, how = float(FBN.today(w, cfg_path=cfg_path)), "re-walked on today's exit"
            try:
                hold = _fin(FBN.today(w, "hold", cfg_path))
            except KeyError:
                hold = None
            tx = te + int(hold * 3_600_000) if hold is not None else _close_ms(r, te)   # the re-walked close (walk_all holds are HOURS)
        elif ran_today:
            net, how, tx = booked, "booked net of funding (ran today's exit; 72 h path not walkable yet)", _close_ms(r, te)
        else:
            info["pending"].append((r.pair, r.o, "older exit, not re-walked yet" + (f" ({w})" if isinstance(w, str) else "")))
            continue
        rows.append(dict(block="batch", era="batch", pair=r.pair, o=r.o, ro=r.o, net=net, kind="real fill", tx=int(tx), how=how))
    out = pd.DataFrame(rows, columns=["block", "era", "pair", "o", "ro", "net", "kind", "tx", "how"])
    out["W"] = out.net > 0
    return out.sort_values(["o", "pair"]).reset_index(drop=True), info


def _fin(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _close_ms(r, te):
    c = pd.to_datetime(str(getattr(r, "closed_at", "") or "")[:19], errors="coerce")
    return int(c.value // 10**6) if pd.notna(c) else te


def master_era_spans(path=MASTER_POOL):
    """{era: (first open day, last close day)} from the master pool (the DCR calendar of each master batch)."""
    m = pd.read_csv(path, low_memory=False, usecols=["era", "opened_at", "closed_at"])
    o = pd.to_datetime(m.opened_at.astype(str).str[:19], errors="coerce")
    c = pd.to_datetime(m.closed_at.astype(str).str[:19], errors="coerce")
    g = pd.DataFrame(dict(era=m.era, o=o, c=c)).groupby("era").agg(d0=("o", "min"), d1=("c", "max"))
    return {e: (r.d0.normalize(), r.d1.normalize()) for e, r in g.iterrows()}


def fb_today_lines(T, info, spans=None, X=None, cfg_path=None, indent="  "):
    """the today's-stack read of the FLATBASE sleeve: master per era + the current batch, N · WR · avg % · DCR one size. PURE given spans."""
    X = one_size_x("flatbase_invest_mult", 0.2, cfg_path) if X is None else X
    L = []
    m = T[T.block == "master"]
    parts = []
    for e in sorted(m.era.unique()):
        g = m[m.era == e]
        sp = (spans or {}).get(e)
        cl = pd.to_datetime(g.tx.astype("int64"), unit="ms").dt.normalize()
        ok = sp is not None and bool(((cl >= sp[0]) & (cl <= sp[1])).all())   # a modelled close outside the era calendar → no DCR
        parts.append(f"{e} {line(g)}" + (f" · DCR {dcr(g.net, g.tx, sp[0], sp[1], X):+.2f}" if ok else " · DCR n/a"))
    b = T[T.block == "batch"]
    b_d = f" · DCR {dcr(b.net, b.tx, FB_BATCH_FROM, pd.Timestamp(int(b.tx.max()), unit='ms'), X):+.2f}" if len(b) else ""
    L.append(f"{indent}today's stack (master = {FB_PIN_TXT}; batch ≥ {FB_BATCH_FROM:%m-%d} rebuilt now: live filters + today's exit; "
             f"N · WR · avg % · DCR %/day at one size X {X:.4f}): master {line(m)} ({' · '.join(parts)}) · batch {line(b)}{b_d}")
    extra = []
    if info.get("blocked"):
        extra.append("blocked today: " + ", ".join(f"{p.replace('USDT', '')} {pd.Timestamp(o):%m-%d} {w}" for p, o, w in info["blocked"]))
    if info.get("pending"):
        extra.append("pending (out): " + ", ".join(f"{p.replace('USDT', '')} {pd.Timestamp(o):%m-%d}" for p, o, _ in info["pending"]))
    if info.get("hh_dropped"):
        extra.append(f"higher-high block ON → {info['hh_dropped']} HH re-admits dropped")
    if extra:
        L.append(f"{indent}  " + " · ".join(extra))
    return L


# ═══════════════════════════ DISTRIBUTION ═══════════════════════════
def btc_daily_rows(path=BTC_5M, fetch=False, now_ms=None):
    """BTC 1d rows [[open ms, o, h, l, c], …] from the local 5m cache (+ public fapi 1d klines for the days after it when fetch)."""
    rows = {}
    try:
        k = pd.read_csv(path, usecols=[0, 1, 2, 3, 4], header=0)
        k.columns = ["open_time", "o", "h", "l", "c"]
        k["t"] = pd.to_datetime(k.open_time, unit="ms")
        d = k.set_index("t").resample("1D").agg(dict(o="first", h="max", l="min", c="last")).dropna()
        for t, r in d.iloc[:-1].iterrows():           # the cache's last day may be partial
            rows[int(t.value // 10**6)] = [int(t.value // 10**6), float(r.o), float(r.h), float(r.l), float(r.c)]
    except Exception:
        pass
    if fetch:
        try:
            import scout_long_stop4 as LS
            now = int(now_ms) if now_ms is not None else int(pd.Timestamp.utcnow().value // 10**6)
            start = (now // DAY - 40) * DAY
            pg = LS.fapi_klines("BTCUSDT", "1d", start, 40, LS.Budget(), os.path.join(_R, "reports", "backtest_cache", "today_stack_723"), now)
            for q in pg or []:
                rows[int(q[0])] = [int(q[0]), float(q[1]), float(q[2]), float(q[3]), float(q[4])]
        except Exception:
            pass
    return [rows[k] for k in sorted(rows)]


def dd30_at(btc_daily, t_ms):
    """services.distribution.btc_dd30 at t_ms, but only when the LAST closed day (the one before t_ms's day) is present — a cache that
    ends earlier would judge the fill on a stale close → None (unreadable → the fill is kept, fail-open, counted). PURE."""
    from services import distribution as DI
    want = (int(t_ms) // DAY - 1) * DAY
    if not any(int(r[0]) == want for r in btc_daily or []):
        return None
    return DI.btc_dd30(btc_daily, t_ms)


def mkt1h_reader(fetch=True, now_ms=None):
    """🫥 (DL 849) t_ms → (BTC 1h ADX, ETH 24 h move %) from public fapi 1h klines (disk-cached), for DIST fills booked before the stamps existed.
    Raises when unreadable → the caller holds."""
    import scout_long_stop4 as LS
    from services import distribution as DI
    bud, cd, H = LS.Budget(), os.path.join(_R, "reports", "backtest_cache", "today_stack_723"), 3_600_000

    def read(t_ms):
        hc = int(t_ms) // H * H
        b, e = (LS.fapi_klines(s, "1h", hc - n * H, n, bud, cd, now_ms, fetch=fetch) for s, n in (("BTCUSDT", DI.MKT_BARS), ("ETHUSDT", 25)))
        adx, eth = DI.btc_adx1h(b, hc), DI.eth_ret24h(e, hc)
        if adx is None or eth is None:   # (849 deep) never judge a fill on a failed read: both gate scouts hold their one-time verdict on this error
            raise RuntimeError(f"BTC / ETH 1h klines unreadable at {pd.Timestamp(hc, unit='ms'):%m-%d %H:%M}")
        return adx, eth
    return read


def dist_today_stack(a, btc_daily, cfg_path=None, mkt1h=None):
    """→ (kept frame, blocked [(pair, o, code)], unread n). a = the DIST scout cohort (o, pair, entry_funding_rate, entry_dist_rsi1h, net).
    Each fill judged with the LIVE config: RSI1h (fail-closed, as the engine) then DIST_CRASH_FUNDING (fail-open, counted), then
    DIST_HOT_SMALL (DL 835), then DIST_FLAT_BTC (DL 849: the fill's own stamps, else mkt1h(ms) → (BTC 1h ADX, ETH 24 h %); neither → kept).
    PURE given rows."""
    from services import distribution as DI
    th = thresholds(cfg_path)
    keep, blocked, unread = [], [], 0
    for i, r in enumerate(a.itertuples()):
        b, code, _ = DI.rsi1h_block(getattr(r, "entry_dist_rsi1h", None), th)
        if b:
            blocked.append((r.pair, r.o, code))
            continue
        t_ms = int(pd.Timestamp(r.o).value // 10**6)
        b2, un, _ = DI.crash_funding_block(dd30_at(btc_daily, t_ms), getattr(r, "entry_funding_rate", None), th)
        if b2 and not un:   # 🛡 (DL 770) the live rule now fails CLOSED on unreadable funding in a crash; a historical fill with no
            blocked.append((r.pair, r.o, DI.B_CRASH_FUND))   # funding STAMP is a missing record, not a failed live read → kept + counted unread
            continue
        if DI.hot_small_block(getattr(r, "entry_dist_rsi1h", None), getattr(r, "entry_dist_bar_ret_pct", None), th)[0]:   # 🔥 (835)
            blocked.append((r.pair, r.o, DI.B_HOT_SMALL))
            continue
        if DI.flat_btc_enabled(th):   # 🫥 (849)
            adx, eth = getattr(r, "entry_dist_btc_adx1h", None), getattr(r, "entry_dist_eth_ret24h", None)
            if mkt1h is not None and (adx is None or adx != adx or eth is None or eth != eth):
                adx, eth = mkt1h(t_ms // 900_000 * 900_000)
            if DI.flat_btc_block(adx, eth, th)[0]:
                blocked.append((r.pair, r.o, DI.B_FLAT_BTC))
                continue
        unread += 1 if un else 0
        keep.append(i)
    return a.iloc[keep].copy(), blocked, unread
