"""🧾 DECISION_LOG 389 — every bot fill records every shared entry stamp (operator 10-27: "make sure all current active sleeves are collecting
ALL data"). After the fill + commit ONE background pass fills the shared entry_* columns a sleeve path left NULL: never overwrites a sleeve's
own value (COALESCE), never the columns an open position's exit / hold logic reads, never MANUAL / replays, never raises. In-memory SQLite,
no network (klines / funding / daily −DI patched). Also pins the FLATBASE scout's frozen OBS-FB1 observe line (zone split)."""
import asyncio
import datetime as dt
import os
import re
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./_x.db")

from test_fade_mcap_stamp import _with_db, _engine  # noqa: E402


def _klines(n=300, p0=1.0):
    t0 = 1_790_000_000_000
    out, p = [], p0
    for i in range(n):
        o = p; p = p * (1.0 + (0.002 if i % 3 else -0.001))
        out.append([t0 + i * 300_000, o, max(o, p) * 1.001, min(o, p) * 0.999, p, 1000.0 + i])
    return out


def _fb_row(**kw):
    import models
    base = dict(pair="BANKUSDT", direction="SHORT", status="OPEN", is_paper=True, entry_strategy="FLATBASE_SHORT", confidence="STRONG_BUY",
                entry_price=1.3, quantity=100.0, investment=100.0, leverage=5, notional_value=500.0,
                opened_at=dt.datetime(2026, 10, 26, 20, 0, 10), entry_atr_pct=None, entry_rsi=None, entry_funding_rate=None,
                entry_frenzy_run_pct=23.5)
    base.update(kw)
    return models.Order(**base)


def _patch_reads(monkeypatch, kl=None, fr=0.00012, ndi=31.5):
    import services.trading_engine as TE

    async def ohlcv(symbol, tf, limit):
        return kl if kl is not None else _klines()

    async def funding(symbol, max_age_s=None):
        return fr

    async def lag(symbol):
        return ndi
    monkeypatch.setattr(TE.binance_service, "get_ohlcv", ohlcv)
    monkeypatch.setattr(TE.binance_service, "fetch_funding_rate", funding)
    monkeypatch.setattr(TE, "_fade_pair_1d_ndi", lag)
    monkeypatch.setattr(TE, "_current_btc_rsi", 55.5)
    monkeypatch.setattr(TE, "_current_btc_adx", 22.0)
    monkeypatch.setattr(TE, "_current_btc_price", 101_000.0)
    # (DL 593) a recent market scan → the backfill never waits STAMP_AWAIT_SCAN_S (300 s) for the "first scan after a restart"; without it
    # this file waited 5 min per test whenever no earlier test had set _market_stamps_at (a test-isolation flake, found 2026-11-21)
    import time as _t
    monkeypatch.setattr(TE, "_market_stamps_at", _t.time(), raising=False)


def _run(monkeypatch, row):
    e = _engine()

    async def fn(ids):
        row.id = ids[0]
        assert e._stamp_backfill_schedule(row) is True
        await asyncio.gather(*list(e._stamp_backfill_tasks))
    _, (got,) = asyncio.run(_with_db(monkeypatch, [row])(fn))
    return got


def test_flatbase_fill_gets_pair_market_and_frenzy_stamps(monkeypatch):
    _patch_reads(monkeypatch)
    got = _run(monkeypatch, _fb_row())
    for c in ("entry_rsi", "entry_adx", "entry_gap", "entry_ema_gap_5_8", "entry_dist_from_ema13_pct", "entry_pos_di", "entry_neg_di",
              "entry_gap_5_20_signed_pct", "entry_pair_volume_ratio", "entry_quality_score"):
        assert getattr(got, c) is not None, c
    assert got.entry_btc_rsi == 55.5 and got.entry_btc_adx == 22.0 and got.entry_btc_price == 101_000.0
    assert got.entry_funding_rate == 0.00012 and got.entry_pair_1d_ndi == 31.5
    assert got.entry_frenzy_di_spread is not None and got.entry_frenzy_vol_trend is not None
    assert got.entry_frenzy_run_pct == 23.5                                  # the sleeve's own stamp untouched


def test_never_overwrites_and_never_touches_exit_columns(monkeypatch):
    _patch_reads(monkeypatch)
    got = _run(monkeypatch, _fb_row(entry_rsi=12.34, entry_funding_rate=-0.0005))
    assert got.entry_rsi == 12.34 and got.entry_funding_rate == -0.0005      # COALESCE: a sleeve value always wins
    assert got.entry_atr_pct is None and got.entry_btc_rsi_closed is None   # exit / hold rulers never appear mid-trade
    assert (got.entry_price, got.quantity, got.investment, got.leverage, got.status) == (1.3, 100.0, 100.0, 5, "OPEN")


def test_reads_fail_soft(monkeypatch):
    import services.trading_engine as TE
    _patch_reads(monkeypatch)

    async def boom(*a, **k):
        raise RuntimeError("418")
    monkeypatch.setattr(TE.binance_service, "get_ohlcv", boom)
    monkeypatch.setattr(TE.binance_service, "fetch_funding_rate", boom)
    got = _run(monkeypatch, _fb_row())
    assert got.entry_rsi is None and got.entry_funding_rate is None          # unreadable → NULL
    assert got.entry_btc_rsi == 55.5                                         # the market snapshot still lands


def test_skips_manual_and_replay(monkeypatch):
    e = _engine()
    assert e._stamp_backfill_schedule(_fb_row(id=1, entry_strategy="MANUAL")) is False
    monkeypatch.setenv("SCALPARS_REPLAY", "1")
    assert e._stamp_backfill_schedule(_fb_row(id=1)) is False


def test_never_set_covers_exit_readers():
    import services.trading_engine as TE
    assert {"entry_atr_pct", "entry_btc_rsi_closed", "entry_btc_regime", "entry_br_door", "entry_price"} <= TE.TradingEngine.STAMP_BACKFILL_NEVER
    src = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    assert src.count("self._stamp_backfill_schedule(order)") == 1           # wired once, in open_position after the commit


def test_backfill_block_is_observe_only():
    src = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    k = src.index("    # 🧾 (DECISION_LOG 389) every bot fill records every entry stamp"); k2 = src.index("    async def _rtp_arm(", k)
    allowed = ("STAMP_BACKFILL_NEVER", "getattr(order, 'entry_price', None)", "entry_price, snap", "if ind and entry_price and float(entry_price) > 0",
               "price=float(entry_price)", "'entry_price', 'entry_fee'")
    for ln in src[k:k2].splitlines():
        if ln.strip().startswith("#"):
            continue
        code = re.sub(r"'entry_[a-z0-9_]+'", "''", ln)              # the STAMP_* column-name lists are data, not trading code
        assert not any(x in code for x in ("_record_filter_block", "investment", "leverage", "quantity")), ln
        if re.search(r"\bentry_price\b(?!_)", ln):
            assert any(a in ln for a in allowed), ln
    assert "await self._stamp_backfill_schedule" not in src and "await self._stamp_backfill(" not in src   # never awaited on the open path


def test_obs_fb1_zone_frozen():
    import scout_flatbase_short as S
    assert (S.OBS_PK_RUN_MAX, S.OBS_PK_OFFPK_MIN, S.OBS_PK_SHADOW) == (67.82, -27.21, "TP1_SL5")
    assert S.obs_pk_zone(67.82, -17.99) == "zone"          # BTR (winner)
    assert S.obs_pk_zone(70.44, -27.21) == "out"           # BMT
    assert S.obs_pk_zone(195.79, -34.77) == "out"          # ORDER
    assert S.obs_pk_zone(None, -5) == "unscored" and S.obs_pk_zone(float("nan"), -5) == "unscored"


# ── 🧾🔒 DECISION_LOG 391: the stamp contract ──────────────────────────────────────────────────────────────────────────────────────

def test_every_entry_column_is_classified():
    """a new entry_* column (or a new sleeve's stamp) cannot ship without deciding: universal / sleeve / booking / legacy."""
    import models
    import services.trading_engine as TE
    E = TE.TradingEngine
    cols = [c.name for c in models.Order.__table__.columns if c.name.startswith("entry_")]
    unc = [c for c in cols if E.stamp_class(c) == "unclassified"]
    assert not unc, f"classify these in TradingEngine.STAMP_* (DECISION_LOG 391): {unc}"
    assert set(E.STAMP_UNIVERSAL) <= set(cols) and set(E.STAMP_BEST_EFFORT) <= set(E.STAMP_UNIVERSAL)
    assert not set(E.STAMP_UNIVERSAL) & (set(E.STAMP_SLEEVE_ONLY) | set(E.STAMP_BOOKING) | set(E.STAMP_LEGACY))


# universal columns the open path's Order(...) constructor stamps for EVERY fill (verified 100 % per sleeve on 10-12 → 10-27 exports);
# a new universal column must be added here or produced by the backfill — the test forces that decision
CTOR_ALWAYS = {
    'entry_pattern_c1_match', 'entry_pattern_c2_match', 'entry_pattern_c3_match', 'entry_pattern_c4_match', 'entry_pattern_c5_match',
    'entry_pattern_c6_match', 'entry_pattern_c7_match', 'entry_pattern_c8_match', 'entry_pattern_c9_match', 'entry_pattern_c_any_match',
    'entry_pattern_w1_match', 'entry_pattern_w2_match', 'entry_pattern_w3_match', 'entry_pattern_w4_match', 'entry_pattern_w5_match',
    'entry_pattern_w6_match', 'entry_pattern_w_any_match', 'entry_slippage_pct', 'entry_desired_notional', 'entry_liquidity_cap_notional',
    'entry_bracket_max_leverage', 'entry_bracket_cap_notional', 'entry_mcap_usd', 'entry_cmc_rank', 'entry_vol_mcap_ratio',
    'entry_alt_corr24', 'entry_alt_beta24', 'entry_mkt_up4h_pct', 'entry_mkt_up4h_n', 'entry_btc_off30d_high_pct', 'entry_pair_1h_ema20_200_gap_pct', 'entry_pair_volume_24h_usd',
    'entry_atr_pct', 'entry_btc_regime', 'entry_btc_rsi_closed', 'entry_btc_r72_pct', 'entry_btc_eff72',   # the never-backfilled five
    'entry_mkt_crash', 'entry_mkt_crash_btc_off24_pct', 'entry_mkt_crash_eth_off24_pct', 'entry_mkt_crash_vol_ratio',   # 🌋 (693) splatted: **self._market_crash_stamps()
}
BACKFILL_EXPLICIT = {'entry_funding_rate', 'entry_pair_1d_ndi', 'entry_quality_score', 'entry_pair_age_days', 'entry_pair_alpha', 'entry_btc_price',
                     'entry_btc_4h_ema50_200_gap_pct', 'entry_btc_ema50_100_gap_pct', 'entry_eth_5m_ret1_pct', 'entry_btc_1d_ret_pct'}


def test_universal_columns_have_a_source_on_every_path():
    """each universal column has an explicit source: the post-fill backfill (any sleeve; minus the never-written columns) or the open
    path's constructor for every fill (CTOR_ALWAYS, checked as a whole-word kwarg). The runtime truth is scripts/scout_stamp_coverage.py
    + the [STAMP_COVERAGE] log — this pins that no universal column is left without a decided source."""
    import services.trading_engine as TE
    E = TE.TradingEngine

    class T:
        pass
    bf = (set(TE.pair_entry_stamps({}, "LONG")) | set(TE.market_entry_stamps({}, "LONG", None, False, T()))
          | set(TE.monitor_entry_stamps({}, {}, 0)) | BACKFILL_EXPLICIT) - set(E.STAMP_BACKFILL_NEVER) - {'entry_macro_trend'}
    src = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    k = src.index("    def _stamp_backfill_schedule("); k2 = src.index("    async def _rtp_arm(", k)
    for c in BACKFILL_EXPLICIT:   # the explicit backfill keys are really assigned in the backfill block
        assert re.search(rf"['\"]{c}['\"]\]\s*=|{c}=", src[k:k2]) or c in ("entry_btc_ema50_100_gap_pct", "entry_eth_5m_ret1_pct",
                                                                             "entry_btc_1d_ret_pct"), c
    i = src.index("        order = Order(\n            binance_order_id=binance_order_id,"); j = src.index("        db.add(order)", i)
    mon = set(TE.monitor_entry_stamps({}, {}, 0)) if "**monitor_entry_stamps(" in src[i:j] else set()   # splatted into the constructor
    if "**self._market_crash_stamps()" in src[i:j]:   # 🌋 (693) the crash stamps are splatted too
        from services import market_crash as _MC
        mon |= set(_MC.stamps(None, {}))
    for c in CTOR_ALWAYS:
        assert c in mon or re.search(rf"\b{c}=(?!=)", src[i:j]), f"{c} is not a kwarg of open_position's Order(...)"
    missing = [c for c in E.STAMP_UNIVERSAL if c not in bf and c not in CTOR_ALWAYS]
    assert not missing, f"universal columns with no decided source: {missing}"


def test_stamp_missing_and_by_design(monkeypatch):
    import services.trading_engine as TE
    e = _engine()
    full = {c: 1 for c in TE.TradingEngine.STAMP_UNIVERSAL}
    assert e.stamp_missing("FRENZY_LITE", full) == []
    assert e.stamp_missing("FRENZY_LITE", dict(full, entry_rsi=None)) == ["entry_rsi"]
    monkeypatch.setattr(TE.TradingEngine, "STAMP_NULL_BY_DESIGN", {"entry_rsi": ("FRENZY_",)})
    assert e.stamp_missing("FRENZY_LITE", dict(full, entry_rsi=None)) == []
    assert e.stamp_missing("SPIKE_FADE", dict(full, entry_rsi=None)) == ["entry_rsi"]


def test_coverage_scout_flags_gaps_and_unclassified(tmp_path):
    import pandas as pd
    import services.trading_engine as TE
    import scout_stamp_coverage as S
    U = TE.TradingEngine.STAMP_UNIVERSAL
    rows = []
    for i in range(4):
        r = {c: 1.0 for c in U}
        r.update(opened_at=f"2026-10-27T0{i}:00:00", pair=f"P{i}USDT", direction="SHORT", entry_strategy="FLATBASE_SHORT", status="CLOSED")
        if i:
            r["entry_rsi"] = None                                              # 25 % coverage → alert
        rows.append(r)
    rows.append(dict({c: 1.0 for c in U}, opened_at="2026-10-27T05:00:00", pair="MUSDT", direction="LONG", entry_strategy="MANUAL", entry_rsi=None))
    for i, (st, cf) in enumerate((("SIGNAL_EXPIRED", "STRONG_BUY"), ("SIGNAL_EXPIRED", "STRONG_BUY"), ("OPEN", "RECOVERED"))):
        rows.append(dict(opened_at=f"2026-10-27T06:0{i}:00", pair=f"X{i}USDT", direction="LONG", status=st, confidence=cf))   # no strategy, no stamps
    p = tmp_path / "scalpars_orders_paper_x.csv"
    pd.DataFrame(rows).assign(entry_new_thing=1).to_csv(p, index=False)
    out = "\n".join(S.run(paths=[str(p)], since_ms=int(pd.Timestamp("2026-10-26").value // 1_000_000)))
    assert "🚨 FLATBASE_SHORT: N 4 · 1 column(s) below the bar: rsi 25%" in out
    assert "UNCLASSIFIED entry_* column(s) in the export — the contract does not know them: entry_new_thing" in out
    assert "- MANUAL" not in out and "- 🚨 MANUAL" not in out and "Verdict: 🚨 ALERT" in out   # MANUAL fills never counted
    assert "MOMENTUM" not in out                                                              # expired / adopted rows are not fills
    assert "① Current batch BEFORE the fix" in out and "② Since the fix" in out                # the pre-fix fills are shown, never hidden


# ── 🧾⏪ DECISION_LOG 393: the exact rebuild of older fills ─────────────────────────────────────────────────────────────────────────

def _bars(n, step, t_end, p0=1.0):
    """n bars of `step` whose open ≤ t_end, aligned to the exchange grid (opens at multiples of step); each bar's prices depend only on
    its own open time — the same bar is identical whatever read moment asked for it (as on Binance)."""
    last = (int(t_end) // step) * step
    out = []
    for i in range(n):
        t = last - (n - 1 - i) * step
        k = t // step
        o = 1.0 + 0.05 * ((k * 7919) % 13) / 13.0
        c = o * (1.0 + (0.01 if k % 3 else -0.006))
        out.append([t, o, max(o, c) * 1.002, min(o, c) * 0.998, c, 1000.0])
    return out


def test_exact_rebuild_fills_only_the_three_and_keeps_live_values(monkeypatch):
    import services.trading_engine as TE
    from services.indicators import closed_wilder_ndi, closed_ema_gap_pct
    asked = []

    async def until(pair_id, tf, end_ms, limit=1500):
        asked.append((pair_id, tf, limit))
        return _bars(limit, 86_400_000 if tf == "1d" else 14_400_000, end_ms)

    async def nosleep(*a, **k):
        return None

    async def nomk():
        return None
    monkeypatch.setattr(TE.binance_service, "get_ohlcv_until", until)
    monkeypatch.setattr(TE.binance_service, "load_public_markets", nomk)
    monkeypatch.setattr(TE.binance_service, "public_exchange", type("X", (), {"markets": {"BANK/USDT:USDT": {"info": {"onboardDate": 1_700_000_000_000}}}})())
    monkeypatch.setattr(TE.binance_service, "regime_limited", lambda: False)
    monkeypatch.setattr(TE.asyncio, "sleep", nosleep)
    e = _engine()
    rows = [_fb_row(opened_at=dt.datetime(2026, 10, 26, 21, 0, 10)), _fb_row(pair="AUSDT", entry_strategy="MOMENTUM", entry_pair_1d_ndi=12.5, entry_btc_4h_ema50_200_gap_pct=-1.0,
                                entry_pair_age_days=99.0, opened_at=dt.datetime(2026, 10, 25, 1, 0, 0)),
            _fb_row(pair="MUSDT", entry_strategy="MANUAL", opened_at=dt.datetime(2026, 10, 25, 2, 0, 0))]

    async def fn(ids):
        return await e._stamp_rebuild_exact()
    n, got = asyncio.run(_with_db(monkeypatch, rows)(fn))
    fb, mom, man = got
    fms = int((dt.datetime(2026, 10, 26, 21, 0, 10) - dt.datetime(1970, 1, 1)).total_seconds() * 1000)   # 1 h into the 4h bar, 21 h into the day
    assert n == 1                                                                   # the MOMENTUM row was complete, MANUAL out
    assert fb.entry_pair_1d_ndi is not None and fb.entry_pair_1d_ndi == closed_wilder_ndi(_bars(200, 86_400_000, fms))   # the live arithmetic
    assert fb.entry_btc_4h_ema50_200_gap_pct == closed_ema_gap_pct(_bars(1000, 14_400_000, fms), 50, 200)
    assert fb.entry_pair_age_days == round((fms - 1_700_000_000_000) / 86400000.0, 1)
    assert fb.entry_rsi is None and fb.entry_btc_rsi is None                        # nothing beyond the three exact stamps
    assert (mom.entry_pair_1d_ndi, mom.entry_btc_4h_ema50_200_gap_pct, mom.entry_pair_age_days) == (12.5, -1.0, 99.0)
    assert man.entry_pair_1d_ndi is None and ("MUSDT", "1d", 200) not in asked
    assert ("BANKUSDT", "1d", 200) in asked and ("BTCUSDT", "4h", 1000) in asked     # the live windows: 200 daily · 1,000 4h bars


def test_exact_rebuild_stops_when_rate_limited(monkeypatch):
    import services.trading_engine as TE

    async def until(*a, **k):
        raise AssertionError("no read while limited")

    async def nomk():
        return None
    monkeypatch.setattr(TE.binance_service, "get_ohlcv_until", until)
    monkeypatch.setattr(TE.binance_service, "load_public_markets", nomk)
    monkeypatch.setattr(TE.binance_service, "regime_limited", lambda: True)
    e = _engine()

    async def fn(ids):
        return await e._stamp_rebuild_exact()
    n, (row,) = asyncio.run(_with_db(monkeypatch, [_fb_row()])(fn))
    assert n == 0 and row.entry_pair_1d_ndi is None


def test_exact_rebuild_scope_pinned():
    import services.trading_engine as TE
    assert TE.TradingEngine.STAMP_REBUILD_EXACT == ('entry_pair_1d_ndi', 'entry_btc_4h_ema50_200_gap_pct', 'entry_pair_age_days')
    src = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    assert src.count("self._stamp_rebuild_schedule()") == 1 and "await self._stamp_rebuild_schedule" not in src


def test_exact_rebuild_leaves_ambiguous_reads_null(monkeypatch):
    """a fill in the first hour of a UTC day (live 1d −DI cached ≤ 60 min → it may still hold yesterday's reading) and in the first 30 min of
    a 4h bar (the live gap accepted ≤ 30 min stale): when the two possible readings differ, the stamp stays NULL — never a guess."""
    import services.trading_engine as TE

    async def until(pair_id, tf, end_ms, limit=1500):
        return _bars(limit, 86_400_000 if tf == "1d" else 14_400_000, end_ms)

    async def nosleep(*a, **k):
        return None

    async def nomk():
        return None
    monkeypatch.setattr(TE.binance_service, "get_ohlcv_until", until)
    monkeypatch.setattr(TE.binance_service, "load_public_markets", nomk)
    monkeypatch.setattr(TE.binance_service, "public_exchange", type("X", (), {"markets": {}})())
    monkeypatch.setattr(TE.binance_service, "regime_limited", lambda: False)
    monkeypatch.setattr(TE.asyncio, "sleep", nosleep)
    e = _engine()

    async def fn(ids):
        return await e._stamp_rebuild_exact()
    n, (row,) = asyncio.run(_with_db(monkeypatch, [_fb_row(opened_at=dt.datetime(2026, 10, 26, 0, 10, 0))])(fn))
    assert n == 0 and row.entry_pair_1d_ndi is None and row.entry_btc_4h_ema50_200_gap_pct is None
    assert TE.TradingEngine.stamp_rebuild_age(10 * 86_400_000 + 3_600_000, 0) == 10.0          # 10.04 d now and 10.02 d 30 min earlier → 10.0
    assert TE.TradingEngine.stamp_rebuild_age(int(10.25 * 86_400_000) + 60_000, 0) is None      # crosses the 10.2 / 10.3 rounding edge


# ── 🚨 DECISION_LOG 405: the live missing-data banner (operator 10-28: "this error never again can happen") ───────────────────────────

def _full(**kw):
    import services.trading_engine as TE
    r = {c: 1 for c in TE.TradingEngine.STAMP_UNIVERSAL}
    r.update(kw)
    return r


def test_stamp_gaps_from_rows_required_only_manual_skipped_newest_first():
    import services.trading_engine as TE
    T = TE.TradingEngine
    rows = [_full(id=1, pair="AUSDT", entry_strategy="FLATBASE_SHORT", opened_at=dt.datetime(2026, 10, 28, 10), entry_rsi=None, entry_adx=None),
            _full(id=2, pair="BUSDT", entry_strategy="SPIKE_FADE", opened_at=dt.datetime(2026, 10, 28, 11)),                  # complete
            _full(id=3, pair="CUSDT", entry_strategy="FRENZY_LITE", opened_at=dt.datetime(2026, 10, 28, 12),
                  entry_mcap_usd=None, entry_funding_rate=None),                                                                 # best-effort only
            _full(id=4, pair="DUSDT", entry_strategy="MANUAL", opened_at=dt.datetime(2026, 10, 28, 13), entry_rsi=None),          # own pass
            _full(id=5, pair="EUSDT", entry_strategy=None, opened_at=dt.datetime(2026, 10, 28, 14), entry_btc_price=None),
            _full(id=6, pair="FUSDT", entry_strategy=None, confidence="RECOVERED", opened_at=dt.datetime(2026, 10, 28, 15),
                  entry_rsi=None, entry_adx=None)]                                                                               # adopted
    g = T.stamp_gaps_from_rows(rows)
    assert [x["id"] for x in g] == [5, 1]
    assert g[0]["sleeve"] == "MOMENTUM" and g[0]["missing"] == ["btc_price"] and g[0]["n_missing"] == 1
    assert g[1]["missing"] == ["rsi", "adx"] and g[1]["opened_at"] == "2026-10-28T10:00:00"
    assert T.stamp_gaps_from_rows([]) == [] and T.stamp_gaps_from_rows(None) == []


def test_refresh_stamp_gaps_window_grace_mode_and_status(monkeypatch):
    import models
    import services.trading_engine as TE
    monkeypatch.setattr(TE.TradingEngine, "STAMP_GAP_SINCE", dt.datetime(2020, 1, 1))
    now = dt.datetime.utcnow()
    full = {c: 1.0 for c in TE.TradingEngine.STAMP_UNIVERSAL if c not in ("entry_btc_regime", "entry_pattern_c1_match")}
    full.update(entry_btc_regime="NEUTRAL")
    pats = {c: True for c in TE.TradingEngine.STAMP_UNIVERSAL if c.startswith("entry_pattern_")}

    def row(pair, mins_ago, paper=True, gap=True, status="CLOSED"):
        kw = dict(full, **pats)
        if gap:
            kw.update(entry_rsi=None, entry_adx=None)
        return _fb_row(pair=pair, opened_at=now - dt.timedelta(minutes=mins_ago), is_paper=paper, status=status, **kw)
    rows = [row("GAPUSDT", 60), row("OKUSDT", 60, gap=False), row("FRESHUSDT", 5),                   # inside the grace → not yet
            row("OLDUSDT", 60 * 49), row("LIVEUSDT", 60, paper=False), row("OPENUSDT", 120, status="OPEN"),
            row("EXPUSDT", 60, status="SIGNAL_EXPIRED")]
    e = _engine()
    e.is_paper_mode = True

    async def fn(ids):
        return await e.refresh_stamp_gaps()
    gaps, _ = asyncio.run(_with_db(monkeypatch, rows)(fn))
    assert [g["pair"] for g in gaps] == ["GAPUSDT", "OPENUSDT"]
    assert gaps[0]["missing"] == ["rsi", "adx"] and gaps[0]["sleeve"] == "FLATBASE_SHORT"
    assert e._stamp_gaps == gaps


def test_refresh_stamp_gaps_never_raises_and_keeps_last_list(monkeypatch):
    import services.trading_engine as TE
    e = _engine()
    e.is_paper_mode = True
    e._stamp_gaps = [{"id": 9, "pair": "XUSDT"}]

    class Boom:
        def __call__(self):
            raise RuntimeError("db down")
    monkeypatch.setattr(TE, "AsyncSessionLocal", Boom())
    monkeypatch.setattr(TE.TradingEngine, "STAMP_GAP_SINCE", dt.datetime(2020, 1, 1))
    assert asyncio.run(e.refresh_stamp_gaps()) == [{"id": 9, "pair": "XUSDT"}]
    assert e.schedule_stamp_gap_refresh() is False          # no running loop → refused quietly, never raises


def test_stamp_gap_banner_wired_end_to_end():
    src = open(os.path.join(ROOT, "services", "trading_engine.py")).read()
    assert '"stamp_gaps": list(' in src and '"stamp_gap_count":' in src
    assert "self.__dict__.pop('_stamp_gaps', None)" in src                       # cleared on a paper ⇄ live switch
    m = open(os.path.join(ROOT, "main.py")).read()
    assert "trading_engine.schedule_stamp_gap_refresh()" in m and "STAMP_GAP_SWEEP_TICKS = 300" in m
    h = open(os.path.join(ROOT, "templates", "index.html")).read()
    assert h.count('id="stamp-gap-alert"') == 1 and "getElementById('stamp-gap-alert')" in h
    assert "data.stamp_gaps" in h and "Missing entry data alarm (DECISION_LOG 405)" in h
    assert h.count("lines.push(..._buildConfigLines(") == 2                      # the report line rides BOTH text exports


def test_stamp_gap_exempt_follows_the_cap_config():
    import types
    import services.trading_engine as TE
    T = TE.TradingEngine
    on = types.SimpleNamespace(max_notional_pct_of_pair_volume=0.1, max_notional_hard_ceiling=500000, max_gross_leverage=25.0,
                               leverage_bracket_cap_enabled=True)
    assert T.stamp_gap_exempt(on) == frozenset()
    off = types.SimpleNamespace(max_notional_pct_of_pair_volume=0, max_notional_hard_ceiling=0, max_gross_leverage=0,
                                leverage_bracket_cap_enabled=False)
    assert T.stamp_gap_exempt(off) == {'entry_liquidity_cap_notional', 'entry_desired_notional', 'entry_bracket_max_leverage',
                                       'entry_bracket_cap_notional'}
    gross_only = types.SimpleNamespace(max_notional_pct_of_pair_volume=0, max_notional_hard_ceiling=0, max_gross_leverage=25.0)
    assert T.stamp_gap_exempt(gross_only) == {'entry_liquidity_cap_notional'}
    r = _full(id=1, pair="AUSDT", entry_strategy="SPIKE_FADE", opened_at=dt.datetime(2026, 10, 28), entry_bracket_cap_notional=None)
    assert T.stamp_gaps_from_rows([r], T.stamp_gap_exempt(off)) == []
    assert T.stamp_gaps_from_rows([r], T.stamp_gap_exempt(on))[0]["missing"] == ["bracket_cap_notional"]


def test_refresh_stamp_gaps_since_floor_and_mode_switch_mid_sweep(monkeypatch):
    import services.trading_engine as TE
    now = dt.datetime.utcnow()
    full = {c: 1.0 for c in TE.TradingEngine.STAMP_UNIVERSAL if c not in ("entry_btc_regime",)}
    full.update(entry_btc_regime="NEUTRAL", **{c: True for c in TE.TradingEngine.STAMP_UNIVERSAL if c.startswith("entry_pattern_")})
    full.update(entry_rsi=None)
    rows = [_fb_row(pair="PREUSDT", opened_at=now - dt.timedelta(hours=10), status="CLOSED", **full),     # before the contract floor
            _fb_row(pair="POSTUSDT", opened_at=now - dt.timedelta(hours=2), status="CLOSED", **full)]
    monkeypatch.setattr(TE.TradingEngine, "STAMP_GAP_SINCE", now - dt.timedelta(hours=5))
    e = _engine()
    e.is_paper_mode = True

    async def fn(ids):
        return await e.refresh_stamp_gaps()
    gaps, _ = asyncio.run(_with_db(monkeypatch, rows)(fn))
    assert [g["pair"] for g in gaps] == ["POSTUSDT"]

    e2 = _engine()
    e2.is_paper_mode = True
    real = TE.TradingEngine.stamp_gaps_from_rows.__func__

    def flip(cls, rows, exempt=()):
        e2.is_paper_mode = False            # the operator switched to LIVE while the sweep was reading
        return real(cls, rows, exempt)
    monkeypatch.setattr(TE.TradingEngine, "stamp_gaps_from_rows", classmethod(flip))

    async def fn2(ids):
        return await e2.refresh_stamp_gaps()
    out, _ = asyncio.run(_with_db(monkeypatch, rows)(fn2))
    assert out == [] and '_stamp_gaps' not in e2.__dict__      # the paper list was never written under LIVE


def test_schedule_stamp_gap_refresh_one_in_flight():
    import services.trading_engine as TE
    e = _engine()
    gate = {}

    async def slow(self=None):
        await gate['ev'].wait()
        return []

    async def go():
        gate['ev'] = asyncio.Event()
        e.refresh_stamp_gaps = slow
        assert e.schedule_stamp_gap_refresh() is True
        assert e.schedule_stamp_gap_refresh() is False        # one sweep in flight
        gate['ev'].set()
        await e._stamp_gap_task
        assert e.schedule_stamp_gap_refresh() is True         # done → the next one runs
        await e._stamp_gap_task
    asyncio.run(go())


# ── ✅ DECISION_LOG 446: "known gap, accepted" (operator 11-03, the AAVEUSDT #173 alt_beta24 gap the repair cannot fill) ─────────────

def test_split_acked_gaps_needs_every_missing_column_accepted_for_that_exact_fill():
    import services.trading_engine as TE
    g1 = {"id": 173, "opened_at": "2026-11-03T12:47:01", "missing": ["alt_beta24"]}
    g2 = {"id": 174, "opened_at": "2026-11-03T13:00:00", "missing": ["rsi", "adx"]}
    g3 = {"id": 173, "opened_at": "2026-11-09T09:00:00", "missing": ["alt_beta24"]}            # the same id after a paper reset
    acks = {(173, "2026-11-03T12:47:01"): {"alt_beta24"}, (174, "2026-11-03T13:00:00"): {"rsi"}}
    shown, acc = TE.TradingEngine.split_acked_gaps([g1, g2, g3], acks)
    assert acc == [g1] and shown == [g2, g3]
    assert TE.TradingEngine.split_acked_gaps([], acks) == ([], []) and TE.TradingEngine.split_acked_gaps(None, {}) == ([], [])


def test_accept_hides_the_fill_logs_it_and_a_new_missing_column_brings_it_back(monkeypatch, caplog):
    import models
    import main as M
    import services.trading_engine as TE
    from sqlalchemy import update as sa_update
    from fastapi import HTTPException
    monkeypatch.setattr(TE.TradingEngine, "STAMP_GAP_SINCE", dt.datetime(2020, 1, 1))
    now = dt.datetime.utcnow().replace(microsecond=0)
    full = {c: 1.0 for c in TE.TradingEngine.STAMP_UNIVERSAL if c not in ("entry_btc_regime", "entry_pattern_c1_match")}
    full.update(entry_btc_regime="NEUTRAL", **{c: True for c in TE.TradingEngine.STAMP_UNIVERSAL if c.startswith("entry_pattern_")})
    rows = [_fb_row(pair="AAVEUSDT", status="CLOSED", opened_at=now - dt.timedelta(minutes=90), **dict(full, entry_alt_beta24=None)),
            _fb_row(pair="OTHERUSDT", status="CLOSED", opened_at=now - dt.timedelta(minutes=60), **dict(full, entry_rsi=None))]
    e = _engine()
    e.is_paper_mode = True
    monkeypatch.setattr(M, "trading_engine", e)

    async def fn(ids):
        monkeypatch.setattr(M, "AsyncSessionLocal", TE.AsyncSessionLocal)
        g0 = await e.refresh_stamp_gaps()
        aave = next(g for g in g0 if g["pair"] == "AAVEUSDT")
        try:
            await M.accept_stamp_gap(order_id=99999)                                       # not on the banner → refused
            refused = False
        except HTTPException as x:
            refused = x.status_code == 404
        r = await M.accept_stamp_gap(order_id=aave["id"])
        immediately = [g["pair"] for g in e._stamp_gaps]                                   # gone at once, before the next sweep
        with caplog.at_level("INFO"):
            g1 = await e.refresh_stamp_gaps()
        acc = list(e._stamp_gaps_accepted)
        async with TE.AsyncSessionLocal() as s:                                             # a NEW column goes missing on the accepted fill
            await s.execute(sa_update(models.Order).where(models.Order.id == aave["id"]).values(entry_rsi=None))
            await s.commit()
        g2 = await e.refresh_stamp_gaps()
        return g0, refused, r, immediately, g1, acc, g2
    (g0, refused, r, immediately, g1, acc, g2), _ = asyncio.run(_with_db(monkeypatch, rows)(fn))
    assert sorted(g["pair"] for g in g0) == ["AAVEUSDT", "OTHERUSDT"] and refused
    assert r["ok"] and r["accepted"] == ["alt_beta24"] and immediately == ["OTHERUSDT"]
    assert [g["pair"] for g in g1] == ["OTHERUSDT"] and [g["pair"] for g in acc] == ["AAVEUSDT"]
    assert "known gap ACCEPTED" in caplog.text and "AAVEUSDT" in caplog.text                # the log keeps listing it
    aave2 = next(g for g in g2 if g["pair"] == "AAVEUSDT")                                  # back on the banner with the new column
    assert set(aave2["missing"]) == {"alt_beta24", "rsi"}
    assert e._stamp_gaps_accepted == [] and len(e._stamp_gaps) == 2
    assert '"stamp_gaps_accepted": len(' in open(os.path.join(ROOT, "services", "trading_engine.py")).read()   # the status payload count


def test_accept_is_wired_to_the_banner():
    h = open(os.path.join(ROOT, "templates", "index.html")).read()
    assert "/api/stamp-gaps/accept?order_id=" in h and "'[accept]'" in h and "_sa.replaceChildren(" in h
    assert "_sa.innerHTML" not in h                                                         # pair / sleeve text never parsed as HTML
    m = open(os.path.join(ROOT, "main.py")).read()
    assert '@app.post("/api/stamp-gaps/accept")' in m


def test_accept_twice_merges_into_one_row_with_microsecond_open_times(monkeypatch):
    import json
    import models
    import main as M
    import services.trading_engine as TE
    from sqlalchemy import select
    monkeypatch.setattr(TE.TradingEngine, "STAMP_GAP_SINCE", dt.datetime(2020, 1, 1))
    now = dt.datetime.utcnow().replace(microsecond=654321)
    full = {c: 1.0 for c in TE.TradingEngine.STAMP_UNIVERSAL if c not in ("entry_btc_regime", "entry_pattern_c1_match")}
    full.update(entry_btc_regime="NEUTRAL", **{c: True for c in TE.TradingEngine.STAMP_UNIVERSAL if c.startswith("entry_pattern_")})
    rows = [_fb_row(pair="AAVEUSDT", status="CLOSED", opened_at=now - dt.timedelta(minutes=90), **dict(full, entry_alt_beta24=None))]
    e = _engine()
    e.is_paper_mode = True
    monkeypatch.setattr(M, "trading_engine", e)

    async def fn(ids):
        monkeypatch.setattr(M, "AsyncSessionLocal", TE.AsyncSessionLocal)
        g = (await e.refresh_stamp_gaps())[0]
        await M.accept_stamp_gap(order_id=g["id"])
        e._stamp_gaps = [dict(g, missing=["alt_beta24", "rsi"])]                          # the same fill, a second column missing since
        await M.accept_stamp_gap(order_id=g["id"])
        async with TE.AsyncSessionLocal() as s:
            acks = (await s.execute(select(models.StampGapAck))).scalars().all()
        shown = await e.refresh_stamp_gaps()
        return acks, shown
    (acks, shown), _ = asyncio.run(_with_db(monkeypatch, rows)(fn))
    assert len(acks) == 1 and json.loads(acks[0].columns_json) == ["alt_beta24", "rsi"]
    assert shown == []                                                                       # hidden: both missing columns accepted
