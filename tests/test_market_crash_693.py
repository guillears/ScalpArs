"""🌋 DL 693 — MARKET_CRASH long guard: the pure rule (services/market_crash.py), the engine gate / stamps / status, the scout, config / UI / export parity."""
import asyncio
import json
import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from services import market_crash as MC  # noqa: E402

H, D = 3_600_000, 86_400_000
NOW = 1_796_400_000_000 // H * H + 60_000          # one minute into an hour


class TH:
    def __init__(self, **kw):
        self.__dict__.update({MC.FIELDS[k]: v for k, v in MC.DEFAULTS.items()})
        self.__dict__.update(kw)


def series(n, step, end, price, ramp=None, wiggle=0.01, panic=0):
    """n closed bars ending at `end`: a ± wiggle zig-zag around `price`; ramp = (k, factor) walks the last k closes linearly down to price × factor;
    panic = the last `panic` bars zig-zag ± 4 % instead (a disorderly tape)."""
    out = []
    for i in range(n):
        t = end - (n - i) * step
        lvl = price
        if ramp and i >= n - ramp[0]:
            lvl = price * (1 - (1 - ramp[1]) * (i - (n - ramp[0]) + 1) / ramp[0])
        w = 0.04 if (panic and i >= n - panic) else wiggle
        c = lvl * (1 + (w if i % 2 else -w))
        out.append([t, c, c * 1.001, c * 0.999, c, 1.0])
    return out


def market(crash=True, bear=True, eth=True, panic=False):
    end_h = NOW // H * H
    end_d = NOW // D * D
    b1h = series(1000, H, end_h, 100.0, ramp=(20, 0.90) if crash else None, panic=(24 if panic else 0))
    e1h = series(60, H, end_h, 50.0, ramp=(20, 0.90) if eth else None)
    d = series(400, D, end_d, 100.0, wiggle=0.002)
    f = 0.7 if bear else 1.3          # the last 120 days lower (bear: daily EMA50 < EMA200) or higher (bull)
    d = [[r[0], r[1] * (f if i >= 280 else 1), r[2] * (f if i >= 280 else 1), r[3], r[4] * (f if i >= 280 else 1), r[5]] for i, r in enumerate(d)]
    return b1h, e1h, d


def test_crash_on_when_all_legs_hold():
    on, rd, why = MC.state(*market(), NOW, TH())
    assert on is True and rd["c_speed"] and rd["c_pressure"] and rd["c_bear"] and rd["c_broad"] and why.startswith("CRASH")


@pytest.mark.parametrize("kw, leg", [(dict(crash=False), "speed"), (dict(bear=False), "bear"), (dict(eth=False), "broad (no panic either)")])
def test_off_when_a_leg_fails(kw, leg):
    on, rd, _ = MC.state(*market(**kw), NOW, TH())
    assert on is False, leg


def test_panic_replaces_eth():
    on, rd, _ = MC.state(*market(eth=False, panic=True), NOW, TH())
    assert rd["c_broad"] is False and rd["c_panic"] is True and on is True


def test_cuts_follow_the_config():
    assert MC.state(*market(), NOW, TH(market_crash_btc_drop_pct=12.0))[0] is False          # an 8 % drop is not ≥ 12 %
    assert MC.state(*market(), NOW, TH(market_crash_eth_drop_pct=12.0, market_crash_panic_mult=50.0))[0] is False


def test_fails_open_on_unreadable_data():
    b, e, d = market()
    assert MC.state(b[-500:], e, d, NOW, TH())[0] is None                                    # too short for the 30-day vol median
    assert MC.state(b, e, d[-100:], NOW, TH())[0] is None                                    # too few days for the EMA200
    g = b[:500] + b[501:]
    assert MC.state(g, e, d, NOW, TH())[0] is None                                           # a missing hour
    assert MC.state(b, e, d, NOW + 10 * H, TH())[0] is None                                  # stale
    assert MC.state(None, None, None, NOW, TH())[0] is None and MC.state([["x"]], e, d, NOW, TH())[0] is None


def test_only_closed_bars_count():
    b, e, d = market(crash=False)
    t_open = NOW // H * H
    b2 = b + [[t_open, 100, 100.1, 80, 80.0, 1.0]]                                           # the forming hour crashes — ignored
    assert MC.state(b2, e, d, NOW, TH())[0] is False


def test_params_and_config_errors():
    assert MC.params(TH())["enabled"] is True and MC.params(TH(market_crash_guard_enabled="yes"))["enabled"] is False
    assert MC.params(TH(market_crash_btc_drop_pct="bad"))["drop"] == 5.0
    assert MC.config_errors(TH()) == [] and any("drop" in x for x in MC.config_errors(TH(market_crash_btc_drop_pct=0.1)))
    assert MC.stamps(None, {}) == dict(entry_mkt_crash=None, entry_mkt_crash_btc_off24_pct=None, entry_mkt_crash_eth_off24_pct=None, entry_mkt_crash_vol_ratio=None)
    assert MC.stamps(True, dict(btc_off24_pct=-8.0, eth_off24_pct=-7.0, vol_ratio=1.2))["entry_mkt_crash"] == 1.0


@pytest.fixture(autouse=True)
def _guard_on(monkeypatch):
    """the suite's conftest switches the guard OFF for every other test; here it runs ON (as trading_config.json ships it)."""
    import config
    monkeypatch.setattr(config.trading_config.thresholds, "market_crash_guard_enabled", True, raising=False)


def _engine():
    import services.trading_engine as TE
    e = TE.TradingEngine.__new__(TE.TradingEngine)
    e.__dict__["_filter_block_counts"] = {}
    return TE, e


def test_engine_gate_blocks_only_the_long_sleeves(monkeypatch):
    TE, e = _engine()
    calls = []

    async def fake(self=None):
        calls.append(1)
        return True, {"btc_off24_pct": -8.0}, "CRASH — test"
    monkeypatch.setattr(TE.TradingEngine, "_market_crash_refresh", lambda self: fake())
    run = lambda s: asyncio.get_event_loop().run_until_complete(e._market_crash_gate(s, "XUSDT")) if False else asyncio.run(e._market_crash_gate(s, "XUSDT"))
    assert run("FRENZY_WILLY_HT") == "CRASH — test" and run("FRENZY_WILLY") and run("ENCORE_LONG")
    assert run("EXHAUSTION_SHORT") is None and run("FLATBASE_SHORT") is None


def test_engine_gate_fails_open_and_counts(monkeypatch):
    TE, e = _engine()
    seen = []
    monkeypatch.setattr(TE.TradingEngine, "_record_filter_block", lambda self, n, d: seen.append(n))

    async def none_():
        return None, {}, "unreadable (test)"
    monkeypatch.setattr(TE.TradingEngine, "_market_crash_refresh", lambda self: none_())
    assert asyncio.run(e._market_crash_gate("FRENZY_WILLY_HT", "XUSDT")) is None and seen == [MC.B_UNREAD]


def test_engine_gate_switch_off(monkeypatch):
    TE, e = _engine()
    import config
    monkeypatch.setattr(config.trading_config.thresholds, "market_crash_guard_enabled", False, raising=False)

    async def boom():
        raise AssertionError("must not read when off")
    monkeypatch.setattr(TE.TradingEngine, "_market_crash_refresh", lambda self: boom())
    assert asyncio.run(e._market_crash_gate("FRENZY_WILLY_HT", "XUSDT")) is None


def test_stamps_from_the_published_state(monkeypatch):
    TE, e = _engine()
    import time
    monkeypatch.setitem(TE.__dict__, "_market_crash_state", dict(on=True, readings=dict(btc_off24_pct=-9.0, eth_off24_pct=-8.0, vol_ratio=2.5), at=int(time.time() * 1000)))
    assert e._market_crash_stamps() == dict(entry_mkt_crash=1.0, entry_mkt_crash_btc_off24_pct=-9.0, entry_mkt_crash_eth_off24_pct=-8.0, entry_mkt_crash_vol_ratio=2.5)
    monkeypatch.setitem(TE.__dict__, "_market_crash_state", dict(on=True, readings={}, at=int(time.time() * 1000) - 3 * H))
    assert e._market_crash_stamps()["entry_mkt_crash"] is None                               # stale → unread


def test_engine_wiring_in_source():
    src = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    assert "_mcw = await self._market_crash_gate(_es, pair) if _wl else None" in src                      # WILLY / HT path, judged after the armed lines
    assert src.index("_wfl = watch_frenzy_blocks(th, _es, **_wf_kw)") < src.index("_mcw = await self._market_crash_gate(_es, pair) if _wl else None")
    assert '_mcw = await self._market_crash_gate("ENCORE_LONG", pair)' in src and '"ENC_" + _mkt_crash.B_CRASH' in src
    assert "**self._market_crash_stamps()," in src and '"market_crash": (dict(' in src
    import services.trading_engine as TE
    for c in ("entry_mkt_crash", "entry_mkt_crash_btc_off24_pct", "entry_mkt_crash_eth_off24_pct", "entry_mkt_crash_vol_ratio"):
        assert TE.TradingEngine.stamp_class(c) == "universal" and c in TE.TradingEngine.STAMP_SINCE
    import models
    assert {"entry_mkt_crash", "entry_mkt_crash_vol_ratio"} <= set(models.Order.__table__.columns.keys())
    assert "'entry_mkt_crash', 'entry_mkt_crash_btc_off24_pct'" in open(os.path.join(ROOT, "database.py"), encoding="utf-8").read()


def test_scout_windows_and_verdict():
    import scout_market_crash_693 as S
    assert S.windows([0, H, 8 * H, 9 * H, 30 * H]) == [0, 0, 1, 1, 2]
    assert S.verdict([1.0] * 3)[0] == "COLLECTING"
    assert S.verdict([5, 5, 5, 5, 5, -1, -1, -1])[0] == "REVIEW"
    assert S.verdict([5, 5, 5, -1, -1, -1, -1, -1])[0] == "KEEP"                              # Σ > 0 but not > half positive
    assert S.verdict([-5, 1, 1, 1, 1, 1, -9, -1])[0] == "KEEP"                                # Σ < 0
    import scout_blocked_filters as SB
    assert all("MARKET_CRASH" not in v for v in SB.LINES.values())                           # (693 review) never a per-trade gate line
    assert 'B0 = B0[~_has_line(B0.lines, "MARKET_CRASH")]' in open(SB.__file__, encoding="utf-8").read()


def test_config_ui_export_parity():
    import config
    t = config.SignalThresholds()
    js = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    for k, d in MC.DEFAULTS.items():
        f = MC.FIELDS[k]
        assert getattr(t, f) == (True if k == "enabled" else float(d)) and js[f] == getattr(t, f)
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    for i in ("config-mc-enabled", "config-mc-drop", "config-mc-hours", "config-mc-ema", "config-mc-panic", "config-mc-eth", "market-crash-alert"):
        assert html.count(f'id="{i}"') == 1, i
    assert "market_crash_guard_enabled: document.getElementById('config-mc-enabled')?.checked ?? true" in html
    assert "config.thresholds.market_crash_guard_enabled !== false" in html and html.count("🌋 MARKET_CRASH long guard (DECISION_LOG 693") == 1
    main = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert "_cfg_errs.extend(_mc_cfg_errors(new_config.thresholds))" in main


def test_refresh_backs_off_after_a_failed_read(monkeypatch):
    """(693 review) Binance down + no cache: one real read, then ≥ 60 s without retrying (no 8 s wait on every decision / scan)."""
    TE, e = _engine()
    calls = []

    async def ohlcv(*a, **k):
        calls.append(a)
        return []
    monkeypatch.setattr(TE.binance_service, "get_ohlcv", ohlcv)
    monkeypatch.setattr(TE, "_bs_ban_active", lambda: False)
    on1, _, why1 = asyncio.run(e._market_crash_refresh())
    n1 = len(calls)
    on2, _, why2 = asyncio.run(e._market_crash_refresh())
    assert on1 is None and on2 is None and n1 == 3 and len(calls) == n1 and "unreadable" in why2
    e._mkt_crash_fail_ms -= 61_000
    asyncio.run(e._market_crash_refresh())
    assert len(calls) == 2 * n1                                                               # retried after a minute


@pytest.mark.parametrize("state, opens", [(True, False), (False, True), (None, True)])
def test_encore_end_to_end(monkeypatch, state, opens):
    """ENCORE's real +10 % setup: crash ON → BLOCKED ENC_MARKET_CRASH, no order · OFF → opens · unreadable → opens (fail-open, counted)."""
    import test_encore_long_677 as H
    import services.trading_engine as TE

    async def fake(self):
        return state, {}, ("CRASH — test" if state else "no crash" if state is False else "unreadable (test)")
    monkeypatch.setattr(TE.TradingEngine, "_market_crash_refresh", fake)
    e, rows, od, calls, blocks = H.run_pass(monkeypatch, [], H.Net(H.path), H.T0, orders=[H.ht(H.T0 - 75 * H.MIN, H.TOUCH)], passes=1)
    if opens:
        assert len(calls) == 1 and rows[0].status == "OPENED"
        assert blocks == ([MC.B_UNREAD] if state is None else [])
    else:
        assert calls == [] and rows[0].status == "BLOCKED" and rows[0].block == "ENC_MARKET_CRASH" and blocks == ["ENC_MARKET_CRASH"]


def test_scout_encore_counts_dedup_and_floor(tmp_path):
    import scout_market_crash_693 as S
    rows = "e,gate,enc_block,pair,t\nENCORE,ENC_MARKET_CRASH,ENC_MARKET_CRASH,AUSDT,2026-12-10T01:00:05\nENCORE,ENC_MARKET_CRASH,ENC_MARKET_CRASH,BUSDT,2026-12-09T01:00:00\n"
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text(rows); b.write_text(rows)                                                   # two overlapping exports
    assert S.encore_counts([str(a), str(b)]) == 2
    assert S.encore_counts([str(a), str(b)], since_ms=int(__import__("pandas").Timestamp("2026-12-10").value // 10**6)) == 1
