"""🫂 DECISION_LOG 694 — EXH_CROWDED_SHORTS: no EXHAUSTION_SHORT entry while BTC's last settled funding < the cut (declared override).

Pure rule (services/exhaustion.crowded_block), the REAL engine judge path (tests/test_exhaustion_short._run) with the BTC funding read stubbed,
the settled-funding reader, config / JSON / UI / export (D11), the scout (windows / verdict / hooks), registry and gitignore."""
import asyncio
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from services import exhaustion as X  # noqa: E402
from tests import test_exhaustion_short as TX  # noqa: E402

H = 3_600_000


def _th(**kw):
    return TX._th(**dict(dict(exhaustion_crowded_shorts_block_enabled=True), **kw))


def test_rule_blocks_below_the_cut_only():
    th = _th()
    assert X.crowded_block(-0.00001, th)[0] == X.B_CROWDED
    assert X.crowded_block(0.0, th) == (None, False, "") and X.crowded_block(0.0001, th) == (None, False, "")
    assert X.crowded_block(0.00005, _th(exhaustion_crowded_shorts_btc_funding_max=0.0001))[0] == X.B_CROWDED   # the cut is configurable
    assert X.crowded_block(None, th) == (None, True, X.crowded_block(None, th)[2]) and "fail-open" in X.crowded_block(None, th)[2]
    assert X.crowded_block(-0.001, _th(exhaustion_crowded_shorts_block_enabled=False)) == (None, False, "")
    assert X.crowded_block(float("nan"), th)[1] is True


def test_bad_cut_falls_back_and_save_refuses():
    assert X.exhaustion_params(_th(exhaustion_crowded_shorts_btc_funding_max=0.5))["crowded_max"] == 0.0       # out of range → the default
    errs = X.exhaustion_config_errors(_th(exhaustion_crowded_shorts_btc_funding_max=0.5))
    assert any("exhaustion_crowded_shorts_btc_funding_max" in e for e in errs)
    assert any("exhaustion_crowded_shorts_block_enabled" in e for e in X.exhaustion_config_errors(_th(exhaustion_crowded_shorts_block_enabled="yes")))


def _go(btc_funding, th_kw=None):
    import services.trading_engine as TE
    mp = pytest.MonkeyPatch()
    try:
        async def fs(self):
            return btc_funding
        mp.setattr(TE.TradingEngine, "_btc_settled_funding", fs)

        def hook(e):
            async def sh(db):
                return 5000.0
            e._exh_shadow_notional = sh
        return TX._run(mp, k=1, th_kw=dict(dict(exhaustion_crowded_shorts_block_enabled=True), **(th_kw or {})), oi_rows=[], engine_hook=hook)
    finally:
        mp.undo()


def test_engine_blocks_journals_and_never_orders():
    e, opens, sig, _, _ = _go(-0.00003)
    assert opens == [] and "EXH_CROWDED_SHORTS" in e.blocks
    s = sig[0]
    assert s.status == "BLOCKED" and s.block == "EXH_CROWDED_SHORTS" and "crowded short" in s.reason
    assert s.decision_price and s.tp_pct and s.sl_pct and s.shadow_notional_usd == 5000.0      # what the revert scout prices with


def test_engine_passes_and_stamps_when_not_crowded():
    e, opens, sig, _, _ = _go(0.00012)
    assert len(opens) == 1 and sig[0].status == "OPENED" and opens[0]["entry_exh_btc_funding"] == 0.00012
    assert not [b for b in e.blocks if b.startswith("EXH_CROWDED")]


def test_engine_unread_fails_open_and_counts():
    e, opens, sig, _, _ = _go(None)
    assert len(opens) == 1 and "EXH_CROWDED_SHORTS_UNREAD" in e.blocks and opens[0]["entry_exh_btc_funding"] is None


def test_engine_switch_off_never_reads():
    import services.trading_engine as TE
    mp = pytest.MonkeyPatch()
    try:
        async def boom(self):
            raise AssertionError("must not read when off")
        mp.setattr(TE.TradingEngine, "_btc_settled_funding", boom)
        e, opens, sig, _, _ = TX._run(mp, k=1, th_kw=dict(exhaustion_crowded_shorts_block_enabled=False), oi_rows=[])
        assert len(opens) == 1 and opens[0]["entry_exh_btc_funding"] is None
    finally:
        mp.undo()


def test_settled_funding_reader_cache_and_fallback(monkeypatch):
    import services.trading_engine as TE
    e = TE.TradingEngine.__new__(TE.TradingEngine)
    now = int(TE._leash_time.time() * 1000)
    calls = []

    async def hist(pair, a, b):
        calls.append(pair)
        return [(now - 9 * H, 0.0002, None), (now - H, -0.00004, None)]
    monkeypatch.setattr(TE.binance_service, "fetch_funding_history", hist)
    assert asyncio.run(e._btc_settled_funding_read()) == -0.00004 and calls == ["BTCUSDT"]
    assert asyncio.run(e._btc_settled_funding_read()) == -0.00004 and len(calls) == 1          # cached

    async def none(pair, a, b):
        return None
    monkeypatch.setattr(TE.binance_service, "fetch_funding_history", none)
    e._btc_fs_cache = (now - 11 * 60_000, -0.00004, now - H)                                  # cache expired, settlement 1 h old → reused
    assert asyncio.run(e._btc_settled_funding_read()) == -0.00004
    e._btc_fs_cache = (now - 11 * 60_000, -0.00004, now - 10 * H)                             # settlement > 9 h old → unread
    assert asyncio.run(e._btc_settled_funding_read()) is None


def test_config_json_ui_export_wiring():
    import config
    t = config.SignalThresholds()
    assert t.exhaustion_crowded_shorts_block_enabled is False and t.exhaustion_crowded_shorts_btc_funding_max == 0.0   # code default OFF
    js = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert js["exhaustion_crowded_shorts_block_enabled"] is True and js["exhaustion_crowded_shorts_btc_funding_max"] == 0.0
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    for i in ("config-exh-crowded-enabled", "config-exh-crowded-max"):
        assert html.count(f'id="{i}"') == 1, i
    assert "['config-exh-crowded-max', 'exhaustion_crowded_shorts_btc_funding_max', 0.0]" in html
    assert "exhaustion_crowded_shorts_block_enabled: document.getElementById('config-exh-crowded-enabled')?.checked ?? false" in html
    assert "config.thresholds.exhaustion_crowded_shorts_block_enabled === true" in html and html.count("🫂 EXH_CROWDED_SHORTS (DL 694") == 1
    import models
    assert "entry_exh_btc_funding" in models.Order.__table__.columns.keys()
    assert "entry_exh_btc_funding" in open(os.path.join(ROOT, "database.py"), encoding="utf-8").read()


def test_scout_windows_verdict_and_hooks():
    import scout_exh_crowded_694 as S
    assert S.windows([0, H, 8 * H, 9 * H, 30 * H]) == [0, 0, 1, 1, 2]
    assert S.verdict([1.0] * 3)[0] == "COLLECTING"
    assert S.verdict([5, 5, 5, 5, 5, -1, -1, -1])[0] == "REVIEW" and S.verdict([5, 5, 5, -1, -1, -1, -1, -1])[0] == "KEEP"
    assert S.verdict([-5, 1, 1, 1, 1, 1, -9, -1])[0] == "KEEP"
    import pandas as pd
    j = pd.DataFrame([dict(exh_block="EXH_CROWDED_SHORTS", exh_signal_at="2026-12-10T01:00:00", pair="AUSDT", exh_universe="WIDE"),
                      dict(exh_block="EXH_CROWDED_SHORTS", exh_signal_at="2026-12-10T01:00:00", pair="AUSDT", exh_universe="WIDE"),
                      dict(exh_block="EXH_BEAR80", exh_signal_at="2026-12-10T02:00:00", pair="BUSDT")])
    c = S.cohort(j, 0)
    assert len(c) == 1 and c[0]["pair"] == "AUSDT"                                           # every universe, deduped, its own line only
    assert "not evaluable" in S.report(j, floor_ms=None).lower()
    src = open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "import scout_exh_crowded_694 as _sxc" in src
    import observe_registry as R
    assert "scout_exh_crowded_694.py" in R.EXIT
    assert "reports/SCOUT_EXH_CROWDED_694.json" in open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read()
