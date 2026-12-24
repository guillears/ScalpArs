"""🧱 DECISION_LOG 829 — DISTRIBUTION_SHORT's target stops 5 % above the 24 h low; under 2 % of room there is no trade. Pure rules, the real judge
(study rows) and the real open path in paper. No network."""
import json
import os
from types import SimpleNamespace as NS

import pytest

import tests.test_distribution_short as TD
from services import distribution as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ON = dict(distribution_tp_floor_enabled=True, distribution_tp_floor_margin_pct=5.0, distribution_tp_floor_min_room_pct=2.0)


def _th(**kw):
    return TD._th(**dict(ON, **kw))


def _judge(k=0, **th_kw):
    mp = pytest.MonkeyPatch()
    try:
        return TD._run(mp, k=k, th_kw=th_kw)
    finally:
        mp.undo()


def test_target_table():
    th = _th()
    for px, want in ((1.20, 10.0), (1.12, 6.25), (1.105, (1 - 1.05 / 1.105) * 100)):
        assert D.floor_block(px, 1.0, th)[0] is False
        assert D.floor_tp_pct(10.0, px, 1.0, th) == pytest.approx(want, abs=1e-6)
    for px in (1.06, 1.05, 1.0, 0.9):
        assert D.floor_block(px, 1.0, th)[0] is True
    assert D.floor_tp_pct(4.0, 1.12, 1.0, th) == 4.0                 # a calm coin's own target is nearer than the line
    assert D.floor_tp_pct(10.0, 1.06, 1.0, th) == 2.0                # a fill worse than the signal: never below the minimum room
    assert D.floor_tp_pct(1.5, 1.06, 1.0, th) == 1.5                 # … and never above the trade's own target
    edge = 1.05 / 0.98
    assert D.floor_block(edge, 1.0, th)[0] is False                  # exactly 2 % is enough


def test_off_or_unreadable_floor_is_exit_b():
    for th, fl in ((_th(distribution_tp_floor_enabled=False), 1.0), (TD._th(), 1.0), (_th(), None), (_th(), 0.0), (_th(), float("nan"))):
        assert D.floor_block(1.06, fl, th) == (False, "") and D.floor_tp_pct(10.0, 1.06, fl, th) == 10.0


def test_features_floor_is_the_24h_low_with_the_signal_candle():
    pair, T, raw, k5, pos, m = TD._row(0)
    f = D.features(raw, T, _th())
    last = [r for r in raw if r[0] + TD.M15 <= T][-96:]
    assert len(last) == 96 and f["floor24"] == min(r[3] for r in last)


def test_judge_lowers_skips_or_leaves_the_target():
    e, opens, sig, *_ = _judge()
    base = opens[0]["entry_dist_tp_pct"]
    px = opens[0]["entry_dist_decision_price"]
    fl = opens[0]["entry_dist_floor24"]
    room = lambda m: (1 - fl * (1 + m / 100) / px) * 100
    assert base == D.exit_levels(opens[0]["entry_dist_atr_pct"], TD._th())[0] and fl > 0       # switch off: Exit B
    m_low = next(m for m in [x / 10 for x in range(0, 300)] if 2.0 <= room(m) < base - 0.2)
    e, opens, sig, *_ = _judge(**dict(ON, distribution_tp_floor_margin_pct=m_low))
    assert opens[0]["entry_dist_tp_pct"] == pytest.approx(room(m_low), abs=1e-5) == pytest.approx(sig[0].tp_pct, abs=1e-5)
    assert room(30.0) < 2.0
    e, opens, sig, *_ = _judge(**dict(ON, distribution_tp_floor_margin_pct=30.0))
    assert opens == [] and sig[0].block == "DIST_FLOOR_ROOM" and sig[0].status == "BLOCKED" and e.blocks.count("DIST_FLOOR_ROOM") == 1


def test_fill_recomputes_from_its_own_price(monkeypatch):
    now_ms = int(__import__("time").time() * 1000)
    kw = dict(distribution_short=True, distribution_bar_close_ms=now_ms, entry_dist_atr_pct=1.2, entry_dist_tp_pct=9.9, entry_dist_sl_pct=1.8)
    r, *_ = TD._e2e(monkeypatch, th_extra=ON, entry_dist_floor24=0.88, **kw)
    want = (1 - 0.88 * 1.05 / r.entry_price) * 100
    assert 2 < want < 10 and r.entry_dist_tp_pct == pytest.approx(want, abs=1e-5) and r.entry_dist_floor24 == 0.88
    assert r.resting_tp_price == pytest.approx(0.88 * 1.05, rel=2e-3)                       # the resting limit sits on the line
    import services.trading_engine as TE
    assert (TE._open_orders_cache.get("FBSUSDT") or [])[-1]["entry_dist_tp_pct"] == r.entry_dist_tp_pct
    assert D.row_levels(r, _th())[0] == r.entry_dist_tp_pct


def test_fill_worse_than_the_signal_keeps_the_minimum_room(monkeypatch):
    import services.trading_engine as TE
    now_ms = int(__import__("time").time() * 1000)
    r, *_ = TD._e2e(monkeypatch, th_extra=ON, entry_dist_floor24=0.94, distribution_short=True, distribution_bar_close_ms=now_ms,
                    entry_dist_atr_pct=1.2, entry_dist_tp_pct=6.0, entry_dist_sl_pct=1.8)
    assert (1 - 0.94 * 1.05 / r.entry_price) * 100 < 2.0 and r.entry_dist_tp_pct == 2.0      # the trade is open: 2 %, not the 1.3 % left, not 6
    src = open(TE.__file__, encoding="utf-8").read()
    assert "floor_tp_pct(_dtp0, actual_price, entry_dist_floor24" in src                      # the real fill price, not the signal's


def test_idle_with_the_trail_and_no_refusal_when_off():
    import config as C
    th = _th(distribution_trail_enabled=True)
    assert D.floor_block(1.06, 1.0, th) == (False, "") and D.floor_tp_pct(10.0, 1.12, 1.0, th) == 10.0
    off = NS(**dict(C.trading_config.thresholds.model_dump(), distribution_tp_floor_enabled=False, distribution_tp_cap_pct=2.0))
    assert D.distribution_config_errors(off, 20.0) == []                                      # a switched-off rule never refuses a save


def test_fill_far_from_the_floor_or_switched_off_keeps_exit_b():
    now_ms = int(__import__("time").time() * 1000)
    for th, fl in ((ON, 0.5), ({}, 0.88), (ON, None)):
        mp = pytest.MonkeyPatch()
        try:
            r, *_ = TD._e2e(mp, th_extra=th, entry_dist_floor24=fl, distribution_short=True, distribution_bar_close_ms=now_ms,
                            entry_dist_atr_pct=1.2, entry_dist_tp_pct=10.0, entry_dist_sl_pct=1.8)
        finally:
            mp.undo()
        assert r.entry_dist_tp_pct == 10.0 and r.resting_tp_price == pytest.approx(r.entry_price * 0.9, rel=2e-3)


def test_config_ui_json_registry_and_columns():
    import config as C
    import models
    import scripts.observe_registry as OR
    mf = C.SignalThresholds.model_fields
    cfg = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert mf["distribution_tp_floor_enabled"].default is False and cfg["distribution_tp_floor_enabled"] is True
    assert (cfg["distribution_tp_floor_margin_pct"], cfg["distribution_tp_floor_min_room_pct"]) == (5.0, 2.0)
    th = C.trading_config.thresholds
    assert D.distribution_config_errors(th, 20.0) == []
    bad = NS(**dict(th.model_dump(), distribution_tp_floor_enabled="yes", distribution_tp_floor_margin_pct=99))
    errs = " | ".join(D.distribution_config_errors(bad, 20.0))
    assert "distribution_tp_floor_enabled" in errs and "distribution_tp_floor_margin_pct" in errs
    tight = NS(**dict(th.model_dump(), distribution_tp_cap_pct=3.0, distribution_tp_floor_min_room_pct=4.0))
    assert "must be below distribution_tp_cap_pct" in " ".join(D.distribution_config_errors(tight, 20.0))
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    for i in ("config-dist-floor-enabled", "config-dist-floor-margin", "config-dist-floor-min-room"):
        assert html.count(f'id="{i}"') == 1, i
    assert "config.thresholds.distribution_tp_floor_enabled" in html and "distribution_tp_floor_enabled: document.getElementById('config-dist-floor-enabled')" in html
    assert ", 'distribution_tp_floor_margin_pct', " in html and ", 'distribution_tp_floor_min_room_pct', " in html
    assert "entry_dist_floor24" in models.Order.__table__.columns
    assert "'entry_dist_floor24'" in open(os.path.join(ROOT, "database.py"), encoding="utf-8").read()
    assert all(r[4] == "OK" for r in OR.status(cfg) if "dist" in r[0])
