"""🔥 DECISION_LOG 835 — DIST_HOT_SMALL: no DISTRIBUTION short when 1h RSI ≥ 95 and the red candle fell less than 3 %. Pure rule, the REAL judge
(study rows), config / JSON / UI, today's-stack read, the alert scout. No network."""
import json
import os
import sys
from types import SimpleNamespace as NS

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), ROOT]
import tests.test_distribution_short as TD    # noqa: E402
from services import distribution as D        # noqa: E402
import scout_dist_hot_small_835 as S          # noqa: E402
import today_stack_723 as TS                  # noqa: E402

ON = NS(distribution_hot_small_block_enabled=True)


def test_rule_table():
    for rsi, bar, want in ((95.0, -2.99, True), (99.0, -0.1, True), (94.99, -1.0, False), (95.0, -3.0, False), (98.0, -7.0, False)):
        assert D.hot_small_block(rsi, bar, ON)[0] is want, (rsi, bar)
    assert "95.00 ≥ 95" in D.hot_small_block(95.0, -2.5, ON)[1] and "2.50 % (< 3 %)" in D.hot_small_block(95.0, -2.5, ON)[1]
    for th in (NS(), NS(distribution_hot_small_block_enabled=False), NS(distribution_hot_small_block_enabled="yes")):
        assert D.hot_small_block(99.0, -1.0, th) == (False, "")
    for rsi, bar in ((None, -1.0), (99.0, None), (float("nan"), -1.0), ("x", object())):
        assert D.hot_small_block(rsi, bar, ON) == (False, "")            # unreadable never blocks
    for i in range(1, 400):                                                # a computed −3 % candle (float noise) always trades
        o = i / 1000
        assert D.hot_small_block(99.0, (o * 0.97 / o - 1) * 100, ON)[0] is False and D.hot_small_block(99.0, (round(o * 0.97, 8) / o - 1) * 100, ON)[0] is False
    own = NS(distribution_hot_small_block_enabled=True, distribution_hot_small_rsi1h_min=80.0, distribution_hot_small_red_pct=-5.0)
    assert D.hot_small_block(81.0, -4.0, own)[0] is True


def _judge(**th_kw):
    mp = pytest.MonkeyPatch()
    try:
        return TD._run(mp, k=0, th_kw=th_kw)
    finally:
        mp.undo()


def test_engine_blocks_counts_and_journals_with_levels(monkeypatch):
    e, opens, sig, *_ = _judge()
    rsi, bar = opens[0]["entry_dist_rsi1h"], opens[0]["entry_dist_bar_ret_pct"]        # switch absent → trades
    real = D.features
    monkeypatch.setattr(D, "features", lambda *a, **k: dict(real(*a, **k), rsi1h=96.0, bar_ret_pct=-2.0))
    e, opens, sig, *_ = _judge(distribution_hot_small_block_enabled=True)
    assert opens == [] and sig[0].status == "BLOCKED" and sig[0].block == "DIST_HOT_SMALL" and e.blocks.count("DIST_HOT_SMALL") == 1
    assert sig[0].tp_pct and sig[0].sl_pct and sig[0].decision_price and sig[0].rsi1h == 96.0
    fl = dict(distribution_tp_floor_enabled=True, distribution_tp_floor_margin_pct=0.0, distribution_tp_floor_min_room_pct=0.5)
    e, opens, base, *_ = _judge(**fl)
    e, opens, sig, *_ = _judge(distribution_hot_small_block_enabled=True, **fl)
    assert opens == [] and sig[0].tp_pct == base[0].tp_pct and sig[0].funding_rate == base[0].funding_rate == 0.0001   # the target it would have run
    e, opens, sig, *_ = _judge(distribution_hot_small_block_enabled=True, distribution_rsi1h_min=99.0)
    assert sig[0].block == "DIST_RSI1H"                                    # judged after the other rules
    e, opens, sig, *_ = _judge(distribution_hot_small_block_enabled=False)
    assert len(opens) == 1
    monkeypatch.setattr(D, "features", lambda *a, **k: dict(real(*a, **k), rsi1h=96.0, bar_ret_pct=-3.5))
    e, opens, sig, *_ = _judge(distribution_hot_small_block_enabled=True)
    assert len(opens) == 1 and "DIST_HOT_SMALL" not in e.blocks
    assert rsi is not None and bar < 0


def test_config_json_ui_wiring():
    import config as C
    import scripts.observe_registry as OR
    from services import sleeve_status as SS
    mf = C.SignalThresholds.model_fields
    t = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert mf["distribution_hot_small_block_enabled"].default is False and t["distribution_hot_small_block_enabled"] is True
    assert (t["distribution_hot_small_rsi1h_min"], t["distribution_hot_small_red_pct"]) == (95.0, -3.0)
    th = C.trading_config.thresholds
    assert D.distribution_config_errors(th, 20.0) == []
    bad = NS(**dict(th.model_dump(), distribution_hot_small_block_enabled="yes", distribution_hot_small_rsi1h_min=40, distribution_hot_small_red_pct=3))
    errs = " | ".join(D.distribution_config_errors(bad, 20.0))
    assert all(k in errs for k in ("distribution_hot_small_block_enabled", "distribution_hot_small_rsi1h_min", "distribution_hot_small_red_pct"))
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    for i in ("config-dist-hot-small-enabled", "config-dist-hot-small-rsi", "config-dist-hot-small-red"):
        assert html.count(f'id="{i}"') == 1, i
    assert html.count("'config-dist-hot-small-enabled'") == 2                       # load + save
    assert ", 'distribution_hot_small_rsi1h_min', 95.0]" in html and ", 'distribution_hot_small_red_pct', -3.0]" in html
    assert "hot coin + small red candle (DL 835)" in html and "DIST_HOT_SMALL" in SS.DIST_REASON
    assert all(r[4] == "OK" for r in OR.status(t) if "dist" in r[0])
    assert "scout_dist_hot_small_835" in open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    ig = open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read()
    assert "reports/SCOUT_DIST_HOT_SMALL_835.json" in ig and "reports/.dist_hot_small_cache.json" in ig


def test_today_stack_applies_it_and_the_loaders_carry_the_candle(tmp_path):
    import scout_dist_thin_crash_724 as T7
    import scout_distribution_586 as DS
    assert "entry_dist_bar_ret_pct" in DS.COLS and "entry_dist_bar_ret_pct" in T7.COLS
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(dict(thresholds=dict(distribution_rsi1h_min=74.07, distribution_hot_small_block_enabled=True))))
    a = pd.DataFrame(dict(o=pd.to_datetime(["2026-12-25"] * 3), pair=["A", "B", "C"], entry_funding_rate=[0.0] * 3, entry_dist_rsi1h=[96.0] * 3,
                          entry_dist_bar_ret_pct=[-2.0, -5.0, None], net=[1.0] * 3))
    k, blocked, _ = TS.dist_today_stack(a, [], str(cfg))
    assert list(k.pair) == ["B", "C"] and [(p, c) for p, _, c in blocked] == [("A", "DIST_HOT_SMALL")]


def _journal(n, pair=lambda i: f"C{i}USDT"):
    return pd.DataFrame([dict(e="DISTRIBUTION", pair=pair(i), dist_signal_at=f"2026-12-{26 + i // 4} {i % 4:02d}:00:00", dist_status="BLOCKED",
                              dist_block="DIST_HOT_SMALL", dist_decision_price=1.0, dist_tp_pct=7.0, dist_sl_pct=3.0, dist_atr_pct=2.0,
                              dist_q5_usd=1e6, dist_rsi1h=96.0) for i in range(n)])


def test_scout_gate_freezes_once_and_prices_the_rows_own_levels(tmp_path):
    seen = []

    def pr(net):
        def f(pair, t_ms, px, tp, sl, slip, cache, now_ms):
            seen.append((tp, sl)); return (net, "TP")
        return f
    fr = pd.DataFrame(dict(notional_value=[1000.0]))
    kw = dict(frame=fr, floor_ms=0, state_path=str(tmp_path / "s.json"), cache_path=None)
    txt = S.report(journal=_journal(4), pricer=pr(2.0), **kw)
    assert "COLLECTING" in txt and "4/5" in txt and seen[0] == (7.0, 3.0) and not os.path.exists(tmp_path / "s.json")
    txt = S.report(journal=_journal(5), pricer=pr(2.0), **kw)
    assert "FROZEN" in txt and "REVERT" in txt and "Σ +10.00 %" in txt
    txt = S.report(journal=_journal(7), pricer=pr(-2.0), **kw)
    assert "FROZEN" in txt and "REVERT" in txt and "N 7" in txt                    # the verdict never moves, the running total does
    assert S.gate([("d", -1.0)] * 5)[0] == "KEEP" and S.gate([("d", 0.0)] * 5)[0] == "KEEP"
    same = S.report(journal=_journal(4, pair=lambda i: "SAMEUSDT"), pricer=pr(1.0), **dict(kw, state_path=None))
    assert "1/5" in same                                                           # one per coin per hold
    old = _journal(5, pair=lambda i: "SAMEUSDT").assign(dist_signal_at=[f"2026-12-{d} 00:00:00" for d in (30, 20, 28, 26, 24)])
    assert "FROZEN" not in S.report(journal=old, pricer=pr(1.0), **dict(kw, state_path=None)) and len(S.CF.one_per_coin(old, block=S.BLOCK)) == 5   # any row order
    assert "NOT EVALUABLE" in S.report(journal=_journal(1), frame=fr, floor_ms=None, state_path=None)
