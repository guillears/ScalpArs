"""📉 DECISION_LOG 760 — EXH_DD_BTCRSI declared-override entry block: the pure judge, config / UI / snapshot parity, the engine wiring order,
and the revert scout (first 10 priced blocked signals, frozen once)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from services import exhaustion as X   # noqa: E402
import test_exhaustion_short as TX     # noqa: E402

H = 3_600_000


def _th(**kw):
    return TX._th(**dict(dict(exhaustion_ddrsi_block_enabled=True), **kw))


def _src(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return f.read()


def test_judge_zone_edges_and_fail_open():
    th = _th()
    assert X.ddrsi_block(-20.0, 60.0, "FRENZY", th)[0] == X.B_DDRSI                  # both cuts inclusive
    assert X.ddrsi_block(-35.0, 75.0, "FRENZY", th)[0] == X.B_DDRSI
    assert X.ddrsi_block(-19.9, 70.0, "FRENZY", th)[0] is None                       # drawdown not deep enough
    assert X.ddrsi_block(-30.0, 59.9, "FRENZY", th)[0] is None                       # BTC not bouncing
    assert X.ddrsi_block(-30.0, 70.0, "WIDE", th) == (None, False, "")               # WIDE never blocked
    assert X.ddrsi_block(None, 70.0, "FRENZY", th)[:2] == (None, True)               # unreadable → fail-open, counted
    assert X.ddrsi_block(-30.0, None, "FRENZY", th)[:2] == (None, True)
    assert X.ddrsi_block(-30.0, 70.0, "FRENZY", _th(exhaustion_ddrsi_block_enabled=False)) == (None, False, "")
    assert X.ddrsi_block(-30.0, 70.0, "FRENZY", _th(exhaustion_ddrsi_block_enabled="yes")) == (None, False, "")   # anything but True = off
    assert X.ddrsi_block(-26.0, 66.0, "FRENZY", _th(exhaustion_ddrsi_btc_dd_max_pct=-25.0, exhaustion_ddrsi_btc_rsi_min=65.0))[0] == X.B_DDRSI
    assert X.ddrsi_block(-24.0, 66.0, "FRENZY", _th(exhaustion_ddrsi_btc_dd_max_pct=-25.0))[0] is None


def test_params_ranges_and_config_errors():
    p = X.exhaustion_params(_th(exhaustion_ddrsi_btc_dd_max_pct=5.0, exhaustion_ddrsi_btc_rsi_min=20.0))
    assert p["ddrsi_dd_max"] == -20.0 and p["ddrsi_rsi_min"] == 60.0                 # out of range → the pre-registered value
    errs = X.exhaustion_config_errors(_th(exhaustion_ddrsi_btc_dd_max_pct=5.0, exhaustion_ddrsi_btc_rsi_min=101.0))
    assert any("exhaustion_ddrsi_btc_dd_max_pct" in e for e in errs) and any("exhaustion_ddrsi_btc_rsi_min" in e for e in errs)
    assert any("exhaustion_ddrsi_block_enabled" in e for e in X.exhaustion_config_errors(_th(exhaustion_ddrsi_block_enabled="yes")))
    assert not [e for e in X.exhaustion_config_errors(_th()) if "ddrsi" in e]


def test_config_json_ui_snapshot_parity():
    import config as C
    f = type(C.trading_config.thresholds).model_fields
    assert f["exhaustion_ddrsi_block_enabled"].default is False                       # code default OFF, armed in the JSON
    assert f["exhaustion_ddrsi_btc_dd_max_pct"].default == -20.0 and f["exhaustion_ddrsi_btc_rsi_min"].default == 60.0
    js = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert js["exhaustion_ddrsi_block_enabled"] is True and js["exhaustion_ddrsi_btc_dd_max_pct"] == -20.0 and js["exhaustion_ddrsi_btc_rsi_min"] == 60.0
    html = _src("templates/index.html")
    for i in ("config-exh-ddrsi-enabled", "config-exh-ddrsi-dd-max", "config-exh-ddrsi-rsi-min"):
        assert html.count(f'id="{i}"') == 1
    assert "['config-exh-ddrsi-dd-max', 'exhaustion_ddrsi_btc_dd_max_pct', -20.0]" in html
    assert "exhaustion_ddrsi_block_enabled: document.getElementById('config-exh-ddrsi-enabled')?.checked ?? false" in html
    assert "config.thresholds.exhaustion_ddrsi_block_enabled === true" in html
    import route_b_signals.today_stack as TS
    assert TS.ENTRY_SNAPSHOT["exhaustion_ddrsi_block_enabled"] is True and TS.ENTRY_SNAPSHOT["exhaustion_ddrsi_btc_rsi_min"] == 60.0


def test_engine_judges_after_e2_with_the_cached_reads():
    src = _src("services/trading_engine.py")
    e2 = src.index("_exh_rules.e2_block(f.get('runup3h'), f.get('high_age_h'), universe, th)")
    dr = src.index("_exh_rules.ddrsi_block(_dr_dd, _dr_rsi, universe, th)")
    op = src.index('logger.warning(f"[EXHAUSTION_SHORT] {pair}: {why} · TP {tp:.2f} % / SL {sl:.2f} %')
    assert e2 < dr < op                                                               # judged after E2, before the open
    blk = src[dr - 900:dr + 900]
    assert "await self._dist_btc_dd30()" in blk and "_rh_rsi_fresh(globals().get('_current_btc_rsi_closed_bar_ts')" in blk
    assert "self._exh_count(_exh_rules.B_DDRSI_UNREAD, pair)" in blk and "_exh_rules.ST_BLOCKED, _dr_code" in blk


def test_revert_scout_cohort_verdict_and_hooks():
    import pandas as pd
    import scout_exh_ddrsi_760 as S
    assert (S.DL, S.LINE, S.KEY) == (760, "EXH_DD_BTCRSI", "FIRST10@760")
    assert S.verdict([1.0] * 9)[0] == "COLLECTING"
    assert S.verdict([3, -1, -1, -1, -1, 2, 2, -1, -1, -0.5])[0] == "REVERT ALERT"
    assert S.verdict([3, -1, -1, -1, -1, 2, 2, -1, -1, -1.5])[0] == "KEEP"
    j = pd.DataFrame([dict(exh_block="EXH_DD_BTCRSI", exh_signal_at="2026-12-15T01:00:00", pair="AUSDT"),
                      dict(exh_block="EXH_DD_BTCRSI", exh_signal_at="2026-12-15T01:00:00", pair="AUSDT"),
                      dict(exh_block="EXH_E2", exh_signal_at="2026-12-15T02:00:00", pair="BUSDT"),
                      dict(exh_block="EXH_DD_BTCRSI", exh_signal_at="2026-12-01T02:00:00", pair="OLDUSDT")])
    c = S.cohort(j, S.SO._ms("2026-12-14T00:00:00"))
    assert len(c) == 1 and c[0]["pair"] == "AUSDT"                                    # deduped, its own block code, forward only
    assert "not evaluable" in S.report(j, floor_ms=None).lower()
    assert "import scout_exh_ddrsi_760 as _sdr" in _src("scripts/opportunity_scout.py")
    import observe_registry as R
    assert "scout_exh_ddrsi_760.py" in R.EXIT
    assert "reports/SCOUT_EXH_DDRSI_760.json" in _src(".gitignore")


# ── the REAL engine judge path (BTC reads stubbed: the cached daily drawdown + the closed-bar 5m RSI global) ──────────────────────────

CALLS = []


def _go(dd, rsi, th_kw=None, rsi_fresh=True):
    import pytest
    import services.trading_engine as TE
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(TE, "_current_btc_rsi_closed", rsi, raising=False)
        mp.setattr(TE, "_rh_rsi_fresh", lambda ts, now: rsi_fresh)

        def hook(e):
            async def sh(db):
                return 5000.0

            async def dd30():
                CALLS.append(1)
                return dd
            e._exh_shadow_notional = sh
            e._dist_btc_dd30 = dd30
        return TX._run(mp, k=1, th_kw=dict(dict(exhaustion_ddrsi_block_enabled=True), **(th_kw or {})), oi_rows=[], engine_hook=hook)
    finally:
        mp.undo()


def test_engine_blocks_journals_and_never_orders():
    e, opens, sig, _, _ = _go(-31.0, 66.0)
    assert opens == [] and "EXH_DD_BTCRSI" in e.blocks
    s = sig[0]
    assert s.status == "BLOCKED" and s.block == "EXH_DD_BTCRSI" and "deep drawdown" in s.reason
    assert s.decision_price and s.tp_pct and s.sl_pct and s.shadow_notional_usd == 5000.0 and s.model_slip_pct is not None


def test_engine_passes_outside_the_zone():
    for dd, rsi in ((-31.0, 55.0), (-12.0, 70.0)):
        e, opens, sig, _, _ = _go(dd, rsi)
        assert len(opens) == 1 and not [b for b in e.blocks if b.startswith("EXH_DD_BTCRSI")]


def test_engine_unread_or_stale_fails_open_and_counts():
    e, opens, _, _, _ = _go(None, 66.0)
    assert len(opens) == 1 and "EXH_DD_BTCRSI_UNREAD" in e.blocks
    e, opens, _, _, _ = _go(-31.0, 66.0, rsi_fresh=False)                             # a stale RSI is never used
    assert len(opens) == 1 and "EXH_DD_BTCRSI_UNREAD" in e.blocks


def test_engine_switch_off_never_blocks_nor_reads():
    CALLS.clear()
    e, opens, _, _, _ = _go(-31.0, 66.0, th_kw=dict(exhaustion_ddrsi_block_enabled=False))
    assert len(opens) == 1 and not [b for b in e.blocks if b.startswith("EXH_DD_BTCRSI")]
    assert CALLS == []                                                                  # switch off → the BTC daily read is never awaited
    _go(-31.0, 66.0)
    assert CALLS == [1]


def test_text_report_config_line():
    html = _src("templates/index.html")
    assert "EXH_DD_BTCRSI (DL 760, declared override): ${_bt.exhaustion_ddrsi_block_enabled === true ? 'ON' : 'OFF'}" in html
