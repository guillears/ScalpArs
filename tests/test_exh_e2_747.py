"""🕯 DECISION_LOG 747 — EXH_E2: no FRENZY-universe EXHAUSTION_SHORT entry after a small 3 h run-up (≤ 5 %) under a 24 h high older than 1 h
(declared override).

Pure features (services/exhaustion.e2_features, hand-built 5m rows + a numpy re-derivation of the research definition), the pure block
(zone / rest / unread / WIDE never / switch off), the REAL engine judge path (tests/test_exhaustion_short._run) with the features stubbed,
config / JSON / UI / export (D11), the stamp classes (D13), the revert scout (cohort / verdict / freeze / hooks), registry and gitignore."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from services import exhaustion as X  # noqa: E402
from tests import test_exhaustion_short as TX  # noqa: E402

H, B = 3_600_000, 300_000
T0 = 1_765_000_000_000 // B * B                     # a 5m-aligned signal close


def _th(**kw):
    return TX._th(**dict(dict(exhaustion_e2_block_enabled=True), **kw))


def _rows(T=T0, n=300, base=100.0, hi_at=None, hi=None, drop=()):
    """n 5m rows ending at T (the last bar opens T − 5 min): flat at `base` (o = c = base, h = base × 1.001), one high `hi` at bar open
    hi_at; bars whose open is in `drop` are missing. [open, o, h, l, c, v, close ms, qv] like the engine's raw klines."""
    out = []
    for i in range(n):
        t0 = T - (n - i) * B
        if t0 in drop:
            continue
        h = hi if (hi_at is not None and t0 == hi_at) else base * 1.001
        out.append([t0, base, h, base * 0.999, base, 1.0, t0 + B - 1, 1000.0])
    return out


def _np_ref(rows, T):
    """the research definition (scripts/EXH_LOWRUNUP_THEORY feats_from) on the same 5m bars: bars open in [T − 24 h, T)."""
    r = [x for x in rows if T - 24 * H <= x[0] < T]
    t = np.array([x[0] for x in r]); o = np.array([x[1] for x in r]); h = np.array([x[2] for x in r]); c = np.array([x[4] for x in r])
    m3 = t >= T - 3 * H
    i = int(np.argmax(h))
    return (c[-1] / o[m3][0] - 1) * 100, (T - t[i]) / H


# ── ① the pure features ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_features_runup_and_high_age_match_the_research_definition():
    rows = _rows(hi_at=T0 - 5 * H, hi=130.0)
    # a 3 h run-up: the first bar opening at T − 3 h opens at 100, the last close is 104
    i3 = next(i for i, r in enumerate(rows) if r[0] == T0 - 3 * H)
    rows[-1][4] = 104.0
    rows[-1][2] = 104.1
    ru, age = X.e2_features(rows, T0)
    assert ru == pytest.approx(4.0) and age == pytest.approx(5.0)
    assert (ru, age) == pytest.approx(_np_ref(rows, T0))
    rows[i3][1] = 80.0                                                         # the 3 h anchor is the OPEN of the first bar ≥ T − 3 h
    assert X.e2_features(rows, T0)[0] == pytest.approx((104 / 80 - 1) * 100)


def test_features_tie_takes_the_oldest_bar_and_ignores_bars_outside_24h():
    rows = _rows(hi_at=T0 - 20 * H, hi=150.0)
    for r in rows:
        if r[0] == T0 - 2 * H:
            r[2] = 150.0                                                       # the max repeats → the OLDEST (np.argmax)
    assert X.e2_features(rows, T0)[1] == pytest.approx(20.0)
    assert X.e2_features(rows, T0) == pytest.approx(_np_ref(rows, T0))
    old = _rows(n=320, hi_at=T0 - 25 * H, hi=500.0)                            # a higher high 25 h back is outside the window
    assert X.e2_features(old, T0)[1] == pytest.approx(24.0)                     # flat ties inside → the oldest IN-window bar (T − 24 h), never 25 h
    late = _rows() + [[T0, 100.0, 999.0, 99.0, 100.0, 1.0, T0 + B - 1, 1.0]]  # a bar opening AT T (not closed by T) is ignored
    assert X.e2_features(late, T0) == X.e2_features(_rows(), T0)


def test_features_unread_on_thin_or_bad_rows_never_raise():
    assert X.e2_features(_rows(n=269), T0) == (None, None)                                     # < 270 bars in 24 h
    gap3 = {T0 - k * B for k in range(1, 5)}                                                   # 4 of 36 bars missing in the 3 h → 32 < 33
    assert X.e2_features(_rows(drop=gap3), T0) == (None, None)
    assert X.e2_features(_rows(drop={T0 - k * B for k in range(1, 4)}), T0)[0] is not None    # 33 real bars → read
    assert X.e2_features(None, T0) == (None, None) and X.e2_features([["x"]], T0) == (None, None)
    assert X.e2_features(_rows(), "bad") == (None, None)


# ── ② the pure block ────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_block_zone_rest_unread_wide_and_switch():
    th = _th()
    assert X.e2_block(4.9, 1.5, "FRENZY", th)[0] == X.B_E2
    assert X.e2_block(5.0, 1.01, "FRENZY", th)[0] == X.B_E2                                   # run-up ≤ 5 (inclusive)
    assert X.e2_block(5.01, 3.0, "FRENZY", th) == (None, False, "")                           # run-up above the cut
    assert X.e2_block(-3.0, 1.0, "FRENZY", th) == (None, False, "")                           # high age exactly 1 h → not older (strict)
    assert X.e2_block(2.0, 0.5, None, th) == (None, False, "")
    assert X.e2_block(2.0, 3.0, None, th)[0] == X.B_E2                                         # no universe → FRENZY
    assert X.e2_block(2.0, 3.0, "WIDE", th) == (None, False, "")                              # WIDE never blocked
    c, u, why = X.e2_block(None, 3.0, "FRENZY", th)
    assert c is None and u is True and "fail-open" in why
    assert X.e2_block(float("nan"), 3.0, "FRENZY", th)[1] is True
    assert X.e2_block(2.0, 3.0, "FRENZY", _th(exhaustion_e2_block_enabled=False)) == (None, False, "")
    assert X.e2_block(2.0, 3.0, "FRENZY", _th(exhaustion_e2_block_enabled="yes")) == (None, False, "")   # anything but True = off
    assert X.e2_block(7.0, 3.0, "FRENZY", _th(exhaustion_e2_runup_max_pct=7.5))[0] == X.B_E2            # cuts configurable
    assert X.e2_block(2.0, 1.5, "FRENZY", _th(exhaustion_e2_high_age_min_h=2.0))[0] is None


def test_bad_cuts_fall_back_and_save_refuses():
    p = X.exhaustion_params(_th(exhaustion_e2_runup_max_pct=500.0, exhaustion_e2_high_age_min_h=-1.0))
    assert p["e2_runup_max"] == 5.0 and p["e2_age_min"] == 1.0
    errs = X.exhaustion_config_errors(_th(exhaustion_e2_runup_max_pct=500.0, exhaustion_e2_high_age_min_h=30.0))
    assert any("exhaustion_e2_runup_max_pct" in e for e in errs) and any("exhaustion_e2_high_age_min_h" in e for e in errs)
    assert any("exhaustion_e2_block_enabled" in e for e in X.exhaustion_config_errors(_th(exhaustion_e2_block_enabled="yes")))
    assert not [e for e in X.exhaustion_config_errors(_th(exhaustion_e2_runup_max_pct=5.0, exhaustion_e2_high_age_min_h=1.0)) if "e2" in e]


# ── ③ the REAL engine judge path ────────────────────────────────────────────────────────────────────────────────────────────────────

def _go(feat, th_kw=None):
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(X, "e2_features", lambda rows, T: feat)

        def hook(e):
            async def sh(db):
                return 5000.0
            e._exh_shadow_notional = sh
        return TX._run(mp, k=1, th_kw=dict(dict(exhaustion_e2_block_enabled=True), **(th_kw or {})), oi_rows=[], engine_hook=hook)
    finally:
        mp.undo()


def test_engine_blocks_journals_and_never_orders():
    e, opens, sig, _, _ = _go((2.5, 4.0))
    assert opens == [] and "EXH_E2" in e.blocks
    s = sig[0]
    assert s.status == "BLOCKED" and s.block == "EXH_E2" and "stale top" in s.reason
    assert s.decision_price and s.tp_pct and s.sl_pct and s.shadow_notional_usd == 5000.0 and s.model_slip_pct is not None   # what the scout prices with
    assert s.runup3h_pct == 2.5 and s.high_age_h == 4.0


def test_engine_passes_and_stamps_in_the_rest():
    e, opens, sig, _, _ = _go((9.0, 4.0))
    assert len(opens) == 1 and sig[0].status == "OPENED"
    assert opens[0]["entry_exh_runup3h_pct"] == 9.0 and opens[0]["entry_exh_high_age_h"] == 4.0
    assert sig[0].runup3h_pct == 9.0 and sig[0].high_age_h == 4.0
    assert not [b for b in e.blocks if b.startswith("EXH_E2")]


def test_engine_unread_fails_open_and_counts():
    e, opens, sig, _, _ = _go((None, None))
    assert len(opens) == 1 and "EXH_E2_UNREAD" in e.blocks and opens[0]["entry_exh_runup3h_pct"] is None


def test_engine_switch_off_still_stamps_never_blocks():
    e, opens, sig, _, _ = _go((1.0, 9.0), th_kw=dict(exhaustion_e2_block_enabled=False))
    assert len(opens) == 1 and opens[0]["entry_exh_runup3h_pct"] == 1.0 and opens[0]["entry_exh_high_age_h"] == 9.0
    assert not [b for b in e.blocks if b.startswith("EXH_E2")]


def test_engine_real_features_on_the_fixture_are_stamped():
    """no stub: the fixture's real 5m rows (a fresh push, rest) → stamped with the pure function's values, opened."""
    mp = pytest.MonkeyPatch()
    try:
        e, opens, sig, _, _ = TX._run(mp, k=1, th_kw=dict(exhaustion_e2_block_enabled=True), oi_rows=[])
    finally:
        mp.undo()
    pair, T, on, sp, rows, spot, m, _ = TX._row(1)
    ru, age = X.e2_features(rows, T)
    assert len(opens) == 1 and opens[0]["entry_exh_runup3h_pct"] == pytest.approx(round(ru, 4))
    assert opens[0]["entry_exh_high_age_h"] == pytest.approx(round(age, 4))


def test_engine_e2_judged_after_crowded_shorts():
    import services.trading_engine as TE
    src = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    i, j = src.index("_cr_code, _cr_unread, _cr_why = _exh_rules.crowded_block("), src.index("_e2_code, _e2_unread, _e2_why = _exh_rules.e2_block(")
    assert i < j < src.index("entry_exh_runup3h_pct=(round(f['runup3h'], 4)")
    mp = pytest.MonkeyPatch()
    try:
        async def crowded(self):
            return -0.0001
        mp.setattr(TE.TradingEngine, "_btc_settled_funding", crowded)
        mp.setattr(X, "e2_features", lambda rows, T: (1.0, 5.0))
        e, opens, sig, _, _ = TX._run(mp, k=1, th_kw=dict(exhaustion_e2_block_enabled=True, exhaustion_crowded_shorts_block_enabled=True), oi_rows=[])
        assert opens == [] and sig[0].block == "EXH_CROWDED_SHORTS" and "EXH_E2" not in e.blocks      # one block per signal, the earlier gate
    finally:
        mp.undo()


# ── ④ config / JSON / UI / export / stamps ──────────────────────────────────────────────────────────────────────────────────────────

def test_config_json_ui_export_wiring():
    import config
    t = config.SignalThresholds()
    assert t.exhaustion_e2_block_enabled is False and t.exhaustion_e2_runup_max_pct == 5.0 and t.exhaustion_e2_high_age_min_h == 1.0
    js = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert js["exhaustion_e2_block_enabled"] is True and js["exhaustion_e2_runup_max_pct"] == 5.0 and js["exhaustion_e2_high_age_min_h"] == 1.0
    html = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()
    for i in ("config-exh-e2-enabled", "config-exh-e2-runup-max", "config-exh-e2-age-min"):
        assert html.count(f'id="{i}"') == 1, i
    assert "['config-exh-e2-runup-max', 'exhaustion_e2_runup_max_pct', 5.0], ['config-exh-e2-age-min', 'exhaustion_e2_high_age_min_h', 1.0]" in html
    assert "exhaustion_e2_block_enabled: document.getElementById('config-exh-e2-enabled')?.checked ?? false" in html
    assert "config.thresholds.exhaustion_e2_block_enabled === true" in html and html.count("🕯 EXH_E2 (DL 747") == 1
    import models
    for c in ("entry_exh_runup3h_pct", "entry_exh_high_age_h"):
        assert c in models.Order.__table__.columns.keys()
    for c in ("runup3h_pct", "high_age_h"):
        assert c in models.ExhaustionSignal.__table__.columns.keys()
    db = open(os.path.join(ROOT, "database.py"), encoding="utf-8").read()
    assert "'entry_exh_runup3h_pct', 'entry_exh_high_age_h'" in db and "'ret_1h_pct', 'runup3h_pct', 'high_age_h'" in db
    mn = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert '"exh_runup3h_pct", "exh_high_age_h"' in mn and "exh_runup3h_pct=getattr(b, 'runup3h_pct', None)" in mn


def test_stamp_classes():
    from services.trading_engine import TradingEngine
    assert TradingEngine.stamp_class("entry_exh_runup3h_pct") == "sleeve" and TradingEngine.stamp_class("entry_exh_high_age_h") == "sleeve"


# ── ⑤ the revert scout ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_scout_cohort_verdict_and_hooks():
    import pandas as pd
    import scout_exh_e2_747 as S
    assert S.verdict([1.0] * 9)[0] == "COLLECTING"
    assert S.verdict([3, -1, -1, -1, -1, 2, 2, -1, -1, -0.5])[0] == "REVERT ALERT"           # Σ +0.5 > 0
    assert S.verdict([3, -1, -1, -1, -1, 2, 2, -1, -1, -1.5])[0] == "KEEP"                   # Σ −0.5
    assert S.verdict([-5] * 10 + [99] * 5)[0] == "KEEP"                                       # only the FIRST 10 decide
    j = pd.DataFrame([dict(exh_block="EXH_E2", exh_signal_at="2026-12-13T01:00:00", pair="AUSDT"),
                      dict(exh_block="EXH_E2", exh_signal_at="2026-12-13T01:00:00", pair="AUSDT"),
                      dict(exh_block="EXH_CROWDED_SHORTS", exh_signal_at="2026-12-13T02:00:00", pair="BUSDT"),
                      dict(exh_block="EXH_E2", exh_signal_at="2026-12-01T02:00:00", pair="OLDUSDT")])
    floor = S.SO._ms("2026-12-12T00:00:00")
    c = S.cohort(j, floor)
    assert len(c) == 1 and c[0]["pair"] == "AUSDT"                                           # deduped, its own line, forward only
    assert "not evaluable" in S.report(j, floor_ms=None).lower()
    src = open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "import scout_exh_e2_747 as _se2" in src
    import observe_registry as R
    assert "scout_exh_e2_747.py" in R.EXIT
    assert "reports/SCOUT_EXH_E2_747.json" in open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read()
    assert "scout_exh_e2_747.py" in open(os.path.join(ROOT, "scripts", "scout_exh_e2_741.py"), encoding="utf-8").read()


def _scout_env(monkeypatch, nets):
    import scout_exh_e2_747 as S
    it = iter(nets)
    monkeypatch.setattr(S.SO, "row_levels", lambda *a: (7.0, 6.0))
    monkeypatch.setattr(S.SO, "price_signal", lambda *a, **k: next(it))
    monkeypatch.setattr(S.SO, "_save", lambda *a, **k: None)
    monkeypatch.setattr(S, "cohort", lambda j, f: [dict(pair="X", _t=i * H, exh_signal_at="x") for i in range(len(nets))])
    return S


def test_scout_freezes_once_at_10_and_never_moves(tmp_path, monkeypatch):
    st = str(tmp_path / "st.json")
    S = _scout_env(monkeypatch, [(-1.0, "SL")] * 9)
    txt = S.report(None, now_ms=100 * H, state_path=st, floor_ms=0)
    assert "COLLECTING" in txt and "FROZEN" not in txt and not os.path.exists(st)
    S = _scout_env(monkeypatch, [(2.0, "TP")] * 10)
    txt = S.report(None, now_ms=100 * H, state_path=st, floor_ms=0)
    assert "FROZEN" in txt and "REVERT ALERT" in txt and os.path.exists(st)
    S = _scout_env(monkeypatch, [(-9.0, "SL")] * 12)                        # later data never moves the frozen verdict
    txt = S.report(None, now_ms=200 * H, state_path=st, floor_ms=0)
    assert "FROZEN" in txt and "REVERT ALERT" in txt


def test_scout_pause_stops_the_prefix_and_failed_write_is_reported(tmp_path, monkeypatch):
    import scout_exh_regime_650 as RG
    S = _scout_env(monkeypatch, [(-1.0, "SL")] * 5 + [None] + [(-1.0, "SL")] * 6)   # path 6 not complete → the walk stops at 5
    txt = S.report(None, now_ms=100 * H, state_path=str(tmp_path / "a.json"), floor_ms=0)
    assert "priced 5" in txt and "paused" in txt and "FROZEN" not in txt
    S = _scout_env(monkeypatch, [(-1.0, "SL")] * 10)
    monkeypatch.setattr(RG, "_save", lambda d, p: False)
    txt = S.report(None, now_ms=100 * H, state_path=str(tmp_path / "b.json"), floor_ms=0)
    assert "FROZEN" not in txt and "not saved" in txt


def test_gap_filler_bar_never_sets_the_24h_high():
    """(747 review) bars missing at the window start are filled by grid5 with the PREVIOUS close (here 120, before the window) — that must
    never be read as the 24 h high."""
    from services import exhaustion as EX
    T = 1_800_000_000_000 // 300_000 * 300_000
    lo = T - 24 * 3_600_000
    rows = [[lo - 300_000, 120.0, 120.0, 120.0, 120.0, 1, 0, 1.0]]           # a bar before the window, close 120
    for k in range(3, 288):                                                   # first 3 window bars missing
        t0 = lo + k * 300_000
        rows.append([t0, 100.0, 101.0 if k == 280 else 100.0, 99.5, 100.0, 1, 0, 1.0])
    run, age = EX.e2_features(rows, T)
    assert age is not None and abs(age - (T - (lo + 280 * 300_000)) / 3_600_000) < 1e-9
