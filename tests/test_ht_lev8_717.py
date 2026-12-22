"""🎚 (DECISION_LOG 717, operator 2026-12-10 "set HT to 8x, keep the rest at 5x"): FRENZY_WILLY_HT's OWN leverage
(frenzy_willy_ht_lev_mult; 0 = WILLY's). Helper · config validation · engine wiring (HT at its own leverage, WILLY unchanged) · D11 surfaces
(config.py default, trading_config.json, UI input + load / save list, monitor + export text, Sleeve Sizing HT row) · best-case settings ·
the alert-only revert scout. No network."""
import json
import os
import re
import sys
from types import SimpleNamespace as NS

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
HTML = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()


# ── helper ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_helper_default_follows_willy_and_bad_values_never_raise():
    from services.frenzy import frenzy_willy_ht_lev, WILLY_HT_LEV_MAX
    assert WILLY_HT_LEV_MAX == 0.7
    assert frenzy_willy_ht_lev(NS()) == 0.0                                                    # missing → follow WILLY
    for v, want in ((0, 0.0), (0.0, 0.0), (None, 0.0), ("", 0.0), (" ", 0.0), ("x", 0.0), (-0.4, 0.0), (0.71, 0.0), (5, 0.0),
                    (float("nan"), 0.0), (float("inf"), 0.0), (0.4, 0.4), ("0.4", 0.4), (0.25, 0.25), (0.7, 0.7), (0.05, 0.05)):
        assert frenzy_willy_ht_lev(NS(frenzy_willy_ht_lev_mult=v)) == want, v
    assert int(round(20 * frenzy_willy_ht_lev(NS(frenzy_willy_ht_lev_mult=0.4)))) == 8


def test_config_validation():
    from services.frenzy import frenzy_willy_ht_config_errors as ce
    ok = dict(frenzy_willy_ht_enabled=True, frenzy_willy_ht_size_frac=1.0, frenzy_willy_ht_max_slots=10, frenzy_willy_stop_pct=4.0,
              broker_backstop_pct=2.5)
    for v in (0, 0.0, None, "", 0.25, 0.4, 0.7):
        assert ce(NS(**ok, frenzy_willy_ht_lev_mult=v)) == [], v
    for v in (-0.05, 0.75, 1.0, "x", float("nan")):
        e = ce(NS(**ok, frenzy_willy_ht_lev_mult=v))
        assert e and "frenzy_willy_ht_lev_mult" in e[0], v
    # a wider HT (= WILLY) stop: 14× leaves a liquidation-capped backstop ≈ 6.1 % → an −8 stop has no room; 8× (≈ 11 %) does
    assert any("too high for HT" in x for x in ce(NS(**{**ok, "frenzy_willy_stop_pct": 8.0}, frenzy_willy_ht_lev_mult=0.7)))
    assert ce(NS(**{**ok, "frenzy_willy_stop_pct": 8.0}, frenzy_willy_ht_lev_mult=0.4)) == []
    assert any("too high" in x for x in ce(NS(**ok, frenzy_willy_ht_lev_mult=0.7), base_leverage=30.0))   # 0.7 × 30 = 21× → backstop inside the −4 stop
    main = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert "_cfg_errs.extend(_ht_cfg_errors(new_config.thresholds, _ht_base_lev))" in main


# ── engine ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _set(monkeypatch, **kw):
    import config as C
    for k, v in kw.items():
        monkeypatch.setattr(C.trading_config.thresholds, k, v, raising=False)


def test_engine_ht_gets_its_own_leverage_willy_unchanged(monkeypatch):
    from tests.test_frenzy_willy_ht import _open
    _set(monkeypatch, frenzy_willy_lev_mult=0.25, frenzy_willy_ht_size_frac=1.0, frenzy_willy_ht_lev_mult=0.4)
    r1, _, w = _open(monkeypatch, "FOOUSDT", frenzy_willy=True)
    r2, _, h = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True)
    assert r1 is not None and r2 is not None
    (_, wes, winv, wlev, wnot, _, _), (_, hes, hinv, hlev, hnot, _, hfr) = w[0], h[0]
    assert wes == "FRENZY_WILLY" and hes == "FRENZY_WILLY_HT"
    assert wlev == 5 and hlev == 8                                                             # WILLY 5×, HT its own 8×
    assert abs(hinv - winv) < 1e-6 and hfr == 1.0                                              # margin = WILLY's × frac 1.0 (leverage-free)
    assert abs(hnot / wnot - 8 / 5) < 1e-3


def test_engine_zero_follows_willy(monkeypatch):
    from tests.test_frenzy_willy_ht import _open
    _set(monkeypatch, frenzy_willy_lev_mult=0.25, frenzy_willy_ht_size_frac=0.5, frenzy_willy_ht_lev_mult=0.0, frenzy_willy_ht_invest_mult=0.0)
    _, _, w = _open(monkeypatch, "FOOUSDT", frenzy_willy=True)
    _, _, h = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True)
    assert h[0][3] == w[0][3] == 5 and abs(h[0][2] / w[0][2] - 0.5) < 1e-6


def test_engine_bracket_keep_and_min_margin_at_ht_leverage(monkeypatch):
    """the exchange brackets read HT's OWN leverage: a coin capped at 5× → DL 535 keeps HT's planned 8× position at 5× with ≤ 1.6× the
    margin (8 / 5 = exactly 1.6); with the keep off, the margin never grows (same margin at the lower leverage)."""
    import config as C
    from tests.test_frenzy_willy_ht import _open
    _set(monkeypatch, frenzy_willy_lev_mult=0.25, frenzy_willy_ht_size_frac=1.0, frenzy_willy_ht_lev_mult=0.4)
    _, _, h0 = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True)
    inv0, not0 = h0[0][2], h0[0][4]
    tiers = [(not0 * 100, 5.0)]                                                                # the coin allows ≤ 5×
    r, blocks, h = _open(monkeypatch, "FOOUSDT", tiers=tiers, frenzy_willy=True, frenzy_willy_ht=True)
    assert r is not None, blocks
    assert h[0][3] == 5 and h[0][2] <= inv0 * 1.6 + 1e-6 and h[0][4] > inv0 * 5 + 1.0           # kept above the plain resize
    monkeypatch.setattr(C.trading_config.investment, "bracket_keep_position_enabled", False, raising=False)
    r, blocks, h = _open(monkeypatch, "FOOUSDT", tiers=tiers, frenzy_willy=True, frenzy_willy_ht=True)
    assert r is not None and h[0][3] == 5 and abs(h[0][2] - inv0) < 1e-6                       # plain resize: same margin, lower leverage


def test_engine_backstop_reads_the_row_leverage():
    import config as C
    import services.trading_engine as TE
    th = C.trading_config.thresholds
    b5, b8 = TE.order_backstop_pct(th, "FRENZY_WILLY_HT", leverage=5), TE.order_backstop_pct(th, "FRENZY_WILLY_HT", leverage=8)
    stop = abs(float(th.frenzy_willy_stop_pct))
    assert b5 == b8 == round(stop + TE.MANUAL_BACKSTOP_MARGIN_PCT, 4)                          # 8×: liquidation ≈ 12 % — far beyond −4.5
    assert TE.order_backstop_pct(th, "FRENZY_WILLY_HT", leverage=20) < stop + TE.MANUAL_BACKSTOP_MARGIN_PCT   # (why the cap exists)
    eng = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    assert "_ht_lev = frenzy_willy_ht_lev(_th_sg)" in eng and "_sg_lev = _ht_lev" in eng and "[FRENZY_WILLY_HT_LEV]" in eng


# ── D11 surfaces ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_config_default_json_value_and_evidence():
    import config as C
    mf = type(C.trading_config.thresholds).model_fields
    assert mf["frenzy_willy_ht_lev_mult"].default == 0.0
    th = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert th["frenzy_willy_ht_lev_mult"] == 0.4
    assert (th["frenzy_willy_invest_mult"], th["frenzy_willy_lev_mult"], th["frenzy_willy_ht_size_frac"]) == (0.75, 0.25, 1.0)   # WILLY unchanged
    assert (th["exhaustion_lev_mult"], th["distribution_lev_mult"], th["encore_lev_mult"], th["flatbase_lev_mult"]) == (0.25, 0.25, 0.25, 0.05)   # Flatbase 1×: DL 780 · DIST back to 5×: DL 807
    src = open(os.path.join(ROOT, "config.py"), encoding="utf-8").read()
    i = src.index("frenzy_willy_ht_lev_mult: float = 0.0")
    assert "DECISION_LOG 717" in src[i - 1500:i] and "PF 4.03" in src[i - 1500:i] and "−0.12 %/trade" in src[i - 1500:i]


def test_ui_input_load_save_and_text():
    assert HTML.count('id="config-fz-willy-ht-lev-mult"') == 1
    decl = HTML[HTML.index("const FRENZY_NUM_FIELDS = ["):]
    decl = decl[:decl.index("];")]
    assert "['config-fz-willy-ht-lev-mult', 'frenzy_willy_ht_lev_mult', 0]" in decl            # the load AND save walk this list
    assert "for (const [_id, _key, _def] of FRENZY_NUM_FIELDS)" in HTML and "FRENZY_NUM_FIELDS.map(([_id, _key, _def])" in HTML
    assert "WILLY_HT Lev mult must be 0 (WILLY’s leverage) or > 0 and ≤ 0.7 (14×) — not saved" in HTML
    # monitor line (dashboard + both exports) and the config block (both exports)
    assert "own Lev x' + m.willy_ht_lev_mult + ' (DL 717)'" in HTML
    assert "own Lev ×' + _bt.frenzy_willy_ht_lev_mult + ' (DL 717)'" in HTML and "own Lev ' + _bt.frenzy_willy_ht_lev_mult + 'x (DECISION_LOG 717)'" in HTML
    assert HTML.count("lines.push(..._buildConfigLines(cfg, changelog, hr, hr2, status));") == 2
    main = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert '"willy_ht_lev_mult": _fz_ht_lev(_th),' in main


def test_monitor_payload_carries_ht_lev():
    import main as M
    assert M._frenzy_monitor_payload().get("willy_ht_lev_mult") == 0.4


def test_sleeve_sizing_ht_row_is_priced_at_ht_leverage():
    assert "function _ssSize(B, cellInv, cellLev, target, baseLev, baseInv, postScale)" in HTML
    assert "if (postScale && postScale > 0 && postScale !== 1) { inv = inv * postScale; minScale = postScale; }" in HTML
    assert "_ssSize(B, sp.inv, sp.lev, sp.target, sp.baseLev, sp.baseInv, sp.postScale)" in HTML
    assert "const _hw = absCap(_hi > 0 ? _hi : _ssNum('config-fz-willy-invest-mult', 0.5), _hl > 0 ? _hl : _ssNum('config-fz-willy-lev-mult', 0.25));" in HTML
    assert "S.fzyht = { ..._hw, postScale: (_hi > 0 ? 1 : _htf)," in HTML and "S.fzyht = { info:" not in HTML


def test_best_case_settings_read_ht_leverage():
    from best_case import size_settings as SS
    cfg = {"confidence_levels": {"STRONG_BUY": {"leverage": 20}}, "frenzy_willy_invest_mult": 0.75, "frenzy_willy_lev_mult": 0.25,
           "frenzy_willy_ht_size_frac": 1.0, "frenzy_willy_ht_lev_mult": 0.4}
    t = SS.today(cfg, SS.HT)
    assert t["lev"] == 8 and t["lev_key"] == "frenzy_willy_ht_lev_mult" and abs(t["inv"] - 0.75) < 1e-9
    r = SS.recommend(cfg, SS.HT, 0.5)
    assert r["new"]["lev"] == 8 and abs(r["new"]["inv_set"] - 0.5) < 1e-9 and abs(r["size_x"] - 0.5) < 1e-9
    t0 = SS.today({**cfg, "frenzy_willy_ht_lev_mult": 0}, SS.HT)
    assert t0["lev"] == 5 and t0["lev_key"] == "frenzy_willy_lev_mult"


# ── scout ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

FLOOR = int(pd.Timestamp("2026-12-11").value // 1_000_000)


def _fr(ht, other=(), open_ht=()):
    """ht: (hours after the floor, pct, usd?) closed HT fills · other: (hours, usd, es) closed fills of other sleeves · open_ht: hours."""
    o0 = pd.Timestamp("2026-12-11")
    d = [dict(o=o0 + pd.Timedelta(hours=h[0]), c=o0 + pd.Timedelta(hours=h[0] + 1), status="CLOSED", es="FRENZY_WILLY_HT",
              entry_strategy="FRENZY_WILLY_HT", pct=h[1], usd=(h[2] if len(h) > 2 else h[1] * 10), close_reason="FRENZY_TP", paper=True, leverage=8.0)
         for h in ht]
    d += [dict(o=o0 + pd.Timedelta(hours=x[0]), c=o0 + pd.Timedelta(hours=x[0] + 1), status="CLOSED", es=x[2], entry_strategy=x[2], pct=-1.0,
               usd=x[1], close_reason="STOP_LOSS", paper=True, leverage=5.0) for x in other]
    d += [dict(o=o0 + pd.Timedelta(hours=h), c=pd.NaT, status="OPEN", es="FRENZY_WILLY_HT", entry_strategy="FRENZY_WILLY_HT", pct=None,
               usd=None, close_reason="", paper=True, leverage=8.0) for h in open_ht]
    return pd.DataFrame(d)


def _t(f, account=10000.0):
    import scout_ht_lev8_717 as S
    return " ".join(S.lines(f, FLOOR, account))


def test_scout_gate():
    import scout_ht_lev8_717 as S
    assert S.DEPLOY_UTC is None and S.N_GATE == 15 and S.DAY_LOSS_FRAC == 0.20                # placeholder until the deploy time is set
    win = [(i * 30, 6.0) for i in range(5)] + [(200 + i * 30, -4.0) for i in range(10)]      # 5 W / 10 L: avg −0.67 < 0
    assert "collecting 14/15" in _t(_fr(win[:14]))
    assert "**REVERT**" in _t(_fr(win)) and "frenzy_willy_ht_lev_mult 0.4 → 0" in _t(_fr(win))
    keep = [(i * 30, 6.0) for i in range(9)] + [(300 + i * 30, -4.0) for i in range(6)]
    assert "**KEEP**" in _t(_fr(keep)) and "KEEP 8×" in _t(_fr(keep))
    later = keep + [(1000 + i, -4.0) for i in range(30)]                                      # later fills never move the first-15 verdict
    assert "**KEEP**" in _t(_fr(later))
    assert "WAITING" in _t(_fr(keep, open_ht=(10,)))                                          # an earlier HT still open → wait
    f = _fr([(-5, -4.0)] + keep[:3])
    assert "3/15" in _t(f)                                                                     # pre-deploy fill out
    assert "NOT EVALUABLE" in " ".join(S.lines(f, None, 10000.0)) and "no exports" in " ".join(S.lines(pd.DataFrame(), FLOOR, 10000.0))


def test_scout_day_loss_leg():
    keep = [(i * 30, 6.0) for i in range(3)]
    big = _t(_fr(keep, other=[(5, -2500.0, "EXHAUSTION_SHORT")]))                              # bot day −2,500 + HT +180 → −23 % of ≈ $10k
    assert "🛑 REVERT" in big and "orders exports carry no balance" in big
    small = _t(_fr(keep, other=[(5, -1500.0, "EXHAUSTION_SHORT")]))
    assert "🛑 REVERT" not in small and "collecting 3/15" in small
    ht_only = _t(_fr([(1, -4.0, -2100.0)]))                                                    # HT alone > 20 % of the stated account
    assert "🛑 REVERT" in ht_only
    manual = _t(_fr(keep, other=[(5, -5000.0, "MANUAL")]))                                     # operator trades never trip the bot leg
    assert "🛑 REVERT" not in manual
    assert "day-loss leg: NOT EVALUABLE" in _t(_fr(keep), account=None)


def test_scout_registered_and_hooked():
    import observe_registry as OR
    assert "scout_ht_lev8_717.py" in OR.BOOKED and OR.BOOKED["scout_ht_lev8_717.py"]["frenzy_willy_ht_lev_mult"] == 0.4
    row = [r for r in OR.status() if r[0] == "scout_ht_lev8_717.py"][0]
    assert row[4] == "OK"                                                                      # matches today's config
    src = open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "import scout_ht_lev8_717 as _hl8" in src and "_rg_sec += _hl8.run(now_ms)" in src


def test_old_scouts_no_longer_say_ht_always_follows_willy():
    for f, s_ in (("scout_lev_step.py", "HT follows WILLY's leverage only while frenzy_willy_ht_lev_mult = 0"),
                  ("scout_willy_size_669.py", "HT's own 8× leverage, DL 717, is judged by scout_ht_lev8_717.py"),
                  ("scout_willy_ht.py", "def _lev_note():")):
        assert s_ in open(os.path.join(ROOT, "scripts", f), encoding="utf-8").read(), f
    import scout_willy_ht as H
    assert "own 8×" in H._lev_note()
