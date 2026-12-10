"""💰 (DECISION_LOG 718, operator 2026-12-10 "the Inv in HT should also be a different configuration than WILLY, same as we did with leverage"):
FRENZY_WILLY_HT's OWN invest mult (frenzy_willy_ht_invest_mult; 0 = WILLY's margin × frenzy_willy_ht_size_frac). Helper · validation · engine
(own margin independent of WILLY's invest, no fraction, min judged at its own size; 0 = the old rule exactly; WILLY unchanged) · D11 surfaces ·
Sleeve Sizing proxy · book_capacity ticket · best-case settings. No network."""
import json
import os
import sys
from types import SimpleNamespace as NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
HTML = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()


def test_helper():
    from services.frenzy import frenzy_willy_ht_invest
    assert frenzy_willy_ht_invest(NS()) == 0.0
    for v, want in ((0, 0.0), (None, 0.0), ("", 0.0), ("x", 0.0), (-0.5, 0.0), (float("nan"), 0.0), (float("inf"), 0.0),
                    (0.75, 0.75), ("0.5", 0.5), (3.0, 3.0)):                    # above the cap: the engine clamps (validation refuses it)
        assert frenzy_willy_ht_invest(NS(frenzy_willy_ht_invest_mult=v)) == want, v


def test_validation_uses_the_engine_invest_cap():
    from services.frenzy import frenzy_willy_ht_config_errors as ce
    ok = dict(frenzy_willy_ht_enabled=True, frenzy_willy_ht_size_frac=1.0, frenzy_willy_ht_max_slots=10, frenzy_willy_stop_pct=4.0,
              rsi_adx_multiplier_hard_cap=2.5)
    for v in (0, None, "", 0.1, 0.75, 2.5):
        assert ce(NS(**ok, frenzy_willy_ht_invest_mult=v)) == [], v
    for v in (-0.1, 2.6, "x"):
        e = ce(NS(**ok, frenzy_willy_ht_invest_mult=v))
        assert e and "frenzy_willy_ht_invest_mult" in e[0], v
    assert ce(NS(**{**ok, "rsi_adx_multiplier_hard_cap": 2.0}, frenzy_willy_ht_invest_mult=2.2))   # the configured cap


def _set(monkeypatch, **kw):
    import config as C
    for k, v in kw.items():
        monkeypatch.setattr(C.trading_config.thresholds, k, v, raising=False)


def test_engine_own_invest_independent_of_willy(monkeypatch):
    from tests.test_frenzy_willy_ht import _open
    _set(monkeypatch, frenzy_willy_lev_mult=0.25, frenzy_willy_ht_lev_mult=0.0, frenzy_willy_ht_size_frac=0.5, frenzy_willy_ht_invest_mult=0.6)
    _set(monkeypatch, frenzy_willy_invest_mult=0.75)
    _, _, h1 = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True)
    _, _, w1 = _open(monkeypatch, "FOOUSDT", frenzy_willy=True)
    _set(monkeypatch, frenzy_willy_invest_mult=0.3)
    _, _, h2 = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True)
    _, _, w2 = _open(monkeypatch, "FOOUSDT", frenzy_willy=True)
    assert abs(h1[0][2] - h2[0][2]) < 1e-6                                     # HT's margin does not move with WILLY's invest mult
    assert abs(h1[0][2] / w1[0][2] - 0.6 / 0.75) < 1e-6                         # own 0.6, the 0.5 fraction NOT applied
    assert abs(w2[0][2] / w1[0][2] - 0.3 / 0.75) < 1e-6                         # WILLY follows its own field, unchanged
    assert abs(h1[0][6] - 0.8) < 1e-6 and abs(h2[0][6] - 2.0) < 1e-6             # stamp = the equivalent fraction of WILLY's margin


def test_engine_zero_is_the_old_rule_exactly(monkeypatch):
    from tests.test_frenzy_willy_ht import _open
    _set(monkeypatch, frenzy_willy_invest_mult=0.75, frenzy_willy_lev_mult=0.25, frenzy_willy_ht_lev_mult=0.0, frenzy_willy_ht_size_frac=0.5,
         frenzy_willy_ht_invest_mult=0.0)
    _, _, w = _open(monkeypatch, "FOOUSDT", frenzy_willy=True)
    _, _, h = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True)
    assert abs(h[0][2] / w[0][2] - 0.5) < 1e-6 and h[0][6] == 0.5 and h[0][3] == w[0][3]


def test_engine_deploy_value_is_no_size_change(monkeypatch):
    """the live JSON (own 0.75 at 8×) opens exactly the margin the DL 717 rule (WILLY 0.75 × frac 1.0) opened."""
    from tests.test_frenzy_willy_ht import _open
    _, _, a = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True)
    _set(monkeypatch, frenzy_willy_ht_invest_mult=0.0)
    _, _, b = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True)
    assert abs(a[0][2] - b[0][2]) < 1e-6 and a[0][3] == b[0][3] == 8 and a[0][6] == b[0][6] == 1.0


def test_engine_wiring_source():
    eng = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    assert "_ht_inv = frenzy_willy_ht_invest(_th_sg)" in eng and "_sg_inv = _ht_inv" in eng and "[FRENZY_WILLY_HT_INV]" in eng
    i = eng.index("if frenzy_willy_ht_invest(_th_ht) > 0:")
    j = eng.index("else:", i)
    assert "_ht_min_scale" not in eng[i:j] and "investment * _htf" not in eng[i:j]   # own size: no fraction, min judged at its own size


def test_d11_surfaces():
    import config as C
    assert type(C.trading_config.thresholds).model_fields["frenzy_willy_ht_invest_mult"].default == 0.0
    th = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert th["frenzy_willy_ht_invest_mult"] == 0.75 == th["frenzy_willy_invest_mult"] * th["frenzy_willy_ht_size_frac"]   # no size change at deploy
    src = open(os.path.join(ROOT, "config.py"), encoding="utf-8").read()
    i = src.index("frenzy_willy_ht_invest_mult: float = 0.0")
    assert "DECISION_LOG 718" in src[i - 1200:i] and "NO size change at deploy" in src[i - 1200:i]
    assert HTML.count('id="config-fz-willy-ht-invest-mult"') == 1
    decl = HTML[HTML.index("const FRENZY_NUM_FIELDS = ["):]
    assert "['config-fz-willy-ht-invest-mult', 'frenzy_willy_ht_invest_mult', 0]" in decl[:decl.index("];")]
    assert "WILLY_HT Inv mult must be 0 (WILLY’s margin × the size fraction)" in HTML
    assert "own Inv x' + m.willy_ht_invest_mult + ' (DL 718)'" in HTML                         # monitor line
    assert "own Inv ×' + _bt.frenzy_willy_ht_invest_mult + ' (DL 718" in HTML and "own Inv ' + _bt.frenzy_willy_ht_invest_mult + 'x (DECISION_LOG 718)'" in HTML
    assert "Used ONLY while WILLY_HT Inv mult is 0" in HTML                                    # the fraction's tooltip says it
    main = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert '"willy_ht_invest_mult": _fz_ht_inv(_th),' in main
    import main as M
    assert M._frenzy_monitor_payload().get("willy_ht_invest_mult") == 0.75


def test_sleeve_sizing_row():
    i = HTML.index('<tr data-ss="fzyht"')
    row = HTML[i:HTML.index("</tr>", i)]
    assert 'data-src="config-fz-willy-ht-invest-mult"' in row and 'data-src="config-fz-willy-ht-lev-mult"' in row and "ss-ro-inv" not in row
    assert "S.fzyht = { ..._hw, postScale: (_hi > 0 ? 1 : _htf)," in HTML and "roInv: _hw.inv };" in HTML


def test_book_capacity_ticket():
    import book_capacity as BK
    th = {"frenzy_willy_invest_mult": 0.75, "frenzy_willy_ht_size_frac": 0.5, "rsi_adx_multiplier_hard_cap": 2.5}
    assert BK.ticket("FRENZY_WILLY_HT", th) == 0.375
    assert BK.ticket("FRENZY_WILLY_HT", {**th, "frenzy_willy_ht_invest_mult": 0.6}) == 0.6
    assert BK.ticket("FRENZY_WILLY_HT", {**th, "frenzy_willy_ht_invest_mult": 9}) == 2.5          # the engine's cap
    assert BK.ticket("FRENZY_WILLY_HT", {**th, "frenzy_willy_ht_invest_mult": 0}) == 0.375


def test_best_case_settings():
    from best_case import size_settings as SS
    cfg = {"confidence_levels": {"STRONG_BUY": {"leverage": 20}}, "frenzy_willy_invest_mult": 0.75, "frenzy_willy_lev_mult": 0.25,
           "frenzy_willy_ht_size_frac": 1.0, "frenzy_willy_ht_lev_mult": 0.4, "frenzy_willy_ht_invest_mult": 0.6}
    t = SS.today(cfg, SS.HT)
    assert t["inv"] == 0.6 and t["inv_key"] == "frenzy_willy_ht_invest_mult" and t["lev"] == 8
    r = SS.recommend(cfg, SS.HT, 0.5)
    assert r["new"]["inv_key"] == "frenzy_willy_ht_invest_mult" and abs(r["new"]["inv"] - 0.3) < 1e-9 and r["new"]["lev"] == 8


def test_scouts_wording():
    for f, s_ in (("scout_willy_size_669.py", "frenzy_willy_ht_invest_mult 0.75 → 0.5"),
                  ("scout_willy_ht.py", "HT may also have its OWN invest mult"),
                  ("scout_ht_lev8_717.py", "since DL 718 HT's own invest mult")):
        assert s_ in open(os.path.join(ROOT, "scripts", f), encoding="utf-8").read(), f


# ── deep-review fixes (DL 718) ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_engine_min_clamp_with_own_mult_and_small_fraction(monkeypatch):
    """own mult tiny + fraction < 1: the margin is clamped UP to min_investment_size (judged at HT's own size, no ×frac shrink) and the
    fraction is never applied after the clamp."""
    import config as C
    from tests.test_frenzy_willy_ht import _open
    mn = float(C.trading_config.investment.min_investment_size)
    _set(monkeypatch, frenzy_willy_ht_size_frac=0.25, frenzy_willy_ht_invest_mult=0.1, frenzy_willy_ht_lev_mult=0.0)
    r, blocks, h = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True)
    assert r is not None, blocks
    assert h[0][2] >= mn - 1e-6                                                             # ≥ the min, not min × 0.25


def test_engine_stamp_none_willy_invest_reads_one(monkeypatch):
    from tests.test_frenzy_willy_ht import _open
    _set(monkeypatch, frenzy_willy_invest_mult=None, frenzy_willy_ht_invest_mult=0.5, frenzy_willy_ht_lev_mult=0.0)
    _, _, h = _open(monkeypatch, "FOOUSDT", frenzy_willy=True, frenzy_willy_ht=True)
    assert abs(h[0][6] - 0.5) < 1e-6                                                       # 0.5 ÷ (None → 1.0)
    eng = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    assert "_w_inv = max(0.1, min(1.0 if _w_raw is None else float(_w_raw), _inv_cap))" in eng
    assert "_ht_sz_txt = (\"own frenzy_willy_ht_invest_mult, DL 718\"" in eng


def test_book_capacity_non_finite_reads_zero():
    import book_capacity as BK
    th = {"frenzy_willy_invest_mult": 0.75, "frenzy_willy_ht_size_frac": 0.5, "rsi_adx_multiplier_hard_cap": 2.5}
    assert BK.ticket("FRENZY_WILLY_HT", {**th, "frenzy_willy_ht_invest_mult": float("inf")}) == 0.375
    assert BK.ticket("FRENZY_WILLY_HT", {**th, "frenzy_willy_ht_invest_mult": "inf"}) == 0.375


def test_best_case_ht_own_one_rule_and_clamp():
    from best_case import size_settings as SS
    cfg = {"confidence_levels": {"STRONG_BUY": {"leverage": 20}}, "frenzy_willy_invest_mult": 0.75, "frenzy_willy_lev_mult": 0.25,
           "frenzy_willy_ht_size_frac": 1.0, "frenzy_willy_ht_lev_mult": 0.4, "frenzy_willy_ht_invest_mult": 0.75, "rsi_adx_multiplier_hard_cap": 2.5}
    r = SS.recommend(cfg, SS.HT, 2.0)                                                         # 0.75 × 8 × 2 = 12 → > 1 slot → raise HT's OWN lev
    assert r["new"]["lev"] == 12 and r["new"]["inv"] == 1.0 and r["new"]["lev_key"] == "frenzy_willy_ht_lev_mult" and r["new"]["lev_set"] == 0.6
    r = SS.recommend(cfg, SS.HT, 4.0)                                                         # 24 → HT's lev capped at 14× (0.7) → inv stays > 1 slot
    assert r["new"]["lev"] == 14 and "stays above one slot" in r["flag"]
    r = SS.recommend({**cfg, "frenzy_willy_ht_lev_mult": 0}, SS.HT, 2.0)                       # HT on WILLY's lev → the lev is HELD (never moves WILLY)
    assert r["new"]["lev"] == 5 and r["new"]["lev_key"] == "frenzy_willy_lev_mult" and r["new"]["inv"] == 1.5 and "above one slot" in r["flag"]
    r = SS.recommend(cfg, SS.HT, 0.05)                                                        # below the 0.1 floor → clamped, flagged
    assert r["new"]["inv"] == 0.1 and "engine clamps" in r["flag"]
    assert SS.today({**cfg, "frenzy_willy_ht_invest_mult": 9}, SS.HT)["inv"] == 2.5             # today() clamps like the engine


def test_scout_wording_after_review():
    src = open(os.path.join(ROOT, "scripts", "scout_willy_size_669.py"), encoding="utf-8").read()
    assert "HT is independent of WILLY and stays where it is" in src and "frenzy_willy_ht_size_frac = 1.0" in src
    import pandas as pd
    import scout_willy_ht as H
    V2B = int(pd.Timestamp("2026-10-30").value // 1_000_000)
    rows = [dict(o=pd.Timestamp("2026-12-11"), status="CLOSED", es="FRENZY_WILLY_HT", entry_strategy="FRENZY_WILLY_HT", pct=1.0,
                 close_reason="FRENZY_TP", entry_willy_ht_size_frac=0.8)]
    t = " ".join(H.resize_lines(pd.DataFrame(rows), V2B, V2B, frac_now=0.8, invest_now=0.75))
    assert "set frenzy_willy_ht_size_frac to a rung" in t                                    # explicit frac → the fraction advice
    hsrc = open(os.path.join(ROOT, "scripts", "scout_willy_ht.py"), encoding="utf-8").read()
    assert "set frenzy_willy_ht_invest_mult to " in hsrc and "_own_inv = True" in hsrc


def test_text_lines_drop_the_fraction_with_own_mult():
    assert "(turnover-only refusals${Number(m.willy_ht_invest_mult) > 0 ? '' : ' at ×' + (m.willy_ht_size_frac ?? 0.25) + ' size'}" in HTML
    assert "${Number(_bt.frenzy_willy_ht_invest_mult) > 0 ? 'own Inv ×' + _bt.frenzy_willy_ht_invest_mult + ' (DL 718), ' : '×' + (_bt.frenzy_willy_ht_size_frac ?? 0.25) + ' size, '}" in HTML
    assert "${Number(_bt.frenzy_willy_ht_invest_mult) > 0 ? '' : 'HT size ×' + (_bt.frenzy_willy_ht_size_frac ?? 0.5) + ' of WILLY" in HTML
