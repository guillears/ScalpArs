"""⚖️ Oct-4 Sleeve Sizing table (Liquidity & Risk Caps) — single source of truth for every sleeve's switch + Inv / Lev
multipliers. Pins: each moved input exists ONCE and lives inside the table (old locations keep only a note), the new
Bull-long / Bounce-long inputs are loaded AND saved (D11), the preview's engine mirrors stay in sync, and the balance
endpoint carries the sizing base the preview needs."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = open(os.path.join(ROOT, "templates", "index.html"), encoding="utf-8").read()

MOVED = [
    "config-long-unmatched-quiet-mult", "config-long-unmatched-quiet-lev-mult", "config-long-unmatched-demux-inv-mult",
    "config-long-unmatched-demux-lev-mult", "config-nonexp-calm3d-enabled", "config-nonexp-calm3d-invest-mult",
    "config-nonexp-calm3d-lev-mult", "config-long-cross-ob-narrow-enabled", "config-long-cross-ob-invest-mult",
    "config-long-cross-ob-lev-mult", "config-long-btc-adx-surge-enabled", "config-long-btc-adx-surge-invest-mult",
    "config-long-btc-adx-surge-lev-mult", "config-c1-demux-breadth-enabled", "config-flip-entry-enabled",
    "config-flip-long-enabled", "config-flip-negdi-mult", "config-flip-negdi-lev", "config-flip-tg-shallow-mult",
    "config-flip-tg-shallow-lev", "config-spike-fade-enabled", "config-spike-fade-invest-mult", "config-spike-fade-lev-mult",
    "config-spike-chase-enabled", "config-spike-invest-mult", "config-spike-lev-mult", "config-spike-bounce-enabled",
    "config-spike-bounce-invest-mult", "config-spike-bounce-lev-mult", "config-br-enabled", "config-br-invest-mult",
    "config-br-lev-mult", "config-be-enabled", "config-be-invest-mult", "config-be-lev-mult", "config-sg-long-enabled",
    "config-sg-short-enabled", "config-sg-long-invest-mult", "config-sg-long-lev-mult", "config-sg-short-invest-mult",
    "config-sg-short-lev-mult", "config-fz-long-enabled", "config-fz-invest-mult", "config-fz-lev-mult",
    "config-fz-lev-mult-strong", "config-fz-wide-enabled", "config-fz-wide-invest-mult", "config-fz-wide-lev-mult",
    "config-manual-max-open-positions",
]
NEW = {
    "config-bull-long-enabled": "bull_long_enabled", "config-bull-long-size-mult": "bull_long_size_mult",
    "config-bull-long-lev-mult": "bull_long_lev_mult", "config-bounce-long-enabled": "bounce_long_enabled",
    "config-bounce-long-size-mult": "bounce_long_size_mult", "config-bounce-long-lev-mult": "bounce_long_lev_mult",
}


def _table():
    a = HTML.index("<!-- ===== ⚖️ SLEEVE SIZING")
    b = HTML.index("<!-- BNB Fee Management -->")
    assert a < b and HTML.index("💧 Liquidity &amp; Risk Caps") < a          # inside Liquidity & Risk Caps, above BNB
    return HTML[a:b]


def test_every_sizing_input_lives_once_in_the_table():
    t = _table()
    for _id in MOVED + list(NEW):
        assert HTML.count(f'id="{_id}"') == 1, _id
        assert f'id="{_id}"' in t, f"{_id} not in the Sleeve Sizing table"
    assert HTML.count("→ set in ⚖️ Sleeve Sizing") >= 20                      # old locations keep a pointer note
    for key in ("mom_long", "unm", "quiet", "demux", "calm3d", "crossob", "adxs", "mom_short", "c1", "c1demux", "flip",
                "negdi", "tg", "fade", "chase", "bounce", "bullrun", "bearrun", "sg_long", "sg_short", "bull_long",
                "bounce_long", "fz", "fz_strong", "fzw", "manual"):
        assert t.count(f'data-ss="{key}"') == 1, key
        assert key == "manual" or re.search(rf"(\bS\.{key}\s*=|\['{key}', )", HTML), f"row {key} has no sizing spec"


def test_new_observation_sleeve_inputs_are_loaded_and_saved():
    import config as C
    th = type(C.trading_config.thresholds).model_fields
    import json
    cfgj = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    for _id, key in NEW.items():
        assert key in th and key in cfgj, key                                   # config default + JSON value
        assert HTML.count(f"'{_id}'") >= 1, _id                                 # load / save walk the id
    assert "bull_long_enabled: document.getElementById('config-bull-long-enabled')?.checked === true" in HTML
    assert "bounce_long_enabled: document.getElementById('config-bounce-long-enabled')?.checked === true" in HTML
    assert HTML.count("['config-bounce-long-lev-mult', 'bounce_long_lev_mult', 0.05]") == 2   # load + save share the default


def test_preview_mirrors_engine_constants():
    eng = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    assert "flips now exit via the NORMAL realtime stack" in eng                        # → the preview prices flips at the momentum stop
    assert "target: 'both', stop: momSl, stopNote: momNote, note });" in HTML
    assert "return max(1, int(round(base_leverage * m)))" in eng and "leverage = compose_leverage(leverage, cell_lev_multiplier, apply_lev, base_lev_multiplier)" in eng   # the JS uses Python half-even rounding (compose_leverage, DECISION_LOG 283)
    assert "function _ssPyRound(x)" in HTML and "renderSleeveSizing();" in HTML
    assert "window._ssEquity = Number(data.sizing_equity)" in HTML


def test_balance_endpoint_carries_the_sizing_base():
    src = open(os.path.join(ROOT, "main.py"), encoding="utf-8").read()
    assert src.count('"sizing_equity":') == 2 and src.count('"fee_reserve_burn_usd": round(_fee_reserve_burn_leg(), 2)') == 2
    assert "_fee_res = max(_fee_res, _fee_reserve_burn_leg())" in src           # one burn-leg source for the card and the preview


def test_switchless_cell_rows_follow_their_parent_sleeve():
    """↳ cell rows with no switch of their own (FLIP's NEGDI / Trend-gap, FRENZY_LONG's strong-bar lev) grey + hide with
    their parent row — FLIP OFF left its two cells showing under "Hide inactive sleeves" (operator, 2026-12-09)."""
    assert "const SS_PARENT = { negdi: 'flip', tg: 'flip', fz_strong: 'fz', fzlr: 'fzl' }, ssOff = {}, ssAct = [];" in HTML
    assert "|| !!ssOff[SS_PARENT[k]];" in HTML and "ssOff[k] = rowOff;" in HTML
    assert "const sticky = _ssStickyRows.has(k) || _ssStickyRows.has(SS_PARENT[k]);" in HTML   # caveman: a child keeps its parent's stickiness
    rows = re.findall(r'data-ss="([a-z_0-9]+)"', HTML)
    for child, parent in (("negdi", "flip"), ("tg", "flip"), ("fz_strong", "fz"), ("fzlr", "fzl")):
        assert rows.index(parent) < rows.index(child), child   # the parent renders first, so its OFF state is known


def test_every_switchless_cell_row_has_a_parent_rule():
    """(702 deep review) a future ↳ row with no switch of its own must map to a parent (momentum family / pcells / SS_PARENT)."""
    mom = re.search(r"const MOM_L = \[([^\]]*)\], MOM_S = \[([^\]]*)\]", HTML)
    covered = set(re.findall(r"'([a-z_0-9]+)'", mom.group(1) + mom.group(2))) | {"pcells"}
    covered |= set(re.findall(r"(\w+): '\w+'", re.search(r"const SS_PARENT = \{([^}]*)\}", HTML).group(1)))
    for m in re.finditer(r'<tr data-ss="([a-z_0-9]+)"[^>]*>(.*?)</tr>', HTML, re.S):
        key, row = m.group(1), m.group(2)
        if "↳" not in row[:200] or 'type="checkbox"' in row or "ss-ro-sw" in row or "ss-proxy" in row:
            continue
        assert key in covered, f"↳ row {key} has no switch and no parent rule"


def test_total_line_prices_the_active_sleeves_not_momentum():
    """(703) TOTAL = every slot opened by the ACTIVE row whose stop costs the most, all stopped at once — the old line priced the
    momentum base size (0.7 %) while momentum entries were OFF and today's sleeves cost ≈ 3.7 % a stop (operator, 2026-12-09)."""
    assert "if (!rowOff && r.inv > 0) ssAct.push({" in HTML                                                   # only rows that can trade
    assert "worst case of the active sleeves" in HTML and "TOTAL — no active sleeve: nothing can open." in HTML
    assert "const maxSlots = redeploy ? Math.max(B.maxPos, hardMax) : B.maxPos;" in HTML        # deep review: the engine's count gate (redeploy → hard limit)
    eng = open(os.path.join(ROOT, "services", "trading_engine.py"), encoding="utf-8").read()
    assert "_eff_max_pos = max(_eff_max_pos, getattr(_inv_cfg, 'max_open_positions_hard', _eff_max_pos))" in eng
    assert "Math.max(0, budget - notional)" in HTML and "margin - 0.01 >= minInv" in HTML       # gross cap + partial last position
    assert "all ${B.maxPos} slots filled at the base momentum size" not in HTML
