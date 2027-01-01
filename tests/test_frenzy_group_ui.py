"""🔥 Oct-4 collapsible FRENZY group in "Top Pairs by Volume" (operator): the pinned FRENZY rows fold under one header row.

Pinned: ALWAYS starts collapsed on every page load (no storage read/write — page-session toggle only); the header is highlighted, never
auto-expanded, when a FRENZY pair is READY / just opened a FRENZY or WIDE trade; non-FRENZY rows are untouched; ids unique.
"""
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = open(os.path.join(ROOT, "templates", "index.html")).read()


def test_starts_collapsed_and_never_persisted():
    assert "var _frenzyGroupExpanded = false;" in HTML
    i = HTML.index("var _frenzyGroupExpanded"); j = HTML.index("let _refreshCooldown = null;")
    block = HTML[i:j]
    assert "localStorage" not in block and "sessionStorage" not in block
    # the render only ever reads the flag; nothing outside the toggle assigns it
    assert len(re.findall(r"_frenzyGroupExpanded\s*=[^=]", HTML)) == 2          # the declaration + the toggle
    assert "frenzyMark(_fz)" in HTML                                             # the 🔥 badge on each FRENZY row stays


def test_header_markup_ids_unique():
    for i in ("frenzy-group-header", "frenzy-group-chevron"):
        assert HTML.count(f'id="{i}"') == 1
    assert 'colspan="16"' in HTML[HTML.index('id="frenzy-group-header"'):HTML.index('id="frenzy-group-chevron"')]


def _js():
    s = HTML
    i = s.index("                const _fzIdx = data.map"); j = s.index("                _setHTMLIfChanged(tbody, _rowsHtml);", i)
    k = s.index("        var _frenzyGroupExpanded"); m = s.index("        let _refreshCooldown = null;")
    # ⏳ (684) the armed helpers + the clock they print with (outside the render block)
    h0 = s.index("        const FRENZY_TZ"); h1 = s.index("\n", h0)
    c0 = s.index("        function frenzyOnClock("); c1 = s.index("        function frenzyAgo(", c0)
    w0 = s.index("        function frenzyWillyClock("); w1 = s.index("\n", w0)
    a0 = s.index("        function frenzyArmedList("); a1 = s.index("        function frenzyMark(", a0)
    return s[h0:h1] + "\n" + s[c0:c1] + s[w0:w1] + "\n" + s[a0:a1] + s[k:m], s[i:j]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_render_groups_highlights_without_expanding():
    fn, grp = _js()
    prog = "var window = {};\n" + fn + r"""
function pad(n){return String(n).padStart(2,'0')}
const d = new Date(Date.now() - 3 * 60000);
const d0 = new Date(Date.now() - 40 * 86400000);   // never a fixed date: '01-01 00:00' was recent on New Year's night
const lf = pad(d.getUTCMonth()+1)+'-'+pad(d.getUTCDate())+' '+pad(d.getUTCHours())+':'+pad(d.getUTCMinutes())+' WIDE opened';
function render(data){ const _rowsArr = data.map(p => '<tr' + (p.frenzy ? ' class="frenzy-group-row' + (_frenzyGroupExpanded === true ? '' : ' hidden') + '"' : '') + '>' + p.pair + '</tr>');
""" + grp + r"""
return _rowsHtml; }
const out = {
  calm: render([{pair:'AUSDT', frenzy:{in_state:true, ready:false}}, {pair:'CUSDT'}]),
  ready: render([{pair:'AUSDT', frenzy:{in_state:true, ready:true}}, {pair:'CUSDT'}]),
  just: render([{pair:'AUSDT', open_positions:{long:1}, frenzy:{in_state:false, ready:false, last_fire: lf}}, {pair:'CUSDT'}]),
  // 🩹 (754) the same recent entry already closed → 'just closed', no highlight
  justClosed: render([{pair:'AUSDT', open_positions:{long:0}, frenzy:{in_state:false, ready:false, last_fire: lf}}, {pair:'CUSDT'}]),
  none: render([{pair:'CUSDT'}, {pair:'DUSDT'}]),
  // 🔁 (683) every long sleeve off → counts shown as inert, a READY pair does not light the header; a just-opened trade still does
  off: (window._cachedConfig = {thresholds: {frenzy_long_enabled: false, frenzy_wide_enabled: false, frenzy_lite_enabled: false,
        frenzy_lite_retry_enabled: false, frenzy_willy_enabled: true, frenzy_willy_entry_b: false}},
        render([{pair:'AUSDT', frenzy:{in_state:true, ready:true}}, {pair:'CUSDT'}])),
  offjust: render([{pair:'AUSDT', open_positions:{long:1}, frenzy:{in_state:false, ready:false, last_fire: lf}}, {pair:'CUSDT'}]),
  armed: (window._cachedConfig = {thresholds: {frenzy_willy_enabled: true, frenzy_willy_entry_b: false}},
          render([{pair:'VANAUSDT', frenzy:{pair:'VANAUSDT', in_state:false, ready:false, willy_pending:{trig:'A', armed_ms: Date.now()-60000, exp_ms: Date.now()+40*60000}}},
                  {pair:'XUSDT', frenzy:{pair:'XUSDT', in_state:true, ready:true, willy_pending:{trig:'A', armed_ms: Date.now()-90*60000, exp_ms: Date.now()-60000}}}])),
  armedOpened: render([{pair:'VANAUSDT', open_positions:{long:1}, frenzy:{pair:'VANAUSDT', willy_pending: null, willy_ht_last: lf.replace('WIDE opened', 'WILLY HT A opened')}}]),
  blocked: render([{pair:'VANAUSDT', frenzy:{pair:'VANAUSDT', willy_pending:{trig:'A', exp_ms: Date.now()+40*60000, blocked: true}}}]),
  entryb: (window._cachedConfig = {thresholds: {frenzy_willy_enabled: true}}, render([{pair:'AUSDT', frenzy:{in_state:true, ready:true}}])),
  old: _frenzyJustOpened({last_fire: pad(d0.getUTCMonth()+1)+'-'+pad(d0.getUTCDate())+' 00:00 opened'}),
  refused: _frenzyJustOpened({last_fire: lf.replace('WIDE opened', 'refused: slots')}),
};
console.log(JSON.stringify(out));
"""
    import json
    r = json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True).stdout)
    assert '🔥 FRENZY pairs (1) · 1 ON · 0 READY' in r["calm"] and 'bg-orange-500/10' in r["calm"]
    assert r["calm"].index('frenzy-group-header') < r["calm"].index('AUSDT') < r["calm"].index('CUSDT')
    assert '<tr class="frenzy-group-row hidden">AUSDT</tr>' in r["calm"] and '<tr>CUSDT</tr>' in r["calm"]
    for k in ("ready", "just"):                                                   # highlighted, still collapsed
        assert 'bg-emerald-500/15' in r[k] and 'frenzy-group-row hidden' in r[k] and 'aria-expanded="false"' in r[k]
    assert '1 just opened' in r["just"] and 'just closed' not in r["just"]
    assert '1 just closed' in r["justClosed"] and 'just opened' not in r["justClosed"] and 'bg-orange-500/10' in r["justClosed"] and 'animate-pulse' not in r["justClosed"]
    assert r["none"] == '<tr>CUSDT</tr><tr>DUSDT</tr>'                           # no FRENZY pair → no header, rows unchanged
    assert r["old"] is False and r["refused"] is False
    # 🔁 (683) → ⏳ (684): all ON / READY readers off → the header shows the WILLY / HT armed state instead, never the dead counts
    assert "nothing armed" in r["off"] and " ON · " not in r["off"] and "READY</" not in r["off"] and "bg-orange-500/10" in r["off"] and "animate-pulse" not in r["off"]
    assert "⏳ 1 armed · VANA until " in r["armed"] and "XUSDT" not in r["armed"].split("armed · ")[1].split("<")[0] and "bg-emerald-500/15" in r["armed"]
    assert " ON · " not in r["armed"] and "armed · VANA" not in r["armedOpened"] and "1 just opened" in r["armedOpened"]
    assert "⏳ 1 armed · VANA until " in r["blocked"] and "(blocked: hold / slots / pair held)" in r["blocked"] and "bg-orange-500/10" in r["blocked"]
    assert "bg-emerald-500/15" in r["offjust"] and "1 just opened" in r["offjust"]
    assert "1 ON · 1 READY" in r["entryb"] and "nothing armed" not in r["entryb"] and "bg-emerald-500/15" in r["entryb"]   # → ON / READY shown   # entry B unset = engine default ON


def test_willy_pending_view_reads_engine_map():
    """⏳ (684 review) the armed state comes from the engine's live pending map, never the flag's one-pass-stale copy."""
    import main as M
    eng = M.trading_engine
    old = getattr(eng, '_fz_willy_pending', None)
    try:
        eng._fz_willy_pending = {"VANAUSDT": dict(trig="A", armed=1000, exp=5000, blocked=True)}
        assert M._willy_pending_view("VANAUSDT") == dict(trig="A", armed_ms=1000, exp_ms=5000, blocked=True)
        assert M._willy_pending_view("XUSDT") is None                      # refused / opened / expired = gone from the map
        v = M._frenzy_flag_view(dict(pair="XUSDT", spike_ts=0, willy_pending=dict(trig="A", armed_ms=1, exp_ms=9e15)))
        assert v["willy_pending"] is None                                  # a stale flag copy is never shown
    finally:
        eng._fz_willy_pending = old
