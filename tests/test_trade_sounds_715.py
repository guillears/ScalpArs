"""🔔 DECISION_LOG 715 — the shared trade-sound engine (static/trade_sounds.js, run in node with a stub AudioContext) and the
dashboard hooks (new open / closed orders from the lists the dashboard already polls)."""
import json
import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "static", "trade_sounds.js")
HTML = open(os.path.join(ROOT, "templates", "index.html")).read()
SRC = open(ENGINE).read()

STUB = """
let clock = 1e6; Date.now = () => clock;
const started = [];
class FakeCtx {
  constructor() { this.state = globalThis.__startState || 'running'; this.currentTime = 0; this.destination = {}; }
  createOscillator() { return { type: '', frequency: { setValueAtTime(v) { this.v = v; }, exponentialRampToValueAtTime() {} },
                                connect() {}, start() { started.push(this.frequency.v); }, stop() {} }; }
  createGain() { return { gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} }, connect() {} }; }
  resume() { if (globalThis.__resumeLag) { return new Promise(r => setTimeout(() => { clock += globalThis.__resumeLag; this.state = 'running'; r(); }, 0)); }
             this.state = 'running'; return Promise.resolve(); }
  suspend() { this.state = 'suspended'; return Promise.resolve(); }
}
globalThis.AudioContext = FakeCtx;
"""


def _node(body):
    script = STUB + f"const T = require({json.dumps(ENGINE)});\n" + body
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_engine_gesture_burst_and_mute():
    r = _node("""
const res = {};
res.beforeGesture = T.play('long');                 // no click yet → silent, no context created
T.unlock();
res.long = T.play('long'); res.longN = started.length;
res.burstOpen = T.play('short');                    // same group within 2 s → one sound
res.close = T.play('win'); res.afterWin = started.length;
clock += 2100;
res.afterBurst = T.play('short');
res.loss = (clock += 2100, T.play('loss'));
res.unknown = (clock += 2100, T.play('nope'));
T.toggle(); res.muted = (clock += 2100, T.play('long')); T.toggle();
res.total = started.length;
process.stdout.write(JSON.stringify(res));
""")
    assert r["beforeGesture"] is False
    assert r["long"] is True and r["longN"] == 2                      # option 5: two notes
    assert r["burstOpen"] is False and r["close"] is True and r["afterWin"] == 5   # B1 win: 3 tones, its own group
    assert r["afterBurst"] is True and r["loss"] is True and r["unknown"] is False and r["muted"] is False
    assert r["total"] == 2 + 3 + 2 + 2


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_suspended_context_plays_only_if_it_resumes_in_time():
    r = _node("""
globalThis.__startState = 'suspended';
T.unlock();                                          // unlock resumes → running
(async () => {
  await Promise.resolve();
  const a = T.play('long'); await new Promise(r => setTimeout(r, 0));
  process.stdout.write(JSON.stringify({ a, n: started.length }));
  process.exit(0);
})();
""")
    assert r["a"] is True and r["n"] == 2


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_same_trade_heard_once_late_resume_and_idle_sleep():
    r = _node("""
const res = {};
T.unlock(); const ctx = null;
res.a = T.play('win', 'NOMUSDT');                    // the terminal hears the close
clock += 15000;
res.b = T.play('win', 'nomusdt');                    // the dashboard sees it 15 s later → refused (same coin + close)
res.c = T.play('long', 'NOMUSDT');                   // an OPEN of the same coin is another sound
clock += 125000;
res.d = T.play('loss', 'NOMUSDT');                   // > 2 min later: a new trade
(async () => {
  await new Promise(r => setTimeout(r, 3100));        // idle: the context sleeps 3 s after the last sound
  res.slept = T._state();
  globalThis.__resumeLag = 2500; clock += 5000;
  const n0 = started.length;
  res.e = T.play('short', 'XUSDT');                  // suspended → resume finishes 2.5 s later → no stale notes
  await new Promise(r => setTimeout(r, 20));
  res.lateNotes = started.length - n0;
  process.stdout.write(JSON.stringify(res)); process.exit(0);
})();
""")
    assert r["a"] is True and r["b"] is False and r["c"] is True and r["d"] is True
    assert r["slept"] == "suspended"
    assert r["e"] is True and r["lateNotes"] == 0


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_dashboard_sound_function_runs():
    i = HTML.index("const _DASH_SOUND_MAX_AGE_MS = 120000;")
    j = HTML.index("async function loadClosedOrders() {")
    fn = HTML[i:j]
    script = """
let now = Date.parse('2026-12-10T12:00:00Z'); Date.now = () => now;
const listeners = {}; const played = [];
const document = { hidden: false, addEventListener(k, f) { listeners[k] = f; } };
const window = { TradeSounds: { play(k, key) { played.push([k, key]); return true; } }, LiveTerminal: { isOpen: () => false } };
""" + fn + """
const iso = s => new Date(now - s * 1000).toISOString().replace('Z', '');   // naive UTC like the API
const o = (id, s, extra) => Object.assign({ id, pair: 'P' + id + 'USDT', opened_at: iso(s), closed_at: iso(s), direction: 'LONG', pnl: 1 }, extra || {});
const k = r => (r.direction === 'SHORT' ? 'short' : 'long');
_dashTradeSound([o(1, 10), o(2, 5, { direction: 'SHORT' })], 'opened_at', k);    // newest first → short
_dashTradeSound([o(3, 300)], 'opened_at', k);                                     // 5 min old → silent
window.LiveTerminal.isOpen = () => true; _dashTradeSound([o(4, 1)], 'opened_at', k); window.LiveTerminal.isOpen = () => false;
document.hidden = true; _dashTradeSound([o(5, 1)], 'opened_at', k); document.hidden = false;
now += 600000; listeners.visibilitychange();                                       // the tab comes back
_dashTradeSound([o(6, 30)], 'opened_at', k);                                      // happened while hidden → silent
_dashTradeSound([o(7, 0.5)], 'opened_at', k);                                     // after the return → plays
process.stdout.write(JSON.stringify(played));
"""
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [["short", "P2USDT"], ["long", "P7USDT"]]


def test_dashboard_hooks():
    assert "function _dashTradeSound(rows, tsField, kindOf)" in HTML
    assert "_DASH_SOUND_MAX_AGE_MS = 120000" in HTML
    assert "window.LiveTerminal.isOpen()" in HTML and "document.hidden" in HTML[HTML.index("function _dashTradeSound"):][:800]
    # new open orders (not the first load) → long / short
    assert "if (_prev) _dashTradeSound((data || []).filter(o => o && o.id != null && !_prev.has(o.id)), 'opened_at'" in HTML
    # new closed orders (not the first load) → win / loss; unknown P&L silent
    assert "if (_cPrev) _dashTradeSound(_rows.filter(o => !_cPrev.has(o.id) && isFinite(parseFloat(o.pnl))), 'closed_at'" in HTML
    # (715 review) the closed-ids baseline is taken BEFORE the empty-list return: the first close after a reset is heard
    body = HTML[HTML.index("async function loadClosedOrders() {"):]
    assert body.index("window._coPrevIds = new Set(_rows.map(o => o.id));") < body.index("if (!data || data.length === 0) {")
    assert "o => (parseFloat(o.pnl) < 0 ? 'loss' : 'win')" in HTML


def test_engine_sounds_are_the_chosen_ones():
    assert "long:  c => { _tone(c, 659.3, 0, 0.25, 'triangle', 0.5); _tone(c, 987.8, 0.13, 0.45, 'triangle', 0.5); }" in SRC
    assert "short: c => { _tone(c, 659.3, 0, 0.25, 'triangle', 0.5); _tone(c, 987.8, 0.13, 0.45, 'triangle', 0.5); }" in SRC   # (756) same as long
    assert "_tone(c, 2093, 0.16, 1.4, 'sine', 0.75)" in SRC and "_tone(c, 330, 0, 0.7, 'triangle', 0.8, 220)" in SRC
    assert "d.addEventListener('pointerdown', unlock, true);" in SRC and "d.addEventListener('click', unlock, true);" in SRC
