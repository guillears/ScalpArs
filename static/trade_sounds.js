/* 🔔 Trade sounds (DECISION_LOG 714 terminal · 715 dashboard) — ONE engine for the Live Terminal and the dashboard.
 *
 *   order OPENED : two rising notes — the SAME sound for long and short (DECISION_LOG 756, operator 12-14; was falling = short)
 *   order CLOSED : coin = win (P&L ≥ 0) · low knock = loss      (B1)
 *
 * Web Audio oscillators, no files. Browsers allow audio only after a gesture: the first click / tap anywhere on the page
 * creates the context; play() never creates one. One sound per group (open / close) per 2 s for the whole page, so the two
 * views can never double-play. The audio thread sleeps 3 s after the last sound; a suspended context never queues notes on
 * a frozen clock (they would all sound at the next click). 🔔 / 🔕 in the header, remembered per browser ('ltSound').
 * Callers decide WHEN (live, fresh, on screen); this file only decides HOW and HOW OFTEN.
 */
(function (root) {
  "use strict";
  const BURST_MS = 2000, IDLE_MS = 3000, SAME_TRADE_MS = 120000;
  let ctx = null, on = true, idleT = null;
  const last = { open: 0, close: 0 };
  // (715 review) the SAME trade is heard once: the terminal (live log, ~1 s) and the dashboard (its polls, ≤ 15 s later) can both
  // see one open / close when the operator switches views in between → key = coin + open / close, refused again for 2 min
  const heard = new Map();
  try { on = localStorage.getItem('ltSound') !== 'off'; } catch (e) { /* private mode */ }

  function _quiet(p) { if (p && p.catch) p.catch(() => {}); }   // old WebKit resume() / suspend() return no promise
  function _ctx(create) {
    if (!ctx && create) {
      const AC = root.AudioContext || root.webkitAudioContext;
      if (AC) { try { ctx = new AC(); } catch (e) { ctx = null; } }
    }
    return ctx;
  }
  function _tone(c, freq, start, dur, type, peak, endFreq) {
    const o = c.createOscillator(), g = c.createGain(), t = c.currentTime + start;
    o.type = type; o.frequency.setValueAtTime(freq, t);
    if (endFreq) o.frequency.exponentialRampToValueAtTime(endFreq, t + dur);
    g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(peak * 0.7, t + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g); g.connect(c.destination); o.start(t); o.stop(t + dur + 0.05);   // two calls: old WebKit connect() returns nothing
  }
  const SOUNDS = {
    long:  c => { _tone(c, 659.3, 0, 0.25, 'triangle', 0.5); _tone(c, 987.8, 0.13, 0.45, 'triangle', 0.5); },
    short: c => { _tone(c, 659.3, 0, 0.25, 'triangle', 0.5); _tone(c, 987.8, 0.13, 0.45, 'triangle', 0.5); },   // (756) = long
    win:   c => { _tone(c, 1567.98, 0, 0.18, 'square', 0.16); _tone(c, 2093, 0.16, 1.4, 'sine', 0.75); _tone(c, 4186, 0.16, 0.6, 'sine', 0.14); },
    loss:  c => { _tone(c, 330, 0, 0.7, 'triangle', 0.8, 220); _tone(c, 165, 0, 0.7, 'sine', 0.6, 120); },
  };

  // (715 review) suspend from any live state — a resume still pending from the muting click must not leave it running
  function sleep() { if (ctx && ctx.state !== 'closed') { try { _quiet(ctx.suspend()); } catch (e) { /* */ } } }
  function _armIdle() { if (idleT) clearTimeout(idleT); idleT = setTimeout(() => { idleT = null; sleep(); }, IDLE_MS); }
  function play(kind, tradeKey) {
    if (!on || !SOUNDS[kind]) return false;
    const group = (kind === 'long' || kind === 'short') ? 'open' : 'close', now = Date.now();
    if (tradeKey) {
      const k = String(tradeKey).toUpperCase() + '|' + group, seen = heard.get(k);
      if (seen != null && now - seen < SAME_TRADE_MS) return false;
      heard.set(k, now);                       // also when the burst limit swallows it: never heard late from the other view
      if (heard.size > 200) for (const [kk, t] of heard) { if (now - t >= SAME_TRADE_MS) heard.delete(kk); }
    }
    if (now - last[group] < BURST_MS) return false;
    const c = _ctx(false);
    if (!c) return false;                      // no click on the page yet → the browser would refuse; stay silent
    last[group] = now;
    const go = () => {
      try { SOUNDS[kind](c); } catch (e) { /* a sound bug never breaks the page */ }
      _armIdle();
    };
    if (c.state === 'running') { go(); return true; }
    let p;
    try { p = c.resume(); } catch (e) { return false; }
    if (p && p.then) _quiet(p.then(() => { if (c.state === 'running' && Date.now() - now < BURST_MS) go(); }));
    return true;
  }
  // every click wakes the context (a gesture keeps it allowed) and re-arms the 3-s sleep: it never runs idle (DL 705)
  function unlock() {
    if (!on) return;
    const c = _ctx(true);
    if (!c) return;
    if (c.state === 'suspended') { try { _quiet(c.resume()); } catch (e) { /* */ } }
    _armIdle();
  }
  function paint() {
    const b = root.document && root.document.getElementById('trade-sound-btn');
    if (!b) return;
    b.textContent = on ? '🔔' : '🔕';
    b.title = on ? 'Trade sounds ON — order opened: 2 rising notes (long or short) · closed: coin = win, knock = loss. '
                 + 'Plays on the dashboard and the Live Terminal while this browser tab is visible (the browser needs one click on the page first). Click to mute.'
                 : 'Trade sounds OFF. Click to turn on.';
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  function toggle() {
    on = !on;
    try { localStorage.setItem('ltSound', on ? 'on' : 'off'); } catch (e) { /* private mode */ }
    paint();
    if (on) unlock(); else sleep();
  }
  function isOn() { return on; }

  const api = { play, unlock, sleep, paint, toggle, isOn, BURST_MS, IDLE_MS, _state: () => (ctx ? ctx.state : null) };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.TradeSounds = api;
  if (root.document) {
    const d = root.document;
    // the first click / tap anywhere on the page unlocks audio (pointerdown for mouse, click for iOS taps)
    d.addEventListener('pointerdown', unlock, true);
    d.addEventListener('click', unlock, true);
    const wire = () => { const b = d.getElementById('trade-sound-btn'); if (b) b.addEventListener('click', toggle); paint(); };
    if (d.readyState === 'loading') d.addEventListener('DOMContentLoaded', wire); else wire();
  }
})(typeof window !== 'undefined' ? window : globalThis);
