/* Live Terminal — client-side controller.
 *
 * Connects to /api/terminal/stream (SSE), receives events, renders the
 * phosphor-green terminal UI: feed, radar, ticker, heatmap, status bar,
 * positions panel. All purely additive; does not touch any dashboard code.
 *
 * Public API (called from index.html toggle):
 *   LiveTerminal.show()   — switch into terminal view (plays boot once per tab)
 *   LiveTerminal.hide()   — return to dashboard
 *   LiveTerminal.toggle() — switch
 */
(function () {
  "use strict";

  const MAX_FEED_ROWS = 200;
  const MAX_HEATMAP_BARS = 60;
  const KATAKANA_CHARS = "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎ0123456789";
  const KERNEL_BOOT_LINES = [
    "[0000.000] scalpars kernel v2.4.1-prod            [OK]",
    "[0000.012] initializing event subsystem           [OK]",
    "[0000.041] registering log handler                [OK]",
    "[0000.067] ring buffer maxlen=500 thread-safe     [OK]",
    "[0000.094] sse stream /api/terminal/stream        [OK]",
    "[0000.112] websocket handshake                    [OK]",
    "[0000.148] subscribing to __SYMBOLS__ symbols     [OK]",
    "[0000.171] heartbeat interval 3000ms              [OK]",
    "[0000.195] regime detector loaded                 [OK]",
    "[0000.241] auth tokens validated                  [OK]",
    "[0000.255] > scalpars ready · trading live"
  ];
  const BOOT_DURATION_MS = 2500;

  // ─── State ─────────────────────────────────────────────────────────────
  const state = {
    eventSource: null,
    bootShown: false,
    inTerminal: false,
    // ev/min rolling — events in the last 60s
    evTimes: [],
    // heatmap — array of {sec: epoch, count: number}, length cap 60
    heat: Array.from({ length: MAX_HEATMAP_BARS }, (_, i) => ({ sec: 0, count: 0 })),
    heatMaxRecent: 1,
    // ticker pairs
    // scan crawl
    scanCycle: 0,
    scanTotal: 50,
    scanCurrent: 0,
    scanCurrentPair: '',
    // radar — { symbol: { angle, brightness, state, lastSweepHit } }
    // Persistent across the session. State: 'dim' | 'bright' | 'amber' | 'reject'
    radarBlips: new Map(),
    radarSweepAngle: 0,             // current sweep angle (rad), driven by rAF
    radarSweepStarted: 0,           // performance.now() reference
    radarSymbolEvents: [],          // {ts, symbol} for last 60s — drives score
    radarRejectFlash: new Map(),    // symbol → expiry timestamp (ms)
    // positions — { symbol: { pnl_pct, direction } }
    positions: new Map(),
    // last closed trade (most recent EXIT seen) — drives positions waiting state
    lastClosed: null,               // { symbol, pnl_pct, at }
    // filter funnel — last parsed values, drives funnel panel
    funnel: {
      totalBinance: null,
      afterNewListing: null,
      afterAlpha: null,
      afterBlacklist: null,
      active: null,
      excludedNewListing: 0,
      excludedAlpha: 0,
      excludedBlacklist: 0,
    },
    // equity curve — cumulative pnl history from EXIT events
    equityHistory: [],   // {ts, cum_pnl}
    cumPnl: 0,
    // regime tracking for change banner
    lastSeenRegime: null,
    // activity pulse throttle
    lastPulseAt: 0,
    // 📟 (706) LAT = median delay bot log line → this screen (ms), measured per event; null = not measured yet ("—")
    latencyMs: null,
    // health
    health: { ws: true, api: true, log: true, ex: true },
    // bot state from heartbeat
    botState: {},
    // stats
    tradesToday: 0,
    pnlToday: 0,
    winsToday: 0,
    closedTrades: 0,
    // alert banner
    alertActive: false,
  };

  // ─── DOM hooks ─────────────────────────────────────────────────────────
  let elView, elFeed, elLatencyBar, elLatencyText,
    elConstellation, elEvMin, elScanCrawlBar, elScanCrawlText, elCycleNum,
    elRadarSvg, elPosBody, elHeatmap, elFooterStats, elBoot,
    elBootLines, elAlertBanner, elAlertMsg, elKatakana, elHbDot,
    elFeedPulse, elRegimeBanner, elFunnelBody, elEquityCurve,
    elHeatCompassSvg, elHcPanel, elHcFootLean, elHcFootRegime, elHcFootPressure;
  let _hcLastBeatAt = 0;

  // ─── Public API ────────────────────────────────────────────────────────
  function show() {
    if (state.inTerminal) return;
    state.inTerminal = true;
    document.body.classList.add('lt-mode');
    elView.style.display = '';
    document.getElementById('dashboard-view').style.display = 'none';
    setNavActive('terminal');
    if (!state.bootShown) {
      playBoot();
      state.bootShown = true;
    }
    ltSound.wake();       // 🔔 (714) the nav click is a gesture: resume an already-unlocked context
    _loadHistory();       // 🧾 (707) once per page: the last 24 h of decisions for the tape
    _loadEncore();        // 🔁💰 (708) ENCORE armed setups now (then every 30 s while on screen)
    connect();
    syncRealPositions();  // immediate authoritative populate on entering terminal
    updateFooterStats();  // (705) painted only while the terminal is open
  }

  function hide() {
    if (!state.inTerminal) return;
    state.inTerminal = false;
    document.body.classList.remove('lt-mode');
    elView.style.display = 'none';
    document.getElementById('dashboard-view').style.display = '';
    setNavActive('dashboard');
    disconnect();
    ltSound.sleep();      // 🔔 (714) no audio thread while the terminal is closed
  }

  function toggle() { state.inTerminal ? hide() : show(); }

  function setNavActive(which) {
    const btnDash = document.getElementById('lt-nav-dashboard');
    const btnTerm = document.getElementById('lt-nav-terminal');
    if (btnDash && btnTerm) {
      btnDash.classList.toggle('active', which === 'dashboard');
      btnTerm.classList.toggle('active', which === 'terminal');
    }
  }

  // ─── SSE connection ────────────────────────────────────────────────────
  function connect() {
    if (state.eventSource) return;
    try {
      const es = new EventSource('/api/terminal/stream');
      state.eventSource = es;

      es.onmessage = (ev) => { handleEvent(JSON.parse(ev.data), false); };
      es.addEventListener('replay', (ev) => { handleEvent(JSON.parse(ev.data), true); });
      // 📟 (706) the old server_time "latency" (local gap + 25 ms + random) is gone — LAT is measured per event in _realOnEvent
      es.onerror = () => {
        // Browser will auto-retry. Mark log dot unhealthy until reconnect.
        state.health.log = false;
        updateConstellation();
      };
    } catch (err) {
      console.warn('[LiveTerminal] SSE connect failed:', err);
    }
  }

  function disconnect() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
  }

  // ─── Event router ──────────────────────────────────────────────────────
  // (705 deep review) a hide → show reconnect replays the last 200 events again: drop what this page already saw (ordered by the
  // server's own clock, so a bot restart that resets the event ids does not hide new events)
  let _lastSeen = { ts: 0, id: 0 };
  function handleEvent(evt, isReplay) {
    if (!evt) return;
    if (evt.tag !== 'HEARTBEAT') {
      const t = Number(evt.ts) || 0, id = Number(evt.id) || 0;
      if (t < _lastSeen.ts || (t === _lastSeen.ts && id <= _lastSeen.id)) return;
      _lastSeen = { ts: t, id };
      _realOnEvent(evt, isReplay);
    }
    // Track ev/min
    state.evTimes.push(evt.ts * 1000);
    const cutoff = Date.now() - 60000;
    while (state.evTimes.length > 0 && state.evTimes[0] < cutoff) state.evTimes.shift();
    tickHeatmap(evt.ts);

    // HEARTBEAT — update bot state, health, positions panel
    if (evt.tag === 'HEARTBEAT') {
      if (evt.hb) {
        if (evt.hb.state) {
          // Detect regime change for banner + glitch (May 18)
          const newRegime = evt.hb.state.regime;
          if (state.lastSeenRegime && newRegime && newRegime !== state.lastSeenRegime) {
            showRegimeBanner(state.lastSeenRegime, newRegime);
            triggerRegimeGlitch();
          }
          if (newRegime) state.lastSeenRegime = newRegime;
          state.botState = evt.hb.state;
        }
        if (evt.hb.health) { state.health = evt.hb.health; updateConstellation(); }
        updatePositionsPanel();
        updateFooterStats();
        if (evt.hb.state) updateHeatCompass(evt.hb.state);
        if (evt.hb.state) renderGateWall(evt.hb.state.gates);
        if (evt.hb.state) { real.sys = evt.hb.state.sys || {}; updateRealStats(); }
        if (evt.hb.state) renderWatching(evt.hb.state.watching);
        if (!isReplay) ltSound.clock(evt.ts);           // 🔔 (714) sound age on the server clock
        if (!isReplay) _latSample(evt);                 // (706 review) a steady LAT sample every 3 s, also when the log is quiet
        state.health.log = true;
        updateConstellation();
      }
      return;
    }

    // Track ALL symbols mentioned in the event for the radar frequency score
    // and top-scans list.  Skip filter-out lines (excluded / Blacklist /
    // "filter:") so the radar reflects pairs we're actively scanning, not
    // pairs we just filtered away.  Multi-symbol messages contribute every
    // symbol — previously only the first match was captured.
    if (!isReplay) {
      const msg = evt.msg || '';
      const isFilterOut = /\b(excluded|Blacklist active|new-listing filter|Alpha-subtype filter)\b/i.test(msg);
      if (!isFilterOut) {
        const allSyms = msg.match(/\b[A-Z0-9]{2,15}USDT\b/g);
        if (allSyms && allSyms.length > 0) {
          const now = Date.now();
          for (const sym of allSyms) {
            state.radarSymbolEvents.push({ ts: now, symbol: sym });
          }
          const cutoff = now - 60000;
          while (state.radarSymbolEvents.length > 0 && state.radarSymbolEvents[0].ts < cutoff) {
            state.radarSymbolEvents.shift();
          }
        } else if (evt.symbol) {
          // Fallback: at least record the parsed primary symbol
          state.radarSymbolEvents.push({ ts: Date.now(), symbol: evt.symbol });
        }
      }
    }
    // Reject flash on radar — always honor parsed primary symbol (REJECT
    // category by definition mentions the rejected pair).
    if (evt.category === 'REJECT' && evt.symbol) {
      state.radarRejectFlash.set(evt.symbol, Date.now() + 1000);
    }
    // Filter funnel parsing — only [BINANCE] and [SCAN] tags carry the relevant lines
    if (evt.tag === 'BINANCE' || evt.tag === 'SCAN') {
      parseFilterFunnel(evt.msg || '');
    }

    // the scan crawl is painted by _realOnEvent from the [SCAN] lines (📟 706: real pairs, not a count of log lines)

    // ENTRY — open position tracking
    if (evt.category === 'ENTRY' && evt.symbol) {
      // Track open position (we won't know P&L yet — just placeholder)
      const dir = evt.side || 'LONG';
      state.positions.set(evt.symbol, { pnl_pct: 0, direction: dir });
      updatePositionsPanel();
    }

    // EXIT — read pnl_pct from kv, increment stats, append equity curve
    if (evt.category === 'EXIT' && evt.symbol) {
      const pnlPct = parseFloat(evt.kv?.pnl_pct ?? evt.kv?.pnl ?? '0');
      const isWin = isFinite(pnlPct) ? pnlPct > 0 : null;
      if (!isReplay) {
        state.closedTrades += 1;
        if (isWin === true) {
          state.winsToday += 1;
          state.pnlToday += pnlPct;
        } else if (isWin === false) {
          state.pnlToday += pnlPct;
        }
        // Equity curve history (live trades only — replay would distort timestamps)
        if (isFinite(pnlPct)) {
          state.cumPnl += pnlPct;
          state.equityHistory.push({ ts: evt.ts * 1000, cum_pnl: state.cumPnl });
          if (state.equityHistory.length > 200) state.equityHistory.shift();
        }
      }
      // Record last-closed for positions waiting state
      if (isFinite(pnlPct)) {
        state.lastClosed = {
          symbol: evt.symbol,
          pnl_pct: pnlPct,
          at: evt.ts * 1000,
        };
      }
      state.positions.delete(evt.symbol);
      updatePositionsPanel();
      updateFooterStats();
    }

    // ERROR/CRITICAL — flash + alert banner
    if ((evt.level === 'ERROR' || evt.level === 'CRITICAL') && !isReplay) {
      triggerAlert(evt);
    }

    // Render: the decision tape always; the raw log keeps a 200-event buffer and only builds DOM while it is on screen
    if (evt.tag !== 'HEARTBEAT') {
      tapeIngest(evt, isReplay);
      rawBuf.push(evt);
      if (rawBuf.length > MAX_FEED_ROWS) rawBuf.shift();
      if (feedView === 'raw') appendFeedRow(evt, isReplay);
    }
  }

  // (705) every decorative timer runs only while the terminal is on screen: the view is open AND the browser tab is visible
  function _onScreen() { return state.inTerminal && !document.hidden; }

  // ─── 🧾 Decision tape + 🧱 gate wall (DECISION_LOG 705) ───────────────
  // The tape (static/lt_tape.js, pure) folds the raw stream into one row per decision; the raw log stays one click away.
  // CPU: no timers, no animation — the tape and the wall repaint only when an event / a heartbeat arrives.
  const MAX_TAPE_ROWS = 300;
  const rawBuf = [];
  let feedView = 'tape', tape = null, elTape = null, elGateBody = null, elRefusalBody = null;
  let _gates = [], _gateSig = '', _refSig = '';
  // the replayed history arrives BEFORE the first heartbeat (which says whether momentum is switched off) → hold the tape until
  // that heartbeat, or 6 s at most, so the momentum scans fold the same way on a reload as live
  let _gatesKnown = false, _tapeHold = [], _tapeHoldTimer = null;
  // 🧾 (707) the 24 h PRE-FILL (/api/terminal/history: the bot's own decision tables) is folded in with the held live events, by time
  let _histState = 'none', _histEvents = [], _gatesSeen = false;
  function _loadHistory() {
    if (_histState !== 'none') return;
    _histState = 'loading';
    const ctl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
    if (ctl) setTimeout(() => ctl.abort(), 5000);      // (707 review) never outlasts the 6 s hold — a late pre-fill would be lost
    if (!_tapeHoldTimer && !_gatesKnown) _tapeHoldTimer = setTimeout(_releaseTape, 6000);
    fetch('/api/terminal/history?hours=24', ctl ? { signal: ctl.signal } : undefined).then(r => (r.ok ? r.json() : [])).then(a => { _histEvents = Array.isArray(a) ? a : []; })
      .catch(() => { _histEvents = []; })
      .finally(() => { _histState = 'done'; if (_gatesSeen && !_gatesKnown) _releaseTape(); });
  }
  const tapeRowEls = new Map();

  function _gateState(key) { const g = _gates.find(x => x && x.key === key); return g ? g.state : null; }

  function initTape() {
    elTape = document.getElementById('lt-tape');
    elGateBody = document.getElementById('lt-gate-body');
    elRefusalBody = document.getElementById('lt-refusal-body');
    if (window.LTTape) {
      tape = window.LTTape.create({ momentumOff: side => _gateState(side === 'SHORT' ? 'veto_short' : 'veto_long') === 'off' });
    }
    const bT = document.getElementById('lt-view-tape'), bR = document.getElementById('lt-view-raw');
    if (bT) bT.addEventListener('click', () => setFeedView('tape'));
    if (bR) bR.addEventListener('click', () => setFeedView('raw'));
    // 🔔 (714) trade sounds: the toggle + the first click anywhere in the terminal unlocks audio (browser rule)
    const bS = document.getElementById('lt-sound');
    if (bS) bS.addEventListener('click', () => ltSound.toggle());
    ltSound.paint();
    const view = document.getElementById('live-terminal-view');
    if (view) { view.addEventListener('pointerdown', () => ltSound.unlock()); view.addEventListener('click', () => ltSound.unlock()); }   // click: iOS taps
    let v = 'tape';
    try { v = localStorage.getItem('ltFeedView') === 'raw' ? 'raw' : 'tape'; } catch (e) { /* private mode */ }
    setFeedView(v);
  }

  function setFeedView(v) {
    feedView = v === 'raw' ? 'raw' : 'tape';
    try { localStorage.setItem('ltFeedView', feedView); } catch (e) { /* private mode */ }
    const bT = document.getElementById('lt-view-tape'), bR = document.getElementById('lt-view-raw');
    if (bT) bT.classList.toggle('active', feedView === 'tape');
    if (bR) bR.classList.toggle('active', feedView === 'raw');
    if (elTape) elTape.style.display = feedView === 'tape' ? '' : 'none';
    if (elFeed) elFeed.style.display = feedView === 'raw' ? '' : 'none';
    if (feedView === 'raw' && elFeed) {          // rebuild the raw log from its buffer (no type-on: history)
      elFeed.querySelectorAll('.lt-feed-row').forEach(r => r.remove());
      for (const e of rawBuf) appendFeedRow(e, true, true);
      elFeed.scrollTop = elFeed.scrollHeight;   // one layout read for the whole rebuild
    }
    if (feedView === 'tape' && elTape) elTape.scrollTop = elTape.scrollHeight;
  }

  function _hms(ms) {
    const d = new Date(ms), t = new Date();
    const day = d.toDateString() === t.toDateString() ? '' : pad(d.getDate()) + '/' + pad(d.getMonth() + 1) + ' ';   // (707) pre-fill rows of yesterday
    return day + pad(d.getHours()) + ':' + pad(d.getMinutes()) + (day ? '' : ':' + pad(d.getSeconds()));
  }

  function _tapeRowEl(row) {
    const el = document.createElement('div');
    el.className = 'lt-tape-row k-' + row.kind.replace(/\s+/g, ' k-') + (row.dim ? ' dim' : '');
    el.dataset.id = row.id;
    el.innerHTML = `<span class="tt">${_hms(row.ts)}</span><span class="ti">${escapeText(row.icon)}</span>`
      + `<span class="tl">${escapeText(row.title)}</span><span class="tn"></span>`
      + (row.detail ? `<span class="td">${escapeText(row.detail)}</span>` : '');
    tapeRowEls.set(row.id, el);
    return el;
  }

  function tapeIngest(evt, isReplay) {
    if (!tape || !elTape) return;
    if (!_gatesKnown) {
      _tapeHold.push(evt);
      if (!_tapeHoldTimer) _tapeHoldTimer = setTimeout(_releaseTape, 6000);
      return;
    }
    _tapeApply(evt, false, !isReplay);
  }

  function _releaseTape() {
    if (_gatesKnown) return;
    _gatesKnown = true;
    if (_tapeHoldTimer) { clearTimeout(_tapeHoldTimer); _tapeHoldTimer = null; }
    const held = _tapeHold; _tapeHold = [];
    // history stops where the live replay starts (the same decision is never shown twice); then everything in time order
    // a table row's time (bar close / fill) can precede its log line by up to ~a minute: within 3 min of the cut, a coin the replay
    // already carries is left to the replay (no double row)
    const cut = held.length ? Math.min(...held.map(e => Number(e.ts) || Infinity)) : Infinity;
    const heldSyms = new Set(held.map(e => e.symbol).filter(Boolean));
    const hist = _histEvents.filter(e => { const t = Number(e.ts) || 0; return t < cut && !(t > cut - 180 && heldSyms.has(e.symbol)); });
    _histEvents = [];
    for (const e of hist.concat(held).sort((a, b) => (Number(a.ts) || 0) - (Number(b.ts) || 0))) _tapeApply(e, true);
    if (elTape) elTape.scrollTop = elTape.scrollHeight;    // one layout for the whole fold
  }

  function _tapeApply(evt, bulk, live) {
    let ops;
    try { ops = tape.ingest(evt); } catch (e) { return; }   // a tape bug never breaks the terminal
    if (!ops || !ops.length) return;
    const nearBottom = bulk ? false : elTape.scrollHeight - elTape.scrollTop - elTape.clientHeight < 60;
    const frag = document.createDocumentFragment();
    for (const o of ops) {
      if (o.op === 'add' && o.row.sound && live && !bulk) ltSound.play(o.row.sound, evt.ts);
      if (o.op === 'add') frag.appendChild(_tapeRowEl(o.row));
      else if (o.op === 'replace') {
        const old = tapeRowEls.get(o.id);
        if (old) { old.remove(); tapeRowEls.delete(o.id); }
        frag.appendChild(_tapeRowEl(o.row));
      } else if (o.op === 'repeat') {
        const el = tapeRowEls.get(o.id);
        if (el) {
          const n = el.querySelector('.tn'), t = el.querySelector('.tt');
          if (n) n.textContent = '×' + o.n;
          if (t) t.textContent = _hms(o.ts);
        } else tape.forget(o.id);            // the row was evicted: the next repeat starts a new one
      }
    }
    elTape.appendChild(frag);
    while (elTape.childElementCount > MAX_TAPE_ROWS) {
      const f = elTape.firstElementChild;
      tapeRowEls.delete(Number(f.dataset.id));
      tape.forget(Number(f.dataset.id));
      f.remove();
    }
    if (nearBottom) elTape.scrollTop = elTape.scrollHeight;
  }

  // ─── 🔔 Trade sounds (DECISION_LOG 714) ── a new order: two notes, rising = long, falling = short (option 5); a close: one coin = win,
  // one low knock = loss (B1). Only LIVE tape rows while the terminal is on screen (never the 24 h pre-fill, a reconnect replay or a
  // hidden tab), only events < 60 s old, one sound per kind per 2 s (a burst of fills / closes = one sound). Web Audio oscillators: no
  // files, no timers; the AudioContext is created on the first click in the terminal (browsers allow sound only after a gesture) and
  // suspended while the terminal is hidden and 3 s after the last sound. 🔔 / 🔕 in the tape toolbar, remembered per browser.
  const ltSound = (function () {
    const BURST_MS = 2000, MAX_AGE_S = 60;
    const IDLE_MS = 3000;                      // the audio thread sleeps 3 s after the last sound (nothing runs idle, DL 705)
    let ctx = null, on = true, last = { open: 0, close: 0 }, skew = 0, idleT = null;
    try { on = localStorage.getItem('ltSound') !== 'off'; } catch (e) { /* private mode */ }
    function _ctx(create) {
      if (!ctx && create) {
        const AC = window.AudioContext || window.webkitAudioContext;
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
    function _quiet(p) { if (p && p.catch) p.catch(() => {}); }   // old WebKit resume() / suspend() return no promise
    const SOUNDS = {
      long:  c => { _tone(c, 659.3, 0, 0.25, 'triangle', 0.5); _tone(c, 987.8, 0.13, 0.45, 'triangle', 0.5); },
      short: c => { _tone(c, 987.8, 0, 0.25, 'triangle', 0.5); _tone(c, 659.3, 0.13, 0.45, 'triangle', 0.5); },
      win:   c => { _tone(c, 1567.98, 0, 0.18, 'square', 0.16); _tone(c, 2093, 0.16, 1.4, 'sine', 0.75); _tone(c, 4186, 0.16, 0.6, 'sine', 0.14); },
      loss:  c => { _tone(c, 330, 0, 0.7, 'triangle', 0.8, 220); _tone(c, 165, 0, 0.7, 'sine', 0.6, 120); },
    };
    function play(kind, evtTs) {
      if (!on || !SOUNDS[kind] || !_onScreen()) return;
      const ts = Number(evtTs);
      if (!isFinite(ts) || Date.now() / 1000 - skew - ts > MAX_AGE_S) return;   // age on the SERVER clock (heartbeat skew)
      const group = (kind === 'long' || kind === 'short') ? 'open' : 'close', now = Date.now();
      if (now - last[group] < BURST_MS) return;
      const c = _ctx(false);
      if (!c) return;                          // no click in the terminal yet → the browser would refuse; stay silent
      last[group] = now;
      const go = () => {
        try { SOUNDS[kind](c); } catch (e) { /* a sound bug never breaks the terminal */ }
        if (idleT) clearTimeout(idleT);
        idleT = setTimeout(() => { idleT = null; sleep(); }, IDLE_MS);
      };
      if (c.state === 'running') { go(); return; }
      // a suspended context: play only if it resumes within the burst window — never schedule notes on a frozen clock that would
      // all sound later at the next click (Safari without a fresh gesture)
      let p;
      try { p = c.resume(); } catch (e) { return; }
      if (p && p.then) _quiet(p.then(() => { if (c.state === 'running' && Date.now() - now < BURST_MS) go(); }));
    }
    function unlock() { if (!on) return; const c = _ctx(true); if (c && c.state === 'suspended') { try { _quiet(c.resume()); } catch (e) { /* */ } } }
    function wake() { if (on && ctx && ctx.state === 'suspended') { try { _quiet(ctx.resume()); } catch (e) { /* */ } } }   // never creates one
    function sleep() { if (ctx && ctx.state === 'running') { try { _quiet(ctx.suspend()); } catch (e) { /* */ } } }
    function clock(serverTs) { const t = Number(serverTs); if (isFinite(t)) skew = Date.now() / 1000 - t; }
    function paint() {
      const b = document.getElementById('lt-sound');
      if (!b) return;
      b.textContent = on ? '🔔' : '🔕';
      b.title = on ? 'Trade sounds ON: 2 notes up = long opened, down = short opened · coin = win closed, knock = loss closed (the browser needs one click in the terminal first). Click to mute.'
                   : 'Trade sounds OFF. Click to turn on.';
      b.classList.toggle('active', on);
    }
    function toggle() {
      on = !on;
      try { localStorage.setItem('ltSound', on ? 'on' : 'off'); } catch (e) { /* private mode */ }
      paint();
      if (on) unlock(); else sleep();
    }
    return { play, unlock, wake, sleep, paint, toggle, clock };
  })();

  // ─── 👁 WATCHING NOW (DECISION_LOG 707) ── every coin a switched-on sleeve follows, what it waits for and until when (heartbeat data)
  let _watchSig = '', _watchRows = [], _encoreRows = [];
  // 🔁💰 (DECISION_LOG 708) ENCORE setups that can buy now (WAIT_UP) live in the database only: read every 30 s while on screen
  function _loadEncore() {
    if (!_onScreen()) return;
    fetch('/api/terminal/encore').then(r => (r.ok ? r.json() : [])).then(a => {
      _encoreRows = Array.isArray(a) ? a : [];
      renderWatching(_watchRows);
    }).catch(() => { /* display only — keep the last chips */ });
  }
  setInterval(_loadEncore, 30000);
  function _clock(ms) { const d = new Date(ms); return pad(d.getHours()) + ':' + pad(d.getMinutes()); }
  function _left(ms) {
    const m = Math.round((ms - Date.now()) / 60000);
    if (m <= 0) return 'now';
    return m < 120 ? m + ' min' : Math.round(m / 60) + ' h';
  }
  function _ago(ms) {
    const m = Math.max(0, Math.round((Date.now() - ms) / 60000));
    return m < 120 ? m + ' min ago' : (m < 2880 ? Math.round(m / 60) + ' h ago' : Math.round(m / 1440) + ' d ago');
  }
  function renderWatching(rows) {
    const body = document.getElementById('lt-watch-body'), head = document.getElementById('lt-watch-head');
    if (!body) return;
    _watchRows = Array.isArray(rows) ? rows : [];
    // merge the ENCORE chips into the heartbeat rows (a coin HT / FRENZY no longer lists gets its own row)
    rows = _watchRows.map(r => Object.assign({}, r, { chips: (r.chips || []).slice() }));
    for (const e of _encoreRows) {
      if (!e || !e.pair || (e.until_ms && e.until_ms < Date.now())) continue;
      let r = rows.find(x => x.pair === e.pair);
      if (!r) { r = { pair: e.pair, spike_ms: null, run_pct: null, off_peak_pct: null, chips: [] }; rows.push(r); }
      r.chips.push({ sleeve: 'ENCORE' + (e.level != null ? ' ≥ ' + Number(e.level).toPrecision(5) : ''), state: 'armed', until_ms: e.until_ms, text: e.text });
      r.folded = false;                                   // (709) an armed ENCORE always gets a full row
    }
    const _rk = r => ((r.chips || []).some(c => c.state === 'armed') ? 0 : r.folded ? 2 : (r.chips || []).length ? 1 : 3);
    rows.sort((a, b) => _rk(a) - _rk(b));                // stable: the server's armed · hot · confirm order holds inside each group
    const sig = JSON.stringify(rows) + '|' + Math.floor(Date.now() / 30000);     // repaint on new data, and every 30 s for the clocks
    if (sig === _watchSig) return;
    _watchSig = sig;
    // (709) full rows = coins that can act soon (armed · hot RSI · confirm · Flatbase); passive EXH / DIST windows fold onto one line
    const tracked = rows.filter(r => r.chips && r.chips.length && !r.folded), folded = rows.filter(r => r.chips && r.chips.length && r.folded),
          flagged = rows.filter(r => !r.chips || !r.chips.length);
    const nArmed = tracked.filter(r => r.chips.some(c => c.state === 'armed')).length;
    const nHot = tracked.filter(r => r.chips.some(c => c.state === 'hot')).length;
    if (head) head.title = "full rows = coins that can act soon (armed · EXH RSI above 70 · Flatbase); ENCORE shows only when it can buy (read every 30 s)";
    if (head) head.textContent = `${tracked.length} close to acting${nArmed ? ' · ' + nArmed + ' armed' : ''}${nHot ? ' · ' + nHot + ' hot' : ''}`
      + `${folded.length ? ' · ' + folded.length + ' in a short window' : ''}${flagged.length ? ' · ' + flagged.length + ' flagged only' : ''}`;
    if (!rows.length) { body.innerHTML = '<div class="lt-w-empty">nothing tracked — no FRENZY coin and no open sleeve window right now</div>'; return; }
    const fmtP = v => (v == null ? '' : (v >= 0 ? '+' : '') + Number(v).toFixed(1) + ' %');
    const line = r => {
      const coin = escapeText(String(r.pair || '').replace(/USDT$/, ''));
      const meta = [r.spike_ms ? 'spike ' + _ago(r.spike_ms) : null, r.run_pct != null ? 'run ' + fmtP(r.run_pct) : null,
                    r.off_peak_pct != null ? fmtP(r.off_peak_pct) + ' off peak' : null].filter(Boolean).join(' · ');
      const chips = (r.chips || []).map(c => {
        const until = c.until_ms ? ` · until ${_clock(c.until_ms)} (${_left(c.until_ms)})` : '';
        return `<span class="lt-chip c-${escapeText(c.state)}" title="${escapeText(c.text)}">${escapeText(c.label || (c.sleeve + ' ' + c.state))}${escapeText(until)}</span>`;
      }).join('');
      return `<div class="lt-w-row"><span class="wp">${coin}</span><span class="wm">${escapeText(meta)}</span><span class="wc">${chips}</span></div>`;
    };
    const foldTxt = folded.map(r => {
      const c = r.chips[0] || {};
      return `<span title="${escapeText(c.text || '')}">${escapeText(String(r.pair).replace(/USDT$/, ''))}${c.rsi_unread ? '?' : ''}${c.state === 'hot_blocked' ? ' hot✗' : ''}${c.until_ms ? ' ' + escapeText(_left(c.until_ms)) : ''}</span>`;
    }).join(' · ');
    body.innerHTML = (tracked.length ? tracked.map(line).join('') : '<div class="lt-w-empty">no coin close to acting right now</div>')
      + (folded.length ? `<div class="lt-w-more lt-w-fold" title="? = 15m RSI not read yet (after a restart or a new episode): it could still fire on the next 15m close · hot✗ = RSI above the EXH level but EXH would refuse it (24 h volume / no spot market / position open / too soon after the spike) — hover the coin">EXH / DIST short window open, waiting for the signal (${folded.length}): ${foldTxt}</div>` : '')
      + (flagged.length ? `<div class="lt-w-more" title="FRENZY-flagged coins no sleeve is tracking yet">also flagged: ${flagged.map(r => escapeText(String(r.pair).replace(/USDT$/, ''))).join(' · ')}</div>` : '');
  }

  function renderGateWall(gates) {
    if (!elGateBody) return;
    _gates = Array.isArray(gates) ? gates : [];
    _gatesSeen = true;
    if (!_gatesKnown && _histState !== 'loading') _releaseTape();   // wait for the pre-fill too (the 6 s timer still caps it)
    const v = tape ? tape.veto() : { long: null, short: null };
    const rows = _gates.map(g => {
      if (g.state !== 'tape') return g;
      const r = g.key === 'veto_short' ? v.short : v.long;     // the momentum macro veto comes from the scan log
      return Object.assign({}, g, r == null ? { state: 'unread', reading: 'waiting for the next scan' }
                                            : (r === 'OK' ? { state: 'pass', reading: 'no BTC macro veto this scan' }
                                                          : { state: 'block', reading: r }));
    });
    const sig = JSON.stringify(rows);
    if (sig !== _gateSig) {                 // repaint only when a verdict or a reading changed
      _gateSig = sig;
      const nBlock = rows.filter(r => r.state === 'block').length;
      elGateBody.innerHTML = rows.length ? rows.map(r =>
        `<div class="lt-gate s-${escapeText(r.state)}" title="${escapeText(r.name + ' — ' + r.guards + ': ' + r.reading)}">`
        + `<span class="gl"></span><span class="gn">${escapeText(r.name)}</span>`
        + `<span class="gs">${escapeText(r.state === 'block' ? 'BLOCKING' : r.state === 'pass' ? 'pass' : r.state)}</span>`
        + `<span class="gr"><span class="gg">${escapeText(r.guards)}</span> · ${escapeText(r.reading)}</span></div>`).join('')
        + `<div class="lt-gate-sum">${nBlock ? nBlock + ' guard' + (nBlock > 1 ? 's' : '') + ' blocking now' : 'no guard blocking now'}</div>`
        : '<div class="lt-gate-sum">waiting for the first heartbeat…</div>';
    }
    if (elRefusalBody && tape) {
      const top = tape.refusalCounts(Date.now() - 3600 * 1000).slice(0, 6);
      const rs = JSON.stringify(top);
      if (rs !== _refSig) {
        _refSig = rs;
        elRefusalBody.innerHTML = top.length
          ? top.map(r => `<div class="lt-ref"><span class="rn">${escapeText(r.reason)}</span><span class="rc">${r.n}</span></div>`).join('')
          : '<div class="lt-ref dim">none in the last hour</div>';
      }
    }
  }

  // ─── Feed (event log) ──────────────────────────────────────────────────
  function appendFeedRow(evt, isReplay, noScroll) {
    const row = document.createElement('div');
    row.className = 'lt-feed-row cat-' + (evt.category || 'INFO');
    const ts = new Date(evt.ts * 1000);
    const hh = pad(ts.getHours()), mm = pad(ts.getMinutes()), ss = pad(ts.getSeconds());
    const time = `${hh}:${mm}:${ss}`;
    const tagText = evt.tag === 'RAW' ? '·' : `[${evt.tag}]`;

    // Build the rendered text. For ENTRY rows, wrap the symbol in lock-anim spans.
    let body = (evt.msg || evt.tail || '').replace(/\s+/g, ' ').trim();
    if (body.length > 280) body = body.substring(0, 277) + '…';

    if (evt.category === 'ENTRY' && evt.symbol) {
      const replaced = escapeText(body).replace(escapeText(evt.symbol),
        `<span class="lt-entry-lock">[${escapeText(evt.symbol)}]</span>`);   // (705) the log text is escaped before it becomes HTML
      row.innerHTML = `<span style="color:#64748b">${time}</span>  <span class="lt-glow">${tagText}</span>  ${replaced}`;
      if (!isReplay) row.classList.add('lt-flash-entry');
    } else if (evt.category === 'EXIT' && evt.symbol) {
      row.innerHTML = `<span style="color:#64748b">${time}</span>  <span class="lt-glow-bright">${tagText}</span>  ${escapeText(body)}`;
      if (!isReplay) {
        const pnlPct = parseFloat(evt.kv?.pnl_pct ?? evt.kv?.pnl ?? '0');
        if (isFinite(pnlPct) && pnlPct > 0) {
          row.classList.add('lt-flash-win');
          floatPnl(row, '+' + pnlPct.toFixed(2) + '%');
        } else if (isFinite(pnlPct) && pnlPct < 0) {
          row.classList.add('lt-flash-loss');
        }
      }
    } else {
      row.innerHTML = `<span style="color:#64748b">${time}</span>  <span class="lt-glow">${tagText}</span>  ${escapeText(body)}`;
    }

    elFeed.appendChild(row);

    // Type-on animation for new events (skip on replay — too much work)
    if (!isReplay) {
      typeOn(row, body);
      triggerActivityPulse(evt.level);
    }

    // Cap row count
    while (elFeed.childElementCount > MAX_FEED_ROWS) {
      elFeed.removeChild(elFeed.firstChild);
    }

    if (noScroll) return;
    // Auto-scroll to bottom unless user has scrolled up
    const scrollGap = elFeed.scrollHeight - elFeed.scrollTop - elFeed.clientHeight;
    if (scrollGap < 60) elFeed.scrollTop = elFeed.scrollHeight;
  }

  function typeOn(row, fullBody) {
    // Only animate the body portion; keep time + tag instant. The row HTML
    // is already populated; we briefly hide and reveal characters using a
    // CSS clip on a wrapper. Cheap: animate `clip-path` via rAF.
    row.style.clipPath = 'inset(0 100% 0 0)';
    const start = performance.now();
    const dur = Math.min(900, Math.max(200, fullBody.length * 12)); // ~80 chars/sec
    function step(now) {
      const t = Math.min(1, (now - start) / dur);
      row.style.clipPath = `inset(0 ${(1 - t) * 100}% 0 0)`;
      if (t < 1) requestAnimationFrame(step);
      else row.style.clipPath = '';
    }
    requestAnimationFrame(step);
  }

  function floatPnl(row, text) {
    const f = document.createElement('span');
    f.className = 'lt-pnl-float';
    f.textContent = text;
    const rect = row.getBoundingClientRect();
    const parent = elFeed.getBoundingClientRect();
    f.style.left = (rect.right - parent.left - 60) + 'px';
    f.style.top = (rect.top - parent.top) + 'px';
    elFeed.appendChild(f);
    setTimeout(() => { try { elFeed.removeChild(f); } catch (_) { } }, 2100);
  }

  // ─── Heatmap (events per second × 60s) ─────────────────────────────────
  function tickHeatmap(eventTs) {
    const sec = Math.floor(eventTs);
    const last = state.heat[state.heat.length - 1];
    if (last.sec === sec) {
      last.count += 1;
    } else {
      // Advance — drop oldest, push new
      while (state.heat[state.heat.length - 1].sec < sec) {
        state.heat.shift();
        state.heat.push({ sec: (state.heat[state.heat.length - 1].sec || sec) + 1, count: 0 });
      }
      state.heat[state.heat.length - 1].sec = sec;
      state.heat[state.heat.length - 1].count = 1;
    }
    // Refresh peak
    state.heatMaxRecent = Math.max(1, ...state.heat.map(b => b.count));
    renderHeatmap();
  }

  function renderHeatmap() {
    if (!elHeatmap) return;
    const bars = elHeatmap.children;
    for (let i = 0; i < state.heat.length; i++) {
      const bar = bars[i];
      if (!bar) continue;
      // Logarithmic scaling: tiny bursts look substantial, heavy activity still differentiates
      // height_percent = min(100, ln(count + 1) * 30)
      const c = state.heat[i].count;
      const h = Math.min(100, Math.log(c + 1) * 30);
      bar.style.height = h.toFixed(0) + '%';
      bar.style.opacity = (0.25 + 0.75 * Math.min(1, c / Math.max(state.heatMaxRecent, 1))).toFixed(2);
    }
  }

  // Drift heatmap forward every second so empty seconds appear as gaps
  setInterval(() => {
    if (!state.inTerminal) return;
    const sec = Math.floor(Date.now() / 1000);
    if (state.heat[state.heat.length - 1].sec < sec) {
      state.heat.shift();
      state.heat.push({ sec: sec, count: 0 });
      renderHeatmap();
    }
  }, 1000);

  // ─── Constellation (WS · API · LOG · EX) ───────────────────────────────
  function updateConstellation() {
    const map = { ws: 'dot-ws', api: 'dot-api', log: 'dot-log', ex: 'dot-ex' };
    Object.entries(map).forEach(([k, cls]) => {
      const el = elConstellation.querySelector('.' + cls);
      if (el) el.classList.toggle('unhealthy', !state.health[k]);
    });
  }

  // ─── Latency bar ───────────────────────────────────────────────────────
  function updateLatencyBar() {
    if (!elLatencyBar || !elLatencyText) return;
    const lat = state.latencyMs;
    if (lat == null) { elLatencyText.textContent = 'LAT —'; return; }
    // 📟 (706) a real bot → screen delay: the stream polls every 0.15 s, so ~0.2–0.8 s is normal; > 2 s warns, > 5 s is critical
    const fillPct = Math.min(100, (lat / 5000) * 100);
    elLatencyBar.querySelector('div').style.width = fillPct + '%';
    elLatencyBar.classList.remove('warn', 'crit');
    if (lat > 5000) elLatencyBar.classList.add('crit');
    else if (lat > 2000) elLatencyBar.classList.add('warn');
    elLatencyText.textContent = lat >= 1000 ? `LAT ${(lat / 1000).toFixed(1)}s` : `LAT ${lat}ms`;
  }

  // Ev/min display
  setInterval(() => {
    if (!state.inTerminal) return;
    if (elEvMin) elEvMin.textContent = `ev/min ${state.evTimes.length}`;
  }, 1000);

  // 📟 (706) real counters from the stream: events, warnings / errors, the bot → screen delay (LAT), the scan progress + duration
  const _latSamples = [];
  function _realOnEvent(evt, isReplay) {
    real.pkt += 1;
    if (evt.level === 'WARNING' || evt.level === 'ERROR' || evt.level === 'CRITICAL') real.errTs.push((Number(evt.ts) || 0) * 1000);
    const msg = evt.msg || '';
    let m;
    if (evt.tag === 'SCAN') {
      if (/Starting scan_and_trade cycle/.test(msg)) {
        state.scanCycle += 1; state.scanCurrent = 0; state.scanCurrentPair = ''; real.batchN = 0;
        _paintScan('starting');
      } else if ((m = /Fetched (\d+) pairs/.exec(msg))) {
        state.scanTotal = Number(m[1]) || state.scanTotal; _paintScan('pairs fetched');
      } else if ((m = /Processing batch (\d+)\/(\d+) \((\d+) pairs\)/.exec(msg))) {
        state.scanCurrent = Math.min(state.scanTotal, state.scanCurrent + (real.batchN || 0));   // the batches FINISHED so far
        real.batchN = Number(m[3]); _paintScan(`batch ${m[1]}/${m[2]} running`);
      } else if ((m = /Completed in ([\d.]+)s - (\d+) pairs processed/.exec(msg))) {
        real.scanS = Number(m[1]); state.scanTotal = Number(m[2]) || state.scanTotal; state.scanCurrent = state.scanTotal;
        _paintScan(`done in ${Number(m[1]).toFixed(0)} s`);
      }
    }
    if (!isReplay) _latSample(evt);
  }
  // LAT = now − the log line's server time, median of the last 20 live events (includes any clock difference browser ↔ server)
  function _latSample(evt) {
    const lag = Date.now() - (Number(evt.ts) || 0) * 1000;
    if (!isFinite(lag) || lag < -5000 || lag > 600000) return;
    _latSamples.push(Math.max(0, lag));
    if (_latSamples.length > 20) _latSamples.shift();
    state.latencyMs = Math.round(_median(_latSamples));
    updateLatencyBar();
  }
  function _paintScan(label) {
    if (!state.inTerminal) return;
    const tot = Math.max(1, state.scanTotal);
    const pct = Math.min(100, (state.scanCurrent / tot) * 100);
    if (elScanCrawlBar) elScanCrawlBar.querySelector('div').style.width = pct + '%';
    if (elScanCrawlText) elScanCrawlText.textContent = `${state.scanCurrent}/${state.scanTotal} · ${label}`;
    if (elCycleNum) { elCycleNum.textContent = `#${state.scanCycle}`; elCycleNum.title = 'momentum scans seen by this page (replayed ones included)'; }
  }

  // ─── Radar (SVG) — persistent blips + sweep collision + frequency score ─
  // Layout: 220×220 viewBox, center (110,110), three rings at r=40/70/100.
  // Score proxy = symbol frequency in last 60s of events. Higher score →
  // closer to center. Angle is deterministic from symbol hash.
  // Sweep is rAF-driven so we can detect blip collisions and brighten them.
  function buildRadar() {
    const ns = 'http://www.w3.org/2000/svg';
    elRadarSvg.innerHTML = '';
    const w = 220, h = 220, cx = w / 2, cy = h / 2;
    elRadarSvg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    elRadarSvg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
    // Rings + edge-right labels indicating what each ring means
    const ringSpec = [
      { r: 30, label: 'score>85' },
      { r: 60, label: 'score>70' },
      { r: 95, label: 'score>50' },
    ];
    for (const { r, label } of ringSpec) {
      const c = document.createElementNS(ns, 'circle');
      c.setAttribute('cx', cx); c.setAttribute('cy', cy); c.setAttribute('r', r);
      c.setAttribute('fill', 'none');
      c.setAttribute('stroke', '#22c55e');
      c.setAttribute('stroke-opacity', '0.18');
      c.setAttribute('stroke-width', '1');
      elRadarSvg.appendChild(c);
      // Ring label — placed at the TOP of each ring's right side so the
      // three labels are vertically staggered (one per ring) instead of
      // stacking on the same y and visually overlapping each other.
      const t = document.createElementNS(ns, 'text');
      t.setAttribute('class', 'lt-ring-label');
      t.setAttribute('x', cx + 4);
      t.setAttribute('y', cy - r - 2);
      t.textContent = label;
      elRadarSvg.appendChild(t);
    }
    // Crosshair
    for (const [x1, y1, x2, y2] of [[cx, cy - 100, cx, cy + 100], [cx - 100, cy, cx + 100, cy]]) {
      const l = document.createElementNS(ns, 'line');
      l.setAttribute('x1', x1); l.setAttribute('y1', y1);
      l.setAttribute('x2', x2); l.setAttribute('y2', y2);
      l.setAttribute('stroke', '#22c55e');
      l.setAttribute('stroke-opacity', '0.12');
      elRadarSvg.appendChild(l);
    }
    // Defs (gradient for sweep)
    const defs = document.createElementNS(ns, 'defs');
    defs.innerHTML = `<linearGradient id="lt-sweep-grad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#22c55e" stop-opacity="0.6"/>
      <stop offset="100%" stop-color="#22c55e" stop-opacity="0"/>
    </linearGradient>`;
    elRadarSvg.appendChild(defs);
    // Sweep — rAF-driven so we can detect blip collisions. Radius 95 to
    // match outer ring exactly (was 100, overshooting). Pivot is specified
    // via SVG `transform="rotate(deg cx cy)"` attribute in radarTick — do
    // NOT set CSS transform-origin here (mixes coordinate systems on SVG
    // and visibly shifts the wedge off-center in some browsers).
    const R = 95;
    const sweep = document.createElementNS(ns, 'path');
    sweep.setAttribute('id', 'lt-radar-sweep');
    sweep.setAttribute('d', `M ${cx} ${cy} L ${cx + R} ${cy} A ${R} ${R} 0 0 0 ${cx + R * Math.cos(-Math.PI / 6)} ${cy + R * Math.sin(-Math.PI / 6)} Z`);
    sweep.setAttribute('fill', 'url(#lt-sweep-grad)');
    elRadarSvg.appendChild(sweep);
    // Container groups for blips and labels (rendered above sweep)
    const blipGroup = document.createElementNS(ns, 'g');
    blipGroup.setAttribute('id', 'lt-blip-group');
    elRadarSvg.appendChild(blipGroup);
    const labelGroup = document.createElementNS(ns, 'g');
    labelGroup.setAttribute('id', 'lt-blip-label-group');
    elRadarSvg.appendChild(labelGroup);
    // Center dot
    const center = document.createElementNS(ns, 'circle');
    center.setAttribute('cx', cx); center.setAttribute('cy', cy); center.setAttribute('r', 2);
    center.setAttribute('fill', '#4ade80');
    elRadarSvg.appendChild(center);
    // Kick off the rAF sweep loop
    state.radarSweepStarted = performance.now();
    requestAnimationFrame(radarTick);
  }

  // Per-frame: advance sweep, recompute blip positions/states, render.
  function radarTick(now) {
    if (!state.inTerminal || !elRadarSvg) {
      // Pause the loop when terminal hidden, but reschedule for when we come back (1 s poll — no painting while hidden)
      setTimeout(() => requestAnimationFrame(radarTick), 1000);
      return;
    }
    // Sweep angle — full rotation every 4s, clockwise.  Convert to radians.
    const elapsed = (now - state.radarSweepStarted) / 1000;
    const sweepDeg = (elapsed * 90) % 360;          // 90 deg/s = 4s/rev
    const sweepAngle = (sweepDeg * Math.PI) / 180;
    state.radarSweepAngle = sweepAngle;
    const sweepEl = elRadarSvg.querySelector('#lt-radar-sweep');
    if (sweepEl) sweepEl.setAttribute('transform', `rotate(${sweepDeg} 110 110)`);
    renderRadarBlips(sweepAngle);
    requestAnimationFrame(radarTick);
  }

  // Frequency score per symbol from last 60s. Returns Map<symbol, score 0..100>.
  function computeRadarScores() {
    const counts = new Map();
    for (const e of state.radarSymbolEvents) {
      counts.set(e.symbol, (counts.get(e.symbol) || 0) + 1);
    }
    if (counts.size === 0) return counts;
    // Normalize: max-frequency symbol = 100
    let maxC = 1;
    counts.forEach(v => { if (v > maxC) maxC = v; });
    const out = new Map();
    counts.forEach((v, k) => out.set(k, (v / maxC) * 100));
    return out;
  }

  // Hash → 0..2π (deterministic per symbol; preserves prior placement so blips
  // don't jump as their score changes).
  function symbolToAngle(symbol) {
    let h = 5381;
    for (let i = 0; i < symbol.length; i++) {
      h = ((h << 5) + h + symbol.charCodeAt(i)) | 0;
    }
    return ((Math.abs(h) % 360) * Math.PI) / 180;
  }

  // Score → distance from center (px). Higher score = closer to center.
  function scoreToDist(score) {
    // score 100 → r=20 (inside inner ring), score 0 → r=100 (outer edge)
    return 100 - Math.max(0, Math.min(100, score)) * 0.8;
  }

  function renderRadarBlips(sweepAngle) {
    const blipGroup = elRadarSvg.querySelector('#lt-blip-group');
    const labelGroup = elRadarSvg.querySelector('#lt-blip-label-group');
    if (!blipGroup || !labelGroup) return;
    const ns = 'http://www.w3.org/2000/svg';
    const cx = 110, cy = 110;
    const scores = computeRadarScores();
    if (scores.size === 0) {
      blipGroup.innerHTML = '';
      labelGroup.innerHTML = '';
      return;
    }
    // Determine top-3 for amber state
    const sortedSymbols = [...scores.entries()].sort((a, b) => b[1] - a[1]);
    const top3 = new Set(sortedSymbols.slice(0, 3).map(e => e[0]));
    const topClosest = sortedSymbols.slice(0, 5).map(e => e[0]);
    const now = Date.now();
    // Build set of existing blip elements for diff
    const seen = new Set();
    scores.forEach((score, symbol) => {
      seen.add(symbol);
      const angle = symbolToAngle(symbol);
      const dist = scoreToDist(score);
      const x = cx + dist * Math.cos(angle);
      const y = cy + dist * Math.sin(angle);
      // Determine state
      let stateClass = 'lt-blip-dim';
      // Reject flash (highest priority)
      const rejectUntil = state.radarRejectFlash.get(symbol);
      if (rejectUntil && rejectUntil > now) {
        stateClass = 'lt-blip-reject';
      } else if (rejectUntil) {
        state.radarRejectFlash.delete(symbol);
      }
      // Top-3 amber
      if (stateClass === 'lt-blip-dim' && top3.has(symbol)) {
        stateClass = 'lt-blip-amber';
      }
      // Sweep collision — bright for ~0.8s after pass
      const diff = Math.abs(((angle - sweepAngle + Math.PI * 3) % (Math.PI * 2)) - Math.PI);
      const onSweep = diff > (Math.PI - 0.18);  // within ~10° of sweep
      if (onSweep) {
        const blip = state.radarBlips.get(symbol) || {};
        blip.lastSweepHit = now;
        state.radarBlips.set(symbol, blip);
      }
      const hit = state.radarBlips.get(symbol);
      if (hit && hit.lastSweepHit && (now - hit.lastSweepHit) < 800) {
        if (stateClass === 'lt-blip-dim' || stateClass === 'lt-blip-amber') {
          stateClass = 'lt-blip-bright';
        }
      }
      const id = 'lt-blip-' + cssId(symbol);
      let circle = blipGroup.querySelector('#' + id);
      if (!circle) {
        circle = document.createElementNS(ns, 'circle');
        circle.setAttribute('id', id);
        circle.setAttribute('r', '2.5');
        circle.setAttribute('class', 'lt-blip ' + stateClass);
        blipGroup.appendChild(circle);
      }
      circle.setAttribute('cx', x.toFixed(1));
      circle.setAttribute('cy', y.toFixed(1));
      circle.setAttribute('class', 'lt-blip ' + stateClass);
    });
    // Cleanup blips for symbols that aged out
    Array.from(blipGroup.children).forEach(c => {
      const sym = c.id.replace('lt-blip-', '');
      const realSym = sym; // simplified — cssId is reversible since it just maps
      if (!seen.has(realSym)) c.remove();
    });
    // Render labels for top-5 closest only
    labelGroup.innerHTML = '';
    topClosest.forEach(symbol => {
      const angle = symbolToAngle(symbol);
      const dist = scoreToDist(scores.get(symbol));
      const x = cx + dist * Math.cos(angle);
      const y = cy + dist * Math.sin(angle);
      const t = document.createElementNS(ns, 'text');
      t.setAttribute('class', 'lt-blip-label');
      t.setAttribute('x', (x + 4).toFixed(1));
      t.setAttribute('y', (y + 2).toFixed(1));
      t.textContent = symbol.replace('USDT', '');
      labelGroup.appendChild(t);
    });
  }

  // Sanitize a symbol for use as an SVG id (USDT pairs are already safe but be defensive)
  function cssId(s) { return String(s).replace(/[^A-Za-z0-9_-]/g, '_'); }

  // ─── HEAT COMPASS (May 16) ─────────────────────────────────────────────
  // Cardinal-compass visualization: LONGS (N) / SHORTS (S) / VOL (E) / VLT (W).
  // Center drift dot summarizes overall market lean. Data from HEARTBEAT.
  const HC = {
    cx: 130, cy: 95,              // viewBox center (0 0 260 190)
    rings: [22, 38, 54],          // 3 concentric ring radii
    cardLabelOffset: 70,          // cardinal label distance from center
    barMaxN: 50,                  // max bar extent in viewBox units
    barThickness: 6,              // bar thickness
    bullScale: 30,                // bull/bear count → bar length (count of 30 → max bar)
    volScale: 2.0,                // global vol 0..2.0 maps to 0..1
  };
  function buildHeatCompassSvg() {
    if (!elHeatCompassSvg) return;
    const { cx, cy, rings, cardLabelOffset } = HC;
    elHeatCompassSvg.innerHTML = '';

    // Concentric rings
    rings.forEach((r, i) => {
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      c.setAttribute('cx', cx); c.setAttribute('cy', cy); c.setAttribute('r', r);
      c.setAttribute('class', 'lt-hc-ring' + (i === rings.length - 1 ? ' lt-hc-ring-outer' : ''));
      elHeatCompassSvg.appendChild(c);
    });

    // Cross lines (faint cardinal guides)
    const crossSpan = rings[rings.length - 1] + 4;
    [
      [cx, cy - crossSpan, cx, cy + crossSpan],
      [cx - crossSpan, cy, cx + crossSpan, cy],
    ].forEach(([x1, y1, x2, y2]) => {
      const l = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      l.setAttribute('x1', x1); l.setAttribute('y1', y1);
      l.setAttribute('x2', x2); l.setAttribute('y2', y2);
      l.setAttribute('class', 'lt-hc-cross');
      elHeatCompassSvg.appendChild(l);
    });

    // Cardinal labels (LONGS / SHORTS / VOL / VLT)
    const cards = [
      { id: 'lt-hc-card-n', x: cx,                       y: cy - cardLabelOffset,           t: 'LONGS' },
      { id: 'lt-hc-card-s', x: cx,                       y: cy + cardLabelOffset + 6,       t: 'SHORTS' },
      { id: 'lt-hc-card-e', x: cx + cardLabelOffset + 8, y: cy + 3,                         t: 'VOL' },
      { id: 'lt-hc-card-w', x: cx - cardLabelOffset - 8, y: cy + 3,                         t: 'VLT' },
    ];
    cards.forEach(({ id, x, y, t }) => {
      const tx = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      tx.setAttribute('id', id); tx.setAttribute('x', x); tx.setAttribute('y', y);
      tx.setAttribute('class', 'lt-hc-card-label'); tx.textContent = t;
      elHeatCompassSvg.appendChild(tx);
    });

    // Bars (rect elements, sized at update time) and numeric labels
    const t = HC.barThickness;
    const bars = [
      { id: 'lt-hc-bar-n', cls: 'lt-hc-bar lt-hc-bar-n', x: cx - t/2, y: cy,         w: t, h: 0 },
      { id: 'lt-hc-bar-s', cls: 'lt-hc-bar lt-hc-bar-s', x: cx - t/2, y: cy,         w: t, h: 0 },
      { id: 'lt-hc-bar-e', cls: 'lt-hc-bar lt-hc-bar-e', x: cx,       y: cy - t/2,   w: 0, h: t },
      { id: 'lt-hc-bar-w', cls: 'lt-hc-bar lt-hc-bar-w', x: cx,       y: cy - t/2,   w: 0, h: t },
    ];
    bars.forEach(b => {
      const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      r.setAttribute('id', b.id); r.setAttribute('class', b.cls);
      r.setAttribute('x', b.x); r.setAttribute('y', b.y);
      r.setAttribute('width', b.w); r.setAttribute('height', b.h);
      r.setAttribute('rx', 1); r.setAttribute('ry', 1);
      elHeatCompassSvg.appendChild(r);
    });

    // Numeric labels at bar tips (positioned at update time)
    const nums = [
      { id: 'lt-hc-num-n', cls: 'lt-hc-num lt-hc-num-green', x: cx, y: cy - 14 },
      { id: 'lt-hc-num-s', cls: 'lt-hc-num lt-hc-num-red',   x: cx, y: cy + 18 },
      { id: 'lt-hc-num-e', cls: 'lt-hc-num lt-hc-num-green', x: cx + 14, y: cy + 3 },
      { id: 'lt-hc-num-w', cls: 'lt-hc-num',                 x: cx - 14, y: cy + 3 },
    ];
    nums.forEach(n => {
      const tx = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      tx.setAttribute('id', n.id); tx.setAttribute('class', n.cls);
      tx.setAttribute('x', n.x); tx.setAttribute('y', n.y);
      tx.textContent = '—';
      elHeatCompassSvg.appendChild(tx);
    });

    // Center drift dot — outer <g> handles data-driven translate (CSS transition),
    // inner <g> runs the continuous wander animation (CSS keyframe), innermost is the circle itself
    const drift = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    drift.setAttribute('id', 'lt-hc-drift');
    drift.setAttribute('class', 'lt-hc-center-drift');
    drift.style.transform = 'translate(0px, 0px)';
    drift.style.transformOrigin = `${cx}px ${cy}px`;
    drift.style.transformBox = 'fill-box';

    const wander = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    wander.setAttribute('class', 'lt-hc-center-wander');

    const dot = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    dot.setAttribute('class', 'lt-hc-center-dot');
    dot.setAttribute('cx', cx); dot.setAttribute('cy', cy); dot.setAttribute('r', 3.5);
    wander.appendChild(dot);
    drift.appendChild(wander);
    elHeatCompassSvg.appendChild(drift);
  }

  function _hcClassifyVlt(adx) {
    if (adx == null || isNaN(adx)) return { label: '—', frac: 0 };
    if (adx < 20) return { label: 'LOW',  frac: 0.30 };
    if (adx <= 25) return { label: 'MID', frac: 0.65 };
    return { label: 'HIGH', frac: 1.0 };
  }
  function _hcClassifyPressure(gv, adx) {
    // Simple heuristic: high pressure = high vol AND high ADX. Low = both low.
    if (gv == null && adx == null) return { label: '—', cls: 'lt-hc-foot-grey' };
    const v = gv == null ? 0 : Math.min(gv / 1.5, 1);
    const a = adx == null ? 0 : Math.min(adx / 35, 1);
    const score = (v + a) / 2;
    if (score < 0.40) return { label: 'LOW',  cls: 'lt-hc-foot-grey' };
    if (score < 0.70) return { label: 'MID',  cls: '' };           // default green
    return { label: 'HIGH', cls: 'lt-hc-foot-amber' };
  }

  function updateHeatCompass(s) {
    if (!elHeatCompassSvg || !s) return;
    // TEMP DIAGNOSTIC (May 16) — remove once payload confirmed
    console.log('[HC]', 'bull=', s.breadth_n_bull, 'bear=', s.breadth_n_bear,
                'gv=', s.global_volume_ratio, 'adx=', s.btc_adx, 'regime=', s.regime);
    _hcLastBeatAt = Date.now();
    if (elHcPanel) elHcPanel.classList.remove('lt-hc-stale');

    const { cx, cy, barMaxN, barThickness: bt, bullScale, volScale } = HC;
    const bull = s.breadth_n_bull;
    const bear = s.breadth_n_bear;
    const gv   = s.global_volume_ratio;
    const adx  = s.btc_adx;

    // N bar — LONGS count → height upward
    const barN = document.getElementById('lt-hc-bar-n');
    const numN = document.getElementById('lt-hc-num-n');
    if (barN && numN) {
      const h = bull == null ? 0 : Math.min(bull / bullScale, 1) * barMaxN;
      barN.setAttribute('y', cy - h);
      barN.setAttribute('height', h);
      const tipY = Math.max(cy - h - 4, cy - barMaxN - 4);
      numN.setAttribute('x', cx);
      numN.setAttribute('y', tipY);
      numN.textContent = bull == null ? '—' : String(bull);
    }
    // S bar — SHORTS count → height downward
    const barS = document.getElementById('lt-hc-bar-s');
    const numS = document.getElementById('lt-hc-num-s');
    if (barS && numS) {
      const h = bear == null ? 0 : Math.min(bear / bullScale, 1) * barMaxN;
      barS.setAttribute('y', cy);
      barS.setAttribute('height', h);
      const tipY = Math.min(cy + h + 10, cy + barMaxN + 10);
      numS.setAttribute('x', cx);
      numS.setAttribute('y', tipY);
      numS.textContent = bear == null ? '—' : String(bear);
    }
    // E bar — VOL → width rightward
    const barE = document.getElementById('lt-hc-bar-e');
    const numE = document.getElementById('lt-hc-num-e');
    if (barE && numE) {
      const w = gv == null ? 0 : Math.min(gv / volScale, 1) * barMaxN;
      barE.setAttribute('x', cx);
      barE.setAttribute('width', w);
      const tipX = Math.min(cx + w + 12, cx + barMaxN + 12);
      numE.setAttribute('x', tipX);
      numE.setAttribute('y', cy + 3);
      numE.textContent = gv == null ? '—' : gv.toFixed(2);
    }
    // W bar — VLT (BTC ADX classified) → width leftward
    const vlt = _hcClassifyVlt(adx);
    const barW = document.getElementById('lt-hc-bar-w');
    const numW = document.getElementById('lt-hc-num-w');
    if (barW && numW) {
      const w = vlt.frac * barMaxN;
      barW.setAttribute('x', cx - w);
      barW.setAttribute('width', w);
      const tipX = Math.max(cx - w - 12, cx - barMaxN - 12);
      numW.setAttribute('x', tipX);
      numW.setAttribute('y', cy + 3);
      numW.textContent = vlt.label;
    }

    // Center drift dot — data-driven offset on the outer <g>
    const drift = document.getElementById('lt-hc-drift');
    if (drift) {
      const totBB = (bull || 0) + (bear || 0);
      const xLean = totBB > 0 ? (((bull || 0) - (bear || 0)) / totBB) * 6 : 0;
      const adxNorm = adx == null ? 0 : Math.min(adx / 30, 1);
      const volNorm = gv == null ? 0 : Math.min(gv / 1.5, 1);
      const yLean = -((volNorm + adxNorm) / 2 - 0.5) * 6;
      const xOff = Math.max(-8, Math.min(8, xLean));
      const yOff = Math.max(-8, Math.min(8, yLean));
      drift.style.transform = `translate(${xOff.toFixed(2)}px, ${yOff.toFixed(2)}px)`;
    }

    // Footer meta line
    if (elHcFootLean) {
      if (bull == null || bear == null) {
        elHcFootLean.textContent = '—';
        elHcFootLean.className = 'lt-hc-foot-val lt-hc-foot-grey';
      } else {
        const diff = bull - bear;
        if (diff === 0) {
          elHcFootLean.textContent = 'BALANCED';
          elHcFootLean.className = 'lt-hc-foot-val lt-hc-foot-grey';
        } else if (diff > 0) {
          elHcFootLean.textContent = `LONG +${diff}`;
          elHcFootLean.className = 'lt-hc-foot-val';
        } else {
          elHcFootLean.textContent = `SHORT +${Math.abs(diff)}`;
          elHcFootLean.className = 'lt-hc-foot-val lt-hc-foot-red';
        }
      }
    }
    if (elHcFootRegime) {
      const r = s.regime || '—';
      elHcFootRegime.textContent = r;
      const isBull = /BULL/i.test(r);
      const isBear = /BEAR/i.test(r);
      elHcFootRegime.className = 'lt-hc-foot-val' +
        (isBull ? '' : isBear ? ' lt-hc-foot-red' : ' lt-hc-foot-grey');
    }
    if (elHcFootPressure) {
      const p = _hcClassifyPressure(gv, adx);
      elHcFootPressure.textContent = p.label;
      elHcFootPressure.className = 'lt-hc-foot-val' + (p.cls ? ' ' + p.cls : '');
    }
  }

  // Mark compass stale if no heartbeat for >6s (2 missed beats)
  setInterval(() => {
    if (!elHcPanel) return;
    if (_hcLastBeatAt && (Date.now() - _hcLastBeatAt) > 6000) {
      elHcPanel.classList.add('lt-hc-stale');
    }
  }, 2000);

  // ─── Positions panel ───────────────────────────────────────────────────
  function updatePositionsPanel() {
    if (!elPosBody) return;
    if (state.positions.size > 0) {
      const html = [];
      for (const [sym, pos] of state.positions.entries()) {
        const sym4 = sym.replace('USDT', '').padEnd(4).substring(0, 4);
        const pnl = isFinite(pos.pnl_pct) ? pos.pnl_pct : 0;
        const cls = pnl >= 0 ? 'lt-pos-up' : 'lt-pos-dn';
        const bar = pnlBar(pnl);
        const pnlStr = (pnl >= 0 ? '+' : '') + pnl.toFixed(2) + '%';
        html.push(`<div class="lt-pos-row"><span>${sym4}</span><span class="lt-pos-bar ${cls}">${bar}</span><span class="${cls}">${pnlStr}</span></div>`);
      }
      elPosBody.innerHTML = html.join('');
      return;
    }
    // Waiting state — always has motion + status
    const scanned = state.botState && state.botState.scanned_pairs_count
      ? state.botState.scanned_pairs_count
      : (state.funnel.active || '—');
    const cycle = state.scanCycle;
    let lastClosedLine = '';
    if (state.lastClosed) {
      const ago = Math.max(0, Math.floor((Date.now() - state.lastClosed.at) / 60000));
      const sym = state.lastClosed.symbol.replace('USDT', '');
      const pnl = state.lastClosed.pnl_pct;
      const pnlStr = (pnl >= 0 ? '+' : '') + pnl.toFixed(2) + '%';
      const cls = pnl >= 0 ? 'lt-pos-up' : 'lt-pos-dn';
      lastClosedLine = `<div class="lt-pos-line"><span class="lt-label-mini">last closed:</span><span>${sym}</span><span class="${cls}">${pnlStr}</span><span class="lt-label-mini">· ${ago}m ago</span></div>`;
    }
    elPosBody.innerHTML = `<div class="lt-pos-waiting">
      <div class="lt-pos-line" style="opacity:0.5">no open positions</div>
      <div class="lt-pos-line"><span class="lt-spin">◌</span><span>waiting for entry signal</span></div>
      <div class="lt-pos-line"><span class="lt-label-mini">scanning ${scanned} pairs · cycle</span><span>#${cycle}</span></div>
      ${lastClosedLine}
    </div>`;
  }

  // Real open positions — authoritative poll of /api/orders/open (READ-ONLY).
  // The event-driven ENTRY/EXIT handlers above give instant feedback between
  // polls; this poll is the source of truth — it surfaces positions that were
  // already open before this view connected (e.g. on page reload) and fills in
  // live P&L, which the log-event stream does not carry. The endpoint filters
  // by the bot's current paper/live mode, so it always shows the right set.
  // Pure display: any failure is silently ignored and the panel keeps its last
  // rendered state. Shares no code path with the trading engine.
  async function syncRealPositions() {
    if (!state.inTerminal) return;
    try {
      const _t0 = performance.now();
      const resp = await fetch('/api/orders/open');
      real.rtt.push(performance.now() - _t0);          // 📟 (706) the real browser → bot round trip
      if (real.rtt.length > 5) real.rtt.shift();
      if (!resp.ok) return;
      const orders = await resp.json();
      if (!Array.isArray(orders)) return;
      const next = new Map();
      for (const o of orders) {
        if (!o || !o.pair) continue;
        const pnl = (typeof o.pnl_percentage === 'number') ? o.pnl_percentage : 0;
        next.set(o.pair, { pnl_pct: pnl, direction: o.direction || 'LONG' });
      }
      state.positions = next;
      updatePositionsPanel();
    } catch (_e) {
      // Read-only display poll — ignore errors, keep last rendered state.
    }
  }
  // Refresh real positions every 3s while the terminal view is visible.
  setInterval(syncRealPositions, 3000);

  function pnlBar(pct) {
    // ±1% range mapped to 6-character bar centered
    const slots = 6;
    const norm = Math.max(-1, Math.min(1, pct));
    const filled = Math.round(Math.abs(norm) * slots);
    return '█'.repeat(filled) + '░'.repeat(slots - filled);
  }

  // Ticker removed (May 15 PM) — the empty "awaiting prices…" bar
  // was always-empty when no positions were open, so the whole strip
  // was retired. Scan crawl + radar + heatmap + feed type-on already
  // give the "alive" feel.

  // ─── Footer stats — bigger, glowing values + inline equity sparkline ───
  function updateFooterStats() {
    if (!elFooterStats || !state.inTerminal) return;   // (705) the terminal footer is not painted behind the dashboard
    const wr = state.closedTrades > 0
      ? Math.round((state.winsToday / state.closedTrades) * 100)
      : 0;
    const pnlStr = (state.pnlToday >= 0 ? '+' : '') + state.pnlToday.toFixed(2) + '%';
    const pnlCls = state.pnlToday >= 0 ? '' : ' lt-stat-neg';
    const ts = new Date();
    const tyo = new Date(ts.getTime() + 9 * 60 * 60 * 1000);
    const ldn = new Date(ts.getTime() + 0 * 60 * 60 * 1000);
    const nyc = new Date(ts.getTime() - 5 * 60 * 60 * 1000);
    const fmt = (d) => `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
    elFooterStats.innerHTML = `
      <span><span class="lt-stat-label">trades</span><span class="lt-stat-value">${state.closedTrades}</span></span>
      <span><span class="lt-stat-label">pnl</span><span class="lt-stat-value${pnlCls}">${pnlStr}</span><svg class="lt-equity-curve" viewBox="0 0 120 24" preserveAspectRatio="none"></svg></span>
      <span><span class="lt-stat-label">win</span><span class="lt-stat-value">${wr}%</span></span>
      <span class="lt-clock-cell">TYO ${fmt(tyo)} · LDN ${fmt(ldn)} · NYC ${fmt(nyc)}</span>
    `;
    renderEquityCurve();
  }
  setInterval(updateFooterStats, 5000);

  // ─── Equity curve ──────────────────────────────────────────────────────
  function renderEquityCurve() {
    const svg = elFooterStats && elFooterStats.querySelector('.lt-equity-curve');
    if (!svg) return;
    const hist = state.equityHistory;
    const W = 120, H = 24;
    if (hist.length < 2) {
      // <2 trades — pulsing dot at right edge only (per spec)
      svg.innerHTML = `<circle class="lt-equity-dot" cx="${W - 4}" cy="${H / 2}" r="2"></circle>`;
      return;
    }
    // Auto-scale Y to session range; X spreads evenly across history
    const min = Math.min(...hist.map(p => p.cum_pnl));
    const max = Math.max(...hist.map(p => p.cum_pnl));
    const yPad = 2;
    const range = Math.max(0.01, max - min);
    const yFor = v => yPad + ((max - v) / range) * (H - yPad * 2);
    const xFor = i => (i / (hist.length - 1)) * W;
    const points = hist.map((p, i) => `${xFor(i).toFixed(1)},${yFor(p.cum_pnl).toFixed(1)}`);
    const d = 'M ' + points.join(' L ');
    const lastX = xFor(hist.length - 1).toFixed(1);
    const lastY = yFor(hist[hist.length - 1].cum_pnl).toFixed(1);
    svg.innerHTML = `<path d="${d}"></path><circle class="lt-equity-dot" cx="${lastX}" cy="${lastY}" r="2"></circle>`;
  }

  // ─── Filter funnel ─────────────────────────────────────────────────────
  function parseFilterFunnel(msg) {
    if (!msg) return;
    let changed = false;
    // [BINANCE] Fetched N pairs from Binance (limit=M)
    let m = msg.match(/Fetched (\d+) pairs from Binance/);
    if (m) {
      const n = parseInt(m[1], 10);
      if (state.funnel.active !== n) { state.funnel.active = n; changed = true; }
    }
    // [BINANCE] New-listing filter (180d): excluded N/M pairs
    m = msg.match(/New-listing filter[^:]*:\s*excluded (\d+)\/(\d+)\s*pairs/);
    if (m) {
      const excl = parseInt(m[1], 10);
      const total = parseInt(m[2], 10);
      const after = total - excl;
      if (state.funnel.totalBinance !== total) { state.funnel.totalBinance = total; changed = true; }
      if (state.funnel.afterNewListing !== after) { state.funnel.afterNewListing = after; changed = true; }
      if (state.funnel.excludedNewListing !== excl) { state.funnel.excludedNewListing = excl; changed = true; }
    }
    // [BINANCE] Alpha-subtype filter: excluded N/M pairs
    m = msg.match(/Alpha-subtype filter:\s*excluded (\d+)\/(\d+)\s*pairs/);
    if (m) {
      const excl = parseInt(m[1], 10);
      const inputTotal = parseInt(m[2], 10);
      const after = inputTotal - excl;
      if (state.funnel.afterAlpha !== after) { state.funnel.afterAlpha = after; changed = true; }
      if (state.funnel.excludedAlpha !== excl) { state.funnel.excludedAlpha = excl; changed = true; }
    }
    // [SCAN] Blacklist active: excluded N pairs (...)
    m = msg.match(/Blacklist active:\s*excluded (\d+)\s*pairs/);
    if (m) {
      const excl = parseInt(m[1], 10);
      if (state.funnel.excludedBlacklist !== excl) {
        state.funnel.excludedBlacklist = excl;
        if (state.funnel.afterAlpha != null) {
          state.funnel.afterBlacklist = state.funnel.afterAlpha - excl;
        }
        changed = true;
      }
    }
    if (changed) renderFunnel(true);
  }

  function renderFunnel(flash) {
    if (!elFunnelBody) return;
    const f = state.funnel;
    const fmt = v => v == null ? '—' : String(v);
    const flashCls = flash ? ' lt-funnel-flash' : '';
    // 📏 (DECISION_LOG 712) ONE line — the funnel rarely changes, its space goes to the panels that do
    const step = (n, d, lbl) => `<span class="lt-fn-step" title="${escapeText(lbl)}${d ? ' (−' + d + ')' : ''}">${escapeText(fmt(n))}</span>`;
    elFunnelBody.innerHTML = `<div class="lt-funnel-line${flashCls}" title="Binance perps → after new listings → after Alpha coins → after the blacklist → scanned">`
      + step(f.totalBinance, 0, 'Binance perps') + ' → ' + step(f.afterNewListing, f.excludedNewListing, 'after new listings')
      + ' → ' + step(f.afterAlpha, f.excludedAlpha, 'after Alpha coins') + ' → ' + step(f.afterBlacklist, f.excludedBlacklist, 'after the blacklist')
      + ' → <span class="lt-fn-active" title="scanned each cycle (scan limit)">' + escapeText(fmt(f.active)) + '</span></div>';
    if (flash) {
      setTimeout(() => {
        elFunnelBody.querySelectorAll('.lt-funnel-line.lt-funnel-flash').forEach(el => el.classList.remove('lt-funnel-flash'));
      }, 220);
    }
  }

  // ─── Regime change banner ──────────────────────────────────────────────
  function showRegimeBanner(prev, curr) {
    if (!elRegimeBanner) return;
    // Strip subtype suffixes for the banner — show family only
    const fam = (r) => (r || '').replace(/_.*$/, '').replace('HEALTHY', '').trim() || (r || '—');
    elRegimeBanner.textContent = `▸ REGIME CHANGE   ${prev} → ${curr}`;
    // Re-trigger CSS animation by removing/adding the class
    elRegimeBanner.classList.remove('lt-regime-banner-active');
    void elRegimeBanner.offsetWidth;  // force reflow so animation replays
    elRegimeBanner.classList.add('lt-regime-banner-active');
  }

  // ─── Activity pulse (throttled to 100ms minimum gap) ──────────────────
  function triggerActivityPulse(level) {
    if (!elFeedPulse) return;
    const now = performance.now();
    if (now - state.lastPulseAt < 100) return;
    state.lastPulseAt = now;
    let cls = 'lt-pulse-info';
    if (level === 'ERROR' || level === 'CRITICAL') cls = 'lt-pulse-error';
    else if (level === 'WARNING') cls = 'lt-pulse-warn';
    elFeedPulse.className = 'lt-feed-pulse ' + cls;
    // Fade back to 0 after 150ms
    setTimeout(() => { if (elFeedPulse) elFeedPulse.className = 'lt-feed-pulse'; }, 150);
  }

  // ─── Alert banner ──────────────────────────────────────────────────────
  function triggerAlert(evt) {
    if (state.alertActive) return; // don't pile up
    state.alertActive = true;
    elView.classList.add('lt-flash-bg');
    setTimeout(() => elView.classList.remove('lt-flash-bg'), 250);
    elAlertMsg.textContent = `${evt.level}: ${evt.msg || evt.tail || 'unspecified error'}`;
    elAlertBanner.classList.add('visible');
  }
  function dismissAlert() {
    state.alertActive = false;
    elAlertBanner.classList.remove('visible');
  }

  // ─── Katakana rain (Theater Pass v2, May 18) ──────────────────────────
  // Four edge containers (left/left2/right/right2), each with 2-3 streams.
  // CSS animates fall; JS mutates one glyph per stream every 200ms.
  const _rainStreams = [];  // refs to all stream <div>s for mutation tick
  function _randChar() {
    return KATAKANA_CHARS[Math.floor(Math.random() * KATAKANA_CHARS.length)];
  }
  function buildRainColumn(containerId, streamCount) {
    const el = document.getElementById(containerId);
    if (!el) return;
    el.innerHTML = '';
    const frag = document.createDocumentFragment();
    for (let s = 0; s < streamCount; s++) {
      const len = 16 + Math.floor(Math.random() * 9);    // 16-24 glyphs
      const dur = 3.5 + Math.random() * 4.5;             // 3.5-8s
      const delay = Math.random() * 5;                   // 0-5s stagger
      const stream = document.createElement('div');
      stream.className = 'lt-rain-stream';
      stream.style.animationDuration = dur.toFixed(2) + 's';
      stream.style.animationDelay = '-' + delay.toFixed(2) + 's';
      // Build glyphs — head bright, rest normal
      const glyphs = [];
      glyphs.push(`<span class="lt-rain-head">${_randChar()}</span>`);
      for (let i = 1; i < len; i++) glyphs.push(`<span>${_randChar()}</span>`);
      stream.innerHTML = glyphs.join('<br>');
      frag.appendChild(stream);
      _rainStreams.push(stream);
    }
    el.appendChild(frag);
  }
  function buildKatakana() {
    // Build 4 edge columns. ~2-3 streams per column → 10-12 total streams.
    buildRainColumn('lt-rain-l1', 3);
    buildRainColumn('lt-rain-l2', 2);
    buildRainColumn('lt-rain-r1', 3);
    buildRainColumn('lt-rain-r2', 2);
    // Mutation tick: replace one random glyph in each stream every 200ms.
    // Pure textContent swap on a <span> — no layout, no reflow.
    if (window._ltRainTick) return;  // guard against double-init
    window._ltRainTick = setInterval(() => {
      if (!_onScreen()) return;            // (705) animations only while the terminal is open and the tab visible
      for (const stream of _rainStreams) {
        const spans = stream.children;  // HTMLCollection of <span>s
        if (!spans || spans.length === 0) continue;
        const idx = Math.floor(Math.random() * spans.length);
        if (spans[idx]) spans[idx].textContent = _randChar();
      }
    }, 200);
  }

  // ─── 📟 Top row — REAL numbers (DECISION_LOG 706; was random theatre) ──
  // BN WT = Binance IP weight used this minute (the bot's own last answers; the ban counter) · CPU / MEM = the bot process on AWS
  // (heartbeat) · RTT = browser → bot round trip (the 3 s open-positions read) · PKT = events received this session · ERR = warnings +
  // errors in the last 60 min · SCAN = the last momentum scan's duration. Painted on data, never on a timer.
  const real = { pkt: 0, errTs: [], rtt: [], scanS: null, sys: {}, batchN: 0 };
  function _median(a) { if (!a.length) return null; const b = a.slice().sort((x, y) => x - y); return b[Math.floor(b.length / 2)]; }
  function _setStat(id, val, cls, title) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = val;
    el.classList.remove('ok', 'warn', 'crit');
    if (cls) el.classList.add(cls);
    if (title) el.parentElement.title = title;
  }
  function updateRealStats() {
    if (!state.inTerminal) return;
    const sy = real.sys || {};
    const w = sy.bn_weight, lim = sy.bn_limit || 2400;
    _setStat('lt-fl-net', w == null ? '—' : String(w), w == null ? null : (w > lim * 0.75 ? 'crit' : w > lim * 0.5 ? 'warn' : 'ok'),
             `Binance IP weight in its 1-minute window, from the bot's last replies (≤ 60 s old): ${w == null ? 'no reply in the last minute' : w + ' of ' + lim} — Binance bans the IP at the limit`);
    _setStat('lt-fl-cpu', sy.cpu_pct == null ? '—' : sy.cpu_pct.toFixed(0) + '%', sy.cpu_pct > 85 ? 'crit' : sy.cpu_pct > 60 ? 'warn' : null,
             'the bot process CPU on AWS, between two heartbeats (3 s)');
    _setStat('lt-fl-mem', sy.mem_mb == null ? '—' : Math.round(sy.mem_mb) + 'MB', null,
             sy.mem_is_peak ? 'the bot process PEAK memory (this server has no /proc)' : 'the bot process resident memory now');
    const r = _median(real.rtt);
    _setStat('lt-fl-rtt', r == null ? '—' : Math.round(r) + 'ms', r > 1500 ? 'crit' : r > 600 ? 'warn' : null,
             'round trip browser → bot → browser (median of the last 5 open-positions reads)');
    _setStat('lt-fl-pkt', String(real.pkt), null, 'log events received by this page since it opened the terminal');
    const cut = Date.now() - 3600 * 1000;
    while (real.errTs.length && real.errTs[0] < cut) real.errTs.shift();
    const nErr = sy.err_1h != null ? sy.err_1h : real.errTs.length;      // the server's count (complete) when it has one
    _setStat('lt-fl-err', String(nErr), nErr ? 'warn' : null, 'warnings + errors the bot logged in the last 60 min');
    _setStat('lt-fl-que', real.scanS == null ? '—' : real.scanS.toFixed(0) + 's', real.scanS > 90 ? 'crit' : real.scanS > 60 ? 'warn' : null,
             'how long the last momentum scan took (a slow scan means late entries)');
  }

  // ─── Regime glitch (Theater Pass v2, May 18) ──────────────────────────
  // Triggered alongside the regime banner. 5s throttle.
  let _lastGlitchAt = 0;
  function triggerRegimeGlitch() {
    const now = Date.now();
    if (now - _lastGlitchAt < 5000) return;
    _lastGlitchAt = now;
    if (!elView) return;
    elView.classList.remove('lt-glitching');
    void elView.offsetWidth;  // force reflow so animation replays
    elView.classList.add('lt-glitching');
    const sc = document.getElementById('lt-glitch-scanline');
    if (sc) {
      sc.classList.remove('lt-glitch-active');
      void sc.offsetWidth;
      sc.classList.add('lt-glitch-active');
    }
    setTimeout(() => {
      if (elView) elView.classList.remove('lt-glitching');
      if (sc) sc.classList.remove('lt-glitch-active');
    }, 150);
  }

  // ─── Boot sequence ─────────────────────────────────────────────────────
  function playBoot() {
    if (!elBoot) return;
    elBoot.classList.remove('gone');
    // Compose lines, swap in real symbol count where we have it
    const symCount = state.botState.open_positions || 50;
    elBootLines.innerHTML = '';
    for (let i = 0; i < KERNEL_BOOT_LINES.length; i++) {
      const txt = KERNEL_BOOT_LINES[i].replace('__SYMBOLS__', String(symCount));
      const el = document.createElement('span');
      el.className = 'lt-boot-line' + (i === KERNEL_BOOT_LINES.length - 1 ? ' bright' : '');
      el.textContent = txt;
      el.style.opacity = '0';
      el.style.animation = `lt-fade-in 0.18s ease-out ${1.0 + i * 0.12}s forwards`;
      elBootLines.appendChild(el);
    }
    setTimeout(() => { elBoot.classList.add('gone'); }, BOOT_DURATION_MS);
  }

  // ─── Key + click handlers ──────────────────────────────────────────────
  document.addEventListener('keydown', (e) => {
    if (!state.inTerminal) return;
    if (e.key === 'Escape') {
      if (state.alertActive) { dismissAlert(); return; }
      if (document.fullscreenElement) return; // first ESC = exit fullscreen (browser default)
      hide();
    }
  });

  // ─── Helpers ───────────────────────────────────────────────────────────
  function pad(n) { return n < 10 ? '0' + n : '' + n; }
  function escapeText(s) {
    return String(s).replace(/[&<>"']/g, m => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[m]));
  }

  // ─── Initialise on DOM ready ───────────────────────────────────────────
  function init() {
    elView = document.getElementById('live-terminal-view');
    if (!elView) return;
    elFeed = document.getElementById('lt-feed');
    elLatencyBar = document.getElementById('lt-latency-bar');
    elLatencyText = document.getElementById('lt-latency-text');
    elConstellation = document.getElementById('lt-constellation');
    elEvMin = document.getElementById('lt-evmin');
    elScanCrawlBar = document.getElementById('lt-crawl-bar');
    elScanCrawlText = document.getElementById('lt-crawl-text');
    elCycleNum = document.getElementById('lt-cycle-num');
    elRadarSvg = document.getElementById('lt-radar-svg');
    elPosBody = document.getElementById('lt-positions-body');
    elHeatmap = document.getElementById('lt-heatmap');
    elFooterStats = document.getElementById('lt-footer-stats');
    elBoot = document.getElementById('lt-boot');
    elBootLines = document.getElementById('lt-boot-lines');
    elAlertBanner = document.getElementById('lt-alert-banner');
    elAlertMsg = document.getElementById('lt-alert-msg');
    elKatakana = document.getElementById('lt-katakana');
    elHbDot = document.getElementById('lt-hb-dot');
    elFeedPulse = document.getElementById('lt-feed-pulse');
    elRegimeBanner = document.getElementById('lt-regime-banner');
    elFunnelBody = document.getElementById('lt-funnel-body');
    elEquityCurve = null;  // resolved per render inside footer
    // HEAT COMPASS (May 16)
    elHcPanel = document.querySelector('#live-terminal-view .lt-heat-compass');
    elHeatCompassSvg = document.getElementById('lt-heat-compass-svg');
    elHcFootLean = document.getElementById('lt-hc-foot-lean');
    elHcFootRegime = document.getElementById('lt-hc-foot-regime');
    elHcFootPressure = document.getElementById('lt-hc-foot-pressure');
    buildHeatCompassSvg();

    if (elHeatmap) {
      const frag = document.createDocumentFragment();
      for (let i = 0; i < MAX_HEATMAP_BARS; i++) {
        const b = document.createElement('div');
        b.className = 'lt-heatmap-bar';
        b.style.height = '0%';
        frag.appendChild(b);
      }
      elHeatmap.appendChild(frag);
    }

    if (elRadarSvg) buildRadar();
    buildKatakana();
    initTape();
    updateConstellation();
    updateLatencyBar();
    updatePositionsPanel();
    updateFooterStats();
    renderFunnel(false);

    // Double-click background → return to dashboard
    elView.addEventListener('dblclick', (e) => {
      if (e.target === elView || e.target.classList.contains('lt-shell')) hide();
    });

    // Dismiss button on alert banner
    const dismissBtn = document.getElementById('lt-alert-dismiss');
    if (dismissBtn) dismissBtn.addEventListener('click', dismissAlert);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

  // Expose API
  window.LiveTerminal = { show, hide, toggle };
})();
