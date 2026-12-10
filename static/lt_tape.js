/* Decision tape (Live Terminal, DECISION_LOG 705) — turns the raw log stream into one line per DECISION.
 *
 * Pure: no DOM, no timers. live_terminal.js feeds every SSE event to ingest() and renders the ops it returns:
 *   {op:'add', row}                         a new tape row
 *   {op:'repeat', id, n, ts}                bump the repeat counter on an earlier row (same decision again)
 *   {op:'replace', id, row}                 drop row `id` and append `row` at the bottom (the rolling "momentum off" scan line)
 * Row = {id, ts, kind, icon, title, detail, dim[, sound]}  sound (714): 'long' | 'short' on an entry, 'win' | 'loss' on a close
 *   kind: scan · group (momentum blocks of one scan, grouped by side + reason) · decision (a sleeve verdict) ·
 *         entry · exit · warn · gate (MARKET_CRASH on / off)
 *
 * Rules (the raw log stays one click away):
 *  · a momentum scan ([SCAN] Starting … Completed) collapses into a header + one row per (side, reason) with the coins;
 *    a scan identical to the previous one only bumps the previous header (×n scans); while BOTH momentum sides are switched off
 *    every scan folds into ONE rolling line (its refusals cannot trade, so they are counted, not listed)
 *  · sleeve verdicts (EXH / DIST / Flatbase / WILLY / HT / ENCORE / FRENZY …) are one row each; the same coin + reason again
 *    within 15 min bumps that row
 *  · entries, exits, warnings and errors always get a row; progress lines ("reading …", "tracking …", WAIT) never do
 */
(function (root) {
  "use strict";

  const SLEEVE_RE = /^(FRENZY|EXHAUSTION|DISTRIBUTION|FLATBASE|ENCORE|SURGE|BULLRUN|BEARRUN|WILLY)/;
  // "— skipped" = every WILLY / HT / ENCORE gate refusal (MARKET_CRASH, armed filters, day cap, pair held …) and every sleeve
  // execution refusal (slots full, depth, late order) — (705 deep review: they were missed)
  const BLOCK_RE = /\b(blocked|refused|rejected|declined|BLOCKED|REFUSED|SKIPPED|MISSED|UNREADABLE|re-blocked|NOT_FLAT|NEAR_BASE|no entry A)\b|— skipped\b/;
  // (711 deep review) guards EVERY sleeve passes through log under generic tags — never treated as momentum-only
  const ANY_SLEEVE_GUARD_RE = /^(MANUAL_BLOCK|UNTRACKED_POSITION_BLOCK|PAIR_NO_TRADE|FUNDING_GUARD|DEPTH_GUARD_SKIP|BLOCKED_SIGNAL)$/;
  const NAMES_SLEEVE_RE = /\b(FRENZY|EXHAUSTION|DISTRIBUTION|FLATBASE|ENCORE|SURGE|BULLRUN|BEARRUN|SPIKE|FLIP|BULL_LONG|BOUNCE|MOMENTUM)(?![A-Z0-9]*USDT)[A-Z_:]*/;
  const _body = m => String(m || '').replace(/^\s*(?:·\s*)?\[[A-Z0-9_\-]+\]\s*/, '');   // the message without its own [TAG]
  // a refusal line that can only be momentum's: not sleeve-tagged, not a shared guard, names no sleeve, not CRITICAL; a pre-fill row
  // only when its recorded sleeve is momentum itself (blocked_signals rows of fades / flips / bull longs keep their own tag)
  function _isMomentumOnly(evt, tag, msg) {
    if (evt.level === 'CRITICAL' || evt.level === 'ERROR') return false;
    if (evt.hist) return /^MOMENTUM(_LONG|_SHORT)?$/.test(tag);
    const nm = _body(msg).match(NAMES_SLEEVE_RE);
    return !SLEEVE_RE.test(tag) && !ANY_SLEEVE_GUARD_RE.test(tag) && !(nm && !/^MOMENTUM/.test(nm[0]));
  }
  const QUIET_TAG_RE = /_PROBE$|^(PORTFOLIO_OPEN|TRADE|MAKER_ENTRY|MAKER_FILL|CELL_MULT|OPEN_POSITION|CLOSE_RACE_PREVENTED|EXIT_SLIPPAGE)$/;
  const WATCH_RE = /FLAT base .*waiting|\barmed\b|\bARMED\b/;
  const SLEEVE_NAME = [
    [/^FRENZY_WILLY_HT/, 'HT'], [/^FRENZY_WILLY/, 'WILLY'], [/^EXHAUSTION/, 'EXH'], [/^DISTRIBUTION/, 'DIST'],
    [/^FLATBASE/, 'Flatbase'], [/^ENCORE/, 'ENCORE'], [/^FRENZY_LITE/, 'LITE'], [/^FRENZY_WIDE/, 'WIDE'],
    [/^FRENZY_LONG/, 'FRENZY long'], [/^FRENZY/, 'FRENZY'], [/^SURGE/, 'SURGE'], [/^BULLRUN/, 'Bull-Run'], [/^BEARRUN/, 'Bear-Run'],
  ];
  const REPEAT_MS = 15 * 60 * 1000;
  const REFUSAL_KEEP_MS = 2 * 3600 * 1000;   // refusals pruned by AGE (a count cap undercounts a busy momentum hour)
  const EXIT_DEDUPE_MS = 120 * 1000;          // PORTFOLIO_CLOSE + CLOSE_COMMITTED describe the same close

  const SYM_RE = /\b([A-Z0-9]{2,15}USDT)\b/;
  // the coin of an event: the server's parse, else the message (older servers missed coins with a digit inside, e.g. API3USDT)
  function symOf(evt) {
    if (evt.symbol) return evt.symbol;
    const m = SYM_RE.exec((evt.msg || '').replace(/^\s*(?:·\s*)?\[[A-Z0-9_\-]+\]\s*/, ''));
    return m ? m[1] : null;
  }
  function short(sym) { return String(sym || '').replace(/USDT$/, ''); }
  function sleeveName(tag) {
    for (const [re, n] of SLEEVE_NAME) if (re.test(tag)) return n;
    return tag;
  }
  function sidePlural(side, n) { return (side === 'SHORT' ? 'short' : 'long') + (n === 1 ? '' : 's'); }

  // the decisive reason of a refusal line: an explicit code beats the log tag
  function reasonOf(evt) {
    const m = evt.msg || '';
    let r = m.match(/last block: ([A-Z0-9_]+)/) || m.match(/\b(?:BLOCKED|REFUSED|SKIPPED|MISSED|UNREADABLE|NOT_FLAT) \(([A-Z0-9_]+)\)/) || m.match(/re-blocked as ([A-Z0-9_]+)/)
      || m.match(/SKIPPED[ :(]+"?([A-Z0-9_]+)/) || m.match(/but (MARKET_CRASH) — skipped/) || m.match(/— skipped \(([A-Z][A-Z0-9_]{2,})[;)]/);
    if (r) return r[1];
    if (/— skipped\b/.test(m)) return 'skipped';
    if ((r = m.match(/\b(NOT_FLAT|NEAR_BASE)\b/))) return r[1];
    // a tag the server parser cannot read (hyphen, leading "·") still names the gate: "[VOL-GATE] X: LONG blocked …"
    const raw = (!evt.tag || evt.tag === 'RAW') && m.match(/^\s*(?:·\s*)?\[([A-Z0-9_\-]+)\]/);
    const tag = evt.tag && evt.tag !== 'RAW' ? evt.tag : (raw ? raw[1].replace(/-/g, '_') : 'BLOCKED');
    return SLEEVE_RE.test(tag) ? 'refused' : tag;
  }

  // a "<signal> but <why> — skipped (…)" line: the why is the reason text
  function skippedWhy(msg) {
    const m = /:\s*(.*?)\s+— skipped\b/.exec(msg.replace(/^\s*(?:·\s*)?\[[A-Z0-9_\-]+\]\s*/, ''));
    if (!m) return '';
    const t = m[1].replace(/^.*?\bbut\s+/, '');
    return t.length > 120 ? t.slice(0, 117) + '…' : t;
  }

  // the human part after the verdict: text after the first " — " (else after "blocked"/": "), coin names removed, ≤ 120 chars
  function detailOf(evt) {
    if (/— skipped\b/.test(evt.msg || '')) return skippedWhy(evt.msg || '');
    let m = (evt.msg || '').replace(/^\s*(?:·\s*)?\[[A-Z0-9_\-]+\]\s*/, '');
    const i = m.indexOf(' — ');
    // " — " inside a closing parenthesis is an aside ("(door legs not met — counted, not opened)"): keep the main clause
    if (i >= 0 && !/^[^(]*\)\s*$/.test(m.slice(i + 3))) m = m.slice(i + 3);
    else if (i >= 0) m = m.replace(/^[^:]*:\s*/, '');
    else {
      const j = m.search(BLOCK_RE);
      m = j >= 0 ? m.slice(j) : m.replace(/^[^:]*:\s*/, '');
    }
    m = m.replace(/\b[A-Z0-9]{2,15}USDT\b:?\s*/g, '').replace(/\s+/g, ' ').trim();
    return m.length > 120 ? m.slice(0, 117) + '…' : m;
  }

  function create(opts) {
    opts = opts || {};
    const momentumOff = opts.momentumOff || (() => false);   // (side) → true when that momentum side is switched off
    let nextId = 1;
    let cycle = null;                 // the momentum scan being collected
    let lastScanSig = null, lastScanRowId = null, lastScanRepeats = 1;
    const recent = new Map();         // sleeve decision key → {id, ts, n}
    const refusals = [];              // {ts, reason} — one per decision (for the gate wall's "recent refusals"), pruned by age
    const lastExit = new Map();       // sym|side → ts of its last exit row (one row per close)
    let veto = { long: null, short: null, at: null };

    function newRow(ts, kind, icon, title, detail, dim) {
      return { id: nextId++, ts, kind, icon, title, detail: detail || '', dim: !!dim };
    }
    function noteRefusal(ts, reason) {
      refusals.push({ ts, reason });
      let k = 0;
      while (k < refusals.length && refusals[k].ts < ts - REFUSAL_KEEP_MS) k++;
      if (k) refusals.splice(0, k);
    }

    function startCycle(ts) {
      cycle = { ts, regime: null, breadth: null, veto: null, signals: new Map(), blocks: new Map() };
    }

    function flushCycle(ts, completedMsg) {
      const c = cycle;
      cycle = null;
      if (!c) return [];
      const out = [];
      veto = { long: (c.veto && c.veto.long) || 'OK', short: (c.veto && c.veto.short) || 'OK', at: ts };
      // group: (side, reason) → coins
      const groups = new Map();
      for (const [key, b] of c.blocks) {
        const [sym, side] = key.split('|');
        const g = groups.get(side + '|' + b.reason) || { side, reason: b.reason, syms: [], details: new Set() };
        g.syms.push(sym);
        g.details.add(b.detail);
        groups.set(side + '|' + b.reason, g);
        if (!momentumOff(side)) noteRefusal(ts, b.reason);   // a switched-off side cannot trade: not a refusal that matters
      }
      const noVerdict = [...c.signals.keys()].filter(k => !c.blocks.has(k));
      const gl = [...groups.values()].sort((a, b) => b.syms.length - a.syms.length || a.reason.localeCompare(b.reason));
      const sig = gl.map(g => g.side + ':' + g.reason + ':' + g.syms.slice().sort().join(',')).join(';') + '|' + noVerdict.sort().join(',');
      const m = /Completed in ([\d.]+)s - (\d+) pairs processed, (\d+) positions? opened/.exec(completedMsg || '');
      const opened = m ? Number(m[3]) : 0;
      const bothOff = momentumOff('LONG') && momentumOff('SHORT');
      if (bothOff && opened === 0) {   // nothing here can trade: one rolling line, refusals counted by reason
        const nref = gl.reduce((a, g) => a + g.syms.length, 0);
        const top = gl.slice(0, 3).map(g => `${g.reason} ${g.syms.length}`).join(' · ');
        const prevId = lastScanSig === '__OFF__' ? lastScanRowId : null;
        lastScanRepeats = prevId != null ? lastScanRepeats + 1 : 1;
        const det = [m ? `${m[2]} pairs` : null, c.regime, c.breadth, `${nref} setups refused${top ? ' (' + top + ')' : ''}`].filter(Boolean).join(' · ');
        const row = newRow(ts, 'scan', '◇', `momentum scans · entries OFF${lastScanRepeats > 1 ? ' · ×' + lastScanRepeats : ''}`, det, true);
        lastScanSig = '__OFF__'; lastScanRowId = row.id;
        return [prevId != null ? { op: 'replace', id: prevId, row } : { op: 'add', row }];
      }
      if (sig === lastScanSig && lastScanRowId != null && opened === 0) {
        lastScanRepeats += 1;
        return [{ op: 'repeat', id: lastScanRowId, n: lastScanRepeats, ts }];
      }
      const head = [m ? `${m[2]} pairs · ${Number(m[1]).toFixed(0)} s · ${opened} opened` : 'scan',
                    c.regime, c.breadth,
                    (c.veto && (c.veto.long || c.veto.short)) ? `veto L ${c.veto.long || 'OK'} · S ${c.veto.short || 'OK'}` : null,
                    bothOff ? 'momentum entries off' : null].filter(Boolean).join(' · ');
      const hr = newRow(ts, 'scan', '◇', 'momentum scan', head, bothOff && opened === 0);
      out.push({ op: 'add', row: hr });
      lastScanSig = sig; lastScanRowId = hr.id; lastScanRepeats = 1;
      for (const g of gl) {
        const coins = g.syms.map(short).join(' ');
        const det = g.details.size === 1 ? [...g.details][0] : `${g.details.size} different readings`;
        out.push({ op: 'add', row: newRow(ts, 'group', '✗', `${g.reason} · ${g.syms.length} ${sidePlural(g.side, g.syms.length)}`,
                                          `${coins}${det ? ' — ' + det : ''}`, momentumOff(g.side)) });
      }
      if (noVerdict.length) {
        out.push({ op: 'add', row: newRow(ts, 'group', '·', `signal, no verdict logged · ${noVerdict.length}`,
                                          noVerdict.map(k => short(k.split('|')[0]) + ' ' + k.split('|')[1].toLowerCase()).join(' · '), true) });
      }
      return out;
    }

    function sleeveDecision(evt, ts) {
      const sym = evt.symbol, tag = evt.tag || '';
      // a guard every sleeve passes through (funding / depth / manual block …): the guard is the reason, the sleeve named in the line is who
      const shared = ANY_SLEEVE_GUARD_RE.test(tag);
      const named = _body(evt.msg).match(NAMES_SLEEVE_RE);
      const who0 = SLEEVE_RE.test(tag) ? sleeveName(tag)
        : (named ? (/^MOMENTUM/.test(named[0]) ? 'momentum' : sleeveName(named[0].replace(/:.*$/, ''))) : (shared ? 'bot' : 'momentum'));
      const r0 = shared ? tag : reasonOf(evt);
      const reason = (r0 === 'refused' || r0 === 'skipped') ? who0 + ' ' + r0 : r0;   // a bare "refused" / "skipped" names its sleeve
      const key = tag + '|' + sym + '|' + reason + '|' + who0;   // a WILLY and an HT refusal on one coin stay two rows
      const prev = recent.get(key);
      noteRefusal(ts, reason);
      if (prev && ts - prev.ts < REPEAT_MS) {
        prev.n += 1; prev.ts = ts;
        return [{ op: 'repeat', id: prev.id, n: prev.n, ts }];
      }
      const side = evt.side ? ' ' + evt.side.toLowerCase() : '';
      const row = newRow(ts, 'decision', '✗', `${short(sym)} · ${who0}${side} · ${reason.replace(who0 + ' ', '')}`, detailOf(evt));
      recent.set(key, { id: row.id, ts, n: 1 });
      if (recent.size > 500) recent.delete(recent.keys().next().value);
      return [{ op: 'add', row }];
    }

    function ingest(evt) {
      if (!evt || evt.tag === 'HEARTBEAT') return [];
      const sym = symOf(evt);
      if (sym !== evt.symbol) evt = Object.assign({}, evt, { symbol: sym });
      const ts = (Number(evt.ts) || Date.now() / 1000) * 1000;
      const msg = evt.msg || '';
      const tag = evt.tag || 'RAW';
      const out = [];

      // ── momentum scan lifecycle ──
      if (tag === 'SCAN' && /Starting scan_and_trade cycle/.test(msg)) {
        if (cycle) out.push(...flushCycle(ts, ''));
        startCycle(ts);
        return out;
      }
      if (tag === 'SCAN' && /Completed in [\d.]+s/.test(msg)) return flushCycle(ts, msg);
      if (cycle) {
        let m;
        if (tag === 'SCAN' && (m = /BTC regime=(\w+)/.exec(msg))) { cycle.regime = m[1]; return out; }
        if (tag === 'BREADTH' && (m = /Bull=([\d.]+)%.*?Bear=([\d.]+)%/.exec(msg))) {
          cycle.breadth = `breadth ${Math.round(+m[1])} / ${Math.round(+m[2])}`; return out;
        }
        if (tag === 'FILTER_BLOCK_ATTRIB' && (m = /LONG=(\w+) SHORT=(\w+)/.exec(msg))) {
          cycle.veto = { long: m[1] === 'OK' ? null : m[1], short: m[2] === 'OK' ? null : m[2] }; return out;
        }
        if ((m = /\[SIGNAL-FOUND\]\s+([A-Z0-9]{2,15}USDT):\s+(LONG|SHORT)\s+(\w+)/.exec(msg))) {
          cycle.signals.set(m[1] + '|' + m[2], m[3]); return out;
        }
        if (tag === 'SIGNAL' && evt.symbol && evt.side && /candidate accepted/.test(msg)) {
          cycle.signals.set(evt.symbol + '|' + evt.side, 'accepted'); return out;
        }
      }

      // ── always a row: fills, closes, warnings / errors ──
      // (705 deep review) an entry row only from a POST-fill line — [ENTRY_EXEC] (every book-path sleeve: FRENZY / WILLY / HT / EXH /
      // DIST / Flatbase / ENCORE / SURGE) or [DEBUG_OPENED] (momentum); [TRADE] / [MAKER_ENTRY] / [CELL_MULT] come before refusals
      if (QUIET_TAG_RE.test(tag)) return out;
      let mm;
      if (tag === 'ENTRY_EXEC' && evt.symbol && (mm = /USDT (LONG|SHORT) \(([A-Z_]+)\):\s*(.*)$/.exec(msg))) {
        const r = newRow(ts, 'entry', '✓', `${short(evt.symbol)} · ${sleeveName(mm[2])} ${mm[1].toLowerCase()} · OPENED`,
                         mm[3].length > 120 ? mm[3].slice(0, 117) + '…' : mm[3]);
        r.sound = mm[1] === 'SHORT' ? 'short' : 'long';
        out.push({ op: 'add', row: r });
        return out;
      }
      if (tag === 'DEBUG_OPENED' && evt.symbol && (mm = /USDT (\w+) (\w+): open_position returned order id=(\d+)/.exec(msg))) {
        const isShort = /SELL|SHORT/.test(mm[1]);
        const r = newRow(ts, 'entry', '✓', `${short(evt.symbol)} · momentum ${isShort ? 'short' : 'long'} · OPENED`,
                         `${mm[1]} ${mm[2]} · order #${mm[3]}`);
        r.sound = isShort ? 'short' : 'long';
        out.push({ op: 'add', row: r });
        return out;
      }
      // one row per close: [PORTFOLIO_CLOSE] (paper + live) or [CLOSE_COMMITTED] (live), whichever comes first; $ net P&L
      if ((tag === 'PORTFOLIO_CLOSE' || tag === 'CLOSE_COMMITTED') && evt.symbol) {
        const k = evt.symbol + '|' + (evt.side || '');
        const prevTs = lastExit.get(k);
        if (prevTs != null && Math.abs(ts - prevTs) < EXIT_DEDUPE_MS) return out;
        lastExit.set(k, ts);
        if (lastExit.size > 300) lastExit.delete(lastExit.keys().next().value);
        const pm = tag === 'PORTFOLIO_CLOSE' ? /PnL=([+-]?[\d.]+)/.exec(msg) : /pnl=\$(-?[\d.]+)/.exec(msg);
        const rm = /reason=([A-Za-z0-9_]+)/.exec(msg);
        const p = pm ? parseFloat(pm[1]) : NaN;
        const usd = isFinite(p) ? ` · ${p >= 0 ? '+' : '−'}$${Math.abs(p).toFixed(2)}` : '';
        const side = evt.side ? ' ' + evt.side.toLowerCase() : '';
        const r = newRow(ts, isFinite(p) && p < 0 ? 'exit loss' : 'exit', '■', `${short(evt.symbol)}${side} · CLOSED${usd}`, rm ? rm[1] : '');
        if (isFinite(p)) r.sound = p < 0 ? 'loss' : 'win';     // 🔔 (714) unknown P&L = no close sound
        out.push({ op: 'add', row: r });
        return out;
      }
      if (evt.category === 'ENTRY' || evt.category === 'EXIT') return out;   // the other fill / close steps are progress (raw log)
      if (tag === 'MARKET_CRASH' && /\b(ON|OFF)\b/.test(msg)) {
        const on = /🌋|\bON\b/.test(msg) && !/✅ OFF|\bOFF\b/.test(msg);
        out.push({ op: 'add', row: newRow(ts, on ? 'gate on' : 'gate', on ? '▲' : '▽', `MARKET_CRASH ${on ? 'ON — WILLY / HT / ENCORE longs blocked' : 'OFF — longs allowed'}`, detailOf(evt)) });
        return out;
      }

      // ── sleeve setups being watched (Flatbase waiting for its S4 close, an armed WILLY / HT) ──
      if (evt.symbol && SLEEVE_RE.test(tag) && WATCH_RE.test(msg) && !BLOCK_RE.test(msg)) {
        const key = 'watch|' + tag + '|' + evt.symbol;
        const prev = recent.get(key);
        if (prev && ts - prev.ts < REPEAT_MS) { prev.n += 1; prev.ts = ts; return [{ op: 'repeat', id: prev.id, n: prev.n, ts }]; }
        const row = newRow(ts, 'watch', '◌', `${short(evt.symbol)} · ${sleeveName(tag)} · setup`, detailOf(evt));
        recent.set(key, { id: row.id, ts, n: 1 });
        return [{ op: 'add', row }];
      }

      // ── decisions: refusals with a coin ──
      if (evt.symbol && BLOCK_RE.test(msg)) {
        if (cycle && !SLEEVE_RE.test(tag)) {
          const key = evt.symbol + '|' + (evt.side || 'LONG');
          const reason = reasonOf(evt);
          const prev = cycle.blocks.get(key);
          // the engine's own "last block" verdict (OPEN_FILTERED) is final; otherwise the first refusal seen decides
          if (!prev || /last block:/.test(msg)) cycle.blocks.set(key, { reason, detail: /last block:/.test(msg) && prev ? prev.detail : detailOf(evt) });
          return out;
        }
        // (DL 711) a momentum refusal OUTSIDE a scan = the middle of a scan the page joined late (restart / reconnect): while that
        // momentum side is switched off it can never trade → not a row, not a refusal count (inside a scan it folds as usual)
        if (_isMomentumOnly(evt, tag, msg) && evt.side && momentumOff(evt.side === 'SHORT' ? 'SHORT' : 'LONG')) return out;
        return sleeveDecision(evt, ts);   // outside a scan (or a sleeve's own verdict): one row per decision
      }

      if ((evt.level === 'ERROR' || evt.level === 'CRITICAL' || evt.level === 'WARNING' || evt.category === 'WARN')
          && !(/_EXIT$/.test(tag) && evt.level === 'WARNING')) {   // a sleeve's exit notice is followed by its close row
        out.push({ op: 'add', row: newRow(ts, evt.level === 'WARNING' || evt.category === 'WARN' ? 'warn' : 'error', '!',
                                          tag !== 'RAW' ? tag : 'warning', detailOf(evt) || msg.slice(0, 120)) });
      }
      return out;
    }

    function refusalCounts(sinceMs) {
      const c = new Map();
      for (const r of refusals) if (r.ts >= sinceMs) c.set(r.reason, (c.get(r.reason) || 0) + 1);
      return [...c.entries()].sort((a, b) => b[1] - a[1]).map(([reason, n]) => ({ reason, n }));
    }

    // the renderer dropped row `id` (300-row cap) → a later repeat of that decision must make a NEW row, not bump a ghost
    function forget(id) {
      for (const [k, v] of recent) if (v.id === id) recent.delete(k);
      if (lastScanRowId === id) { lastScanRowId = null; lastScanSig = null; }
    }

    return { ingest, refusalCounts, forget, veto: () => veto };
  }

  const api = { create, _reasonOf: reasonOf, _detailOf: detailOf, _sleeveName: sleeveName };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.LTTape = api;
})(typeof window !== 'undefined' ? window : this);
