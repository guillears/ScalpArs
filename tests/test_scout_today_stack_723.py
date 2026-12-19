"""🔧 DECISION_LOG 723 — four scout lines read TODAY'S stack (FB sleeve gate DL 348 · BANK-TYPE DL 429 · M1 DL 539 · DIST gate DL 586).
Pure, no network: the walk, the pin, the config, the BTC daily rows and the today's-stack builder are injected."""
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), ROOT]
import today_stack_723 as TS                  # noqa: E402
import scout_flatbase_confirm_watch as W      # noqa: E402
import scout_flatbase_short as FS             # noqa: E402
import scout_distribution_586 as SD           # noqa: E402

DAY = 86_400_000
EXIT_MS = int(pd.Timestamp("2026-12-02 13:44").value // 10**6)      # today's exit deploy (DL 685 + 10 min)


def _cfg(tmp_path, **th):
    base = dict(flatbase_funding_above_base_block=True, flatbase_max_entry_funding_rate=0.00005, flatbase_higher_high_block=False,
                flatbase_stop_counts_funding=False, flatbase_invest_mult=0.2, distribution_rsi1h_min=74.07,
                distribution_crash_funding_block_enabled=True, distribution_crash_btc_dd_pct=-20.0, distribution_crash_funding_min=0.00005)
    base.update(th)
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps({"thresholds": base}))
    return str(p)


def _pin():
    t = int(pd.Timestamp("2026-11-05 04:00").value // 10**6)
    return pd.DataFrame([
        dict(src="master", era="B25", pair="MAUSDT", te=t, real_te=t + 9_000, tx=t + 3_600_000, net=4.94, kind="kept (modelled confirm entry)"),
        dict(src="master", era="B26", pair="HHUSDT", te=t + DAY, real_te=t + DAY, tx=t + DAY + 3_600_000, net=-10.09, kind="HH re-admitted (real fill)"),
        dict(src="batch", era="B28", pair="SHUSDT", te=t + 20 * DAY, real_te=t + 20 * DAY, tx=t + 20 * DAY + 3_600_000, net=4.93,
             kind="HH re-admitted (shadow at the 5m open)"),
        dict(src="batch", era="B28", pair="RFUSDT", te=t + 21 * DAY, real_te=t + 21 * DAY, tx=t + 21 * DAY + 3_600_000, net=-10.2,
             kind="kept (real fill)"),                                                    # the pin's batch REAL fills are rebuilt from the exports
    ])


def _fills():
    rows = [("BLKUSDT", "2026-11-19 08:00:19", -9.94, 0.000109),   # FUNDING_ABOVE_BASE today → out
            ("OLDUSDT", "2026-11-26 20:00:20", -10.09, -0.0026),    # older exit (funding stop era) → re-walked
            ("NOWUSDT", "2026-12-09 20:00:38", 4.93, 0.00003),      # ran today's exit, path not ready → booked
            ("PNDUSDT", "2026-11-28 08:00:20", 4.94, -0.0001)]      # older exit, no walk yet → pending (out, counted)
    f = pd.DataFrame([dict(pair=p, o=pd.Timestamp(o), opened_at=o, closed_at=str(pd.Timestamp(o) + pd.Timedelta(hours=5)), E=1.0,
                           pct=x, entry_funding_rate=fr) for p, o, x, fr in rows])
    return f


def _walk(pair, te, E):
    if pair == "OLDUSDT":
        return dict(NTP_PSL_net=4.93, NTP_PSL_why="TP", NTP_PSL_hold=47.5, NTP_net=-10.2, NTP_hold=30.0)
    return None


def test_fb_blocked_out_old_exit_repriced_today_exit_booked(tmp_path):
    T, info = TS.fb_today_stack(_fills(), walk_fn=_walk, cfg_path=_cfg(tmp_path), pin=_pin(), today_exit_ms=EXIT_MS)
    assert "BLKUSDT" not in set(T.pair) and info["blocked"][0][0] == "BLKUSDT" and info["blocked"][0][2] == "FUNDING_ABOVE_BASE"
    old = T[T.pair == "OLDUSDT"].iloc[0]
    assert old.net == pytest.approx(4.93) and old.how.startswith("re-walked")          # −10.09 booked → +4.93 on today's exit
    assert int(old.tx) == int(pd.Timestamp("2026-11-26 20:00:20").value // 10**6) + int(47.5 * 3_600_000)   # walk holds are hours
    assert T[T.pair == "NOWUSDT"].iloc[0].net == pytest.approx(4.93)
    assert "PNDUSDT" not in set(T.pair) and info["pending"][0][0] == "PNDUSDT"
    assert "RFUSDT" not in set(T.pair)                                                   # pin batch real fills never double-count
    assert set(T[T.block == "master"].pair) == {"MAUSDT", "HHUSDT"} and "SHUSDT" in set(T.pair)


def test_fb_live_config_read_at_run_time(tmp_path):
    T, info = TS.fb_today_stack(_fills(), walk_fn=_walk, cfg_path=_cfg(tmp_path, flatbase_funding_above_base_block=False,
                                                                       flatbase_higher_high_block=True), pin=_pin(), today_exit_ms=EXIT_MS)
    assert not info["blocked"] and info["pending"][0][0] == "BLKUSDT"                    # the filter off → no longer blocked (older exit, no walk → pending)
    assert info["hh_dropped"] == 2 and not ({"HHUSDT", "SHUSDT"} & set(T.pair))          # the HH block back on → every HH re-admit drops


def test_fb_sleeve_gate_frozen_text_kept_and_annotated(tmp_path):
    L = FS.today_stack_lines(_fills(), "OFF", walk_fn=_walk, spans={}, pin=_pin(), today_exit_ms=EXIT_MS, cfg_path=_cfg(tmp_path))
    assert L[0].startswith("  ⚠ frozen on AS-BOOKED fills (main read OFF") and "never re-decided" in L[0]
    assert "today's stack" in L[1] and "master 2 · 50% · -2.57" in L[1] and "batch 3 · 100% · +4.93" in L[1]
    assert "BLK 11-19 FUNDING_ABOVE_BASE" in L[2] and "PND 11-28" in L[2]
    assert FS.today_stack_lines(_fills(), "COLLECTING", walk_fn=_walk, spans={}, pin=_pin(), today_exit_ms=EXIT_MS,
                                cfg_path=_cfg(tmp_path))[0] == "  🔧 today's stack reads (DL 723):"
    # the run() line keeps the gate's own text verbatim, labelled as booked
    src = open(os.path.join(ROOT, "scripts", "scout_flatbase_short.py"), encoding="utf-8").read()
    assert 'L.append(f"Gate verdict: {v} [as booked (history)] — {txt} (booked as traded' in src
    assert FS.today_stack_lines(None, "OFF", walk_fn=_walk, spans={}, pin="bad", today_exit_ms=EXIT_MS)[0].startswith("  🔧 today's-stack read unavailable")


def test_dcr_one_size():
    t = int(pd.Timestamp("2026-11-18 12:00").value // 10**6)
    assert TS.dcr([10.0], [t], "2026-11-18", "2026-11-19", 0.5) == pytest.approx(((1.05) ** 0.5 - 1) * 100)
    assert TS.line(pd.DataFrame(dict(net=[1.0, -1.0]))) == "2 · 50% · +0.00"


# ── BANK-TYPE / M1 (DL 429 / 539) ─────────────────────────────────────────────────────────────────────────────────────────────────
def _bank_fills(n_sh, pct_sh, n_dp=5, pct_dp=4.94, t0="2026-12-03 04:00:10"):
    rows = []
    t = pd.Timestamp(t0)
    for i in range(n_dp + n_sh):
        sh = i >= n_dp
        rows.append(dict(pair=f"P{i}USDT", o=t + pd.Timedelta(hours=8 * i), te=int((t + pd.Timedelta(hours=8 * i)).value // 10**6),
                         depth=(0.5 if sh else 3.0), pct=(pct_sh if sh else pct_dp), entry_frenzy_vwap=1.0, entry_frenzy_vs_vwap_pct=0.0))
    return pd.DataFrame(rows)


def test_bank_today_maps_depth_drops_blocked_and_unscored_shadow():
    f = _bank_fills(2, -10.09, n_dp=1)
    ship = pd.Timestamp("2026-11-02 13:39")
    T = pd.DataFrame(dict(block="batch", era="batch", pair=["P0USDT", "P1USDT", "SHUSDT"], o=[f.o[0], f.o[1], f.o[0]],
                          ro=[f.o[0], f.o[1], pd.NaT], net=[4.93, 4.93, 4.94], kind="x", tx=0, how="x"))
    B = W.bank_today(f, T, ship)                                   # P2 (shallow, −10.09 booked) is absent from T = blocked today → out
    assert list(B.pair) == ["P0USDT", "SHUSDT", "P1USDT"] and B.set_index("pair").pct["P1USDT"] == 4.93   # today's-stack %, not booked
    assert B.set_index("pair").depth["P1USDT"] == 0.5 and pd.isna(B.set_index("pair").depth["SHUSDT"])


def _stack_from(f, net=None):
    def fn(_fills):
        T = pd.DataFrame(dict(block="batch", era="batch", pair=f.pair.values, o=f.o.values, ro=f.o.values,
                              net=(f.pct.values if net is None else net), kind="real fill", tx=0, how="x"))
        return T.assign(W=T.net > 0), {"blocked": [("XUSDT", pd.Timestamp("2026-11-19"), "FUNDING_ABOVE_BASE")], "pending": []}
    return fn


def test_bank_freezes_on_today_stack_not_as_booked(tmp_path, monkeypatch):
    f = _bank_fills(10, -10.09)                                    # as booked: shallow 10 · avg −10.09 < deep → would be a CANDIDATE
    monkeypatch.setattr(W, "bank_depth", lambda keep, led: f)
    monkeypatch.setattr(FS, "read_decisions", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(FS, "load_ledger", lambda fr: pd.DataFrame())
    st = {}
    sp = tmp_path / "s.json"
    net = [4.94] * 5 + [4.93] * 10                                  # on today's stack the shallow fills re-walk to TP
    newest = pd.Timestamp("2027-01-01")
    L = W.bank_lines(f, 0, st, str(sp), newest=newest, bars_fn=lambda *a: None, ship=pd.Timestamp("2026-11-02"), stack_fn=_stack_from(f, net))
    txt = "\n".join(L)
    assert "as booked (history" in txt and "shallow (< 1 %): N 10 · WR 0% · avg -10.090 %" in txt              # history kept
    assert "shallow (< 1 %), today's stack: N 10 · WR 100% · avg +4.930 %" in txt and "X 11-19 FUNDING_ABOVE_BASE" in txt
    assert st[W.BANK_KEY]["state"] == 'KEEP "any close below"' and st[W.BANK_KEY]["cohort"] == W.BANK_STACK_TAG   # decided on today's stack
    assert "M1 shadow" in txt and "— today's stack (DL 723):" in txt


def test_bank_pre_723_frozen_record_is_annotated_never_redecided(monkeypatch):
    f = _bank_fills(10, -10.09)
    monkeypatch.setattr(W, "bank_depth", lambda keep, led: f)
    monkeypatch.setattr(FS, "read_decisions", lambda p=None: pd.DataFrame())
    monkeypatch.setattr(FS, "load_ledger", lambda fr: pd.DataFrame())
    rec = dict(state="1 % MARGIN CANDIDATE (operator decides; never automatic)", detail="shallow N 10 …", at="2026-12-01 00:00 UTC",
               run_at="2026-12-04 00:00 UTC")
    st = {W.BANK_KEY: dict(rec)}
    L = W.bank_lines(f, 0, st, None, bars_fn=lambda *a: None, ship=pd.Timestamp("2026-11-02"), stack_fn=_stack_from(f, [4.94] * 5 + [4.93] * 10))
    txt = "\n".join(L)
    assert st[W.BANK_KEY] == rec                                                                           # frozen text unchanged
    assert f"**Frozen verdict ({rec['at']}, frozen {rec['run_at']}): {rec['state']}** ({rec['detail']})" in txt
    assert "⚠ frozen on AS-BOOKED fills; today's stack reads: shallow N 10 · WR 100% · avg +4.930 %" in txt


# ── DIST gate (DL 586) ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _btc_daily(crash_from):
    """40 daily rows: high 100 until crash_from, then closes at 70 (−30 % under the 30-day high)."""
    t0 = int(pd.Timestamp("2026-10-20").value // 10**6)
    out = []
    for i in range(60):
        t = t0 + i * DAY
        c = 70.0 if t >= int(pd.Timestamp(crash_from).value // 10**6) else 100.0
        out.append([t, c, max(c, 100.0 if c == 100.0 else 71.0), c, c])
    return out


def _dist_frame():
    rows = [("CRUSDT", "2026-11-19 09:15:17", -5.97, 0.000123, 89.1),    # crash × funding ≥ 0.005 % → DIST_CRASH_FUNDING
            ("SQUSDT", "2026-11-19 14:00:00", 9.95, -0.0149, 90.3),      # crash but funding < cut (a squeeze) → kept
            ("RSUSDT", "2026-11-20 10:00:00", -6.0, -0.001, 70.0),       # RSI1h below 74.07 → out
            ("OKUSDT", "2026-11-25 08:30:11", -6.01, -0.003, 84.8)]
    a = pd.DataFrame([dict(opened_at=o, pair=p, direction="SHORT", status="CLOSED", entry_strategy="DISTRIBUTION_SHORT", pnl=x,
                           pnl_percentage=x, close_reason="STOP_LOSS" if x < 0 else "FRENZY_TP", notional_value=1000.0,
                           entry_dist_model_slip_pct=0.0, entry_dist_q5_usd=1e6, entry_depth_mode=None, entry_depth_walk_pct=None,
                           entry_funding_rate=fr, entry_dist_rsi1h=r, distribution_trail_k=1.0) for p, o, x, fr, r in rows])   # 🔁 (794) trail rows
    a["o"] = pd.to_datetime(a.opened_at)
    return a


def test_dist_today_stack_live_filters(tmp_path):
    a = _dist_frame().assign(net=lambda d: d.pnl_percentage)
    k, blocked, unread = TS.dist_today_stack(a, _btc_daily("2026-11-10"), _cfg(tmp_path))
    assert list(k.pair) == ["SQUSDT", "OKUSDT"] and unread == 0
    assert dict((p, c) for p, _, c in blocked) == {"CRUSDT": "DIST_CRASH_FUNDING", "RSUSDT": "DIST_RSI1H"}
    k2, b2, u2 = TS.dist_today_stack(a, [], _cfg(tmp_path))                 # BTC drawdown unreadable → fail-open (kept, counted)
    assert "CRUSDT" in set(k2.pair) and u2 == 3
    stale = [r for r in _btc_daily("2026-11-10") if r[0] < int(pd.Timestamp("2026-11-15").value // 10**6)]   # cache ends days before
    assert TS.dd30_at(stale, int(pd.Timestamp("2026-11-19 09:15").value // 10**6)) is None                  # → never a stale close
    k3, _, _ = TS.dist_today_stack(a, _btc_daily("2026-11-10"), _cfg(tmp_path, distribution_crash_funding_block_enabled=False))
    assert "CRUSDT" in set(k3.pair)                                        # the live switch is read at run time


def test_dist_gate_counts_today_stack_and_annotates_frozen(tmp_path):
    a = _dist_frame()
    since = int(pd.Timestamp("2026-11-18").value // 10**6)
    kw = dict(frame=a, since_ms=since, tally={}, journal=pd.DataFrame(), btc_daily=_btc_daily("2026-11-10"), cfg_path=_cfg(tmp_path),
              state_kept=str(tmp_path / "k.json"), state_blocked=str(tmp_path / "b.json"), cache_path=None)
    txt = SD.report(state_path=str(tmp_path / "s.json"), **kw)
    assert "now (today's stack, DL 723): COLLECTING — ⏳ 2/30" in txt and "fills, today's stack: N 2 · WR 50.0 %" in txt
    assert "CR 11-19 DIST_CRASH_FUNDING" in txt and "RS 11-20 DIST_RSI1H" in txt
    assert "as booked (history" in txt and "⏳ 4/30" in txt and "fills, as booked: N 4" in txt
    fz = tmp_path / "f.json"
    rec = dict(verdict="OFF", detail="frozen as booked", run_at="2026-12-01 00:00 UTC")
    fz.write_text(json.dumps(rec))
    txt = SD.report(state_path=str(fz), **kw)
    assert "FROZEN (2026-12-01 00:00 UTC): OFF — frozen as booked" in txt and json.load(open(fz)) == rec      # never re-decided
    assert "⚠ frozen on AS-BOOKED fills; today's stack reads: fills: N 2" in txt


def test_dist_freeze_written_this_run_carries_the_cohort_tag(tmp_path):
    t0 = pd.Timestamp("2026-12-01")
    rows = [dict(opened_at=str(t0 + pd.Timedelta(hours=9 * i)), pair=f"P{i}USDT", direction="SHORT", status="CLOSED",
                 entry_strategy="DISTRIBUTION_SHORT", pnl=-1.0, pnl_percentage=-1.0, close_reason="STOP_LOSS", notional_value=1000.0,
                 entry_dist_model_slip_pct=0.05, entry_dist_q5_usd=1e6, entry_depth_mode=None, entry_depth_walk_pct=None,
                 entry_funding_rate=-0.001, entry_dist_rsi1h=80.0, distribution_trail_k=1.0) for i in range(31)]   # 🔁 (794) trail rows
    a = pd.DataFrame(rows); a["o"] = pd.to_datetime(a.opened_at)
    st = tmp_path / "s.json"
    txt = SD.report(frame=a, since_ms=int(t0.value // 10**6), state_path=str(st), tally={}, journal=pd.DataFrame(), btc_daily=[],
                    cfg_path=_cfg(tmp_path), state_kept=str(tmp_path / "k.json"), state_blocked=str(tmp_path / "b.json"), cache_path=None)
    rec = json.load(open(st))
    assert rec["verdict"] == "OFF" and rec["cohort"] == "today's stack (DL 723)" and "⚠ frozen on AS-BOOKED" not in txt


def test_committed_pin_loads_and_holds_master_plus_hh():
    P = pd.read_csv(TS.FB_PIN)
    assert set(P.columns) == {"src", "era", "pair", "te", "real_te", "tx", "net", "kind"}
    assert (P.src == "master").sum() == 20 and P.kind.str.startswith("HH re-admitted").sum() == 6
    T, info = TS.fb_today_stack(pd.DataFrame(), walk_fn=lambda *a: None, today_exit_ms=0)
    m = T[T.block == "master"]
    assert len(m) == 20 and round(m.net.mean(), 2) == 4.20 and (m.net > 0).mean() == 0.95
