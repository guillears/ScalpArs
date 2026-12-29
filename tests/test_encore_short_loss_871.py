"""DL 871 watch line: Short ENCORE after a losing EXH, the 4-hour check (tracking only)."""
import json
import os
import sys

import pandas as pd
import pytest

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(R, "scripts"))
import scout_encore_short_loss_871 as L        # noqa: E402

C = L.FLOOR + L.HOUR                            # the stop
T0 = C + L.M5 + 4 * L.HOUR                      # the paper entry


def bars(px, after=(), n=None, vol=1e5):
    """300 candles at px before the entry, then (h, l) pairs around an open of px, then flat."""
    b = [(T0 - (300 - i) * L.M5, px, px, px, px, vol) for i in range(300)]
    b += [(T0 + i * L.M5, px, h, lo, px, vol) for i, (h, lo) in enumerate(after)]
    return b + [(T0 + i * L.M5, px, px, px, px, vol) for i in range(len(after), n or 0)]


NOW = T0 + 200 * L.HOUR


def test_target_stop_and_worst_order():
    assert L.judge(100, C, bars(90, [(90, 80)]), [], NOW)["net"] == pytest.approx(10.0, abs=0.03)
    assert L.judge(100, C, bars(90, [(100, 90)]), [], NOW)["net"] == pytest.approx(-10.1, abs=0.03)
    assert L.judge(100, C, bars(90, [(100, 80)]), [], NOW)["net"] < -10        # both inside one candle → the stop


def test_only_under_the_first_entry_and_enough_volume():
    assert L.judge(90, C, bars(90, [(90, 80)]), [], NOW)["state"] == "ABOVE"
    assert L.judge(100, C, bars(90, [(90, 80)], vol=1e4), [], NOW)["state"] == "VOLUME"
    assert L.judge(100, C, [], [], C + L.HOUR)["state"] == "WAIT"
    assert L.judge(100, C, [], [], NOW)["state"] == "NODATA"


def test_time_exit_open_and_funding():
    assert L.judge(100, C, bars(90, n=100), [], T0 + 100 * L.M5)["state"] == "OPEN"
    r = L.judge(100, C, bars(90, n=1440), [(T0 + L.HOUR, -0.01), (T0 - 1, -0.5)], NOW)
    assert r["state"] == "DONE" and r["net"] == pytest.approx(-0.3 - 1.0, abs=0.02)


def frame(rows):
    f = lambda t: pd.Timestamp(t, unit="ms").isoformat()
    return pd.DataFrame([dict(pair=p, closed_at=f(c), opened_at=f(c - L.HOUR), pnl_percentage=y, entry_price=100.0, close_reason="STOP_LOSS") for p, c, y in rows])


def test_cases_need_a_loss_after_the_floor():
    assert [p for _, p, _ in L.cases(frame([("A", C, -6), ("B", C, 6), ("D", L.FLOOR - 1000, -6), ("E", C, -1)]))] == ["A"]
    f = frame([("A", C, -6), ("B", C, -6), ("D", C, -6)]).assign(close_reason=["STOP_LOSS", "MANUAL_CLOSE", "MAX_HOLD_TIME"])
    assert [p for _, p, _ in L.cases(f)] == ["A"]                               # only the bot's own stop


def test_a_dead_coin_never_holds_the_line(tmp_path):
    late = C + 8 * 24 * L.HOUR
    r = L.judge(100, C, bars(90, n=50), [], late)                               # stops trading inside the paper short
    assert r["state"] == "DONE" and r["end"] == T0 + 50 * L.M5

    class Gone(Exception):
        code = 400

    def fetch(p, c, now):
        raise Gone()
    k = str(tmp_path / "c")
    assert "no candles 1" in "\n".join(L.report(frame([("X", C, -6)]), NOW - 150 * L.HOUR, fetch, str(tmp_path / "s"), k))
    t = "\n".join(L.report(frame([("X", C, -6)]), late, fetch, str(tmp_path / "s"), k))
    assert "left out 1" in t and "could not be read" not in t


def test_funding_covers_the_whole_paper_short(monkeypatch):
    import scout_exh_nospot_630 as NS
    seen = []
    monkeypatch.setattr(NS, "_get", lambda u: seen.append(u) or ([dict(fundingTime=T0 + 3, fundingRate="0.001")] if "fundingRate" in u else []))
    _, f = L.fetch("X", C, NOW)
    assert f"startTime={T0}&" in seen[-1] and "limit=1000" in seen[-1]
    assert L.judge(100, C, bars(90, [(90, 80)]), f, NOW)["net"] == L.judge(100, C, bars(90, [(90, 80)]), [], NOW)["net"]    # the entry minute's own settlement


def test_gate_reads_once_and_waits_for_unread_cases(tmp_path):
    assert L.gate([1.0] * 14)[0] == "COLLECTING"
    assert L.gate([1.0] * 15)[0] == "BRING TO OPERATOR"
    assert L.gate([-0.5] * 14 + [10.0])[0] == "RETIRE"                          # carried by one trade
    s, k = str(tmp_path / "s.json"), str(tmp_path / "c.json")
    fr = frame([(f"P{i}", C, -6) for i in range(15)] + [("BAD", C, -6)])

    def fetch(p, c, now):
        if p == "BAD":
            raise RuntimeError("weight")
        return bars(90, [(90, 80)]), []
    t = "\n".join(L.report(fr, NOW, fetch, s, k))
    assert "COLLECTING" in t and "not read this run 1" in t and "verdict" not in (json.load(open(s)) if os.path.exists(s) else {})
    assert len(json.load(open(k))) == 15                                        # finished cases kept, the unread one asked again
    t = "\n".join(L.report(fr[fr.pair != "BAD"], NOW, None, s, k))
    assert "BRING TO OPERATOR" in t and json.load(open(s))["verdict"] == "BRING TO OPERATOR"


def test_one_paper_short_per_coin(tmp_path):
    fr = frame([("A", C, -6), ("A", C + L.HOUR, -6)])
    t = "\n".join(L.report(fr, T0 + 9 * L.HOUR, lambda p, c, n: (bars(90, n=100), []), str(tmp_path / "s"), str(tmp_path / "c")))
    assert "paper short open 1" in t


def test_registered_and_in_the_scout():
    import observe_registry as OR
    w = OR.EXIT["scout_encore_short_loss_871.py"]["walks"]
    js = json.load(open(os.path.join(R, "trading_config.json")))
    th = js.get("thresholds", js)
    assert (w["encore_short_tp_pct"], w["encore_short_stop_pct"], w["encore_short_max_hold_hours"]) == (L.TP, L.SL, L.HOLD_BARS / 12)
    assert not [k for k, v in w.items() if th.get(k) != v]
    assert "scout_encore_short_loss_871" in open(os.path.join(R, "scripts", "opportunity_scout.py")).read()
