"""⚡👁 DECISION_LOG 721 — FB_QUICK_TP (+1.5 % within 2 min) + DIST_QUICK_TP (+4 % within 5 min) observe lines. Pure math, no network:
the fire rule, short direction, fee, two-sided Δ counting, the frozen gate (CANDIDATE / RETIRE / COLLECTING), unpriced never counted,
registry + scout hooks."""
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import quick_tp_ticks as Q  # noqa: E402
import scout_dist_quick_tp_721 as DQ  # noqa: E402
import scout_fb_quick_tp_721 as FQ  # noqa: E402

MIN = 60_000
TE = 1_800_000_000_000
E = 100.0


def _fire(t_min, price, X=1.5, T=2.0, thru=0.0, booked=-10.0, close_ms=None, own_tp=None):
    hit = Q.first_through_ms([(TE + int(t_min * MIN), price)], TE, E, X, thru)
    return Q.shadow_fill(booked, TE, hit, X, T, close_ms, own_tp)


def test_fire_rule_time_window():
    assert _fire(1.9, 98.4)["fired"] is True                       # +1.6 % at 1.9 min → fires
    assert _fire(2.1, 98.4)["fired"] is False                      # 2.1 min → booked
    assert _fire(2.0, 98.4)["fired"] is True                       # inclusive at T
    s = _fire(2.1, 98.4, booked=-10.0)
    assert s["shadow"] == -10.0 and s["delta"] == 0.0


def test_short_direction_and_trade_through():
    assert _fire(1.0, 101.6)["fired"] is False                     # up is against a short
    assert _fire(1.0, 98.5)["fired"] is False                      # exactly at the level: no trade THROUGH
    assert _fire(1.0, 98.49)["fired"] is True
    assert _fire(1.0, 95.98, X=4.0, T=5.0, thru=0.05)["fired"] is False   # DIST needs 0.05 % through: level 95.95
    assert _fire(1.0, 95.94, X=4.0, T=5.0, thru=0.05)["fired"] is True
    assert Q.first_through_ms([(TE - 1000, 90.0)], TE, E, 1.5) is None    # a pre-entry print never counts


def test_fee_and_delta_two_sided():
    s = _fire(1.0, 98.0, booked=-10.0)
    assert s["shadow"] == pytest.approx(1.5 - 0.07) and s["delta"] == pytest.approx(11.43)
    w = _fire(1.0, 98.0, booked=4.93)
    assert w["delta"] == pytest.approx(1.43 - 4.93)
    rows = [dict(s, booked=-10.0, label="a"), dict(w, booked=4.93, label="b"),
            dict(_fire(3.0, 98.0, booked=-5.0), booked=-5.0, label="c")]
    t = Q.tally(rows)
    assert t["fires"] == 2 and t["saved_n"] == 1 and t["cut_n"] == 1
    assert t["saved_sum"] == pytest.approx(11.43) and t["cut_sum"] == pytest.approx(-3.5)
    assert t["sum"] == pytest.approx(7.93) and t["without_top"] == pytest.approx(-3.5)


def test_booked_close_first_and_own_tp():
    assert _fire(1.5, 98.0, close_ms=TE + MIN)["fired"] is False   # the booked stop / TP came first
    assert _fire(1.0, 95.0, X=4.0, T=5.0, own_tp=4.0)["fired"] is False   # quick TP not below the fill's own TP → no change
    assert _fire(1.0, 95.0, X=4.0, T=5.0, own_tp=10.0)["fired"] is True


def _rows(deltas, booked):
    return [dict(delta=d, booked=b, fired=d != 0, label=str(i)) for i, (d, b) in enumerate(zip(deltas, booked))]


def test_gate_verdicts_at_frozen_n():
    assert Q.gate(_rows([10.0] * 14, [-9.0] * 14), 15)[0] == "COLLECTING"
    good = _rows([11.0, 11.0, -3.5] + [0.0] * 12, [-10.0, -10.0, 4.9] + [4.9] * 12)
    assert Q.gate(good, 15)[0] == "CANDIDATE"
    one = _rows([11.0, -3.5, -3.5] + [0.0] * 12, [-10.0, 4.9, 4.9] + [4.9] * 12)      # Σ > 0 but without the top < 0, cut > saved
    assert Q.gate(one, 15)[0] == "RETIRE"
    neg = _rows([-3.5] * 3 + [0.0] * 12, [4.9] * 15)
    assert Q.gate(neg, 15)[0] == "RETIRE"
    late = good[:15] + _rows([-50.0], [4.9])                                          # only the first N count (frozen)
    assert Q.gate(late, 15)[0] == "CANDIDATE"
    assert FQ.CFG["n_gate"] == 15 and DQ.CFG["n_gate"] == 30
    assert (FQ.CFG["X"], FQ.CFG["T"], DQ.CFG["X"], DQ.CFG["T"]) == (1.5, 2.0, 4.0, 5.0)


def _frame(n):
    return pd.DataFrame(dict(pair=[f"P{i}USDT" for i in range(n)], opened_at=[f"2027-01-0{i + 1}T00:00:00" for i in range(n)],
                             te=[TE + i * 86_400_000 for i in range(n)], E=[E] * n, booked=[-10.0] * n,
                             tc=[TE + i * 86_400_000 + 3_600_000 for i in range(n)], entry_dist_tp_pct=[10.0] * n))


def test_unpriced_never_counted_and_pending_stops_the_prefix():
    st = {"P0USDT": ("OK", [(TE + MIN, 98.0)]), "P1USDT": ("UNPRICED", "no archive"), "P2USDT": ("OK", []),
          "P3USDT": ("PENDING", "not published"), "P4USDT": ("OK", [])}
    fetch = lambda pair, te, win=None, now_ms=None: st[pair]   # noqa: E731
    rows, unp, pend = Q.price_rows(_frame(5), FQ.CFG, TE, fetch_fn=fetch)
    assert [r["label"].split()[0] for r in rows] == ["P0USDT", "P2USDT"]       # P1 out, P3 pending → P4 waits
    assert len(unp) == 1 and "P1USDT" in unp[0] and pend and "P3USDT" in pend
    assert rows[0]["fired"] and not rows[1]["fired"]


def test_report_lines_collecting_and_not_evaluable(monkeypatch):
    fr = _frame(2)
    monkeypatch.setattr(Q, "load", lambda strategy, paths=None: (fr, fr.iloc[0:0]))
    fetch = lambda pair, te, win=None, now_ms=None: ("OK", [(te + MIN, 98.0)])   # noqa: E731
    L = "\n".join(Q.report(FQ.CFG, TE, fetch_fn=fetch))
    assert "COLLECTING 2/15" in L and "NEVER counted" in L
    assert "NOT EVALUABLE" in "\n".join(Q.report(FQ.CFG, None))
    D = "\n".join(Q.report(DQ.CFG, TE, fetch_fn=fetch, dry_run=True))
    assert "DRY-RUN" in D and "gate on the first" not in D and "COLLECTING" not in D


def test_window_cache_and_pending_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "CACHE", str(tmp_path))
    assert Q.window("XUSDT", TE, now_ms=TE + 2 * MIN)[0] == "PENDING"          # the 5-min window is not over
    assert Q.window("XUSDT", TE, now_ms=TE + 60 * MIN, fetch=False)[0] == "PENDING"
    Q._write_cache(Q._cache_path("XUSDT", TE, Q.WIN_MS), [(TE + 1000, 99.0)])
    assert Q.window("XUSDT", TE, now_ms=TE + 60 * MIN, fetch=False) == ("OK", [(TE + 1000, 99.0)])


def test_registry_and_hooks():
    import observe_registry as OR
    for f in ("scout_fb_quick_tp_721.py", "scout_dist_quick_tp_721.py"):
        assert f in OR.EXIT and "721" in OR.EXIT[f]["dl"]
    assert OR.EXIT["scout_dist_quick_tp_721.py"]["walks"] == OR.EXIT["scout_dist_tp_shadow.py"]["walks"]
    assert OR.EXIT["scout_fb_quick_tp_721.py"]["walks"]["flatbase_tp_pct"] == 5.0
    src = open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "import scout_fb_quick_tp_721" in src and "import scout_dist_quick_tp_721" in src
    assert FQ.DEPLOY_UTC is None or isinstance(FQ.DEPLOY_UTC, str)


# ── deep-review additions (mocked network, no real fetch) ─────────────────────────────────────────────────────────────────────────
import io  # noqa: E402
import urllib.error  # noqa: E402
import zipfile  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_run(monkeypatch):
    monkeypatch.setitem(Q._RUN, "stop", None)
    monkeypatch.setitem(Q._RUN, "used", 0)
    monkeypatch.setitem(Q._RUN, "days", {})
    monkeypatch.setattr(Q, "_cooling", lambda now: False)
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)


def _zip_bytes(rows):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("x.csv", "".join(f"{i},{p},1,{i},{i},{t},true\n" for i, (t, p) in enumerate(rows)))
    return b.getvalue()


class _Resp:
    def __init__(self, body, headers=None):
        self._b, self.headers = io.BytesIO(body), dict(headers or {})

    def read(self, n=-1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_err(url, code):
    return urllib.error.HTTPError(url, code, "x", {"Retry-After": "60"}, None)


def _archive_te(days_old):
    """a fill opened at 10:00 UTC on a day that ended `days_old` days before now."""
    d0 = 1_799_971_200_000                                  # a UTC midnight
    return d0 + 10 * 3_600_000, d0 + 86_400_000 + days_old * 86_400_000


def test_archive_404_pending_then_unpriced(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "CACHE", str(tmp_path))
    monkeypatch.setattr(Q.urllib.request, "urlopen", lambda req, timeout=None: (_ for _ in ()).throw(_http_err(req.full_url, 404)))
    te, now = _archive_te(1)
    assert Q.window("AUSDT", te, now_ms=now)[0] == "PENDING"
    Q._RUN["days"].clear()
    te, now = _archive_te(4)
    assert Q.window("AUSDT", te, now_ms=now)[0] == "UNPRICED"


def test_corrupt_archive_unpriced_once_old(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "CACHE", str(tmp_path))
    monkeypatch.setattr(Q.urllib.request, "urlopen", lambda req, timeout=None: _Resp(b"not a zip"))
    te, now = _archive_te(1)
    assert Q.window("AUSDT", te, now_ms=now)[0] == "PENDING"
    te, now = _archive_te(5)
    assert Q.window("BUSDT", te, now_ms=now)[0] == "UNPRICED"


def test_429_arms_cooldown_and_stops_later_fills(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "CACHE", str(tmp_path))
    armed = []
    monkeypatch.setattr(Q, "_arm", lambda code, ra, now: armed.append(code))
    calls = []

    def _uo(req, timeout=None):
        calls.append(req.full_url)
        raise _http_err(req.full_url, 429)
    monkeypatch.setattr(Q.urllib.request, "urlopen", _uo)
    now = TE + 3_600_000                                     # < 1.9 days → fapi
    st = Q.window("AUSDT", TE, now_ms=now)
    assert st[0] == "PENDING" and armed == [429] and Q._RUN["stop"]
    assert Q.window("BUSDT", TE + 60_000, now_ms=now)[0] == "PENDING" and len(calls) == 1   # nothing more fetched


def test_midnight_crossing_window_reads_two_days_once(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "CACHE", str(tmp_path))
    d0 = 1_799_971_200_000
    te = d0 + 86_400_000 - 2 * MIN                            # 23:58 → the window ends 00:03 next day
    urls = []

    def _uo(req, timeout=None):
        urls.append(req.full_url)
        return _Resp(_zip_bytes([(te + MIN, 99.0)] if len(urls) == 1 else [(te + 4 * MIN, 97.0)]))
    monkeypatch.setattr(Q.urllib.request, "urlopen", _uo)
    st, rows = Q.window("AUSDT", te, now_ms=te + 10 * 86_400_000)
    assert st == "OK" and len(urls) == 2 and urls[0] != urls[1] and len(rows) == 2
    Q.window("AUSDT", te + 30_000, now_ms=te + 10 * 86_400_000)   # same pair-days, new fill → no new download
    assert len(urls) == 2


def test_close_ms_inclusive_boundary():
    assert _fire(1.0, 98.0, close_ms=TE + MIN)["fired"] is True    # hit AT the booked close counts
    assert _fire(1.0, 98.0, close_ms=TE + MIN - 1)["fired"] is False


def test_open_fill_ends_the_prefix():
    fr = _frame(4).assign(open=[False, True, False, False])
    fetch = lambda pair, te, win=None, now_ms=None: ("OK", [(te + MIN, 98.0)])   # noqa: E731
    rows, unp, pend = Q.price_rows(fr, FQ.CFG, TE, fetch_fn=fetch)
    assert len(rows) == 1 and "still open" in pend
    cfg = dict(FQ.CFG, n_gate=2)
    assert Q.gate(rows, cfg["n_gate"])[0] == "COLLECTING"                     # the later closed fills never fill the first N


def test_frozen_gate_written_once(tmp_path):
    sp = str(tmp_path / ".fb_quick_tp_gate.json")
    cfg = dict(FQ.CFG, n_gate=2)
    good = _rows([11.0, 8.0], [-10.0, -7.0])
    assert "CANDIDATE" in Q.gate_lines(cfg, good, sp)[0]
    before = open(sp).read()
    bad = _rows([-3.5, -3.5], [4.9, 4.9])
    L = Q.gate_lines(cfg, bad, sp)
    assert "FROZEN" in L[0] and "CANDIDATE" in L[0] and open(sp).read() == before
    assert "COLLECTING" in Q.gate_lines(dict(cfg, key="OTHER"), good[:1], str(tmp_path / "o.json"))[0]
    assert not os.path.exists(tmp_path / "o.json")                           # nothing written while collecting


def test_load_keeps_open_rows_shorts_only(tmp_path):
    p = tmp_path / "scalpars_orders_paper_2027-01-01_00-00-00.csv"
    pd.DataFrame(dict(opened_at=["2027-01-01T00:00:00", "2027-01-01T01:00:00", "2027-01-01T02:00:00", "2027-01-01T03:00:00"],
                      closed_at=["2027-01-01T00:30:00.250000", "", "2027-01-01T02:10:00", ""], pair=["A", "B", "C", "D"],
                      direction=["SHORT", "SHORT", "LONG", "SHORT"], status=["CLOSED", "OPEN", "CLOSED", "CANCELLED"],
                      entry_strategy=["FLATBASE_SHORT"] * 4, entry_price=[1.0] * 4, pnl_percentage=[4.9, None, 1.0, None],
                      close_reason=["FRENZY_TP", "", "FRENZY_TP", ""])).to_csv(p, index=False)
    k, ox = Q.load("FLATBASE_SHORT", [str(p)])
    assert list(k.pair) == ["A", "B"] and list(k.open) == [False, True]
    assert int(k.tc.iloc[0]) % 1000 == 250                                    # sub-second close time kept
