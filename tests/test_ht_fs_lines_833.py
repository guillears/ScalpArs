"""🧊₿ DECISION_LOG 833 — HT FAILED_SPIKE exceptions on watch: the two rules, the recomputed filters, the frozen read, the hooks."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

import observe_registry as OR                       # noqa: E402
import scout_ht_fs_lines_833 as S                   # noqa: E402

DAY, H1, M5, MIN = 86_400_000, 3_600_000, 300_000, 60_000
T0 = int(pd.Timestamp("2026-12-28").value // 10**6)


def _src(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return f.read()


def _btc(te, r48, r72, r96):
    last = te // H1 * H1 - H1
    r = [[last - k * H1, 1, 1, 1, 100.0] for k in range(97)]
    for h, x in ((48, r48), (72, r72), (96, r96)):
        r[h][4] = 100.0 / (1 + x / 100)
    return r


def test_btc_up_is_the_mean_of_three_returns_on_closed_bars():
    te = T0 + 20 * MIN
    assert S.btc_up(_btc(te, 1, 4, 5), te) is True and S.btc_up(_btc(te, 9, 0, -1), te) is False
    assert S.btc_up(_btc(te, 3.1, 3.1, 3.1), te) is True and S.btc_up(_btc(te, 3, 3, 2.9), te) is False
    assert S.btc_up(_btc(te, 1, 4, 5) + [[te // H1 * H1, 1, 1, 1, 1.0]], te) is True        # the forming bar is not read
    assert S.btc_up(_btc(te, 1, 4, 5)[:90], te) is None and S.btc_up([], te) is None


def _m5(te, pk_age=3, push=7.0):
    """72 flat bars at 100; the high (100 + push) sits pk_age bars before the last closed one."""
    e = te // M5 * M5
    r = [[e - k * M5, 100.0, 100.0, 99.0, 100.0] for k in range(72, 0, -1)]
    r[71 - pk_age][2] = 100.0 + push
    return r


def test_cooled_needs_a_big_push_and_an_old_high():
    te = T0 + 7 * MIN
    assert S.cooled(_m5(te), te) is True and S.cooled(_m5(te, pk_age=2), te) is False
    assert S.cooled(_m5(te, push=6.11), te) is False and S.cooled(_m5(te, push=6.12), te) is True
    assert S.cooled(_m5(te)[1:], te) is None                                                   # a missing bar → not scorable
    tie = _m5(te, pk_age=5)
    tie[71][2] = 107.0
    assert S.cooled(tie, te) is True                                                           # the first of two equal highs counts


def _m1(vol, close, n=75):
    r = [[i * MIN, 1.0, 1.1 if i >= 60 else 1.0, 0.9 if i >= 60 else 1.0, 1.0, 1.0 if i < 60 else vol] for i in range(n)]
    r[-1][4] = close
    return r


def test_the_two_unjudged_filters_are_recomputed():
    t, late = 75 * MIN + 9000, 2**60
    k = lambda v, c, n=75: (lambda *a: _m1(v, c, n))
    prem = lambda x: (lambda p, m0: [[m0 - 2 * M5, 0, 0, 0, 0.0], [m0 - M5, 0, 0, 0, x / 100], [m0, 0, 0, 0, 0.0]])
    assert S.other_filter("X", t, None, late, klines=k(2, .92), premium=prem(0)) == "BURST"
    assert S.other_filter("X", t, None, late, klines=k(1, .92), premium=prem(-.7)) == "PREMIUM"
    old = lambda p, m0: [[m0 - 9 * M5, 0, 0, 0, -.007]]
    assert S.other_filter("X", t, None, t, klines=k(1, .92), premium=old) is None              # the newest closed bar is missing → retried
    assert S.other_filter("X", t, None, late, klines=k(1, .92), premium=prem(-1.0)) == ""
    assert S.other_filter("X", t, None, late, klines=k(1, .92), premium=lambda p, m: []) == ""        # unreadable for good → the engine fails open
    assert S.other_filter("X", t, None, t, klines=k(1, .92), premium=lambda p, m: []) is None         # young → retried
    assert S.other_filter("X", t, None, late, klines=lambda *a: None, premium=prem(0)) is None


def test_a_failed_request_is_retried_never_read_as_no_data(monkeypatch):
    def fail(*a, **k):
        a[4].errors += 1
        return []
    monkeypatch.setattr(S.LS, "fapi_klines", fail)
    bud = S.LS.Budget()
    assert S.other_filter("X", 75 * MIN, bud, 2**60) is None and S.flags_of("X", T0, bud, 2**60) == {"BTC_UP": None, "COOLED": None}
    monkeypatch.setattr(S.LS, "fapi_klines", lambda *a, **k: [])
    assert S.flags_of("X", T0, bud, 2**60) == {"BTC_UP": "NA", "COOLED": "NA"}


def _f(n, pct=2.0, per_day=2, st="PRICED"):
    r = [dict(pair=f"P{i:02d}", t_ms=T0 + i // per_day * DAY + i % per_day * H1, pct=pct, st_COOLED=st) for i in range(n)]
    d = pd.DataFrame(r)
    return d.assign(te=d.t_ms + 8000, day=[str(pd.Timestamp(t, unit="ms").date()) for t in d.t_ms])


def test_frozen_read_waits_for_fifteen_new_on_five_days():
    now = T0 + 90 * DAY
    assert S.first_read(_f(14), "COOLED", T0, now) is None and len(S.first_read(_f(20), "COOLED", T0, now)) == 15
    assert S.first_read(_f(15), "COOLED", T0 + 1, now) is None                                 # one of them is from before the commit
    assert S.first_read(_f(15, per_day=4), "COOLED", T0, now) is None
    for held in ("PENDING", "WAIT"):
        d = _f(17)
        d.loc[3, "st_COOLED"] = held
        assert S.first_read(d, "COOLED", T0, now) is None
        d = _f(17)
        d.loc[16, "st_COOLED"] = held
        assert S.first_read(d, "COOLED", T0, now) is not None                                  # a later one does not hold it
    d = _f(17)
    d.loc[3, "st_COOLED"] = "NOT_EVALUABLE"
    assert S.first_read(d, "COOLED", T0, now) is not None and S.first_read(d, "COOLED", T0, int(d.te[3]) + 9 * DAY) is None


def test_verdict_must_hold_without_the_best_trade():
    d = _f(15)
    assert S.verdict(d)[0].startswith("CANDIDATE")
    assert S.verdict(d.assign(pct=[40.0] + [-1.0] * 14))[0].startswith("REFUTED") and S.verdict(d.assign(pct=-1.0))[0].startswith("REFUTED")


def _run(monkeypatch, tmp_path, price="PRICED", **kw):
    """16 refusals on 8 days: all COOLED, BTC flat; plus one refused by two lines and one plain WILLY row (never read)."""
    rows = [dict(pair=f"P{i:02d}", sleeve=S.SLEEVE, lines=S.LINE, t_ms=T0 + i // 2 * DAY + i % 2 * 6 * H1, price=1.0, snap={}) for i in range(16)]
    rows += [dict(rows[0], pair="TWO", lines=S.LINE + "+WILLY_HT_NEAR_HIGH"), dict(rows[0], pair="W", sleeve="FRENZY_WILLY")]
    b = pd.DataFrame(rows)
    b["te"], b["sole"], b["direction"] = b.t_ms + 8000, True, "LONG"
    b["day"] = [str(pd.Timestamp(t, unit="ms").date()) for t in b.t_ms]
    monkeypatch.setattr(S.SB, "price_all", lambda x, now, fetch=True, store_path=None: x.assign(pct=3.0, status=price, exit_ms=x.te + H1))

    def klines(pair, itv, start, n):
        if itv == "1h":
            return [[start + i * H1, 1, 1, 1, 100.0] for i in range(n)]
        if itv == "5m":
            return _m5(start + 72 * M5)
        return [[start + i * MIN, 1.0, 1.0, 1.0, 1.0, 1.0] for i in range(n)]
    p = tmp_path / "s.json"
    return "\n".join(S.run(T0 + 60 * DAY, state_path=str(p), store_path=None, since_ms=T0, blocked=b, klines=klines, premium=lambda p_, m: [[m - M5, 0, 0, 0, 0.0]], **kw)), p


def test_report_counts_and_freezes_once(monkeypatch, tmp_path):
    t, p = _run(monkeypatch, tmp_path)
    assert "alone since 2026-11-11: 16 (16 new)" in t
    assert set(json.loads(p.read_text())) == {"COOLED@608"} and "CANDIDATE" in t               # BTC_UP has no case → not read
    btc = next(x for x in t.splitlines() if x.startswith("| BTC_UP"))
    assert "⏳ 0/15" in btc and "16 · 100% wins" in btc                                          # all of them on its "still refused" side
    before = p.read_text()
    _run(monkeypatch, tmp_path)
    assert p.read_text() == before


def test_same_coin_refusal_inside_an_open_case_is_not_counted():
    d = pd.DataFrame([dict(pair="A", sleeve=S.SLEEVE, te=T0 + k * H1, status="PRICED", exit_ms=T0 + 2 * H1) for k in (0, 1, 3)])
    assert list(S._shadow(d)) == ["PRICED", "SHADOWED", "PRICED"]


def test_premium_rows_request_cache_and_stops(monkeypatch, tmp_path):
    import io
    import urllib.error
    monkeypatch.setattr(S.LS, "CACHE", str(tmp_path))
    monkeypatch.setattr(S.LS, "PACE_S", 0)
    monkeypatch.setattr(S.LS, "_cooling", lambda now: False)
    armed, urls = [], []
    monkeypatch.setattr(S.NF, "_arm_cooldown", lambda *a: armed.append(a[0]))
    m0 = T0 + 4 * MIN

    class R(io.BytesIO):
        headers = {"X-MBX-USED-WEIGHT-1M": "9"}
    body = json.dumps([[T0 + i * M5, "0", "0", "0", "0.001"] for i in (-2, -1, 0)]).encode()
    monkeypatch.setattr(S.urllib.request, "urlopen", lambda u, timeout: (urls.append(u), R(body))[1])
    bud = S.LS.Budget()
    assert [r[0] for r in S.premium_rows("X", m0, bud, 2**60)] == [T0 - 2 * M5, T0 - M5] and f"startTime={T0 - 3 * M5}" in urls[0] and bud.used == 9    # T0's bar is still forming
    assert len(S.premium_rows("X", T0 + M5 + MIN, bud, 2**60)) == 3
    n = len(urls)
    assert len(S.premium_rows("X", T0 + M5 + MIN, bud, 2**60)) == 3 and len(urls) == n           # complete → cached

    def err(code):
        def f(u, timeout):
            raise urllib.error.HTTPError(u, code, "x", {}, None)
        monkeypatch.setattr(S.urllib.request, "urlopen", f)
        b = S.LS.Budget()
        return S.premium_rows("Y", m0, b, 2**60), b.stop
    assert err(400) == ([], False) and err(500) == (None, False) and not armed
    assert err(403) == (None, True) and not armed and err(429) == (None, True) and err(418) == (None, True) and armed == [429, 418]


def test_corrupt_state_never_freezes(monkeypatch, tmp_path):
    (tmp_path / "s.json").write_text("{broken")
    t, _p = _run(monkeypatch, tmp_path)
    assert "corrupt" in t and "CANDIDATE** (" not in t


def test_blocked_exports_are_read_once_until_a_file_changes(monkeypatch, tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("t,e,bl_sleeve,pair\n1,BLOCKED,X,A\n2,OPENED,X,B\n")
    n, real = [], pd.read_csv
    monkeypatch.setattr(S.SB.pd, "read_csv", lambda *a, **k: (n.append(1), real(*a, **k))[1])
    S.SB._FRAMES.clear()
    assert len(S.SB._blocked_frames([str(p)])[0]) == 1 and len(S.SB._blocked_frames([str(p)])[0]) == 1 and len(n) == 1
    p.write_text("t,e,bl_sleeve,pair\n1,BLOCKED,X,A\n2,BLOCKED,X,B\n3,OPENED,X,C\n")
    assert len(S.SB._blocked_frames([str(p)])[0]) == 2 and len(n) == 2
    S.SB._FRAMES.clear()


def test_no_freeze_when_pending_or_offline(monkeypatch, tmp_path):
    t, p = _run(monkeypatch, tmp_path, price="PENDING")
    assert not p.exists() and "⏳ 0/15" in t and "waiting" in t
    _t, p = _run(monkeypatch, tmp_path, fetch=False)
    assert not p.exists()


def test_frozen_constants_and_hooks():
    assert (S.BTC_HOURS, S.BTC_MIN, S.SPIKE_MIN, S.AGE_MIN, S.BARS, S.BACK, S.N_MIN, S.DAYS_MIN) == ((48, 72, 96), 3.0, 6.11342, 3, 72, 6, 15, 5)
    assert "import scout_ht_fs_lines_833 as _hfl" in _src("scripts/opportunity_scout.py")
    assert "scout_ht_fs_lines_833.py" in OR.EXIT and "reports/SCOUT_HT_FS_LINES_833.json" in _src(".gitignore")
