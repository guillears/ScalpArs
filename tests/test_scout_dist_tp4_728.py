"""4️⃣ DECISION_LOG 728 — DIST_TP4_SHADOW: DISTRIBUTION_SHORT at TP 4 % vs Exit B on real fills (observe only, forward from the DL 728 commit)."""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import scout_dist_tp_shadow as S        # noqa: E402
import observe_registry as R            # noqa: E402

MIN, DAYMS = 60_000, 86_400_000
TE = int(pd.Timestamp("2026-12-01 12:00:30").value // 1_000_000)


def _frame(n, tp=10.0, start="2026-12-01"):
    rows = []
    for i in range(n):
        o = pd.Timestamp(start) + pd.Timedelta(hours=12 * i)
        rows.append(dict(opened_at=str(o), pair=f"P{i}USDT", direction="SHORT", status="CLOSED", entry_strategy="DISTRIBUTION_SHORT",
                         pnl=0.0, pnl_percentage=0.0, close_reason="STOP_LOSS", notional_value=1000, entry_price=100.0, entry_dist_tp_pct=tp,
                         entry_dist_sl_pct=3.0, entry_dist_model_slip_pct=0.0, entry_depth_mode=None, entry_depth_walk_pct=None,
                         entry_dist_atr_pct=2.0, distribution_trail_k=1.0))   # 🔁 (794) DL 792 trail rows: "today" = the booked trail
    a = pd.DataFrame(rows)
    a["o"] = pd.to_datetime(a.opened_at)
    return a


def _give_back(pair, te, now):      # −4.1 % our way, then through the own stop → Exit B stops (−3), TP 4 books +4 − fees
    s = (te // MIN + 1) * MIN
    return [[s, 100, 100.2, 95.85, 96.0], [s + MIN, 96.0, 104, 95.9, 103.5]] + [[s + (2 + i) * MIN, 103, 103, 103, 103] for i in range(1500)]


def test_constants_and_registry():
    assert (S.T4_DL, S.T4_KEY, S.T4_TP) == (728, "DIST_TP4_SHADOW", 4.0)
    assert R.EXIT["scout_dist_tp_shadow.py"]["dl"] == "605 · 647 · 728 · 794"                       # 🔁 (794) re-based on the DL 792 trail


def test_tp4_walk_books_the_maker_line_and_needs_trade_through():
    s = (TE // MIN + 1) * MIN
    assert S.walk_x([[s, 100, 100, 95.95, 96]], 100.0, TE, 4.0, 3.0)[:2] == ("TP", 4.0 - S.FEE_IN - S.FEE_MK)
    assert S.walk_x([[s, 100, 100, 96.0, 96]], 100.0, TE, 4.0, 3.0)[0] == "PENDING"    # a touch is not a fill


def test_tp4_read_freezes_once_on_its_own_key_and_keeps_the_other_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "N_MIN", 4)
    monkeypatch.setattr(S, "DAYS_MIN", 2)
    a = _frame(6)
    t4 = int(pd.Timestamp("2026-12-01 06:00").value // 1_000_000)          # the first fill (00:00) is before the TP 4 floor
    st = tmp_path / "s.json"
    kw = dict(frame=a, since_ms=0, state_path=str(st), now_ms=TE + 10 * DAYMS, bars_fn=_give_back, newest=pd.Timestamp("2026-12-20"),
              tr_since_ms=0, t4_since_ms=t4)
    L = "\n".join(S.report(**kw))
    assert "DIST_TP4_SHADOW" in L and "every listed fill (information, never counted): 6 priced" in L
    t4 = L.split("DIST_TP4_SHADOW (DECISION_LOG 728")[1]
    assert "priced 5 on" in t4                                              # the floor drops the 00:00 fill
    cur = json.loads(st.read_text())
    assert {"DIST_TP_SHADOW", "DIST_TRAIL_SHADOW", "DIST_TP4_SHADOW"} <= set(cur)
    rec = cur["DIST_TP4_SHADOW"]
    assert rec["state"] == "SHIP CANDIDATE" and rec["k"] == 4 and "TP4" in rec["risk"]
    L2 = "\n".join(S.report(**kw))
    assert json.loads(st.read_text())["DIST_TP4_SHADOW"]["run_at"] == rec["run_at"] and "Frozen read" in L2


def test_trail_rows_are_always_a_tp4_test_794(tmp_path, monkeypatch):
    """🔁 (794) the live exit is the trail (no TP): a stored Exit B TP ≤ 4 % no longer takes a fill out of the TP 4 read; an Exit B row is out."""
    monkeypatch.setattr(S, "N_MIN", 4)
    monkeypatch.setattr(S, "DAYS_MIN", 2)
    st = tmp_path / "s.json"
    a = _frame(7, tp=4.0)
    a.loc[a.index[-1], "distribution_trail_k"] = None                              # an Exit B row (inside the deploy lag) → out of every read
    L = "\n".join(S.report(frame=a, since_ms=0, state_path=str(st), now_ms=TE + 10 * DAYMS, bars_fn=_give_back,
                           newest=pd.Timestamp("2026-12-20"), tr_since_ms=0, t4_since_ms=0))
    assert "not a test" not in L and "every listed fill (information, never counted): 6 priced" in L
    assert "1 Exit B row(s) after the floor — out" in L and json.loads(st.read_text())["DIST_TP4_SHADOW"]["state"] == "SHIP CANDIDATE"


def test_not_evaluable_before_the_commit(tmp_path, monkeypatch):
    real = S._GK.dl_deploy_ms
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda dl, **k: None if dl == 728 else real(dl, **k))
    L = "\n".join(S.report(frame=_frame(1), since_ms=0, state_path=str(tmp_path / "s.json"), now_ms=TE, bars_fn=_give_back,
                           newest=pd.Timestamp("2026-12-20"), tr_since_ms=0))
    assert "DIST_TP4_SHADOW" in L and "DECISION_LOG 728 commit is not in git yet" in L


def test_pending_fill_holds_the_tp4_read(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "N_MIN", 4)
    monkeypatch.setattr(S, "DAYS_MIN", 2)
    st = tmp_path / "s.json"
    L = "\n".join(S.report(frame=_frame(6), since_ms=0, state_path=str(st), now_ms=TE + 10 * DAYMS,
                           bars_fn=lambda p, t, n: None if p == "P1USDT" else _give_back(p, t, n),
                           newest=pd.Timestamp("2026-12-20"), tr_since_ms=0, t4_since_ms=0))
    t4 = L.split("DIST_TP4_SHADOW (DECISION_LOG 728")[1]
    assert "priced 1 on" in t4 and "the read waits at a pending fill" in t4
    assert "DIST_TP4_SHADOW" not in (json.loads(st.read_text()) if st.exists() else {})


def test_stale_fill_without_a_path_is_not_evaluable(tmp_path):
    L = "\n".join(S.report(frame=_frame(2), since_ms=0, state_path=str(tmp_path / "s.json"), now_ms=TE + 10 * DAYMS,
                           bars_fn=lambda p, t, n: [] if p == "P0USDT" else _give_back(p, t, n),
                           newest=pd.Timestamp("2026-12-20"), tr_since_ms=0, t4_since_ms=0))
    t4 = L.split("DIST_TP4_SHADOW (DECISION_LOG 728")[1]
    assert "1 not evaluable" in t4 and "priced 1 on" in t4


def test_damaged_tp4_record_keeps_the_other_lines(tmp_path):
    st = tmp_path / "s.json"
    st.write_text(json.dumps({"DIST_TP4_SHADOW": {"junk": 1}}))
    L = "\n".join(S.report(frame=_frame(2), since_ms=0, state_path=str(st), now_ms=TE + 10 * DAYMS, bars_fn=_give_back,
                           newest=pd.Timestamp("2026-12-20"), tr_since_ms=0, t4_since_ms=0))
    assert "frozen DIST_TP4_SHADOW record damaged" in L and "DIST_TRAIL_SHADOW" in L and "COLLECTING" in L
    assert json.loads(st.read_text())["DIST_TP4_SHADOW"] == {"junk": 1}
