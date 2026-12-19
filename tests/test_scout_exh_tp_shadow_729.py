"""4️⃣5️⃣ DECISION_LOG 729 — EXH_TP4_SHADOW + EXH_TP5_SHADOW: EXHAUSTION_SHORT at TP 4 / 5 % vs today's TP on real fills (observe only).
🔁 (DECISION_LOG 794) re-based on the DL 793 TP-6 exit: today = the row's level under the live cap 6; fresh _rb793 state; floor the later of 729 / 793."""
import json
import os
import sys

import pandas as pd
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import scout_exh_tp_shadow_729 as S     # noqa: E402
import observe_registry as R            # noqa: E402

MIN, DAYMS = 60_000, 86_400_000
NOW = int(pd.Timestamp("2026-12-30").value // 1_000_000)
TH = SimpleNamespace(exhaustion_tp_cap_pct=6.0, exhaustion_sl_cap_pct=6.0)   # 🔁 (794) today's cap (DL 793)


def _frame(n, tp=6.0, start="2026-12-01"):
    rows = []
    for i in range(n):
        o = pd.Timestamp(start) + pd.Timedelta(hours=12 * i)
        rows.append(dict(opened_at=str(o), pair=f"P{i}USDT", direction="SHORT", status="CLOSED", entry_strategy="EXHAUSTION_SHORT",
                         pnl_percentage=-3.3, close_reason="STOP_LOSS", entry_price=100.0, entry_exh_tp_pct=tp, entry_exh_sl_pct=3.0,
                         entry_exh_atr_pct=(2.0 if tp >= 7 else tp / 20), entry_exh_model_slip_pct=0.0, entry_depth_mode=None, entry_depth_walk_pct=None))
    a = pd.DataFrame(rows)
    a["o"] = pd.to_datetime(a.opened_at)
    return a


def _give_back(pair, te, now):      # −5.1 % our way, then through the own stop → TP 6 stops (−3), TP 4 / TP 5 book
    s = (te // MIN + 1) * MIN
    return [[s, 100, 100.2, 94.85, 95.0], [s + MIN, 95.0, 104, 94.9, 103.5]] + [[s + (2 + i) * MIN, 103, 103, 103, 103] for i in range(1500)]


def _run(tmp_path, a, bars_fn=_give_back, since="2026-12-01 06:00", st=None):
    st = st or tmp_path / "s.json"
    L = "\n".join(S.report(frame=a, era_since_ms=0, since_ms=int(pd.Timestamp(since).value // 1_000_000), state_path=str(st), now_ms=NOW,
                           bars_fn=bars_fn, newest=pd.Timestamp("2026-12-31"), th=TH))
    return L, st


def test_constants_registry_and_hook():
    assert S.DL == 729 and [a[:2] for a in S.ARMS] == [(4.0, "EXH_TP4_SHADOW"), (5.0, "EXH_TP5_SHADOW")]
    assert R.EXIT["scout_exh_tp_shadow_729.py"]["walks"] == R.EXIT["scout_exh_tp6_793.py"]["walks"]          # 🔁 (794) the TP-6 exit
    assert "794" in R.EXIT["scout_exh_tp_shadow_729.py"]["dl"] and S.REBASE_DL == 793 and S.STATE.endswith("SCOUT_EXH_TP_SHADOW_729_rb793.json")
    assert "import scout_exh_tp_shadow_729 as _etp729" in open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "reports/SCOUT_EXH_TP_SHADOW_729.json" in open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read()


def test_both_arms_freeze_once_on_their_own_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(S._DT, "N_MIN", 4)
    monkeypatch.setattr(S._DT, "DAYS_MIN", 2)
    a = _frame(6)
    L, st = _run(tmp_path, a)
    assert "every TP-7 / TP-6-era fill (information, never counted): 6 tested" in L
    for key in ("EXH_TP4_SHADOW (DECISION_LOG 729", "EXH_TP5_SHADOW (DECISION_LOG 729"):
        assert "priced 5 on" in L.split(key)[1].split("###")[0]           # the 00:00 fill is before the forward floor
    cur = json.loads(st.read_text())
    assert cur["EXH_TP4_SHADOW"]["state"] == "SHIP CANDIDATE" and "TP4" in cur["EXH_TP4_SHADOW"]["risk"]
    assert cur["EXH_TP5_SHADOW"]["state"] == "SHIP CANDIDATE" and "TP5" in cur["EXH_TP5_SHADOW"]["risk"]
    run_at = cur["EXH_TP4_SHADOW"]["run_at"]
    L2, _ = _run(tmp_path, a, st=st)
    assert "Frozen read" in L2 and json.loads(st.read_text())["EXH_TP4_SHADOW"]["run_at"] == run_at


def test_own_tp_at_or_below_the_arm_is_not_a_test(tmp_path):
    L, st = _run(tmp_path, _frame(3, tp=4.5), since="2026-11-30")
    t4 = L.split("EXH_TP4_SHADOW (DECISION_LOG 729")[1].split("###")[0]
    t5 = L.split("EXH_TP5_SHADOW (DECISION_LOG 729")[1]
    assert "priced 3 on" in t4 and "3 with own TP ≤ 5 % (not a test)" in t5 and "every TP-7 / TP-6-era fill: none tested yet" in t5


def test_pending_fill_holds_and_old_era_rows_are_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(S._DT, "N_MIN", 4)
    monkeypatch.setattr(S._DT, "DAYS_MIN", 2)
    a = _frame(6)
    a.loc[a.index[0], "entry_exh_tp_pct"] = 9.5                            # a TP-10-era stamp → not read at all
    L, st = _run(tmp_path, a, bars_fn=lambda p, t, n: None if p == "P2USDT" else _give_back(p, t, n), since="2026-11-30")
    assert "TP-7 / TP-6-era fills since the DECISION_LOG 609 commit: 5" in L
    assert "the read waits at a pending fill" in L and not st.exists()


def test_not_evaluable_before_the_commit(tmp_path, monkeypatch):
    real = S._GK.dl_deploy_ms
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda dl, **k: None if dl == 729 else real(dl, **k))
    L = "\n".join(S.report(frame=_frame(1), era_since_ms=0, state_path=str(tmp_path / "s.json"), now_ms=NOW, bars_fn=_give_back,
                           newest=pd.Timestamp("2026-12-31"), th=TH))
    assert L.count("DECISION_LOG 729 commit is not in git yet") == 2


def test_rebased_793_floor_and_tp7_rows_walked_at_today_cap(tmp_path, monkeypatch):
    """🔁 (794) the read waits for the DL 793 commit (not in git → info only, nothing frozen); a TP-7 stamp is walked at today's cap 6."""
    real = S._GK.dl_deploy_ms
    monkeypatch.setattr(S._GK, "dl_deploy_ms", lambda dl, **k: None if dl == 793 else real(dl, **k))
    st = tmp_path / "s.json"
    L = "\n".join(S.report(frame=_frame(3, tp=7.0), era_since_ms=0, state_path=str(st), now_ms=NOW, bars_fn=_give_back,
                           newest=pd.Timestamp("2026-12-31"), th=TH))
    assert "READ NOT EVALUABLE — the DECISION_LOG 729 / 793 commit" in L and not st.exists()
    assert "every TP-7 / TP-6-era fill (information, never counted): 3 tested" in L     # 7 → clamped to 6, still above TP 4 / TP 5


def test_corrupt_state_never_written(tmp_path, monkeypatch):
    monkeypatch.setattr(S._DT, "N_MIN", 4)
    monkeypatch.setattr(S._DT, "DAYS_MIN", 2)
    st = tmp_path / "s.json"
    st.write_text("{")
    L, _ = _run(tmp_path, _frame(6), st=st)
    assert "state file corrupt" in L and st.read_text() == "{"


def test_a_frozen_key_survives_the_other_arm_freezing(tmp_path, monkeypatch):
    monkeypatch.setattr(S._DT, "N_MIN", 4)
    monkeypatch.setattr(S._DT, "DAYS_MIN", 2)
    st = tmp_path / "s.json"
    old = dict(run_at="2026-12-20 00:00 UTC", k=30, state="NO SHIP", detail="x", risk={})
    st.write_text(json.dumps({"EXH_TP4_SHADOW": old}))
    L, _ = _run(tmp_path, _frame(6), st=st)
    cur = json.loads(st.read_text())
    assert cur["EXH_TP4_SHADOW"] == old and cur["EXH_TP5_SHADOW"]["state"] == "SHIP CANDIDATE"
    assert "today's TP " in L.split("EXH_TP5_SHADOW (DECISION_LOG 729")[1]  # the base label reads today's TP (6), not Exit B


def test_loader_reads_exhaustion_only(tmp_path):
    a = _frame(2).drop(columns=["o"])
    a.loc[1, "entry_strategy"] = "NOSPOT_SHORT"
    f = tmp_path / "scalpars_orders_paper_2026-12-12_00-00-00.csv"
    a.to_csv(f, index=False)
    got = S._W.load(paths=[str(f)], sleeve=S.EXHAUSTION_SHORT, cols=S.COLS)
    assert list(got.pair) == ["P0USDT"]
