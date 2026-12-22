"""📈🔒 (DECISION_LOG 669) WILLY / WILLY_HT 0.5 → 0.75: the live values and the frozen revert gates."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import scout_willy_size_669 as S   # noqa: E402

FLOOR = int(pd.Timestamp("2026-11-30").value // 1_000_000)


def fr(rows, es="FRENZY_WILLY_HT", tail_h=48):
    """rows: (hours after the floor, pct, close_reason?) — one row far later (another sleeve) so the freeze may happen."""
    o0 = pd.Timestamp("2026-11-30")
    d = [dict(o=o0 + pd.Timedelta(hours=r[0]), c=o0 + pd.Timedelta(hours=r[0] + 1), status="CLOSED", es=es, entry_strategy=es, pct=r[1],
              close_reason=(r[2] if len(r) > 2 else "FRENZY_TP")) for r in rows]
    if tail_h is not None:
        m = max(r[0] for r in rows)
        d.append(dict(o=o0 + pd.Timedelta(hours=m + tail_h), c=pd.NaT, status="OPEN", es="EXHAUSTION_SHORT", entry_strategy="EXHAUSTION_SHORT", pct=0.0,
                      close_reason=""))
    return pd.DataFrame(d)


def run(tmp_path, f, name="s.json", write=True):
    return " ".join(S.lines(f, FLOOR, str(tmp_path / name), write))


def test_live_values():
    th = json.load(open(os.path.join(ROOT, "trading_config.json")))["thresholds"]
    assert (th["frenzy_willy_invest_mult"], th["frenzy_willy_lev_mult"], th["frenzy_willy_ht_size_frac"]) == (0.75, 0.25, 1.0)
    assert th["exhaustion_invest_mult"] == 0.5 and th["distribution_invest_mult"] == 0.5 and th["flatbase_invest_mult"] == 0.2   # EXH / FB untouched · DIST back to 0.5: DL 807


def test_ht_gate(tmp_path):
    R = lambda k: [(i, 6.0) for i in range(k)] + [(k + i, -4.1) for i in range(8 - k)]
    assert "7/8" in run(tmp_path, fr(R(8)[:7]), "a") and "collecting" in run(tmp_path, fr(R(8)[:7]), "a")
    assert "REVERT (frozen)" in run(tmp_path, fr(R(3)), "b") and "KEEP 0.75 (frozen)" in run(tmp_path, fr(R(4)), "c")
    assert "0.67" in run(tmp_path, fr(R(0)), "d") and "ONLY while WILLY is at 0.75" in run(tmp_path, fr(R(0)), "d")
    assert "REVERT" in run(tmp_path, fr([(i, 0.2) for i in range(5)] + [(6 + i, -4.1) for i in range(3)]), "e")    # WR 62 %, Σ < 0


def test_willy_gate(tmp_path):
    R = lambda k: [(i, 1.6) for i in range(k)] + [(k + i, -3.2) for i in range(8 - k)]
    assert "KEEP 0.75" in run(tmp_path, fr(R(6), "FRENZY_WILLY"), "a")                                            # 6/8: Σ +3.2, 75 %
    assert "REVERT" in run(tmp_path, fr(R(5), "FRENZY_WILLY"), "b") and "frenzy_willy_ht_size_frac = 1.0" in run(tmp_path, fr(R(5), "FRENZY_WILLY"), "b2")
    assert abs(0.75 * 0.67 - 0.5) < 0.005 and abs(0.5 * 1.0 - 0.5) < 1e-9                                          # either revert leaves HT at ≈ 0.5
    assert "REVERT" in run(tmp_path, fr([(i, 5.0) for i in range(5)] + [(6 + i, -1.0) for i in range(3)], "FRENZY_WILLY"), "c")   # Σ > 0, WR 62.5 % < 66 %


def test_frozen_once_and_waits(tmp_path):
    R = lambda k: [(i, 6.0) for i in range(k)] + [(k + i, -4.1) for i in range(8 - k)]
    assert "waiting for an export" in run(tmp_path, fr(R(4), tail_h=None), "w")                                   # no row 24 h after the 8th fill
    assert "KEEP" in run(tmp_path, fr(R(4)), "x")
    later = run(tmp_path, fr(R(4) + [(20 + i, -4.1) for i in range(20)]), "x")
    assert "frozen KEEP" in later and "keep at 0.75" in later                                                  # a later fill never moves it
    late_row = run(tmp_path, fr(R(0)), "x")
    assert "frozen KEEP" in late_row                                                                              # nor a re-write of the early ones
    (tmp_path / "bad").write_text("{")
    assert "unreadable" in run(tmp_path, fr(R(8)), "bad") and (tmp_path / "bad").read_text() == "{"


def test_cohort_floor_and_operator_closed(tmp_path):
    f = fr([(-5, -4.1), (0, 6.0), (1, 6.0, "MANUAL")])
    assert "1/8" in run(tmp_path, f, "a") and "operator-closed out 1" in run(tmp_path, f, "a")                    # pre-deploy + operator-closed out
    assert "NOT EVALUABLE" in " ".join(S.lines(f, None, str(tmp_path / "z")))
    assert "no exports" in " ".join(S.lines(None, FLOOR)) and "no exports" in " ".join(S.lines(pd.DataFrame(), FLOOR))


def test_registered_and_hooked():
    import observe_registry as OR
    assert "scout_willy_size_669.py" in OR.BOOKED
    assert "scout_willy_size_669" in open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()


def test_ladder_at_075_reads_the_fill_era():
    """(669) the DL 365 ladder keeps reading fills opened BEFORE the step at 0.5 full-WILLY units (never at today's 0.75)."""
    import scout_willy_ht as H
    half, step = (int(pd.Timestamp(x).value // 1_000_000) for x in ("2026-11-05", "2026-11-30"))
    V2B = int(pd.Timestamp("2026-10-30").value // 1_000_000)
    rows = [dict(o=pd.Timestamp("2026-11-20"), status="CLOSED", es="FRENZY_WILLY_HT", entry_strategy="FRENZY_WILLY_HT", pct=1.0, close_reason="FRENZY_TP", entry_willy_ht_size_frac=1.0),
            dict(o=pd.Timestamp("2026-12-01"), status="CLOSED", es="FRENZY_WILLY_HT", entry_strategy="FRENZY_WILLY_HT", pct=1.0, close_reason="FRENZY_TP", entry_willy_ht_size_frac=1.0)]
    t = lambda inv: " ".join(H.resize_lines(pd.DataFrame(rows), V2B, V2B, frac_now=1.0, invest_now=inv, half_ms=half, step_ms=step))
    assert "now 0.75" in t(0.75) and "the DECISION_LOG 669 step" in t(0.75) and "OFF the ladder" not in t(0.75)
    assert "newest HT fill opened" not in t(0.75) and "1 fills on 1 days" in " ".join(H.resize_lines(pd.DataFrame(rows[:1]), V2B, V2B, frac_now=0.67, invest_now=0.75, half_ms=half, step_ms=step))
    only_pre = " ".join(H.resize_lines(pd.DataFrame(rows[:1]), V2B, V2B, frac_now=1.0, invest_now=0.75, half_ms=half, step_ms=step))
    assert "sync the config" not in only_pre and "current run at this size: 0 fills" in only_pre.replace("0.75 = ", "")   # pre-step fill = 0.5, not 0.75; no nag before the first fill
    back = " ".join(H.resize_lines(pd.DataFrame(rows), V2B, V2B, frac_now=1.0, invest_now=0.5, half_ms=half, step_ms=step))
    assert "unknown size not counted" in back and "current run at this size: 1 fills" in back                       # WILLY moved again → post-step sizes unknown
