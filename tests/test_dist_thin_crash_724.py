"""👁🌊 DECISION_LOG 724 — DIST_THIN_CRASH observe line. Pure, no network: the tag rule (≤ 48.5M ∧ crash), unscored / unread never counted,
the daily crash state + episode counting from synthetic data, the frozen gate (CANDIDATE / RETIRE / KEEP / COLLECTING), each read written
once, an open fill ends the counted prefix, registry + scout hook."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import scout_dist_thin_crash_724 as S  # noqa: E402

DAY = 86_400_000
D0 = 20_800                                  # a UTC day number (2026-12)
FLOOR = D0 * DAY


def R(tag, net, day, ep=None, ep_new=True):
    return dict(o=pd.Timestamp(day * DAY, unit="ms"), pair="XUSDT", net=net, tc=day * DAY + 3_600_000, day=day,
                crash=tag not in ("NONCRASH", "UNREAD") if tag != "UNREAD" else None, vol=None, tag=tag,
                ep=ep if ep is not None else (day if tag in ("THIN", "THICK", "UNSCORED") else None), ep_new=ep_new, dd=None, stamp_dd=None)


def _thin_rows(n, wins, days, eps, net_w=9.0, net_l=-6.0, start=D0 + 1):
    """n THIN fills spread over `days` days, split across `eps` episodes (all new), `wins` winners first."""
    rows = []
    for i in range(n):
        d = start + (i % days)
        ep = start + ((i % days) * eps // days)            # eps distinct episode starts
        rows.append(R("THIN", net_w if i < wins else net_l, d, ep=ep))
    return sorted(rows, key=lambda r: r["day"])


# ── tag rule ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_tag_rule():
    assert S.tag(True, 48.5e6) == "THIN" and S.tag(True, 10e6) == "THIN"
    assert S.tag(True, 48.5e6 + 1) == "THICK"
    assert S.tag(False, 1e6) == "NONCRASH"
    assert S.tag(None, 1e6) == "UNREAD"
    for v in (None, float("nan"), 0, "x"):
        assert S.tag(True, v) == "UNSCORED"
    assert S.crash_state(True, -20.0) is True and S.crash_state(True, -19.99) is False
    assert S.crash_state(False, -40.0) is False and S.crash_state(None, -40.0) is None and S.crash_state(True, None) is None


def test_unscored_and_unread_never_counted():
    rows = [R("THIN", -6.0, D0 + 1), R("UNSCORED", -6.0, D0 + 2), R("UNREAD", -6.0, D0 + 3), R("THICK", 9.0, D0 + 4)]
    assert S.stats(S.cohort(rows, "THIN"))["n"] == 1 and S.stats(S.cohort(rows, "THICK"))["n"] == 1
    g = S.gate(rows)
    assert g["status"].startswith("COLLECTING 1/15")


# ── crash state + episodes ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_episodes_from_synthetic_daily_state():
    st = {1: True, 2: True, 3: False, 4: True, 5: None, 6: True, 7: True, 8: False}
    assert S.episodes(st) == [(1, 7)]                          # gaps ≤ 3 days merge (B29_SHORT_CRASH_PAUSE); None = not crash
    st2 = {1: True, 5: True, 6: False, 10: True, 11: True}     # 1 → 5: 3 missing days → merged · 5 → 10: 4 missing → new episode
    runs = S.episodes(st2)
    assert runs == [(1, 5), (10, 11)]
    assert S.episode_of(11, runs) == 10 and S.episode_of(7, runs) is None and S.episode_of(3, runs) == 1
    assert S.episodes(st2, gap=0) == [(1, 1), (5, 5), (10, 11)]


def test_day_states_synthetic_btc():
    t0 = (D0 - 300) * DAY
    rows = [[t0 + i * DAY, 100.0, 100.0, 100.0, 100.0] for i in range(290)]
    rows += [[t0 + (290 + j) * DAY, 90.0, 90.0, 70.0, 75.0 - j] for j in range(10)]   # last 10 days crash to 75 … 66
    st = S.day_states(rows)
    bear, dd, s = st[D0]                                       # judged on the 300 closed days before D0
    assert bear is True and dd <= -30 and s is True
    assert st[D0 - 40][2] is False                             # flat market (260 closed days): not bear, dd 0
    assert st[(t0 // DAY) + 100][0] is None                    # < 220 closed days → EMA unreadable → None
    gap = [r for r in rows if r[0] != (D0 - 2) * DAY]          # the last closed day missing → that day is unread (no stale close)
    sg = S.day_states(gap)
    assert sg[D0 - 1][2] is None and sg[D0][1] is None      # dd30 needs 30 contiguous closed days


# ── prefix ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_open_fill_ends_the_prefix_and_new_episode_flag():
    states = {D0 - 2: True, D0 - 1: True, D0: True, D0 + 1: False, D0 + 2: False, D0 + 3: False, D0 + 4: False, D0 + 5: True, D0 + 6: True}
    o = lambda d, h: pd.Timestamp(d * DAY + h * 3_600_000, unit="ms")
    closed = pd.DataFrame(dict(o=[o(D0, 1), o(D0 + 5, 1), o(D0 + 6, 5)], pair=["A", "B", "C"], net=[-6.0, 9.0, -6.0],
                               tc=[D0 * DAY, (D0 + 5) * DAY, (D0 + 6) * DAY], vol=[20e6, 60e6, 20e6], stamp_dd=[None] * 3))
    rows, note, _ = S.build_rows(closed, [o(D0 + 6, 2)], FLOOR, states, now_ms=(D0 + 7) * DAY)
    assert [r["pair"] for r in rows] == ["A", "B"] and note                      # C opened after the open fill → waits
    assert rows[0]["tag"] == "THIN" and rows[0]["ep"] == D0 - 2 and rows[0]["ep_new"] is False   # episode began before the deploy
    assert rows[1]["tag"] == "THICK" and rows[1]["ep"] == D0 + 5 and rows[1]["ep_new"] is True     # 4-day gap → a new episode
    merged, _, _ = S.build_rows(closed, [], FLOOR, {**states, D0 + 2: True})                       # 2-day gaps → one episode (pre-deploy)
    assert merged[1]["ep"] == D0 - 2 and merged[1]["ep_new"] is False
    rows2, note2, _ = S.build_rows(closed, [o(D0 - 5, 0)], FLOOR, states, now_ms=(D0 + 7) * DAY)          # an open fill before the floor does not stop anything
    assert len(rows2) == 3 and note2 is None


# ── gate verdicts ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_gate_candidate():
    rows = _thin_rows(15, wins=4, days=8, eps=2) + [R("THICK", 9.0, D0 + 1)]
    rows.sort(key=lambda r: r["day"])
    g = S.gate(rows)
    assert g["final"][0] == "CANDIDATE" and g["read15"][0] == "CANDIDATE"


def test_gate_retire():
    rows = _thin_rows(15, wins=8, days=8, eps=2) + [R("THICK", -6.0, D0 + 1)]    # tagged WR 53 % avg +2.0 ≥ thick −6
    rows.sort(key=lambda r: r["day"])
    assert S.gate(rows)["final"][0] == "RETIRE"


def test_gate_keep_then_read_at_30():
    rows = _thin_rows(15, wins=6, days=8, eps=2, net_w=4.0) + [R("THICK", 9.0, D0 + 1)]   # WR 40 % ≥ 35 %, avg −2.0 < thick +9
    rows.sort(key=lambda r: r["day"])
    g = S.gate(rows)
    assert g["read15"][0] == "KEEP" and g["final"] is None and g["status"].startswith("KEEP OBSERVING")
    more = rows + _thin_rows(15, wins=2, days=8, eps=2, start=D0 + 20)            # 30 tagged: 8 / 30 = 27 % WR, avg < 0
    g2 = S.gate(more)
    assert g2["final"][0] == "CANDIDATE" and "read again at 30" in g2["final"][1]
    assert S.gate(more, read15_frozen=True)["final"][0] == "CANDIDATE"


def test_gate_collecting_until_days_and_new_episodes():
    assert S.gate(_thin_rows(15, wins=0, days=8, eps=1))["status"].startswith("COLLECTING 15/15")     # 1 episode only
    assert S.gate(_thin_rows(15, wins=0, days=7, eps=2))["read15"] is None                          # 7 days only
    old = [dict(r, ep_new=False) for r in _thin_rows(15, wins=0, days=8, eps=2)]                    # episodes began pre-deploy
    assert S.gate(old)["read15"] is None
    assert S.gate(_thin_rows(14, wins=0, days=8, eps=2))["read15"] is None


def test_verdict_written_once(tmp_path):
    sp = str(tmp_path / ".dist_thin_crash_gate.json")
    cand = sorted(_thin_rows(15, wins=4, days=8, eps=2) + [R("THICK", 9.0, D0 + 1)], key=lambda r: r["day"])
    L = S.gate_lines(cand, sp)
    assert any("CANDIDATE" in x for x in L)
    st = json.load(open(sp))
    assert st["DIST_THIN_CRASH@724"]["verdict"] == "CANDIDATE"
    ret = sorted(_thin_rows(15, wins=8, days=8, eps=2) + [R("THICK", -6.0, D0 + 1)], key=lambda r: r["day"])
    L2 = S.gate_lines(ret, sp)
    assert L2[0].startswith("🔒 FROZEN") and "CANDIDATE" in L2[0]
    assert json.load(open(sp))["DIST_THIN_CRASH@724"]["verdict"] == "CANDIDATE"


def test_keep_read_frozen_then_final(tmp_path):
    sp = str(tmp_path / "g.json")
    keep = sorted(_thin_rows(15, wins=6, days=8, eps=2, net_w=4.0) + [R("THICK", 9.0, D0 + 1)], key=lambda r: r["day"])
    S.gate_lines(keep, sp)
    z = json.load(open(sp))["DIST_THIN_CRASH@724"]
    assert z["read15"]["verdict"] == "KEEP" and "verdict" not in z
    S.gate_lines(keep, sp)                                                        # no re-write of the frozen read
    assert json.load(open(sp))["DIST_THIN_CRASH@724"]["read15"] == z["read15"]
    S.gate_lines(keep + _thin_rows(15, wins=2, days=8, eps=2, start=D0 + 20), sp)
    assert json.load(open(sp))["DIST_THIN_CRASH@724"]["verdict"] == "CANDIDATE"


def test_collecting_writes_nothing(tmp_path):
    sp = str(tmp_path / "g.json")
    L = S.gate_lines(_thin_rows(3, wins=0, days=3, eps=1), sp)
    assert "COLLECTING 3/15" in L[-1] and not os.path.exists(sp)


# ── report / registry / hook ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_report_not_evaluable_and_offline(tmp_path):
    L = S.report(None, paths=[], btc=[], fetch=False)
    assert any("NOT EVALUABLE" in x for x in L)
    t0 = (D0 - 300) * DAY
    btc = [[t0 + i * DAY, 100.0, 100.0, 100.0, 100.0] for i in range(290)] + \
          [[t0 + (290 + j) * DAY, 90.0, 90.0, 70.0, 75.0 - j] for j in range(11)]
    f = tmp_path / "scalpars_orders_paper_x.csv"
    ts = lambda h: pd.Timestamp(D0 * DAY + h * 3_600_000, unit="ms").strftime("%Y-%m-%dT%H:%M:%S")
    pd.DataFrame(dict(opened_at=[ts(1), ts(2), ts(3)], closed_at=[ts(2), ts(3), ""], pair=["A", "B", "C"], direction="SHORT",
                      status=["CLOSED", "CLOSED", "OPEN"], entry_strategy="DISTRIBUTION_SHORT", pnl_percentage=[-6.0, 9.0, None],
                      close_reason=["STOP_LOSS", "FRENZY_TP", None], entry_dist_model_slip_pct=0.0, entry_dist_rsi1h=80.0,
                      entry_funding_rate=-0.001, entry_pair_volume_24h_usd=[20e6, 90e6, 20e6],
                      distribution_trail_k=1.0)).to_csv(f, index=False)                             # 🔁 (794) DL 792 trail rows
    L = S.report(FLOOR, paths=[str(f)], btc=btc, fetch=False, state_path=str(tmp_path / "s.json"), now_ms=(D0 + 1) * DAY)
    txt = "\n".join(L)
    assert "THIN in crash (tagged): 1 · 0%" in txt and "THICK in crash (untagged): 1 · 100%" in txt
    assert "COLLECTING 1/15" in txt and "still open" in txt
    g = tmp_path / "scalpars_orders_paper_y.csv"                                                     # 🔁 (794) an Exit B row (no trail k) → out
    pd.read_csv(f).assign(distribution_trail_k=[None, 1.0, 1.0]).to_csv(g, index=False)
    txt = "\n".join(S.report(FLOOR, paths=[str(g)], btc=btc, fetch=False, state_path=str(tmp_path / "t.json"), now_ms=(D0 + 1) * DAY))
    assert "THIN in crash (tagged): 0\n" in txt + "\n" and "THICK in crash (untagged): 1 · 100%" in txt     # the thin loser A was the Exit B row


def test_registry_and_hook():
    import observe_registry as OR
    e = OR.EXIT["scout_dist_thin_crash_724.py"]
    assert "724" in e["dl"]
    for k, v in OR.EXIT["scout_dist_trail_792.py"]["walks"].items():
        assert e["walks"][k] == v                                                  # 🔁 (794) the DL 792 trail pins (was Exit B)
    assert "794" in e["dl"] and S.REBASE_DL == 792 and S.STATE.endswith(".dist_thin_crash_gate_rb792.json")
    assert e["walks"]["distribution_rsi1h_min"] == 74.07 and e["walks"]["distribution_crash_funding_block_enabled"] is True
    assert not OR.diffs(e["walks"], {**e["walks"]})
    assert OR.diffs(e["walks"], {**e["walks"], "distribution_rsi1h_min": 70.0})   # a filter change → STALE
    src = open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "import scout_dist_thin_crash_724" in src and "DL 724 DIST_THIN_CRASH" in src
    assert S.DEPLOY_UTC is None or isinstance(S.DEPLOY_UTC, str)
    assert S.VOL_CUT == 48.5e6 and S.N_GATE == 15 and S.DAYS_GATE == 8 and S.EP_GATE == 2 and S.BE_WR == 0.35


# ═════════════════════ FB_BEAR_CRASH (the second DL 724 line) ═════════════════════
import scout_fb_crash_724 as F  # noqa: E402

X_FB = 0.2 * 0.24375 * 5


def FR(tag, net, day, ep=None, ep_new=True):
    r = R("THIN" if tag == "CRASH" else tag, net, day, ep=ep, ep_new=ep_new)
    return dict(r, tag=tag)


def _fb_rows(per_ep, eps_nets, outside=(), start=D0 + 1):
    """eps_nets: one list of nets per new episode (each episode 3 days apart); outside nets on the days BEFORE (inside the read prefix)."""
    rows, d = [], start
    for nets in eps_nets:
        for i, x in enumerate(nets):
            rows.append(FR("CRASH", x, d + (i % 2), ep=d))
        d += 3
    for j, x in enumerate(outside):
        rows.append(FR("OUTSIDE", x, start - 1 - j))
    return sorted(rows, key=lambda r: r["day"])


def test_fb_retag_and_open_fill_ends_prefix():
    states = {D0: True, D0 + 1: True, D0 + 2: False, D0 + 3: None}
    o = lambda d: pd.Timestamp(d * DAY + 3_600_000, unit="ms")
    fr = pd.DataFrame(dict(o=[o(D0), o(D0 + 2), o(D0 + 3), o(D0 + 4)], pair=list("ABCD"), net=[1.0, 2.0, 3.0, 4.0],
                           tc=[d * DAY for d in (D0, D0 + 2, D0 + 3, D0 + 4)]))
    rows, note, _ = F.build_rows(fr, [pd.Timestamp((D0 + 4) * DAY, unit="ms")], FLOOR, states, now_ms=(D0 + 5) * DAY)
    assert [r["tag"] for r in rows] == ["CRASH", "OUTSIDE", "UNREAD"] and note                 # D waits behind the open fill
    assert rows[0]["ep"] == D0 and rows[0]["ep_new"] is True


def test_fb_episode_count_and_collecting():
    rows = _fb_rows(5, [[-1.0] * 8, [-1.0] * 8])                                             # 16 fills, 2 episodes
    v, txt, _ = F.gate(rows, X_FB, FLOOR)
    assert v is None and "episodes 2/3" in txt and "fills 16/15" in txt
    old = [dict(r, ep_new=False) for r in _fb_rows(5, [[-1.0] * 6] * 3)]
    assert F.gate(old, X_FB, FLOOR)[0] is None                                               # episodes began before the deploy
    assert len(F.new_episodes(_fb_rows(5, [[-1.0] * 5] * 3))) == 3


def test_fb_pause_candidate():
    rows = _fb_rows(5, [[-6.0, -6.0, 5.0, 5.0, -6.0]] * 3, outside=[1.0])
    v, txt, _ = F.gate(rows, X_FB, FLOOR)
    assert v == "PAUSE_CANDIDATE" and "3 negative" in txt


def test_fb_two_negative_episodes_needed():
    rows = _fb_rows(5, [[-10.0] * 5, [1.0] * 5, [1.0] * 5], outside=[1.0])   # pooled < 0 but 1 negative episode
    v, txt, keep = F.gate(rows, X_FB, FLOOR)
    assert v is None and "1 negative" in keep and "neither bar met" in keep      # KEEP: live text, not frozen


def test_fb_dcr_haircut_leg():
    rows = _fb_rows(5, [[-6.0] * 5] * 3, outside=[1.0])
    t = [r for r in rows if r["tag"] == "CRASH"]
    d0, d1 = pd.Timestamp(FLOOR, unit="ms"), pd.Timestamp(max(r["tc"] for r in rows), unit="ms").normalize()
    w, wo = F.dcr_with_without(rows, X_FB, d0, d1)
    assert wo > w                                                                            # losing tagged fills → removal gains
    assert F.dcr_with_without([r for r in rows if r["tag"] == "OUTSIDE"], X_FB, d0, d1)[0] > 0
    assert len(t) == 15


def test_fb_retire_and_keep_then_reread():
    ret = _fb_rows(5, [[5.0] * 5] * 3, outside=[1.0])                                         # tagged +5 ≥ outside +1
    assert F.gate(ret, X_FB, FLOOR)[0] == "RETIRE"
    keep = _fb_rows(5, [[0.5] * 5] * 3, outside=[1.06])                                       # positive but below outside
    v, txt, k = F.gate(keep, X_FB, FLOOR)
    assert v is None and k and "KEEP_OBSERVING" not in txt and "not frozen" in txt
    more = keep + _fb_rows(5, [[-6.0, -6.0, 5.0, 5.0, -6.0]] * 3, start=D0 + 30)              # 6 episodes, 30 tagged
    v2, txt2, _ = F.gate(more, X_FB, FLOOR)
    assert v2 in ("PAUSE_CANDIDATE", "RETIRE", "KEEP_OBSERVING") and "final" in txt2
    assert F.gate(keep + _fb_rows(5, [[0.5] * 5] * 3, start=D0 + 30), X_FB, FLOOR)[0] == "KEEP_OBSERVING"   # read 2 freezes even KEEP


def test_fb_keep_not_written_then_second_read_frozen(tmp_path):
    sp = str(tmp_path / "g.json")
    keep = _fb_rows(5, [[0.5] * 5] * 3, outside=[1.06])
    L = F.gate_lines(keep, X_FB, FLOOR, sp)
    assert "KEEP_OBSERVING" in L[0]
    z = json.load(open(sp))["FB_BEAR_CRASH@724"]
    assert "verdict" not in z and z["read1"]["verdict"] == "KEEP_OBSERVING" and z["read1"]["at"]          # stored, not a verdict
    flipped = _fb_rows(5, [[5.0] * 5] * 3, outside=[1.06])                                   # a later re-walk would read RETIRE …
    L2 = F.gate_lines(flipped, X_FB, FLOOR, sp)
    assert "verdict" not in json.load(open(sp))["FB_BEAR_CRASH@724"] and "stored" in L2[0]  # … the stored read 1 is never recomputed
    F.gate_lines(keep + _fb_rows(5, [[0.5] * 5] * 3, start=D0 + 30), X_FB, FLOOR, sp)
    z = json.load(open(sp))["FB_BEAR_CRASH@724"]
    assert z["verdict"] == "KEEP_OBSERVING" and "final" in z["text"] and z["read1"]["text"]


def test_fb_verdict_written_once(tmp_path):
    sp = str(tmp_path / ".fb_bear_crash_gate.json")
    assert "COLLECTING" in F.gate_lines(_fb_rows(5, [[-1.0] * 5]), X_FB, FLOOR, sp)[0] and not os.path.exists(sp)
    F.gate_lines(_fb_rows(5, [[-6.0, -6.0, 5.0, 5.0, -6.0]] * 3, outside=[1.0]), X_FB, FLOOR, sp)
    assert json.load(open(sp))["FB_BEAR_CRASH@724"]["verdict"] == "PAUSE_CANDIDATE"
    L = F.gate_lines(_fb_rows(5, [[5.0] * 5] * 3, outside=[1.0]), X_FB, FLOOR, sp)
    assert L[0].startswith("🔒 FROZEN") and "PAUSE_CANDIDATE" in L[0]


def test_fb_registry_and_hook():
    import observe_registry as OR
    e = OR.EXIT["scout_fb_crash_724.py"]
    assert "724" in e["dl"] and e["walks"]["flatbase_tp_pct"] == 5.0 and e["walks"]["flatbase_stop_pct"] == 10.0
    assert e["walks"]["flatbase_funding_above_base_block"] is True and e["walks"]["flatbase_higher_high_block"] is False
    src = open(os.path.join(ROOT, "scripts", "opportunity_scout.py"), encoding="utf-8").read()
    assert "import scout_fb_crash_724" in src and "DL 724 FB_BEAR_CRASH" in src
    assert F.EP_GATE == 3 and F.N_GATE == 15 and F.NEG_EPS == 2 and F.EP_SECOND == 6 and F.N_SECOND == 30
    assert S.MERGE_GAP == 3


def test_fb_report_not_evaluable():
    assert any("NOT EVALUABLE" in x for x in F.report(None, paths=[], btc=[], fetch=False))


def test_fb_dcr_leg_failing_blocks_pause(monkeypatch):
    """pooled avg < 0 and 2 negative episodes, but DCR without the tagged fills ≤ with → no PAUSE."""
    rows = _fb_rows(5, [[-6.0] * 5, [-6.0] * 5, [5.0] * 5], outside=[1.0])
    monkeypatch.setattr(F, "dcr_with_without", lambda *a, **k: (0.10, 0.10))
    v, txt, keep = F.gate(rows, X_FB, FLOOR)
    assert v is None and "2 negative" in keep and "neither bar met" in keep
    monkeypatch.setattr(F, "dcr_with_without", lambda *a, **k: (0.10, 0.11))
    assert F.gate(rows, X_FB, FLOOR)[0] == "PAUSE_CANDIDATE"


def test_holds_end_prefix_and_stale_open_listed():
    states = {D0 + d: True for d in range(10)}
    o = lambda d: pd.Timestamp(d * DAY + 3_600_000, unit="ms")
    closed = pd.DataFrame(dict(o=[o(D0 + 1), o(D0 + 2), o(D0 + 3)], pair=list("ABC"), net=[1.0, 2.0, 3.0],
                               tc=[(D0 + d) * DAY for d in (1, 2, 3)], vol=[1e6] * 3, stamp_dd=[None] * 3))
    rows, note, stale = S.build_rows(closed, [], FLOOR, states, holds=[(o(D0 + 2), "B booked, not re-walked")], now_ms=(D0 + 4) * DAY)
    assert [r["pair"] for r in rows] == ["A"] and "not re-walked" in note and not stale
    rows, note, stale = S.build_rows(closed, [o(D0 + 1) + pd.Timedelta(minutes=1)], FLOOR, states, now_ms=(D0 + 20) * DAY)
    assert len(rows) == 3 and note is None and len(stale) == 1                                # > 7 days open → listed, not blocking
    rows, note, stale = S.build_rows(closed, [o(D0 + 1) + pd.Timedelta(minutes=1)], FLOOR, states, now_ms=(D0 + 4) * DAY)
    assert [r["pair"] for r in rows] == ["A"] and "still open" in note
