#!/usr/bin/env python3
"""ROUTE_B_PEAK RE-READ 2026-12-10 — restrict the REAL cohort to the fills TODAY's filters would still keep (operator requirement, 12-10).
Run AFTER scripts/route_b_peak_1210_data.py and BEFORE the eval / vs_real_exit / reprice copies. Research only.

Kept set = the B28 review's today's-stack re-simulation (reports/BATCH28_REVIEW_2026-12-09_data/today_stack.csv, blk empty, real fills only —
the 'admitted' priced refusals are not REAL fills) THEN the DL 693 MARKET_CRASH (longs FRENZY_WILLY_HT / FRENZY_WILLY / ENCORE_LONG) and DL 694
EXH_CROWDED_SHORTS rules exactly as scripts/BATCH28_PORTFOLIO_2026-12-09.py applies them. Match = (opened_at to the second, pair, direction),
never id. Fills opened after that file's last fill traded live under DL 692-694 (deployed 2026-12-09 ~13:43 / ~14:40 UTC) → kept, after a check
that none opened before the deploys (any that did is DROPPED as PRE_DEPLOY_CHECK_NEEDED — 0 such fills on 12-10).
In: peak_1210/panels.pkl (unfiltered) → saved as peak_1210/panels_all.pkl; out: peak_1210/panels.pkl (SHADOW untouched, REAL kept only) +
peak_1210/kept_meta.json."""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "reports", "ROUTE_B_SIGNALS_data", "peak_1210")
B28 = os.path.join(ROOT, "reports", "BATCH28_REVIEW_2026-12-09_data")
LONGS = ["FRENZY_WILLY_HT", "FRENZY_WILLY", "ENCORE_LONG"]
SHORTS = ["EXHAUSTION_SHORT", "DISTRIBUTION_SHORT", "FLATBASE_SHORT"]
DEPLOY_693 = pd.Timestamp("2026-12-09 13:43:12", tz="UTC")   # commit a3a53195 (10:43 -03:00); AWS deploy follows within minutes
DEPLOY_694 = pd.Timestamp("2026-12-09 14:40:41", tz="UTC")   # commit 68ccfa93 (11:40 -03:00)
DEPLOY_LAG = pd.Timedelta(minutes=15)                        # conservative: a fill this close after the commit is treated as pre-deploy


def key(ts, pair, direction):
    return str(pd.Timestamp(ts).tz_localize(None) if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts))[:19] + "|" + pair + "|" + direction


def main():
    T = pd.read_csv(os.path.join(B28, "today_stack.csv"), low_memory=False)
    T = T[T.src == "fill"].copy()
    T["op"] = pd.to_datetime(T.op, format="mixed")
    T["dir"] = np.where(T.s.isin(LONGS), "LONG", "SHORT")
    stack_end = T.op.max().tz_localize("UTC")
    te = np.array([x.value // 10**6 for x in T.op])
    b = pd.read_pickle(os.path.join(B28, "crash_multi_state.pkl")); bt = b.index.values
    T["crash"] = b.crash.values[np.clip(np.searchsorted(bt, (te // 3_600_000) * 3_600_000 - 3_600_000, side="right") - 1, 0, len(bt) - 1)]
    F = pd.read_pickle(os.path.join(B28, "btc_funding_2024.pkl")).sort_values("t")
    T["crowd"] = F.r.values[np.clip(np.searchsorted(F.t.values, te, side="right") - 1, 0, len(F) - 1)] < 0
    T["why"] = np.where(T.blk.notna(), "TODAY_STACK:" + T.blk.astype(str),
                        np.where(T.crash & T.s.isin(LONGS), "DL693_MARKET_CRASH",
                                 np.where(T.crowd & (T.s == "EXHAUSTION_SHORT"), "DL694_EXH_CROWDED_SHORTS", "")))
    verdict = {key(r.op, r.pair, r.dir): r.why for r in T.itertuples()}

    src = os.path.join(DATA, "panels.pkl")
    allp = os.path.join(DATA, "panels_all.pkl")
    # the data script always writes a FRESH unfiltered panels.pkl; a filtered one carries D["kept_filter"] — never filter twice, never reuse a
    # stale panels_all.pkl over a fresh build (deep review 12-10)
    Dsrc = pd.read_pickle(src)
    if isinstance(Dsrc, dict) and Dsrc.get("kept_filter"):
        raise SystemExit("panels.pkl is already kept-filtered — re-run scripts/route_b_peak_1210_data.py first")
    os.replace(src, allp)
    D = Dsrc
    keep, rows = [], []
    for pn in D["panels"]:
        m = pn["meta"]
        if m["cohort"] != "REAL":
            keep.append(pn)
            continue
        ot = pd.Timestamp(m["key"].split("|")[0][:19], tz="UTC")
        direction = "LONG" if m["side"] > 0 else "SHORT"
        k = m["key"].split("|")[0][:19].replace("T", " ") + "|" + m["pair"] + "|" + direction
        if ot > stack_end:
            why = "LIVE_AFTER_STACK"
            if (m["sleeve"] in LONGS and ot < DEPLOY_693 + DEPLOY_LAG) or (m["sleeve"] == "EXHAUSTION_SHORT" and ot < DEPLOY_694 + DEPLOY_LAG):
                why = "PRE_DEPLOY_CHECK_NEEDED"
        elif k in verdict:
            why = verdict[k] or "KEPT"
        else:
            why = "UNMATCHED"
        rows.append(dict(sleeve=m["sleeve"], key=k, why=why, entry=str(ot), net=m["net_pct"]))
        if why in ("KEPT", "LIVE_AFTER_STACK"):
            keep.append(pn)
    R = pd.DataFrame(rows)
    D2 = dict(D)
    D2["panels"] = keep
    D2["kept_filter"] = R.to_dict("records")
    pd.to_pickle(D2, src)
    summ = R.groupby(["sleeve", "why"]).size().unstack(fill_value=0)
    print(f"today_stack last fill {stack_end} · deploys 693 {DEPLOY_693} / 694 {DEPLOY_694}")
    print(summ.to_string())
    with open(os.path.join(DATA, "kept_meta.json"), "w") as f:
        json.dump(dict(stack_end=str(stack_end), counts={s: {w: int(n) for w, n in r.items()} for s, r in summ.iterrows()},
                       pre_deploy=R[R.why == "PRE_DEPLOY_CHECK_NEEDED"].key.tolist()), f, indent=1)
    R.to_csv(os.path.join(DATA, "kept_filter.csv"), index=False)


if __name__ == "__main__":
    sys.exit(main())
