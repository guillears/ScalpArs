#!/usr/bin/env python3
"""ENCORE — re-buys in the minutes before an extreme-negative funding settlement (pre-registered: reports/ENCORE_PRESETTLE_2026-12-18_PREREG.md).
Cohort = DL 781's frozen rows (reports/ENCORE_WL_THEORY_2026-12-18_data/eval_rows.pkl: 151 fills, today's exit, net TODAY incl. funding).
New variables: f_last (last settled funding %, strictly before entry, ≤ 9 h old) · m_next (minutes to the next settlement).
Cells P1 / S1 / C_time / C_level, testability ≥ 8 fires per era, verdict bar ①–⑥ as frozen. Mechanism: settlement open → +15 min.
Usage: venv/bin/python -I -B scripts/ENCORE_PRESETTLE_2026-12-18.py [live_orders.csv]   Research only."""
import importlib
import os
import sys

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = sys.argv[1] if len(sys.argv) > 1 else None
sys.path[:0] = [os.path.join(R, "scripts"), R]
sys.argv = [sys.argv[0]]
SE = importlib.import_module("ENCORE_EXIT_SEARCH_2026-12-18")   # C = patched 1m / funding readers (ENCORE_CRASH caches)
C, BLD = SE.C, SE.BLD
MIN, HR, DAY = 60_000, 3_600_000, 86_400_000
ROWS = os.path.join(R, "reports", "ENCORE_WL_THEORY_2026-12-18_data", "eval_rows.pkl")
TK1 = os.path.join(R, "reports", "ENCORE_WL_THEORY_2026-12-18_data", "k1m")
OUT = os.path.join(R, "reports", "ENCORE_PRESETTLE_2026-12-18.md")
_old = BLD._path
BLD._path = lambda p, ds: (lambda f: f if os.path.exists(f) else _old(p, ds))(os.path.join(TK1, p, ds + ".npz"))
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def timing(p, ent):
    ft, fr = C.funding(p)
    if not len(ft):
        return np.nan, np.nan, np.nan, np.nan
    z = np.searchsorted(ft, ent) - 1                       # last settlement strictly before the entry
    f_last = fr[z] * 100 if z >= 0 and ent - ft[z] < 9 * HR else np.nan
    n = z + 1
    if n >= len(ft) or ft[n] - ent > 9 * HR:
        return f_last, np.nan, np.nan, np.nan
    return f_last, (ft[n] - ent) / MIN, int(ft[n] // MIN * MIN), fr[n] * 100


def after_settle(p, st):
    """price change % from the settlement minute's open to the close 15 min later (cached 1m only)."""
    try:
        a = C.k1m(p, st - MIN, st + 16 * MIN)
        if a is None:
            return np.nan
        G = C.grid(a, st - MIN, st + 16 * MIN)
        t, o, c = G["t"], G["o"], G["c"]
        i = int(np.searchsorted(t, st))
        if i >= len(t) or t[i] != st or i + 14 >= len(c) or not (np.isfinite(o[i]) and np.isfinite(c[i + 14])):
            return np.nan
        return (c[i + 14] / o[i] - 1) * 100
    except Exception:
        return np.nan


def live_timing(p, ent):
    """same as timing() from the public fapi funding history (the archive cache ends before the live fills; weight 1 per call)."""
    import json
    import urllib.request
    u = f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={p}&startTime={ent - 10 * HR}&endTime={ent + 10 * HR}&limit=100"
    x = json.load(urllib.request.urlopen(u, timeout=20))
    ft = np.array([int(a["fundingTime"]) for a in x], "int64")
    fr = np.array([float(a["fundingRate"]) for a in x])
    z = np.searchsorted(ft, ent) - 1
    f_last = fr[z] * 100 if z >= 0 and ent - ft[z] < 9 * HR else np.nan
    n = z + 1
    if n >= len(ft) or ft[n] - ent > 9 * HR:
        return f_last, np.nan, np.nan, np.nan
    return f_last, (ft[n] - ent) / MIN, int(ft[n]), fr[n] * 100


CELLS = {
    "P1": lambda X: (X.f_last <= -1.0) & (X.m_next <= 15),
    "S1": lambda X: (X.f_last <= -0.3) & (X.m_next <= 30),
    "C_time": lambda X: X.m_next <= 15,
    "C_level": lambda X: (X.f_last <= -0.3) & (X.m_next > 60),
}


def perm_p(y, g, days, draws=5000, seed=7):
    """one-sided p that the cohort − rest gap is ≤ the observed one, whole coin-days shuffled as blocks."""
    if g.sum() < 2 or (~g).sum() < 2:
        return np.nan
    obs = y[g].mean() - y[~g].mean()
    rng = np.random.default_rng(seed)
    ud, inv = np.unique(days, return_inverse=True)
    dg = np.array([g[inv == k].any() for k in range(len(ud))])   # a coin-day is in the cohort if any of its fills is
    cnt = 0
    for _ in range(draws):
        s = rng.permutation(dg)[inv]
        if s.sum() < 1 or (~s).sum() < 1:
            continue
        cnt += (y[s].mean() - y[~s].mean()) <= obs
    return (cnt + 1) / (draws + 1)


def path(p, ent, st, live=False):
    """close / entry price − 1 (%) on 1m bars from 30 min before the settlement to 60 min after; x = minutes from the settlement."""
    t0, t1 = st - 30 * MIN, st + 61 * MIN
    if live:
        import json
        import urllib.request
        k = json.load(urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol={p}&interval=1m&startTime={t0}&endTime={t1}&limit=100", timeout=20))
        t = np.array([int(a[0]) for a in k], "int64"); c = np.array([float(a[4]) for a in k]); o = np.array([float(a[1]) for a in k])
    else:
        a = C.k1m(p, t0, t1)
        if a is None:
            return None
        G = C.grid(a, t0, t1)
        t, o, c = G["t"], G["o"], G["c"]
    i = int(np.searchsorted(t, ent))
    if i >= len(t) or t[i] != ent or not np.isfinite(o[i]):
        return None
    return (t - st) / MIN, (c / o[i] - 1) * 100


def chart(X, live):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=130)
    S = X[CELLS["S1"](X).fillna(False)].sort_values("ent_t")
    for r in S.itertuples():
        q = path(r.pair, int(r.ent_t), int(r.st_next))
        if q:
            ax.plot(q[0], q[1], lw=1.4, alpha=.8, label=f"{r.pair[:-4]} {pd.Timestamp(r.ent_t, unit='ms'):%Y-%m-%d} (f {r.f_last:+.2f} %, {r.m_next:.0f} min) → {r.TODAY:+.1f} %")
    if live:
        o = pd.read_csv(live, low_memory=False)
        o = o[(o.entry_strategy == "ENCORE_LONG") & (o.status == "CLOSED")]
        for r in o.itertuples():
            ent = int(pd.Timestamp(r.opened_at).value // 10**6) // MIN * MIN
            fl, mn, st, _ = live_timing(r.pair, ent)
            if np.isfinite(mn) and fl <= -0.3 and mn <= 30:
                q = path(r.pair, ent, int(st), live=True)
                if q:
                    ax.plot(q[0], q[1], lw=2.6, color="black", label=f"LIVE {r.pair[:-4]} {r.opened_at[:10]} (f {fl:+.2f} %, {mn:.0f} min) → {r.pnl_percentage:+.1f} %")
    ax.axvline(0, color="grey", ls="--", lw=1); ax.axhline(0, color="grey", lw=.6); ax.axhline(-10, color="#b33", ls=":", lw=1)
    ax.text(0.5, ax.get_ylim()[1] * .9 if ax.get_ylim()[1] > 0 else 1, "settlement", fontsize=8, color="grey")
    ax.text(-29, -9.6, "−10 stop", fontsize=8, color="#b33")
    ax.set_xlabel("minutes from the funding settlement"); ax.set_ylabel("price vs ENCORE entry, %")
    ax.set_title("ENCORE re-buys ≤ 30 min before a settlement with last funding ≤ −0.3 % (S1) — price path", fontsize=10)
    ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=.25)
    fig.tight_layout()
    f = os.path.join(R, "reports", "ENCORE_PRESETTLE_2026-12-18_chart.png")
    fig.savefig(f)
    say()
    say("Chart: reports/ENCORE_PRESETTLE_2026-12-18_chart.png (each S1 fill's 1m path from 30 min before to 60 min after its settlement; black = live).")


def fmt(x, p=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{p}f}"


def main():
    X = pd.read_pickle(ROWS).reset_index(drop=True)
    assert len(X) == 151 and X.TODAY.notna().all()
    T = [timing(r.pair, int(r.ent_t)) for r in X.itertuples()]
    X["f_last"], X["m_next"], X["st_next"], X["f_next"] = zip(*T)
    X["after15"] = [after_settle(r.pair, int(r.st_next)) if np.isfinite(r.st_next) else np.nan for r in X.itertuples()]
    X["coinday"] = X.pair + "_" + (X.ent_t // DAY).astype(str)
    X["E"] = np.where(X.era == "2021-24", "2021-24", "2025-26")
    say("# ENCORE — re-buys just before an extreme-negative funding settlement (pre-registered)")
    say()
    say("Pre-registration: reports/ENCORE_PRESETTLE_2026-12-18_PREREG.md (written before any timing feature or outcome). Script: scripts/ENCORE_PRESETTLE_2026-12-18.py. "
        "Cohort: DL 781's frozen 151 fills (crash guard, one per coin, today's exit, net incl. funding).")
    say()
    say("## Coverage")
    say(f"f_last scored {X.f_last.notna().mean():.0%} · m_next scored {X.m_next.notna().mean():.0%} · mechanism read scored {X.after15.notna().mean():.0%} · "
        f"m_next distribution (min): median {X.m_next.median():.0f}, ≤ 15 {int((X.m_next <= 15).sum())}, ≤ 30 {int((X.m_next <= 30).sum())}")
    say(f"f_last ≤ −1.0 %: {int((X.f_last <= -1).sum())} fills · ≤ −0.3 %: {int((X.f_last <= -0.3).sum())} · ≤ 0: {int((X.f_last <= 0).sum())}")
    say()
    say("## Cells (fires = fills; coin-days in brackets)")
    say("| cell | 2025-26 fires | 2021-24 fires | testable (≥ 8 each) | pooled N · avg % · wins · giants ≥ +30 · Σ % | rest avg % | gap | after-settle 15 min avg % |")
    say("|---|---|---|---|---|---|---|---|")
    res = {}
    for nm, f in CELLS.items():
        g = f(X).fillna(False).values.astype(bool)
        n = {e: int(g[(X.E == e).values].sum()) for e in ("2025-26", "2021-24")}
        cd = {e: X[g & (X.E == e).values].coinday.nunique() for e in n}
        ok = min(n.values()) >= 8
        y = X.TODAY.values
        a, b = y[g], y[~g]
        res[nm] = dict(g=g, n=n, ok=ok)
        say(f"| {nm} | {n['2025-26']} ({cd['2025-26']}) | {n['2021-24']} ({cd['2021-24']}) | {'yes' if ok else '**NOT TESTABLE**'} | "
            f"{len(a)} · {fmt(a.mean() if len(a) else np.nan)} · {(a > 0).mean():.0%} · {int((a >= 30).sum())} · {fmt(a.sum(), 1)} | "
            f"{fmt(b.mean())} | {fmt(a.mean() - b.mean() if len(a) else np.nan)} | {fmt(np.nanmean(X.after15.values[g]) if g.any() else np.nan)} |")
    say()
    say("## Verdict legs (only for testable P1 / S1)")
    any_test = False
    for nm in ("P1", "S1"):
        g, ok = res[nm]["g"], res[nm]["ok"]
        if not ok:
            say(f"- {nm}: NOT TESTABLE ({res[nm]['n']['2025-26']} / {res[nm]['n']['2021-24']} fires) → no decision.")
            continue
        any_test = True
        legs = []
        for e in ("2025-26", "2021-24"):
            m = (X.E == e).values
            a, b = X.TODAY.values[m & g], X.TODAY.values[m & ~g]
            legs.append((e, a.mean(), a.mean() - b.mean()))
        mo = (X.E == "2021-24").values
        p = perm_p(X.TODAY.values[mo], g[mo], X.coinday.values[mo])
        ssum = X.TODAY.values[g].sum()
        y, gg = X.TODAY.values, g
        loo = [((np.delete(y, i)[np.delete(gg, i)]).mean() - (np.delete(y, i)[~np.delete(gg, i)]).mean()) for i in np.nonzero(gg)[0]]
        okall = all(a < 0 for _, a, _ in legs) and all(d < 0 for *_, d in legs) and p < 0.10 and ssum < 0 and max(loo) < 0
        say(f"- {nm}: " + " · ".join(f"{e} avg {fmt(a)} gap {fmt(d)}" for e, a, d in legs) + f" · 2021-24 p {p:.3f} · Σ skipped {fmt(ssum, 1)} · LOO worst gap {fmt(max(loo))} → "
            + ("**PASS → observe line only**" if okall else "**FAIL**"))
    if not any_test:
        say("- Neither P1 nor S1 is testable: the frozen rule says pooled numbers are description only.")
    say()
    say("## Descriptive (pooled, NOT a test)")
    for nm in ("P1", "S1"):
        g = res[nm]["g"]
        if g.any():
            Z = X[g].sort_values("ent_t")
            say(f"- {nm}: {len(Z)} fills · stopped ≤ 60 min {int(((Z.TODAY_how.astype(str) == 'stop') & (Z.TODAY_h <= 1)).sum())} · stopped at all {int((Z.TODAY_how.astype(str) == 'stop').sum())} · "
                f"years {Z.yr.value_counts().sort_index().to_dict()} · funding received at that settlement avg {fmt(-Z.f_next.mean())} %")
    if LIVE:
        say()
        say("## Live ENCORE fills (information)")
        o = pd.read_csv(LIVE, low_memory=False)
        o = o[(o.entry_strategy == "ENCORE_LONG") & (o.status == "CLOSED")].copy()
        rows = []
        for r in o.itertuples():
            ent = int(pd.Timestamp(r.opened_at).value // 10**6)
            fl, mn, _, fn = live_timing(r.pair, ent)
            rows.append((r.pair, r.opened_at[:16], fl, mn, fn, r.pnl_percentage))
        say("| pair | opened (UTC) | f_last % | min to settle | that settlement % | booked % | cell |")
        say("|---|---|---|---|---|---|---|")
        for p, t, fl, mn, fn, pp in sorted(rows, key=lambda x: x[1]):
            Z = pd.DataFrame(dict(f_last=[fl], m_next=[mn]))
            cell = ", ".join(k for k, f in CELLS.items() if bool(f(Z).fillna(False).iloc[0])) or "—"
            say(f"| {p} | {t} | {fmt(fl, 3)} | {fmt(mn, 0)} | {fmt(fn, 3)} | {fmt(pp)} | {cell} |")
    chart(X, LIVE)
    X.drop(columns=["coinday"]).to_pickle(os.path.join(R, "reports", "ENCORE_PRESETTLE_2026-12-18_rows.pkl"))
    tail = ""                                                  # the hand-written "What it means / Verdict" sections survive a re-run
    if os.path.exists(OUT):
        prev = open(OUT).read()
        k = prev.find("\n## What it means")
        tail = prev[k:] if k >= 0 else ""
    open(OUT, "w").write("\n".join(L) + "\n" + tail)


if __name__ == "__main__":
    main()
