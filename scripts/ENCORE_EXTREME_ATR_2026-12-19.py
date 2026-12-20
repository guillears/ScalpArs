#!/usr/bin/env python3
"""ENCORE_LONG at EXTREME ATR(1h) at entry — entry question (PREREG: reports/ENCORE_EXTREME_ATR_2026-12-19_PREREG.md).
Current batch first (real fills + open ones, ATR at entry from Binance 1m), then the 710-row DL 776 / 777 backtest on today's exit
(reports/ENCORE_TRAIL_CAP_2026-12-18_data/walk.pkl). Research only.
Usage: venv/bin/python -I -B scripts/ENCORE_EXTREME_ATR_2026-12-19.py exports_archive/scalpars_orders_paper_2026-12-19_12-32-13.csv"""
import importlib
import os
import sys
import time

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTS = sys.argv[1:]
sys.path[:0] = [os.path.join(R, "scripts"), R]
CAPM = importlib.import_module("ENCORE_TRAIL_CAP_2026-12-18")
X, S130 = CAPM.X, CAPM.S130
MIN, DAY = X.MIN, X.DAY
XS = 0.75 * 0.24375 * 5                       # today's ENCORE size (0.75 × 5×)
CUTS = [8, 10, 12]
PRIMARY = 10
D = os.path.join(R, "reports", "ENCORE_EXTREME_ATR_2026-12-19_data")
OUT = os.path.join(R, "reports", "ENCORE_EXTREME_ATR_2026-12-19_raw.md")
rng = np.random.default_rng(1219)
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def path(d, c="TODAY"):
    if not len(d):
        return np.nan, np.nan, np.nan
    day = ((d.ent_t + d[c + "_h"] * 3.6e6) // DAY).astype(int)
    r = (d[c] * XS / 100).groupby(day).sum()
    r = r.reindex(np.arange(day.min(), day.max() + 1), fill_value=0.0).clip(lower=-0.99)
    eq = np.cumprod(1 + r.values)
    return (eq[-1] ** (1 / len(r)) - 1) * 100, (eq / np.maximum.accumulate(eq) - 1).min() * 100, r.min() * 100


def atr_at(pair, ent_ms, price):
    os.makedirs(D, exist_ok=True)
    cf = os.path.join(D, f"k_{pair}_{ent_ms}.pkl")
    if os.path.exists(cf):
        G = pd.read_pickle(cf)
    else:
        s, e, o = ent_ms // MIN * MIN - 2 * DAY, ent_ms // MIN * MIN + MIN, []
        while s < e:
            x = X.api(f"/fapi/v1/klines?symbol={pair}&interval=1m&startTime={s}&endTime={e}&limit=1500")
            if not x:
                break
            o += x
            s = int(x[-1][0]) + MIN
            time.sleep(.3)
        a = np.array([[float(z) for z in x[:6]] for x in o])
        G = dict(t=a[:, 0].astype("int64"), h=a[:, 2], l=a[:, 3], c=a[:, 4])
        pd.to_pickle(G, cf)
    A = S130.atr1h(G)
    q = int(np.searchsorted(G["t"], ent_ms // MIN * MIN))
    q = min(q, len(A) - 1)
    return float(A[q] / price * 100)


def current_batch():
    A = []
    for f in EXPORTS:
        d = pd.read_csv(f, low_memory=False)
        A.append(d[d.cell_multiplier_source == "ENCORE_LONG"])
    A = pd.concat(A).drop_duplicates(["opened_at", "pair"], keep="last").sort_values("opened_at")
    rows = []
    for r in A.to_dict("records"):
        ent = int(pd.Timestamp(r["opened_at"]).value // 10 ** 6)
        rows.append(dict(pair=r["pair"], opened=r["opened_at"][:16], status=r["status"], pnl=float(r["pnl_percentage"]),
                         how=r.get("close_reason"), peak=float(r.get("peak_pnl") or np.nan), atr=atr_at(r["pair"], ent, float(r["entry_price"]))))
    # the open INIT 12-19 22:00 UTC (not in the 12:32 export): pnl = screenshot read +5.2 %, peak +12.86 % (open — shown apart)
    ent = int(pd.Timestamp("2026-12-19T22:00:07").value // 10 ** 6)
    rows.append(dict(pair="INITUSDT", opened="2026-12-19T22:00", status="OPEN", pnl=5.2, how="open", peak=12.86, atr=atr_at("INITUSDT", ent, 0.2584)))
    return pd.DataFrame(rows)


def block_stats(x):
    if not len(x):
        return "0 | – | – | – | – | – | 0 | –"
    s = x.TODAY.sort_values()
    hw = x.TODAY_how.value_counts(normalize=True)
    return (f"{len(x)} | {(x.TODAY > 0).mean():.0%} | {x.TODAY.mean():+.2f} | {s.iloc[:-3].mean() if len(x) > 3 else np.nan:+.2f} | {x.TODAY.median():+.2f} | "
            f"{hw.get('stop', 0):.0%} / {hw.get('trail', 0):.0%} / {hw.get('signal', 0) + hw.get('end', 0):.0%} | {int((x.TODAY >= 30).sum())} | "
            f"{x.ent_t.floordiv(DAY).nunique()}")


def day_boot(x):
    d = x.ent_t // DAY
    g = x.groupby(d).TODAY
    S, N = g.sum().values, g.size().values
    ix = rng.integers(0, len(S), (4000, len(S)))
    b = S[ix].sum(1) / N[ix].sum(1)
    return float((b < 0).mean())


def main():
    say("# ENCORE extreme ATR(1h) at entry — raw output (PREREG: ENCORE_EXTREME_ATR_2026-12-19_PREREG.md)")
    say("\n## ① CURRENT BATCH — real ENCORE_LONG fills, ATR(1h) at entry")
    cb = current_batch()
    say("| pair | opened | status | booked % | exit | peak % | ATR(1h) at entry % |")
    say("|---|---|---|---|---|---|---|")
    for r in cb.to_dict("records"):
        say(f"| {r['pair']} | {r['opened']} | {r['status']} | {r['pnl']:+.2f} | {r['how']} | {r['peak']:+.2f} | {r['atr']:.2f} |")
    cl = cb[cb.status == "CLOSED"]
    for c in CUTS:
        b, k = cl[cl.atr >= c], cl[cl.atr < c]
        say(f"cut {c} %: blocked {len(b)} · Σ {b.pnl.sum():+.1f} · avg {b.pnl.mean() if len(b) else np.nan:+.2f} | kept {len(k)} · Σ {k.pnl.sum():+.1f} · avg {k.pnl.mean() if len(k) else np.nan:+.2f}")

    F = pd.read_pickle(os.path.join(R, "reports", "ENCORE_TRAIL_CAP_2026-12-18_data", "walk.pkl"))
    assert len(F) == 710
    F["zone"] = (F.taker24h <= .503) & (F.vol24_7d > 1.613)
    F = F[(F.R >= 1) & ~F.zone].reset_index(drop=True)
    F["era"] = np.where(F.nm == "OOS", "2021-24", "2025-26")
    F["yr"] = pd.to_datetime(F.ent_t, unit="ms").dt.year
    T = pd.concat([X.one(F[F.era == e], "TODAY") for e in ("2025-26", "2021-24")])
    say(f"\n## ② BACKTEST — today's exit, today's one-per-coin set: 2025-26 {int((T.era == '2025-26').sum())} · 2021-24 {int((T.era == '2021-24').sum())} · ATR missing {int(T.atr_e.isna().sum())}")
    say("ATR(1h) at entry distribution (today's set): " + " · ".join(
        f"{e}: p50 {T[T.era == e].atr_e.median():.2f} / p90 {T[T.era == e].atr_e.quantile(.9):.2f} / max {T[T.era == e].atr_e.max():.2f}" for e in ("2025-26", "2021-24")))
    for e in ("2025-26", "2021-24"):
        x = T[T.era == e]
        w, l_ = x.TODAY[x.TODAY > 0].mean(), -x.TODAY[x.TODAY <= 0].mean()
        say(f"breakeven WR {e}: |avg loss| {l_:.2f} / (avg win {w:.2f} + {l_:.2f}) = {l_ / (w + l_):.0%} · full set WR {(x.TODAY > 0).mean():.0%}")

    say("\n### Buckets (blocked = ATR ≥ cut)")
    say("| era | slice | N | WR | avg | w/o best 3 | median | exit stop / trail / fade-end | giants ≥+30 | days |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for e, yr in (("2025-26", None), ("2025-26", 2025), ("2025-26", 2026), ("2021-24", None)):
        x = T[T.era == e] if yr is None else T[(T.era == e) & (T.yr == yr)]
        lab = e if yr is None else str(yr)
        say(f"| {lab} | all | {block_stats(x)} |")
        for c in CUTS:
            say(f"| {lab} | ATR ≥ {c} | {block_stats(x[x.atr_e >= c])} |")
        say(f"| {lab} | ATR < {PRIMARY} | {block_stats(x[~(x.atr_e >= PRIMARY)])} |")

    say("\n### Removal case at 0.75 × 5× (X 0.914): %/day · max DD · worst day — before → after blocking ATR ≥ cut")
    say("| era | before | " + " | ".join(f"block ≥ {c}" for c in CUTS) + " |")
    say("|---|---|" + "---|" * len(CUTS))
    for e in ("2025-26", "2021-24"):
        x = T[T.era == e]
        f = lambda d: "{:+.3f} · {:.1f} · {:.1f}".format(*path(d))
        say(f"| {e} | {f(x)} | " + " | ".join(f(x[~(x.atr_e >= c)]) for c in CUTS) + " |")

    say(f"\n### Frozen bar on the {PRIMARY} % cut")
    dv, oo = T[T.era == "2025-26"], T[T.era == "2021-24"]
    b, bo = dv[dv.atr_e >= PRIMARY], oo[oo.atr_e >= PRIMARY]
    w, l_ = dv.TODAY[dv.TODAY > 0].mean(), -dv.TODAY[dv.TODAY <= 0].mean()
    be = l_ / (w + l_)
    loss = b[b.TODAY < 0]
    tot = -loss.TODAY.sum() if len(loss) else 0
    tpair = (-loss.groupby("pair").TODAY.sum()).max() / tot if tot else 0
    tday = (-loss.groupby(loss.ent_t // DAY).TODAY.sum()).max() / tot if tot else 0
    p = day_boot(b) if len(b) >= 2 else np.nan
    pb = lambda d: path(d)[0]
    c1 = len(b) and (b.TODAY > 0).mean() < be
    c2 = p >= .95
    c3 = b.ent_t.floordiv(DAY).nunique() >= 8 and tpair < .5 and tday < .5
    c4 = len(b) >= 15
    c5 = "NOT TESTABLE" if len(bo) < 5 else (bo.TODAY.mean() < 0)
    c6 = pb(dv[~(dv.atr_e >= PRIMARY)]) >= pb(dv) and pb(oo[~(oo.atr_e >= PRIMARY)]) >= pb(oo)
    say(f"① WR {(b.TODAY > 0).mean() if len(b) else np.nan:.0%} vs breakeven {be:.0%} → {bool(c1)} · ② P(avg < 0) day-boot {p:.3f} → {bool(c2)} · "
        f"③ days {b.ent_t.floordiv(DAY).nunique()} · top pair {tpair:.0%} · top day {tday:.0%} of the loss → {bool(c3)} · ④ N {len(b)} → {bool(c4)} · "
        f"⑤ 2021-24 blocked {len(bo)} avg {bo.TODAY.mean() if len(bo) else np.nan:+.2f} → {c5} · ⑥ %/day not lower both eras → {bool(c6)}")
    allp = all([c1, c2, c3, c4, c5 is True, c6])
    obs = (len(b) and b.TODAY.mean() < 0) and (c5 is True or c5 == "NOT TESTABLE") and not allp
    v = "FILTER CANDIDATE" if allp else ("OBSERVE (frozen 10 % cut)" if obs else "NO CHANGE")
    say(f"VERDICT: {v}")
    say("\nblocked rows at the primary cut (pair · era · ATR · result · exit) — for audit only:")
    for r in pd.concat([b, bo]).sort_values("ent_t").to_dict("records"):
        say(f"  {r['pair']} {pd.Timestamp(r['ent_t'], unit='ms'):%Y-%m-%d} · ATR {r['atr_e']:.1f} · {r['TODAY']:+.1f} · {r['TODAY_how']}")
    with open(OUT, "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
