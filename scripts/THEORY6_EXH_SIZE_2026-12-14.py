"""THEORY6 study (6) — EXH same-window stop clustering + entry-rate limit + size by edge.

Pre-registered in reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md §2 (6) (frozen). Research only.
  * window = the UTC clock hour of the stop
  * rule  = at most 2 NEW EXH entries per rolling 60 min (sensitivity 3); later signals skipped
  * judged ONLY on DCR, max DD, worst day; pass = max DD AND worst day improve AND DCR does not fall,
    on the backtest, in >= 4 / 6 half-years
  * size-by-edge (DL 547): Kelly at the one-sided 95 % Wilson WR floor vs today's X = 0.609 — information only
Inputs (local only):
  backtest  reports/THEORY6_ADD1_2026-12-14_data/bt_exh.csv.gz  (1,672 kept, today's exit: net0 / why0 / x0)
  batch     reports/THEORY6_ADD1_2026-12-14_data/batch_fills.csv (EXH, kept = today's stack, booked = real P&L)
            + reports/B30_TODAY_STACK_2026-12-14_data/today_stack.csv (close time cl)
Run: venv/bin/python -I scripts/THEORY6_EXH_SIZE_2026-12-14.py
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "reports")
OUT = os.path.join(D, "THEORY6_EXH_SIZE_2026-12-14.md")
X = 0.609375                      # 0.5 invest × 0.24375 × 5× lev (today)
Z1 = 1.6448536                    # one-sided 95 %
HOUR = 3_600_000
L = []


def P(*a):
    L.append(" ".join(str(x) for x in a))


# ------------------------------------------------------------------ data
def load_bt():
    b = pd.read_csv(os.path.join(D, "THEORY6_ADD1_2026-12-14_data/bt_exh.csv.gz"))
    return pd.DataFrame(dict(pair=b.pair, te=b.te.astype(np.int64), x=b.x0.astype(np.int64), net=b.net0.astype(float),
                             stop=(b.why0 == "STOP").values, hl=b.hl)).sort_values("te").reset_index(drop=True)


def load_batch():
    f = pd.read_csv(os.path.join(D, "THEORY6_ADD1_2026-12-14_data/batch_fills.csv"))
    f = f[(f.sleeve == "EXH") & (f.kept == True)].copy()
    t = pd.read_csv(os.path.join(D, "B30_TODAY_STACK_2026-12-14_data/today_stack.csv"))
    t = t[t.s == "EXHAUSTION_SHORT"]
    f["o"] = pd.to_datetime(f.te, unit="ms").dt.floor("s").astype(str)
    m = f.merge(t[["pair", "o", "cl", "blk"]], on=["pair", "o"], how="left")
    assert m.cl.notna().all() and m.blk.isna().all(), "batch join / today's-stack flag mismatch"
    x = pd.to_datetime(m.cl).values.astype("datetime64[ms]").astype(np.int64)
    return pd.DataFrame(dict(pair=m.pair, te=m.te.astype(np.int64), x=x, net=m.booked.astype(float),
                             stop=(m.reason == "STOP_LOSS").values, hl="B30")).sort_values("te").reset_index(drop=True)


# ------------------------------------------------------------------ maths
def daily(g, d0, d1, size):
    days = pd.date_range(pd.Timestamp(d0).normalize(), pd.Timestamp(d1).normalize(), freq="D")
    s = pd.Series(g.net.values * size / 100).groupby(pd.to_datetime(g.x.values, unit="ms").normalize()).sum()
    return s.reindex(days, fill_value=0.0)


def stats(r):
    eq = np.cumprod(1 + r.values)
    dcr = (eq[-1] ** (1 / len(r)) - 1) * 100
    dd = float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100)
    return dcr, dd, float(r.min() * 100)


def rate_limit(g, k):
    """keep a signal only if < k entries were ACCEPTED in the previous 60 min (rolling, [te-60min, te))."""
    keep, acc = np.zeros(len(g), bool), []
    for i, te in enumerate(g.te.values):
        acc = [a for a in acc if a > te - HOUR]
        if len(acc) < k:
            keep[i] = True; acc.append(te)
    return keep


def wilson_lo(w, n, z=Z1):
    p = w / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def kelly_bin(p, aw, al):
    """growth-optimal exposure (account × notional) for a binary bet: +aw % / −al % of notional."""
    return p / (al / 100) - (1 - p) / (aw / 100)


def kelly_daily(r1):
    """growth-optimal X on the daily 1× series (same-day fills summed — clustering-aware)."""
    grid = np.arange(0.05, 20.0, 0.01)
    best, bx = -np.inf, np.nan
    for xx in grid:
        v = 1 + xx * r1
        if (v <= 0).any():
            break
        gl = np.log(v).sum()
        if gl > best:
            best, bx = gl, xx
    return bx


# ------------------------------------------------------------------ sections
def cluster_tables(g, name, size=X):
    s = g[g.stop].copy()
    s["w"] = s.x // HOUR
    cnt = s.groupby("w").size()
    P(f"\n**{name} — stops per UTC-hour window** ({len(s)} stops in {len(cnt)} windows; {len(g)} kept fills)\n")
    P("| stops in the window | windows | stops | share of stops | stop $ at today's size (% of account) |")
    P("|---|---|---|---|---|")
    cost = s.groupby("w").net.sum() * size
    for k in sorted(cnt.unique()):
        ws = cnt[cnt == k].index
        P(f"| {k} | {len(ws)} | {k * len(ws)} | {k * len(ws) / len(s) * 100:.0f} % | {cost[ws].sum():+.1f} % |")
    worst = cost.sort_values().head(5)
    P(f"\nWorst 5 windows at today's size (X = {size:.3f}): " + " · ".join(
        f"{pd.Timestamp(w * HOUR, unit='ms'):%Y-%m-%d %H}h {cnt[w]} stops {v:+.1f} %" for w, v in worst.items()))
    # share of the net loss in windows with >= 3 stops: all fills exited in those hours vs every losing fill
    gw = g.assign(w=g.x // HOUR)
    big = cnt[cnt >= 3].index
    loss_all = gw.net[gw.net < 0].sum()
    loss_big = gw.net[(gw.net < 0) & gw.w.isin(big)].sum()
    P(f"\nLosses in windows with ≥ 3 stops: {len(big)} windows, {loss_big:+.1f} % of {loss_all:+.1f} % gross 1× loss "
      f"(= {loss_big / loss_all * 100 if loss_all else 0:.0f} %); at today's size {loss_big * size:+.1f} % of the account. "
      f"Windows with ≥ 2 stops carry {gw.net[(gw.net < 0) & gw.w.isin(cnt[cnt >= 2].index)].sum() / loss_all * 100 if loss_all else 0:.0f} % of the gross loss.")
    # same-DAY view (operator's 'bad days')
    sd = s.groupby(pd.to_datetime(s.x, unit="ms").dt.date).size()
    P(f"Same-UTC-day stops: max {sd.max()} · days with ≥ 3 stops {int((sd >= 3).sum())} of {len(sd)} stop-days; "
      f"entry hours with ≥ 3 entries: {int((g.groupby(g.te // HOUR).size() >= 3).sum())}.")
    return cnt


def rule_rows(g, d0, d1, k, label, per_half):
    keep = rate_limit(g, k)
    a = g[keep]
    sk = g[~keep]
    sk_w = sk.te // HOUR
    P(f"\n**{label} — at most {k} new entries per rolling 60 min:** skips {len(sk)} of {len(g)} fills "
      f"({sk.stop.sum()} stops · {(sk.net > 0).sum()} winners) in {sk_w.nunique()} entry-hour windows; skipped Σ {sk.net.sum():+.1f} % at 1× "
      f"(avg {sk.net.mean() if len(sk) else 0:+.2f} %, WR {(sk.net > 0).mean() * 100 if len(sk) else 0:.0f} %)\n")
    P("| period | fills before → after | DCR %/day before → after | max DD % | worst day % | pass (DD ↑ ∧ worst ↑ ∧ DCR ≥) |")
    P("|---|---|---|---|---|---|")
    passes, n = 0, 0
    rows = [("all", d0, d1, g, a)]
    if per_half:
        for h in sorted(g.hl.unique()):
            y, half = int(h[:4]), h[-1]
            h0 = pd.Timestamp(f"{y}-01-01") if half == "1" else pd.Timestamp(f"{y}-07-01")
            h1 = pd.Timestamp(f"{y}-06-30") if half == "1" else pd.Timestamp(f"{y}-12-31")
            h0, h1 = max(h0, pd.Timestamp(d0)), min(h1, pd.Timestamp(d1))
            rows.append((h, h0, h1, g[g.hl == h], a[a.hl == h]))
    for name, p0, p1, gb, ga in rows:
        b = stats(daily(gb, p0, p1, X)); c = stats(daily(ga, p0, p1, X))
        ok = (c[1] > b[1] + 1e-9) and (c[2] > b[2] + 1e-9) and (c[0] >= b[0] - 1e-9)
        if name != "all" or not per_half:
            n += 1; passes += ok
        P(f"| {name} | {len(gb)} → {len(ga)} | {b[0]:+.3f} → {c[0]:+.3f} | {b[1]:.1f} → {c[1]:.1f} | {b[2]:.1f} → {c[2]:.1f} | {'✅' if ok else '❌'} |")
    if per_half:
        P(f"\nHalf-years passing: **{passes} / {n}** (bar ≥ 4 / 6) → {'PASS' if passes >= 4 else 'FAIL'}")
    return passes, n


def kelly_table(rows):
    P("\n| cohort | N | WR obs | WR floor (1-sided 95 % Wilson) | breakeven WR | avg win % | avg loss % | avg % | Kelly X at obs | Kelly X at floor | ½-Kelly at floor | today X | today ÷ ½-Kelly-floor | per-stop cost today (% acct) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, g in rows:
        n = len(g); w = int((g.net > 0).sum()); p = w / n; fl = wilson_lo(w, n)
        aw = g.net[g.net > 0].mean(); al = -g.net[g.net <= 0].mean(); be = al / (aw + al)
        ko, kf = kelly_bin(p, aw, al), kelly_bin(fl, aw, al)
        stopc = -g.net[g.stop].mean() * X
        P(f"| {name} | {n} | {p * 100:.1f} % | {fl * 100:.1f} % | {be * 100:.1f} % | {aw:+.2f} | {-al:+.2f} | {g.net.mean():+.2f} | "
          f"{ko:.2f} | {kf:.2f} | {kf / 2:.2f} | {X:.3f} | {(f'{X / (kf / 2):.2f}×') if kf > 0 else 'floor Kelly ≤ 0'} | {stopc:.1f} % |")


def kelly_daily_rows(rows):
    P("\n| cohort | calendar days | growth-optimal X on the DAILY 1× series (clustering-aware) | ½ of it | max same-hour stops × today's per-stop cost |")
    P("|---|---|---|---|---|")
    for name, g, d0, d1, cnt in rows:
        r1 = daily(g, d0, d1, 1.0).values
        kd = kelly_daily(r1)
        stopc = -g.net[g.stop].mean() * X
        P(f"| {name} | {len(r1)} | {kd:.2f} | {kd / 2:.2f} | {cnt.max()} × {stopc:.1f} = {cnt.max() * stopc:.1f} % |")


def size_grid(name, g, d0, d1):
    P(f"\n**{name}** — one size for every fill, every calendar day {pd.Timestamp(d0):%Y-%m-%d} → {pd.Timestamp(d1):%Y-%m-%d}\n")
    P("| size | X | DCR %/day | max DD % | worst day % | worst hour-window % |")
    P("|---|---|---|---|---|---|")
    s = g[g.stop]
    wh = s.groupby(s.x // HOUR).net.sum().min()
    for m in (0.25, 0.5, 0.75, 1.0):
        d, dd, wd = stats(daily(g, d0, d1, X * m))
        P(f"| {m:.2f} × today | {X * m:.3f} | {d:+.3f} | {dd:.1f} | {wd:.1f} | {wh * X * m:.1f} |")


def main():
    bt, ba = load_bt(), load_batch()
    bd0, bd1 = pd.to_datetime(bt.te.min(), unit="ms"), pd.to_datetime(bt.x.max(), unit="ms")
    ad0, ad1 = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-12-14")
    wk = ba[ba.te >= np.datetime64("2026-12-08", "ms").astype(np.int64)]

    P("# THEORY6 ⑥ — EXH same-window stop clustering + entry-rate limit + size by edge (2026-12-14)\n")
    P("Pre-registered: reports/THEORY6_DIST_FB_EXH_2026-12-14_PREREG.md §2 ⑥ (frozen, nothing re-fit). Research only — no bot change. "
      "Script: scripts/THEORY6_EXH_SIZE_2026-12-14.py.\n")
    P("Cohorts: **batch B30** = EXHAUSTION_SHORT fills 11-18 → 12-14 kept on today's stack (B30_TODAY_STACK flags; 13 B29-filter fills out), "
      "REAL booked P&L and real close time — IN-SAMPLE (the give-back observation came from B30). **Backtest** = 1,672 EXH kept on today's stack, "
      "today's exit (TP min(20×ATR, 7) / SL min(1.5×ATR, 6) / 24 h), 2024-06 → 2026-11. One size X = 0.5 × 0.24375 × 5 = 0.609 per fill, "
      "DCR over every UTC calendar day by exit day; max DD on the daily equity path; worst day = worst daily return.\n")
    P("Caveat (batch): only TAKEN fills exist — a signal the bot never took (slots, guards) is invisible, so the rule's batch read can only "
      "remove fills, never show replacements; it is a lower-bound read. In the backtest every kept fill is a signal, but the backtest has no "
      "shared-book limit either.\n")

    P("## 1 · Batch B30 (real fills, in-sample)\n")
    P(f"{len(ba)} fills · WR {(ba.net > 0).mean() * 100:.0f} % · Σ {ba.net.sum():+.1f} % at 1× · {ba.stop.sum()} stops. "
      f"Last week 12-08 → 12-14: {len(wk)} fills · WR {(wk.net > 0).mean() * 100:.0f} % · Σ {wk.net.sum():+.1f} % · {wk.stop.sum()} stops "
      f"in {(wk[wk.stop].x // HOUR).nunique()} hour windows.")
    cb = cluster_tables(ba, "Batch B30")
    rule_rows(ba, ad0, ad1, 2, "Batch B30", False)
    rule_rows(ba, ad0, ad1, 3, "Batch B30 (sensitivity)", False)

    P("\n## 2 · Backtest (1,672 kept, today's exit)\n")
    ct = cluster_tables(bt, "Backtest")
    p2, n2 = rule_rows(bt, bd0, bd1, 2, "Backtest", True)
    p3, n3 = rule_rows(bt, bd0, bd1, 3, "Backtest (sensitivity)", True)

    P("\n## 3 · Size by edge (DL 547 — information, no pass bar)\n")
    P("Kelly X = exposure (notional ÷ account) maximising log growth for a binary bet of +avg win / −avg loss per fill: "
      "X* = p ÷ avg loss − (1 − p) ÷ avg win (as fractions). Floor = one-sided 95 % Wilson lower bound of WR. Breakeven WR = |avg loss| ÷ (avg win + |avg loss|). "
      "Per-fill Kelly assumes independent bets — EXH stops cluster, so the daily-series Kelly (same-day fills summed) is shown beside it.")
    kelly_table([("backtest", bt), ("batch B30", ba), ("batch last week 12-08 → 12-14", wk)])
    kelly_daily_rows([("backtest", bt, bd0, bd1, ct), ("batch B30", ba, ad0, ad1, cb)])
    P("\n### Size grid (DCR / max DD / worst day)")
    size_grid("Backtest", bt, bd0, bd1)
    size_grid("Batch B30 (real, in-sample)", ba, ad0, ad1)
    P("\n### Where the bad days come from (information — NOT a tested window; a day-window rule would be a new pre-registration)\n")
    P("| cohort | worst 5 days at today's size | stops that day | distinct stop hours | fills that day |")
    P("|---|---|---|---|---|")
    for name, g in (("backtest", bt), ("batch B30", ba)):
        dd_ = pd.to_datetime(g.x, unit="ms").dt.date
        r = (g.net * X).groupby(dd_).sum().sort_values().head(5)
        for d_, v in r.items():
            s = g[(dd_ == d_) & g.stop]
            P(f"| {name} | {d_} {v:+.1f} % | {len(s)} | {(s.x // HOUR).nunique()} | {int((dd_ == d_).sum())} |")

    kfb = kelly_bin(wilson_lo(int((bt.net > 0).sum()), len(bt)), bt.net[bt.net > 0].mean(), -bt.net[bt.net <= 0].mean())
    P("\n## 4 · Verdict\n")
    P(f"- **Entry-rate limit 2 / 60 min: FAIL** — backtest half-years passing {p2} / {n2} (bar ≥ 4 / 6); sensitivity 3 / 60 min {p3} / {n3}. "
      "The rule barely binds (backtest skips 12 of 1,672 fills; batch skips 1 of 53, a TP winner) and leaves every max DD and worst day unchanged. "
      "Same-HOUR stop clustering is rare: 91 % of backtest stops are alone in their hour, max 3; batch max 2. The theory's mechanism (one bounce stops "
      "several shorts in the same hour) is not where EXH's bad days come from — they are spread over several hours of one day (table above).")
    P(f"- **Size by edge (information):** backtest WR 51.8 % · floor 49.8 % vs breakeven 41.9 % → per-fill ½-Kelly at floor X = {kfb / 2:.2f}; "
      f"daily-series (clustering-aware) ½-Kelly ≈ 1.13; today X = 0.609 sits below both. At the 53-fill batch the floor (43.5 %) is BELOW its "
      "breakeven (47.3 %) → Kelly at floor ≤ 0 (the batch alone does not prove an edge at 95 %); last week 12 fills 42 % WR, Σ −11.2 %. "
      "Per-stop cost today ≈ 3.0 % (backtest avg stop) – 3.7 % (last week) of the account.")
    P("- **Size grid:** DCR, max DD and worst day scale ~linearly with size (no compounding cliff yet): today = +1.18 %/day, max DD −42 %, worst day −23 % "
      "on the backtest; ½ today = +0.63 %/day, −23 %, −12 %. The trade-off is pure risk appetite — no size choice is decided here (operator).")
    P("- Research only, no bot change. Batch numbers are in-sample (B30 motivated ⑥).")
    open(OUT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
