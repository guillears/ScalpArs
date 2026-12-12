#!/usr/bin/env python3
"""DIST low-RSI 2D (operator 12-12: "there is no 2D? … so there must be a 2D"). Research only, DECISION_LOG 738.
Question: inside DIST fills with 5m RSI ≤ 60.3 (batch 9 · 0 % · −5.47; history 527 · 48 % · +1.61), is there a SECOND variable V whose zone
① loses in HISTORY (today's stack, 1,493 kept) and ② holds this batch's low-RSI losers? Pre-registered before reading:
  V = every numeric column of the DIST backtest table with ≥ 90 % coverage in history AND on the batch fills; zones = V ≤ / > the HISTORY
  median and lowest / highest HISTORY tercile. A cell = low-RSI ∧ V-zone. PASS iff history cell N ≥ 30 ∧ avg < 0 ∧ avg < 0 in ≥ 2 / 3 of the
  half-years holding ≥ 5 of its fills ∧ the batch low-RSI fills inside it ≥ 6 of 9 with avg < 0 ∧ the batch low-RSI fills OUTSIDE it do
  not also all lose (the cell must SEPARATE). Luck: history outcomes shuffled within half-year, 200 draws → expected passing cells.
Batch variables = the backtest's own row for each live fill on the same 15m close (reports/B29_DIST_PARITY_2026-12-11_data/new_rows.csv +
selected_rows.csv; parity: 12 / 12 same exits, RSI to 0.1) — 12-12 DYM has no backtest row (after the parity run) → listed, not scored.
Usage: venv/bin/python -I scripts/DIST_LOWRSI_2D_2026-12-12.py"""
import os
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(738)
CUT = 60.3
SKIP = {"entry_ms", "net_LIVE", "net20_LIVE", "net_T5A", "net20_T5A", "orig_idx", "rk", "day", "ep", "ep_on_ms", "spike_ms", "p_fav", "p_adv",
        "reach", "best_close", "rec", "usd_per_10k", "keep_strength"}   # outcome / id / post-entry columns


def main():
    T = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False)
    k = pd.read_csv(os.path.join(R, "reports", "TP4_EXH_DIST_2026-12-12_data", "dist_backtest.csv"))[["pair", "entry_ms"]]
    H = k.merge(T, on=["pair", "entry_ms"]); H["d"] = pd.to_datetime(H.entry_ms, unit="ms")
    H["hl"] = H.d.dt.year.astype(str) + "-H" + np.where(H.d.dt.month <= 6, "1", "2")
    Lh = H[H.rsi5 <= CUT].reset_index(drop=True)
    N = pd.read_csv(os.path.join(R, "reports", "B29_DIST_PARITY_2026-12-11_data", "new_rows.csv"), low_memory=False)
    c = pd.read_csv(os.path.join(R, "reports", "EXH_DIST_WL_1212_2026-12-12_data", "cohort.csv")); b = c[c.sleeve == "DIST"].copy()
    b["entry_ms"] = (pd.to_datetime(b.opened_at).dt.floor("15min") - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)
    b = b.merge(N, on=["pair", "entry_ms"], how="left", suffixes=("", "_bt"))
    Lb = b[b.entry_rsi <= CUT].reset_index(drop=True)
    print(f"history low-RSI {len(Lh)} · {(Lh.net_LIVE > 0).mean() * 100:.0f} % · {Lh.net_LIVE.mean():+.2f} | batch low-RSI {len(Lb)} "
          f"(with a backtest row {Lb.rsi5.notna().sum()}): {', '.join(Lb.pair)}")
    leak = ("T3A_", "T3F_", "T5A_", "T5F_", "T10A_", "T10F_", "LIVE_", "in_", "net")   # exit-variant RESULTS / flags = outcomes, never inputs
    cols = [x for x in T.columns if x not in SKIP and not x.startswith(leak) and x in N.columns and pd.api.types.is_numeric_dtype(H[x])
            and H[x].notna().mean() >= .9 and pd.to_numeric(Lb[x], errors="coerce").notna().sum() >= 8 and H[x].nunique() > 2]
    zones = []
    for v in cols:
        q = H[v].quantile([1 / 3, .5, 2 / 3])
        for nm, f in ((f"≤ med {q[.5]:.4g}", lambda s, q=q: s <= q[.5]), (f"> med {q[.5]:.4g}", lambda s, q=q: s > q[.5]),
                      (f"≤ ter {q[1/3]:.4g}", lambda s, q=q: s <= q[1 / 3]), (f"> ter {q[2/3]:.4g}", lambda s, q=q: s > q[2 / 3])):
            zones.append((v, nm, f(Lh[v]).fillna(False).values, f(pd.to_numeric(Lb[v], errors="coerce")).fillna(False).values))

    def passes(y, hl):
        out = []
        for v, nm, zh, zb in zones:
            if zh.sum() < 30 or y[zh].mean() >= 0:
                continue
            g = pd.DataFrame(dict(y=y[zh], hl=hl[zh])).groupby("hl").y.agg(["size", "mean"]); g = g[g["size"] >= 5]
            if not len(g) or (g["mean"] < 0).mean() < 2 / 3:
                continue
            out.append((v, nm, zh, zb))
        return out
    y, hl = Lh.net_LIVE.values, Lh.hl.values
    P = passes(y, hl)
    rows = []
    for v, nm, zh, zb in P:
        inb, outb = Lb[zb], Lb[~zb]
        sep = len(inb) >= 6 and inb.pnl_percentage.mean() < 0 and not (len(outb) and (outb.pnl_percentage <= 0).all())
        rows.append(dict(var=v, zone=nm, hist_n=int(zh.sum()), hist_wr=(y[zh] > 0).mean() * 100, hist_avg=y[zh].mean(), hist_rest=y[~zh].mean(),
                         batch_in=f"{len(inb)} · {(inb.pnl_percentage > 0).mean() * 100:.0f}% · {inb.pnl_percentage.mean():+.2f}" if len(inb) else "0",
                         batch_out=f"{len(outb)} · {(outb.pnl_percentage > 0).mean() * 100:.0f}% · {outb.pnl_percentage.mean():+.2f}" if len(outb) else "0",
                         separates=sep))
    O = pd.DataFrame(rows).sort_values("hist_avg") if rows else pd.DataFrame()
    nul = []
    for _ in range(200):
        ys = y.copy()
        for h in np.unique(hl):
            m = hl == h; ys[m] = rng.permutation(ys[m])
        nul.append(len(passes(ys, hl)))
    print(f"variables tested {len(cols)} · cells {len(zones)} · history-losing cells (N ≥ 30, avg < 0, ≥ 2/3 halves) {len(P)} · "
          f"luck expects {np.mean(nul):.1f} (95th pct {np.percentile(nul, 95):.0f}) · cells that also hold and separate the batch losers "
          f"{int(O.separates.sum()) if len(O) else 0}")
    if len(O):
        pd.set_option("display.width", 250); print(O.round(2).to_string(index=False))
        O.to_csv(os.path.join(R, "reports", "DIST_LOWRSI_2D_2026-12-12.csv"), index=False)


if __name__ == "__main__":
    main()
