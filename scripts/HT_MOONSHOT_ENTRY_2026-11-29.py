#!/usr/bin/env python3
"""HT_MOONSHOT_ENTRY_2026-11-29 — is a +20 % runner (before −4, 48 h) visible at entry? Backtest 260: every numeric entry column (1D terciles / median, both
sides) and every pair of columns (median quadrants), max-|z| null (labels shuffled 1,000×), 2025 vs 2026 sign; real 65 fills: the same on stamps. Research only. argv: htmoon.pkl"""
import sys, os, itertools, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); Z = pd.read_pickle(sys.argv[1]); rng = np.random.default_rng(29); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POST = ("net", "exit_ms", "reason", "res", "funding", "target", "worked", "reach", "recovered", "path_res", "E", "day", "half", "entry_ms", "spike_ms", "pair", "sleeve", "opened", "close", "live", "nomiss")
def screen(F, y, w, lbl, tests2=True):
    """w = walk-forward group (0 / 1)."""
    M, names = [], []
    med = {}
    for c in F.columns:
        v = pd.to_numeric(F[c], errors="coerce"); ok = v.notna()
        if ok.mean() < .8 or v.nunique() < 4: continue
        qs = v.quantile([1 / 3, .5, 2 / 3]); med[c] = (v, qs.iloc[1])
        for q, nm in zip(qs, ("t1", "med", "t2")):
            for s in (">", "<="):
                m = ((v > q) if s == ">" else (v <= q)).values
                if 20 <= m.sum() <= len(y) - 20 or (len(y) < 100 and 8 <= m.sum() <= len(y) - 8): M.append(m); names.append(f"{c} {s} {nm} {q:.4g}")
    n1 = len(M)
    if tests2:
        for a, b in itertools.combinations(med, 2):
            va, vb = med[a][0] > med[a][1], med[b][0] > med[b][1]
            for x, yb in itertools.product((1, 0), (1, 0)):
                m = ((va == x) & (vb == yb)).values
                if m.sum() >= 15: M.append(m); names.append(f"{a}{'>' if x else '<='}med & {b}{'>' if yb else '<='}med")
    M = np.array(M); p = y.mean(); n = M.sum(1); var = p * (1 - p) * n * (1 - n / len(y)); z = lambda yy: (M @ yy - n * yy.mean()) / np.sqrt(var)
    zo = z(y); nul = np.array([z(rng.permutation(y)) for _ in range(1000)]); n1x, n2x = nul[:, :n1].max(1), (nul.max(1)); print(f"\n== {lbl}: {len(y)} rows, {int(y.sum())} moonshots ({p:.0%}), {len(med)} columns, tests {n1} 1D + {len(M) - n1} 2D")
    for tag, idx, nl in (("1D", np.arange(n1), n1x), ("ALL", np.arange(len(M)), n2x)):
        o = idx[np.argsort(-zo[idx])][:6]
        for i in o: m = M[i]; print(f"  {tag} {names[i]:75s} N {n[i]} rate {y[m].mean():.0%} vs {y[~m].mean():.0%} z {zo[i]:.2f} family p {np.mean(nl >= zo[i]):.2f} | g0 {y[m & (w == 0)].mean():.0%} vs {y[~m & (w == 0)].mean():.0%} · g1 {y[m & (w == 1)].mean():.0%} vs {y[~m & (w == 1)].mean():.0%}")
b = pd.read_csv(os.path.join(R, "reports", "BASELINE_TRADES_WILLY_HT_2026-11-18.csv"), low_memory=False); b = b[b.sleeve == "FRENZY_WILLY_HT"].copy()
q = Z[Z.src == "BT"].copy(); q["entry_ms"] = q.te.astype("int64"); J = q.merge(b.drop_duplicates(["pair", "entry_ms"]), on=["pair", "entry_ms"], how="left", suffixes=("", "_b")); print("joined", J.vol_mult.notna().mean() if "vol_mult" in J else None, len(J))
a = pd.read_csv(os.path.join(R, "reports", "HT_BLOCKERS_AUDIT_2026-11-27.csv"), usecols=["pair", "te", "pre_vol", "cloc", "dip"]).drop_duplicates(["pair", "te"]); J = J.merge(a, on=["pair", "te"], how="left", suffixes=("", "_a"))
feats = [c for c in list(b.columns) + ["pre_vol", "cloc", "dip"] if c in J and c not in POST and not c.startswith("funding.1")]; w = (J.te >= pd.Timestamp("2026-01-01").value // 10**6).astype(int).values
for k in (20, 10): screen(J[feats], (J.MFE >= k).astype(float).values, w, f"BACKTEST label ≥ +{k}")
tp = np.array([x[2] == "TP" for x in J.TODAY]); screen(J[feats][tp], (J.MFE[tp] >= 20).astype(float).values, w[tp], "BACKTEST, only fills that hit the TP, label ≥ +20", True)
# real fills
import glob
o = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(os.path.join(R, "exports_archive", "scalpars_orders_*.csv")))]); o = o[(o.entry_strategy == "FRENZY_WILLY_HT") & (o.status == "CLOSED")]; o["te"] = pd.to_datetime(o.opened_at, format="mixed").astype("datetime64[ns]").astype("int64") // 10**6 // 60000 * 60000; o = o.drop_duplicates(["pair", "te"], keep="last")
r = Z[Z.src != "BT"].merge(o, on=["pair", "te"], how="left"); fr = [c for c in r.columns if c.startswith("entry_") and c not in ("entry_price", "entry_order_type")]
screen(r[fr], (r.MFE >= 20).astype(float).values, (r.te >= pd.Timestamp("2026-11-11").value // 10**6).astype(int).values, "REAL 65 fills, label ≥ +20")
e = r[(r.pair == "EVAAUSDT") & (r.opened_at.astype(str) >= "2026-11-29")]
print("\nEVAA 11-29 percentile inside real 65:"); 
for c in ["entry_vol_mcap_ratio", "entry_mcap_usd", "entry_frenzy_vol_mult", "entry_frenzy_vs_vwap_pct", "entry_frenzy_willy_dip_pct", "entry_frenzy_pre_vol15_vs60", "entry_frenzy_cloc15", "entry_atr_pct", "entry_adx", "entry_rsi", "entry_funding_rate", "entry_bear_pct", "entry_frenzy_hours", "entry_pair_24h_volume_usd"]:
    if c in r and len(e): v = pd.to_numeric(r[c], errors="coerce"); print("  ", c, e[c].iloc[0], f"{(v <= float(e[c].iloc[0])).mean():.0%}" if pd.notna(e[c].iloc[0]) else "")
# per-coin repeat: is the runner in the coin?
t = Z[Z.kept]; g = t.assign(m=t.MFE >= 20).groupby("pair").m.agg(["size", "sum"]); print("coins with ≥ 2 moonshots:", g[g["sum"] >= 2].sort_values("sum", ascending=False).head(12).T.to_dict()); print("MFE by hours-since… n/a")
