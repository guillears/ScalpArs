#!/usr/bin/env python3
"""FLATBASE: exit on a market shift during the trade (and duration) — reports/FLATBASE_MARKET_SHIFT_2026-11-29_PREREG.md. Research only.
Usage: FS_SCRATCH=… venv/bin/python scripts/FLATBASE_MARKET_SHIFT_2026-11-29.py <orders.csv>"""
import importlib.util, os, pickle, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); HERE = os.path.dirname(os.path.abspath(__file__)); SC = os.environ["FS_SCRATCH"]; HR = 3_600_000; BAR = 300_000; DAY = 24 * HR
sp = importlib.util.spec_from_file_location("np27", os.path.join(HERE, "FLATBASE_NOPROGRESS_STOP_2026-11-27.py")); NP = importlib.util.module_from_spec(sp); sp.loader.exec_module(NP)
ET, C0 = NP.ET, NP.C; HOL = NP.HOL; rng = np.random.default_rng(1129)
cf = os.path.join(SC, "fb_eps.pkl")
if os.path.exists(cf): eps, Fu = pickle.load(open(cf, "rb"))
else:
    Fu = C0.funding_table(); eps = NP.episodes(); pickle.dump((eps, Fu), open(cf, "wb"))
C, Q = pd.read_pickle(os.path.join(SC, "panel1h.pkl")); L = pd.read_pickle(os.path.join(SC, "mk1h.pkl")); L.index = L.index.astype("datetime64[ms]").astype("int64")
R100 = Q.rolling(24).sum().drop(columns="BTCUSDT").rank(axis=1, ascending=False)
def mkt(te, shift=0):
    """hour marks h (epoch ms) after entry → alt median, share up, BTC, all since entry (%). shift = whole days (null)."""
    h0 = (te // HR) * HR - HR + shift
    P = C if h0 + 74 * HR <= C.index[-1] and h0 in C.index else (L if h0 in L.index else None)
    if P is None: return None
    if P is C: cols = list(R100.columns[(R100.loc[h0] <= 100).values])
    else: cols = [c for c in L if c != "BTCUSDT"]
    if len(cols) < 50: return None
    i0 = P.index.get_loc(h0); Z = P.iloc[i0:i0 + 74]
    r = (Z[cols].values / Z[cols].values[0] - 1) * 100; b = (Z["BTCUSDT"].values / Z["BTCUSDT"].values[0] - 1) * 100
    return np.nanmedian(r, axis=1), (r > 0).mean(axis=1) * 100, b
def rule_ok(kind, x, m, k):
    med, up, btc = m
    if k >= len(med): return False
    return med[k] >= x if kind == "ALT" else btc[k] >= x if kind == "BTC" else (up[k] >= x and med[k] >= 1)
RULES = [(a, x, g) for g in (False, True) for a, xs in (("ALT", (1, 2, 3, 4)), ("BTC", (1, 2, 3)), ("UP", (70, 80))) for x in xs]
def one(e, kind=None, x=None, gate=False, m=None):
    t, o, h, l_, c = e["arrs"]; j0, E, sx = e["j0"], e["E"], e["sx"]
    g, fx, why, jx = NP.walk(t, o, h, l_, c, j0, E, sx)
    if kind is not None and m is not None:
        for j in range(j0, jx + 1):
            ct = int(t[j]) + BAR
            if ct % HR: continue
            k = (ct - ((e["te"] // HR) * HR)) // HR
            if k < 1: continue
            if gate and (ct - e["te"] < 6 * HR or c[j] <= E): continue
            if j < jx and rule_ok(kind, x, m, k):
                X_ = c[j] * (1 + max(sx, ET.STOP_SLIP_MIN) / 100); g, fx, why, jx = (1 - X_ / E) * 100, ET.TAKER, "SHIFT", j; break
    tx = int(t[jx]) + BAR; fu, _ = C0.fund(Fu, e["pair"], e["te"] + 10_000, tx)
    return dict(net=g - ET.TAKER - fx + fu, why=why, tx=tx, hold=(tx - e["te"]) / HR)
M = [mkt(e["te"]) for e in eps]; ok = [m is not None for m in M]
base = pd.DataFrame([one(e) for e in eps]); base["src"], base["te"], base["pair"] = [e["src"] for e in eps], [e["te"] for e in eps], [e["pair"] for e in eps]; base["ok"] = ok; base["day"] = base.te // DAY
print("fills", base.src.value_counts().to_dict(), "| market scored", base[base.ok].src.value_counts().to_dict())
base["half"] = [f"{x.year}H{1 if x.month < 7 else 2}" for x in pd.to_datetime(base.te, unit="ms")]
bt = (base.src == "BT") & base.ok; s = lambda z: f"{len(z)} · {(z > 0).mean():.0%} · {z.mean():+.2f}" if len(z) else "0"
print("\n## duration (today's exit, backtest): hold h", {w: base[bt & (base.why == w)].hold.describe()[["25%", "50%", "75%"]].round(1).to_dict() for w in ("TP", "STOP")})
for a, b_ in ((0, 2), (2, 6), (6, 12), (12, 24), (24, 72.1)):
    alive = base[bt & (base.hold > a)]; print(f"  still open after {a} h: {s(alive.net)} | closing in {a}–{b_} h: {s(base[bt & (base.hold > a) & (base.hold <= b_)].net)}")
def at_exit(i, j): k = int(min(max(base.hold[i], 0), 73)); return M[i][j][k] if M[i] is not None else np.nan
base["mx_alt"] = [np.nanmax(M[i][0][:max(2, int(base.hold[i]) + 1)]) if M[i] is not None else np.nan for i in range(len(base))]
base["alt_end"] = [at_exit(i, 0) for i in range(len(base))]
print("\n## market during the trade (alt median since entry): W vs L", {src: {("W" if w else "L"): (len(g), round(g.alt_end.median(), 2), round(g.mx_alt.median(), 2)) for w, g in z.groupby(z.net > 0)} for src, z in base[base.ok].groupby("src")})
def run(shift_m):
    return {r: np.array([one(e, r[0], r[1], r[2], shift_m[i])["net"] if shift_m[i] is not None else base.net[i] for i, e in enumerate(eps)]) for r in RULES}
R = run(M); dayv = base.day.values
def boot(dl, day, n=3000):
    g = pd.Series(dl).groupby(day).sum().values; c_ = pd.Series(dl).groupby(day).size().values; ix = rng.integers(0, len(g), (n, len(g))); return float((g[ix].sum(1) / c_[ix].sum(1) > 0).mean())
print("\n## rules: Δ avg vs today | P(Δ>0) | HOLDOUT Δ | fired | master Δ | batch Δ")
obs = []
for r in RULES:
    d = R[r] - base.net.values; f = d != 0; obs.append(d[bt].mean())
    print(f"  {r[0]} >= {r[1]}{' gated (age>=6h, losing)' if r[2] else ''}: Δ {d[bt].mean():+.3f} P {boot(d[bt], dayv[bt]):.2f} | HOLDOUT {d[bt & (base.te >= HOL)].mean():+.3f} | fired {int(f[bt].sum())} (today avg {base.net[bt & f].mean():+.2f} → {R[r][bt & f].mean():+.2f}) | halves {sum(d[bt & (base.half == h)].mean() > 0 for h in base.half[bt].unique())}/{base.half[bt].nunique()} | master {d[base.src == 'MASTER'].mean():+.2f} (N {int((base.src == 'MASTER').sum())}, fired {int(f[base.src == 'MASTER'].sum())}) | batch {d[base.src == 'BATCH'].mean():+.2f} (fired {int(f[base.src == 'BATCH'].sum())} of {int((base.src == 'BATCH').sum())})")
nul = []
for _ in range(60):
    sh = [int(rng.choice([-1, 1]) * rng.integers(20, 200)) * DAY for _ in eps]; mm = [mkt(e["te"], sh[i]) if base.src[i] == "BT" else None for i, e in enumerate(eps)]
    nul.append(max((v[bt] - base.net.values[bt]).mean() for v in run(mm).values()))
print("\nbest Δ", round(max(obs), 3), "family null (60 whole-day shifts per fill): q95", round(float(np.quantile(nul, .95)), 3), "p", round((1 + sum(x >= max(obs) for x in nul)) / 61, 3))
