"""stage 'read' of FAILED_SPIKE_AUDIT_2026-11-29 (see there + the pre-registration). Prints every table; the .md is written from them."""
import os, sys, itertools, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SCR = os.environ.get("FS_SCRATCH", "/tmp")
F = pd.read_pickle(os.path.join(SCR, "fs_feat.pkl")); rng = np.random.default_rng(20261129)
F["month"] = F.day.str[:7]; F = F[F.net.notna()].copy()
F["NH"] = np.where(F.blk == "D", F.NH0, F.dip < 1.4); F["BU"] = np.where(F.blk == "D", F.BU0, F.burst == "zone")
F["NH"] = F.NH.astype(bool); F["BU"] = F.BU.astype(bool)
PX = ["vs", "red_body", "cloc5", "atr5", "off_hi6", "ret15", "ret30", "ret60", "ret240", "vol_last", "vol_fade", "tb_red", "tb60", "rsi5", "vs_60", "vs_240", "vs_6h",
      "depth_atr", "red_atr", "age", "vs_run", "runup", "peak_gain", "above_share", "pre_vol", "cloc", "dip", "hour"]
MK = ["btc60", "btc240", "btc24h", "btc_d"]
s = lambda g: f"{len(g)} · {(g.net > 0).mean():.0%} · {g.net.mean():+.2f} · worked {g.worked.astype(float).mean():.0%} · reach {g.reach.median():+.1f}" if len(g) else "0"


def opc(d):
    last, keep = {}, []
    for i, p, te, xt in zip(d.index, d.pair, d.te, d.xt):
        if not (p in last and te < last[p]): last[p] = xt; keep.append(i)
    return d.loc[keep]


def dboot(x, day, n=2000):
    u = np.unique(day); ix = {k: np.nonzero(day == k)[0] for k in u}
    m = np.array([x[np.concatenate([ix[k] for k in rng.choice(u, len(u))])].mean() for _ in range(n)]); return float((m < 0).mean()), np.percentile(m, [2.5, 97.5])


def tt(a, b):
    if len(a) < 10 or len(b) < 10: return 0.0
    v = a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b); return float((a.mean() - b.mean()) / np.sqrt(v)) if v > 0 else 0.0


def masks(d, cols, two=True):
    """1D median + 2D median quadrants (training cuts returned as functions of the frame)."""
    ms = {}
    hi = {}
    for c in cols:
        x = pd.to_numeric(d[c], errors="coerce")
        if x.notna().sum() < 20 or x.nunique() < 3: continue
        cut = float(x.median()); hi[c] = cut; ms[(c, cut)] = (x > cut).values & x.notna().values
    if two:
        for a, b in itertools.combinations(list(hi), 2):
            xa, xb = pd.to_numeric(d[a], errors="coerce").values, pd.to_numeric(d[b], errors="coerce").values
            for sa in (1, -1):
                for sb in (1, -1):
                    m = ((xa - hi[a]) * sa > 0) & ((xb - hi[b]) * sb > 0); ms[(a, hi[a], sa, b, hi[b], sb)] = m
    return ms


def screen(d, cols, y, label, two=True, n_perm=1000, strat=True):
    yv = d[y].astype(float).values; ok = {k: m for k, m in masks(d, cols, two).items() if m.sum() >= 10 and (~m).sum() >= 10}
    if not ok: print(f"{label} [{y}] no test has 10 a side (N {len(d)})"); return None
    M = np.array(list(ok.values())); K = list(ok); n1 = M.sum(1); n0 = len(yv) - n1
    def stat(v):
        s1 = M @ v; s2 = M @ (v * v); t1, t2 = v.sum(), (v * v).sum(); m1, m0 = s1 / n1, (t1 - s1) / n0
        v = np.maximum((s2 - n1 * m1 ** 2) + (t2 - s2 - n0 * m0 ** 2), 1e-9) / (n1 + n0 - 2); return (m1 - m0) / np.sqrt(v * (1 / n1 + 1 / n0))   # pooled variance: a one-sided constant cell can not blow up the max null
    t = stat(yv); mon = d.month.values; idx = [np.nonzero(mon == k)[0] for k in np.unique(mon)] if strat else [np.arange(len(yv))]
    mx = []
    for _ in range(n_perm):
        z = yv.copy()
        for ix in idx: z[ix] = z[rng.permutation(ix)]
        mx.append(np.abs(stat(z)).max())
    mx = np.array(mx); o = np.argsort(-np.abs(t))
    print(f"{label} [{y}] N {len(d)} · {len(K)} tests · null 95th max |t| {np.percentile(mx, 95):.2f} · best |t| {abs(t[o[0]]):.2f} family p {(mx >= abs(t[o[0]])).mean():.3f}")
    res = []
    for i in o[:5]: res.append((K[i], t[i], int(n1[i]), yv[M[i]].mean(), yv[~M[i]].mean())); print("    ", K[i] if len(K[i]) == 2 else (K[i][0], '>' if K[i][2] > 0 else '<', round(K[i][1], 3), K[i][3], '>' if K[i][5] > 0 else '<', round(K[i][4], 3)), f"t {t[i]:+.2f} n {n1[i]} / {n0[i]} in {res[-1][3]:+.2f} out {res[-1][4]:+.2f}")
    return res, (mx >= abs(t[o[0]])).mean()


def apply(d, k):
    if len(k) == 2: x = pd.to_numeric(d[k[0]], errors="coerce"); return (x > k[1]).values & x.notna().values
    a, ca, sa, b, cb, sb = k; return ((pd.to_numeric(d[a], errors="coerce").values - ca) * sa > 0) & ((pd.to_numeric(d[b], errors="coerce").values - cb) * sb > 0)


A, B, C_, D, X = (F[F.blk == k].sort_values("te") for k in "ABCDX")
print("== coverage", {k: (len(F[F.blk == k]), round(float(F[F.blk == k].anchor_ok.astype(float).mean()), 2)) for k in "ABCDX"})
print("feature coverage A/B/C/D", {c: [round(float(g[c].notna().mean()), 2) for g in (A, B, C_, D)] for c in PX + MK if min(g[c].notna().mean() for g in (A, B, C_, D)) < 0.9})
fl = pd.concat([B, C_]); print("== parity D re-priced vs 11-27 net: |Δ|>0.05:", int(((D.net - D.net0).abs() > .05).sum()), "of", len(D))
tpb = fl[fl.close_reason.isin(["FRENZY_TP", "STOP_LOSS"])]; print("parity fills TP/STOP: same win/loss side as booked", int(((tpb.net > 0) == (tpb.booked > 0)).sum()), "of", len(tpb), "(old exits: differences expected)")
cb = C_; print("C booked vs walked (current exits +5→+6 era)", cb.booked.mean().round(2), cb.net.mean().round(2), "same sign", int(((cb.net > 0) == (cb.booked > 0)).sum()), "/", len(cb))
try:
    pp = pd.read_csv(os.path.join(R, "reports", "HT_BLOCKERS_LIVE_2026-11-27.csv")); pp["t"] = pd.to_datetime(pp.ts).astype("datetime64[ms]").astype("int64")
    q = A.merge(pp[["pair", "t", "pct"]], left_on=["pair", "te"], right_on=["pair", "t"]); q = q[q.pct.notna()]; print("A walked vs pricer", len(q), "same side", int(((q.net > 0) == (q.pct > 0)).sum()), "mean", q.net.mean().round(2), q.pct.mean().round(2))
except Exception as e: print("pricer parity", e)
print("== block tables (N · WR · avg · worked · median reach)")
for nm, g in (("A refused", A), ("A shallow -1..0", A[A.vs > -1]), ("A deep <=-1", A[A.vs <= -1]), ("B all", B), ("B FS-zone (would be refused)", B[B.FS]), ("B FS-kept", B[~B.FS]), ("B stack_keep", B[B.stack_keep == True]),
              ("B today (FS,NH,BU kept)", B[~B.FS & ~B.NH & ~B.BU]), ("C all (current)", C_), ("C FS-zone", C_[C_.FS]), ("C FS-kept", C_[~C_.FS]), ("C today", C_[~C_.FS & ~C_.NH & ~C_.BU]), ("X MMT extra", X)):
    print(f"{nm}: {s(g)} · pairs {g.pair.nunique()} days {g.day.nunique()}")
for e, g in B.groupby("era"): print("  B", e, "zone", s(g[g.FS]), "| kept", s(g[~g.FS]), "| stack_keep", int((g.stack_keep == True).sum()))
D2 = opc(D); print("D all one-per-coin", s(D2)); P = D[~D.NH & ~D.BU]; P = P.sort_values("te")
for nm, g in (("D FS refused", P[P.FS]), ("D FS kept", P[~P.FS])):
    g = opc(g); p, ci = dboot(g.net.values, g.day.values); print(nm, "(NH,BU pass)", s(g), f"P(mean<0) {p:.2f} CI {ci.round(2)} | " + " · ".join(f"{h} {(x.net).mean():+.2f} ({len(x)})" for h, x in g.groupby("half")), "top pair loss share", round(float(g[g.net < 0].groupby("pair").net.sum().min() / g[g.net < 0].net.sum()), 2))
print("A window count (distinct 60 min):", A.te.floordiv(3_600_000).nunique() if hasattr(A.te, "floordiv") else (A.te // 3_600_000).nunique())
a_ = A.net.values; print("A P(mean<0)", dboot(a_, A.day.values), "LOO", ((a_.sum() - a_) / (len(a_) - 1)).min().round(2), ((a_.sum() - a_) / (len(a_) - 1)).max().round(2), "top pair", A[A.net < 0].groupby("pair").net.sum().min().round(1), "of", A[A.net < 0].net.sum().round(1))
print("== T1 dose response on vs (D, NH/BU pass, one-per-coin)")
Q = opc(P)
for iv, g in Q.groupby(pd.cut(Q.vs, [-99, -10, -5, -3, -1, 0, 1, 3, 5, 10, 99], right=True), observed=True): print("  ", iv, s(g))
print("== A dose"); [print("  ", iv, s(g)) for iv, g in A.groupby(pd.cut(A.vs, [-99, -5, -3, -1, 0], right=True), observed=True)]
fl2 = pd.concat([B, C_]); print("== fills dose"); [print("  ", iv, s(g)) for iv, g in fl2.groupby(pd.cut(fl2.vs, [-99, -5, -3, -1, 0, 1, 3, 99], right=True), observed=True)]
print("== T2/T3 stratified gap D (kept − refused, net) within strata; all rows NH/BU pass, one-per-coin")
def strat(Z, cols, nb=3):
    z = Z.dropna(subset=cols).copy(); keys = [pd.qcut(z[c].rank(method="first"), nb, labels=False) for c in cols]; g = z.groupby(keys); num = den = 0
    for _, x in g:
        a, b = x[~x.FS], x[x.FS]
        if len(a) >= 5 and len(b) >= 5: w = len(a) * len(b) / len(x); num += w * (a.net.mean() - b.net.mean()); den += w
    return (num / den if den else np.nan), len(z)
raw = Q[~Q.FS].net.mean() - Q[Q.FS].net.mean(); print("raw gap", round(raw, 2), "N", len(Q))
for cols in (["red_body"], ["red_atr"], ["cloc5"], ["age"], ["off_hi6"], ["ret60"], ["atr5"], ["dip"], ["red_body", "off_hi6"], ["off_hi6", "atr5"], ["age", "red_body"], ["rsi5"], ["vs_240"]):
    z, n = strat(Q, cols)
    nl = []
    for _ in range(300):
        y = Q.copy(); 
        y["FS"] = y.groupby("month").FS.transform(lambda v: rng.permutation(v.values)); nl.append(strat(y, cols)[0])
    print("  within", cols, "gap", round(z, 2), "N", n, "null p", round(float(np.mean(np.array(nl) >= z)), 3))
okd = Q[Q.anchor_ok == True]
for nm, g in (("age<=3 bars", okd[okd.age <= 3]), ("age 4-12", okd[(okd.age > 3) & (okd.age <= 12)]), ("age>12", okd[okd.age > 12]), ("anchor not recovered (older than 6 h / mismatch)", Q[Q.anchor_ok != True])): print("  anchor", nm, "refused", s(g[g.FS]), "| kept", s(g[~g.FS]))
for nm, g in (("BTC daily up", Q[Q.btc_d == 1]), ("BTC daily down", Q[Q.btc_d == -1])): print("  T4", nm, "refused", s(g[g.FS]), "| kept", s(g[~g.FS]))
print("vs corr D:", {c: round(float(Q[["vs", c]].corr(method="spearman").iloc[0, 1]), 2) for c in ("red_body", "off_hi6", "ret60", "cloc5", "age", "rsi5", "vs_60", "vs_240", "vs_run")})
print("== winners vs losers (median of each feature) inside A, inside D refused, inside kept")
for nm, g in (("A refused", A), ("B+C all refused-zone", fl2[fl2.FS]), ("B+C kept", fl2[~fl2.FS]), ("D refused", Q[Q.FS]), ("D kept", Q[~Q.FS])):
    w, l = g[g.net > 0], g[g.net <= 0]; print(nm, f"W {len(w)} L {len(l)} | " + " · ".join(f"{c} {w[c].median():.2f}/{l[c].median():.2f}" for c in ("vs", "red_body", "off_hi6", "atr5", "age", "ret60", "vol_fade", "rsi5", "btc60", "cloc5", "tb60")))
rf, kp = Q[Q.FS], Q[~Q.FS]; cut = rf.day.sort_values().iloc[len(rf) // 2]; print("== screens; D refused first half <", cut)
h1, h2 = rf[rf.day < cut], rf[rf.day >= cut]; MKT = MK
for y in ("worked", "reach", "net"):
    r = screen(h1, PX, y, "D refused half 1 (discovery)")
    if r:
        for k, t, n, *_ in r[0][:5]:
            m2 = apply(h2, k); line = f"       → half 2: n {m2.sum()} t {tt(h2[y].astype(float).values[m2], h2[y].astype(float).values[~m2]):+.2f}"
            for nm, g in (("A", A), ("B+C zone", fl2[fl2.FS]), ("kept D", kp)):
                m = apply(g, k); line += f" | {nm} in {int(m.sum())} {g[y].astype(float).values[m].mean() if m.any() else float('nan'):+.2f} out {g[y].astype(float).values[~m].mean() if (~m).any() else float('nan'):+.2f}"
            print(line)
print("market-wide by day (D refused)"); dd = rf.groupby("day").agg(net=("net", "mean"), worked=("worked", "mean"), reach=("reach", "mean"), month=("month", "first"), **{c: (c, "mean") for c in MK}).reset_index()
screen(dd, MKT, "net", "day units", two=True)
for y in ("worked", "reach", "net"): screen(kp, PX, y, "D kept (all)")
stamps = [c for c in A.columns if c.startswith("entry_") and pd.to_numeric(A[c], errors="coerce").notna().mean() > 0.9 and c not in ("entry_frenzy_spike_at",)]
print("live stamps available on A:", len(stamps))
for y in ("worked", "reach", "net"): screen(A, stamps + PX, y, "A live refusals (stamps + path features)", strat=False)
for y in ("worked", "net"): screen(fl2[fl2.FS], stamps + PX, y, "B+C fills in the zone (stamps)", strat=False); screen(fl2[~fl2.FS], stamps + PX, y, "B+C fills kept (stamps)", strat=False)
print("== alternatives on D (NH, BU still applied); gap = kept − blocked; month-shuffle p and family max")
def rowof(z, blocked):
    k, b = opc(z[~blocked]), opc(z[blocked]); return k, b
alts = {f"vs<={c}": (P.vs <= c).values for c in (-10, -5, -3, -2, -1, -.5, 0, .5, 1, 2, 3)}
alts["deep only vs<=-1"] = (P.vs <= -1).values; alts["shallow only (-1,0]"] = ((P.vs > -1) & (P.vs <= 0)).values
nb = int((P.vs <= 0).sum())
def bot(col, sign=1):
    x = pd.to_numeric(P[col], errors="coerce") * sign; return (x.rank(method="first") <= nb).values & x.notna().values
for nm, (col, sg) in {"anchor incl. run-up": ("vs_run", 1), "60-min VWAP": ("vs_60", 1), "4h VWAP": ("vs_240", 1), "6h VWAP": ("vs_6h", 1), "red body": ("red_body", 1), "red/ATR": ("red_atr", 1), "close location": ("cloc5", 1), "off 6h high": ("off_hi6", -1), "ret60 lowest": ("ret60", 1), "depth/ATR": ("depth_atr", 1), "RSI lowest": ("rsi5", 1), "age longest": ("age", -1)}.items(): alts[f"{nm} (same N)"] = bot(col, sg)
names = list(alts); MM = np.array([alts[k] for k in names]); ynet = P.net.values; mon = P.month.values; ix = [np.nonzero(mon == k)[0] for k in np.unique(mon)]
tt_ = lambda v: np.array([v[~m].mean() - v[m].mean() for m in MM]); zz = tt_(ynet); nulls = []
for _ in range(1000):
    v = ynet.copy()
    for q in ix: v[q] = v[rng.permutation(q)]
    nulls.append(tt_(v))
nulls = np.array(nulls); sd = nulls.std(0); fam = (np.abs(nulls) / sd).max(1)
for i, k in enumerate(names):
    kk, bb = rowof(P, MM[i]); p, _ = dboot(bb.net.values, bb.day.values, 800) if len(bb) > 5 else (np.nan, 0)
    print(f"  {k}: blocked {s(bb)} | kept {s(kk)} gap {zz[i]:+.2f} p1 {(nulls[:, i] >= zz[i]).mean():.3f} famP {(fam >= abs(zz[i]) / sd[i]).mean():.3f} P(bl<0) {p:.2f} | kept by half " + " ".join(f"{h[2:]} {x.net.mean():+.2f}({len(x)})" for h, x in kk.groupby("half")))
print("== before → after")
def book(d, days):
    if not len(d): return 0, 0, 0
    r = (d.net * .61 / 100).groupby(pd.to_datetime(d.xt, unit="ms").dt.floor("D")).sum().reindex(days, fill_value=0.); e = (1 + r).cumprod(); return (e.iloc[-1] ** (1 / len(days)) - 1) * 100, (e / e.cummax() - 1).min() * 100, d.net.sum()
for nm, Z in (("D backtest", D.sort_values("te")), ("B master", B), ("C current", C_), ("B+C real", fl2.sort_values("te")), ("A+B+C real incl. refusals", pd.concat([A, fl2[~fl2.FS]]).sort_values("te"))):
    days = pd.date_range(pd.to_datetime(Z.te.min(), unit="ms").floor("D"), pd.to_datetime(Z.xt.max(), unit="ms").floor("D")); base = ~Z.NH & ~Z.BU
    for lb, m in (("no FAILED_SPIKE (NH+BU)", base), ("today (FS+NH+BU)", base & ~Z.FS), ("deep only vs<=-1", base & ~(Z.vs <= -1)), ("vs<=-3", base & ~(Z.vs <= -3)), ("4h VWAP<=0", base & ~(Z.vs_240 <= 0)), ("6h-high off>median-ish none: FS + keep shallow", base & ~(Z.vs.between(-99, -1))), ("nothing", pd.Series(True, index=Z.index))):
        k = opc(Z[m]); dc, dm, sm = book(k, days); x = k.net.values; lo = f"{((x.sum() - x) / (len(x) - 1)).min():+.2f}…{((x.sum() - x) / (len(x) - 1)).max():+.2f}" if len(x) > 2 else "–"
        print(f"  {nm} | {lb}: {s(k)} Σ {sm:+.0f} DCR {dc:+.2f} maxDD {dm:+.0f} LOO {lo}")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sys.path[:0] = [os.path.join(R, "scripts"), R]; import importlib; FA = importlib.import_module("FAILED_SPIKE_AUDIT_2026-11-29"); CC = FA.C
    def pth(g):
        o = []
        for p, te in zip(g.pair, g.te):
            te = int(te) // 60000 * 60000; a = CC.k1m(p, te - 60 * 60000, te + 360 * 60000)
            if a is None: continue
            x = CC.grid(a, te - 60 * 60000, te + 360 * 60000)["c"]; o.append((x / x[60] - 1) * 100)
        return np.nanmedian(np.array(o), axis=0), np.nanpercentile(np.array(o), [25, 75], axis=0)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5)); t = np.arange(-60, 360)
    for a, (ti, gs) in zip(ax, (("Live (A refusals, B+C kept)", (("refused, loser", A[A.net <= 0], "tab:red"), ("refused, winner", A[A.net > 0], "tab:green"), ("kept fills", fl2[~fl2.FS], "tab:blue"))), ("Backtest (NH/BU pass)", (("refused, loser", rf[rf.net <= 0].sample(min(200, (rf.net <= 0).sum()), random_state=1), "tab:red"), ("refused, winner", rf[rf.net > 0].sample(min(200, (rf.net > 0).sum()), random_state=1), "tab:green"), ("kept", kp.sample(min(200, len(kp)), random_state=1), "tab:blue"))))):
        for nm, g, c in gs:
            m, (q1, q3) = pth(g); a.plot(t, m, color=c, label=f"{nm} (n {len(g)})"); a.fill_between(t, q1, q3, color=c, alpha=.12)
        a.axvline(0, color="k", lw=.6); a.axhline(0, color="k", lw=.6); a.set_title(ti); a.set_xlabel("minutes from the entry minute"); a.set_ylabel("median % (quartile band)"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(R, "reports", "FAILED_SPIKE_AUDIT_2026-11-29_chart.png"), dpi=110); print("chart ok")
except Exception as e: print("chart", e)
