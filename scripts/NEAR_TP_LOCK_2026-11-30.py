#!/usr/bin/env python3
"""NEAR_TP_LOCK (reports/NEAR_TP_LOCK_2026-11-30_PREREG.md): emergency stop at +0.1 / +0.2 net once a fill came within X % of its TP. Research only.
argv: orders export csv · scratch dir with ht65.pkl, htmoon_paths.pkl, fb_eps.pkl"""
import importlib, os, pickle, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.dont_write_bytecode = True
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(R, "scripts"), R, os.path.join(R, "scripts", "route_b_signals")]
EXPORT, SC = sys.argv[1], sys.argv[2]; sys.argv = sys.argv[:1]
D = os.path.join(R, "reports", "BATCH28_REVIEW_2026-11-27_data"); MIN, HR, DAY = 60_000, 3_600_000, 86_400_000; TK, MK, SL = .05, .02, .10; SZ = .61
XS_ = (.25, .5, 1., 1.5, 2., 3.); FS = (.1, .2, 2., "half"); CE = [(x, f) for x in XS_ for f in FS]; NOW = int(pd.Timestamp.now("UTC").value // 10**6)
import sources as SRC                                                                                                            # noqa: E402


def walk(g, E, side, tp, sl, hold, fund, sx, cell=None, net_mode=False, te=None):
    """1m / 5m bars g (from the first full bar after entry), tp / sl = PRICE distances % (net_mode FB: net TP and stop incl. funding). → net, exit bar, why, armed."""
    n = min(len(g["t"]), hold); o, h, l, c, t = (g[k][:n] for k in "ohlct"); arm = False; fl = None; best = 0.
    up = lambda p: (p / E - 1) * 100 * side                       # favourable move %
    f0 = fund
    for i in range(n):
        fu = f0[i]
        stop_lvl = -sl
        if net_mode: stop_lvl = -(sl + min(fu, 0.))               # funding paid (negative) counts inside the stop
        if net_mode: stop_lvl = min(stop_lvl, -0.1)
        tpd = tp + TK + MK - fu if net_mode else tp
        wo, wa = (up(l[i]), up(h[i])) if side > 0 else (up(h[i]), up(l[i])); op = up(o[i])
        lv = max(stop_lvl, fl) if fl is not None else stop_lvl
        if wo <= lv:
            x = min(lv, op); return x - sx - TK - TK + fu, i, ("LOCK" if fl is not None and lv == fl else "STOP"), arm
        if wa >= tpd: return tpd - TK - MK + fu, i, "TP", arm
        best = max(best, wa)
        if cell is not None and fl is None and best >= tpd - cell[0]:
            arm = True; fl = (cell[1] if cell[1] != "half" else tpd / 2) + TK + TK
    return up(c[n - 1]) - sx - 2 * TK + f0[n - 1], n - 1, "TIME", arm


def fcum(t, side, ft, fr, te):
    """cumulative funding % received (+) / paid (−) by the bar start, settlements after the entry. (mark ≈ entry, small error stated)"""
    o = np.zeros(len(t))
    for a, b in zip(ft, fr):
        if a > te: o[t >= a] += -side * b * 100
    return o


def real_rows():
    o = pd.read_csv(EXPORT, low_memory=False); o = o[o.status == "CLOSED"]; arch = pd.concat([pd.read_csv(os.path.join(R, "exports_archive", f), low_memory=False, usecols=lambda c: c in ("opened_at", "pair", "entry_strategy", "entry_price", "status", "entry_frenzy_willy_spike_high")) for f in sorted(os.listdir(os.path.join(R, "exports_archive"))) if f.startswith("scalpars_orders_")])
    P = pd.read_csv(os.path.join(D, "before_after_1129_2058.csv")); P = P[P.blk.isna()]; ht = pd.read_pickle(os.path.join(SC, "ht65.pkl")); rows = []
    cap = (ht.drift <= .95 + 1e-9) | ht.drift.isna(); bl = set(zip(ht[~cap].opened, ht[~cap].pair))
    for q in P.itertuples():
        e = o[(o.pair == q.pair) & (o.opened_at.astype(str).str[:16] == q.op) & (o.entry_strategy == q.s)].iloc[0]; te = int(pd.Timestamp(e.opened_at).value // 10**6); E = float(e.entry_price); b = float(q.net)
        if q.s == "EXHAUSTION_SHORT": a = float(e.entry_exh_atr_pct); rows.append(("EXH", "BATCH", q.pair, te, E, -1, min(20 * a, 7.), min(1.5 * a, 6.), 1440, b))
        elif q.s == "DISTRIBUTION_SHORT": a = float(e.entry_dist_atr_pct); rows.append(("DIST", "BATCH", q.pair, te, E, -1, min(20 * a, 10.), min(1.5 * a, 6.), 1440, b))
        elif q.s == "FRENZY_WILLY_HT" and (q.op, q.pair) not in bl: rows.append(("HT", "BATCH", q.pair, te, E, 1, 6.07, 3.9, 1440, b))
        elif q.s == "FRENZY_WILLY": rows.append(("WILLY", "BATCH", q.pair, te, E, 1, wtp(E, e.entry_frenzy_willy_spike_high), 3.9, 90, b))
        elif q.s == "FLATBASE_SHORT": rows.append(("FB", "BATCH", q.pair, te, E, -1, 5., 10., 4320, b))
    k = ht[~ht.FS & ~ht.NH & ~ht.BU & cap & (ht.era != "B28")]
    a = arch[arch.status == "CLOSED"]
    for q in k.itertuples():
        m = a[(a.pair == q.pair) & (a.opened_at.astype(str).str[:16] == q.opened) & (a.entry_strategy == "FRENZY_WILLY_HT")]
        if len(m): rows.append(("HT", "MASTER", q.pair, int(pd.Timestamp(m.opened_at.iloc[0]).value // 10**6), float(m.entry_price.iloc[0]), 1, 6.07, 3.9, 1440, float(q.net)))
    m = pd.read_csv(os.path.join(R, "reports", "MASTER_POOL_stacked.csv"), low_memory=False); w = m[(m.entry_strategy == "FRENZY_WILLY") & m.stack_keep.astype(bool)]; mis = 0
    for q in w.itertuples():
        if not (q.entry_frenzy_willy_spike_high == q.entry_frenzy_willy_spike_high): mis += 1
        rows.append(("WILLY", "MASTER", q.pair, int(pd.Timestamp(q.opened_at).value // 10**6), float(q.entry_price), 1, wtp(float(q.entry_price), q.entry_frenzy_willy_spike_high), 3.9, 90, float(q.stack_pct)))
    print("WILLY master without spike high (TP 1.25 used):", mis)
    for q in pickle.load(open(os.path.join(SC, "fb_eps.pkl"), "rb"))[0]:
        if q["src"] == "MASTER": rows.append(("FB", "MASTER", q["pair"], int(q["te"]), float(q["E"]), -1, 5., 10., 4320, float(q["booked"]) if q["booked"] == q["booked"] else np.nan))
    return pd.DataFrame(rows, columns="sl src pair te E side tp sld hold booked".split())


def wtp(E, H):
    t = 1.25 if not (H == H) else max(1.25, min(8., (float(H) * .99 / E - 1) * 100 - TK - MK)); return t + TK + MK


def run_real(X):
    out = []
    for r in X.itertuples():
        t0 = (r.te // MIN + 1) * MIN; k = SRC.klines(r.pair, t0, t0 + (r.hold + 2) * MIN, NOW); k = k[k.open_ms >= t0]
        if not len(k): print("no path", r.pair); continue
        g = dict(t=k.open_ms.to_numpy("int64"), **{c: k[c].to_numpy(float) for c in "ohlc"}); f, ok = SRC.funding_history(r.pair, r.te, t0 + r.hold * MIN, NOW)
        ft, fr = [x[0] for x in f], [x[1] for x in f]; fu = fcum(g["t"], r.side, ft, fr, r.te); nm = r.sl == "FB"
        a = walk(g, r.E, r.side, r.tp, r.sld, r.hold, fu, SL, None, nm); d = dict(zip(X.columns, r[1:])); d.update(ref=a[0], why=a[2], xm=int(g["t"][a[1]]), pk=0.)
        i = a[1]; wv = (g["h"][:i + 1].max() / r.E - 1) * 100 if r.side > 0 else (1 - g["l"][:i + 1].min() / r.E) * 100; d["pk"] = wv
        for ce in CE:
            b = walk(g, r.E, r.side, r.tp, r.sld, r.hold, fu, SL, ce, nm); d[ce] = b[0]; d[("w", ce)] = b[2]; d[("x", ce)] = int(g["t"][b[1]]); d[("a", ce)] = b[3]
        out.append(d)
    return pd.DataFrame(out)


def dcr(net, xm, d0, d1):
    s = (pd.Series(np.asarray(net, float) * SZ / 100).groupby(np.asarray(xm) // DAY).sum()).reindex(np.arange(d0, d1 + 1), fill_value=0.); e = np.r_[1, (1 + s).cumprod()]; return f"DCR {(e[-1] ** (1 / len(s)) - 1) * 100:+.2f} DD {(e / np.maximum.accumulate(e) - 1).min() * 100:.1f}"


def table(Z, lab, d0, d1):
    print(f"\n### {lab}: N {len(Z)} · {(Z.ref > 0).mean():.0%} · avg {Z.ref.mean():+.2f} · {dcr(Z.ref, Z.xm, d0, d1)} · exits {Z.why.value_counts().to_dict()}")
    if "booked" in Z: q = Z[Z.booked.notna()]; print(f"    parity: walk {q.ref.mean():+.2f} vs booked/re-priced {q.booked.mean():+.2f}; |diff| median {(q.ref - q.booked).abs().median():.2f}; max {(q.ref - q.booked).abs().max():.2f}")
    print(f"    reached within X of TP but NOT the TP: " + " ".join(f"{x}: {int(((Z.why != 'TP') & (Z.pk >= Z.tpx - x)).sum())}" for x in XS_))
    for (x, f) in CE:
        c = (x, f); dl = Z[c] - Z.ref; arm = Z[("a", c)].astype(bool); assert dl[~arm].abs().max() < 1e-9 if (~arm).any() else True
        hit = Z[("w", c)] == "LOCK"; sv, ct = dl[hit & (dl > 0)], dl[hit & (dl < 0)]
        print(f"    X {x:<4} F {f!s:<4} armed {int(arm.sum()):4d} · locked {int(hit.sum()):3d} · saved {len(sv):3d} ({sv.sum():+.1f}) · cut {len(ct):3d} ({ct.sum():+.1f}) · avg {Z.ref.mean():+.2f} → {Z[c].mean():+.2f} (ΣΔ {dl.sum():+.1f}) WR {(Z[c] > 0).mean():.0%} · {dcr(Z[c], Z[('x', c)], d0, d1)}")


def d(s): return int(pd.Timestamp(s).value // 10**6 // DAY)


def bt_fb_ht():
    out = {}
    eps, Fu = pickle.load(open(os.path.join(SC, "fb_eps.pkl"), "rb")); rw = []
    import importlib.util
    sp = importlib.util.spec_from_file_location("np27", os.path.join(R, "scripts", "FLATBASE_NOPROGRESS_STOP_2026-11-27.py")); NP = importlib.util.module_from_spec(sp); sp.loader.exec_module(NP); C0 = NP.C
    for e in eps:
        if e["src"] != "BT": continue
        t, o, h, l, c = e["arrs"]; j = e["j0"]; n = min(len(t), j + 864); g = dict(t=np.asarray(t[j:n]), o=o[j:n], h=h[j:n], l=l[j:n], c=c[j:n]); te = e["te"]; fu = np.zeros(len(g["t"])); ft = Fu.get(e["pair"])
        fu = np.array([C0.fund(Fu, e["pair"], te + 10_000, int(x))[0] for x in g["t"]])
        rw.append(one(g, e["E"], -1, 5., 10., 864, fu, max(e["sx"], SL), True, dict(pair=e["pair"], te=te)))
    out["FB"] = pd.DataFrame(rw)
    sys.argv = [sys.argv[0], os.path.join(SC, "ht65.pkl")]; HM = importlib.import_module("HT_MOONSHOT_2026-11-29"); C = HM.C; rw = []
    for r in pd.read_pickle(os.path.join(D, "runner_bt_ht_1129.pkl")).to_dict("records"):
        te = int(r["te"]); a = C.k1m(r["pair"], te - 6 * HR, te + DAY + HR); gg = C.grid(a, te - 6 * HR, min(te + DAY + HR, int(a["t"][-1]) + MIN)); ft, fr = C.funding(r["pair"]); E = float(r["E"]); A = HM.arr({k: gg[k] for k in "tohlc"}, te, ft, fr, E)
        rw.append(one(A, E, 1, 6.07, 3.9, 1440, A["fund"], SL, False, dict(pair=r["pair"], te=te, booked=r["net"])))
    out["HT"] = pd.DataFrame(rw); return out


def one(g, E, side, tp, sld, hold, fu, sx, nm, extra):
    a = walk(g, E, side, tp, sld, hold, fu, sx, None, nm); i = a[1]; q = dict(extra); q.update(ref=a[0], why=a[2], xm=int(g["t"][i]), tpx=tp, pk=(g["h"][:i + 1].max() / E - 1) * 100 if side > 0 else (1 - np.min(g["l"][:i + 1]) / E) * 100)
    for ce in CE: b = walk(g, E, side, tp, sld, hold, fu, sx, ce, nm); q[ce] = b[0]; q[("w", ce)] = b[2]; q[("x", ce)] = int(g["t"][b[1]]); q[("a", ce)] = b[3]
    return q


def bt_short(which):
    XS = importlib.import_module("exh_exit2_sim")
    tp = 7. if which == "EXH" else 10.
    CL = [dict(name="REF", fam="R", sl="atr", tp=tp, mech="none", arm=np.inf, par=0., hold=24)] + [dict(name=str(c), fam="L", sl="atr", tp=tp, mech="lock", arm=tp - c[0], par=(tp / 2 if c[1] == "half" else c[1]) + 2 * TK, hold=24) for c in CE]
    if which == "EXH":
        K = pd.read_pickle(os.path.join(D, "runner_bt_exh_1129.pkl")); F = pd.read_pickle(os.path.join(R, "reports", "TP_GRID_2026-11-20_EXH_data", "rows_FRENZY.pkl")); F = F.merge(K[["pair", "entry_ms", "net", "atrp"]].rename(columns=dict(net="booked", atrp="a2")), on=["pair", "entry_ms"])
    else:
        DD = importlib.import_module("DIST_DEEP_DIVE_2026-11-27"); k = pd.read_csv(os.path.join(R, "reports", "DIST_WL_2026-11-18_trades.csv.gz"), low_memory=False); k = k[k.rsi1h >= 74.07]; q = pd.to_datetime(k.entry_ms, unit="ms").dt.floor("D").map(DD.btc_dd()); k = k[~((q <= -20) & (k.fund_last >= .005 - 1e-9)) & k.net_LIVE.notna()]
        DS = importlib.import_module("dist_exit_sim"); F = DS.frames()["L1"].merge(k[["pair", "entry_ms", "net_LIVE"]].rename(columns=dict(net_LIVE="booked")), on=["pair", "entry_ms"])
    F = F.reset_index(drop=True)
    if "xi" not in F: F["xi"] = np.arange(len(F))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(7) as pool: res = [o for _, o in pool.imap_unordered(XS.work, [(p, g, CL) for p, g in F.groupby("pair")], chunksize=1)]
    Z = {k: np.concatenate([r[k] for r in res]) for k in res[0]}; F = F.set_index("xi").loc[Z["xi"]].reset_index(); o = pd.DataFrame(dict(pair=F.pair, te=F.entry_ms, booked=F.booked)); sx = F.slip.values.astype(float)
    net = lambda j: np.where(Z["k"][:, j] < 0, np.nan, Z["r"][:, j].astype(float) - sx - np.where(Z["k"][:, j] != 0, sx, 0) - TK - np.where(Z["k"][:, j] != 0, TK, MK) + Z["f"][:, j])
    o["ref"] = net(0); o["why"] = np.where(Z["k"][:, 0] == 0, "TP", np.where(Z["k"][:, 0] == 1, "STOP", "TIME")); o["xm"] = Z["xm"][:, 0]; o["tpx"] = tp; o["pk"] = Z["reach"][:, 0]
    for j, c in enumerate(CE, 1): o[c] = net(j); o[("w", c)] = np.where(Z["k"][:, j] == 3, "LOCK", ""); o[("x", c)] = Z["xm"][:, j]; o[("a", c)] = Z["k"][:, j] == 3
    return o[o.ref.notna()].reset_index(drop=True)


def main():
    X = real_rows(); Z = run_real(X); Z["tpx"] = Z.tp.where(Z.sl != "FB", 5.07); d0 = d("2026-10-23"); d1 = d("2026-11-29")
    for s in ("EXH", "DIST", "HT", "WILLY", "FB"):
        for src, a, b in (("BATCH", "2026-11-18", "2026-11-29"), ("MASTER", "2026-10-23", "2026-11-17")):
            g = Z[(Z.sl == s) & (Z.src == src)]
            if len(g): table(g, f"{s} {src}", d(a), d(b))
    r = Z[(Z.sl == "EXH") & (Z.pair == "ROBOUSDT")]; print("\nROBO EXH", r[["pair", "te", "ref", "why", "pk", "tp", "booked"]].round(2).to_string(), "\n", {c: round(float(r[c].iloc[-1]), 2) for c in CE} if len(r) else "")
    Z.to_pickle(os.path.join(SC, "near_tp_real.pkl"))
    if os.environ.get("NOBT"): return
    for n, z in bt_fb_ht().items(): table(z, f"BACKTEST {n}", int(z.xm.min() // DAY), int(z.xm.max() // DAY)); z.to_pickle(os.path.join(SC, f"near_tp_bt_{n}.pkl"))
    for n in ("EXH", "DIST"): z = bt_short(n); table(z, f"BACKTEST {n}", int(z.xm.min() // DAY), int(z.xm.max() // DAY)); z.to_pickle(os.path.join(SC, f"near_tp_bt_{n}.pkl"))


if __name__ == "__main__": main()
