#!/usr/bin/env python3
"""Every entry the FUNDING_GUARD (DL 566) refused, from all decisions exports, priced on the live exit WITH real funding. Research only, no config."""
import glob, json, os, sys, time, urllib.error, urllib.request, csv, numpy as np, pandas as pd
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.join(R, "scripts")); csv.field_size_limit(10**9)
fs = sorted(set(glob.glob(os.path.join(R, "exports_archive", "*decisions*")) + glob.glob(os.path.expanduser("~/Downloads/scalpars_decisions_*.csv")) + [a for a in sys.argv[1:]])); rows = {}
for f in fs:
    try: h = open(f, newline="", errors="replace")
    except Exception: continue
    with h:
        rd = csv.DictReader(h)
        for r in rd:
            if "FUNDING_GUARD" in (r.get("gate") or "") and r.get("e") == "BLOCKED": rows[(r["pair"], r["t"][:16], r["strategy"])] = r
print(len(fs), "exports;", len(rows), "refusals"); 
def get(u):
    for i in range(4):
        try: return json.load(urllib.request.urlopen(u, timeout=30))
        except urllib.error.HTTPError as e:
            if e.code in (403, 418, 429): raise SystemExit(f"Binance {e.code}: stopped")      # never hammer, never price an empty reply as zero funding
        except Exception: pass
        time.sleep(2 * (i + 1))
    raise SystemExit(f"no answer: {u}")
B = "https://fapi.binance.com/fapi/v1/"
for k, r in sorted(rows.items(), key=lambda z: z[1]["t"]):
    time.sleep(.4); js = next((v for v in r.values() if isinstance(v, str) and v.startswith("{")), "{}"); fl = json.loads(js); t = int(pd.Timestamp(r["t"]).value // 10**6); bar = t // 60000 * 60000; k1 = get(f"{B}klines?symbol={r['pair']}&interval=1m&startTime={bar}&limit=1500"); fu = [(int(x["fundingTime"]), float(x["fundingRate"])) for x in get(f"{B}fundingRate?symbol={r['pair']}&startTime={bar}&limit=200")]
    k1 = k1[:1441]; e = float(r["price"]); d = r["dir"]; x = {q: fl.get(q) for q in fl if q.startswith(("entry_exh_tp", "entry_exh_sl", "entry_dist_tp", "entry_dist_sl", "entry_exh_atr", "entry_funding", "entry_frenzy_hours", "entry_exh_spot", "entry_exh_oi_vol", "entry_bear"))}; s = r["strategy"]
    tp = fl.get("entry_exh_tp_pct"); sl = fl.get("entry_exh_sl_pct")
    out = [r["t"][:16], r["pair"], d, s, e, "next fundings", [(pd.Timestamp(a, unit="ms").strftime("%d %H:%M"), round(b * 100, 2)) for a, b in fu[:3]]]
    if s == "EXHAUSTION_SHORT" and len(k1) > 1:      # cost: 0.10 entry slip + fees (TP 0.17, stop 0.30 in all), ≈ 0.10 above the DL 674 scout ruler
        for name, (TP, SL) in {"stamped": (tp or 7, sl or 6)}.items():
            TP, SL = min(float(TP), 7.0), min(float(SL), 6.0); hit, pnl, hi = None, None, None
            for j, q in enumerate(k1[1:], 1):
                if float(q[2]) >= e * (1 + SL / 100): hit, px = "SL", max(e * (1 + SL / 100), float(q[1])); break
                if float(q[3]) <= e * (1 - TP / 100) * .9995: hit, px = "TP", e * (1 - TP / 100); break
            else: hit, px = "TIME", float(k1[-1][4]); j = len(k1) - 1
            te = int(k1[j][0]); paid = sum(100 * b for a, b in fu if bar < a <= te); gross = (1 - px / e) * 100; net = gross - .10 - (.10 if hit != "TP" else 0) - .05 - (.05 if hit != "TP" else .02) + paid
            out += [f"TP{TP:.1f} SL{SL:.1f}", hit, f"gross {gross:+.2f} funding {paid:+.2f} NET {net:+.2f}", f"after {j} min", f"rate stamp {fl.get('entry_funding_rate')}", x]
    print(out)
