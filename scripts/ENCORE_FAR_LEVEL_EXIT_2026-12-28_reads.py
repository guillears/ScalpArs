# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,os; sys.path.insert(0,os.environ["SCRATCH"]); S=os.environ["SCRATCH"]
import fe,numpy as np,pandas as pd,glob; D=86400000; rng=np.random.default_rng(5); ERA=["2021-24","2025","2026"]
o=pd.read_csv("reports/BASELINE28_batch1118-1222_orders.csv",low_memory=False); o=o[o.entry_strategy=="ENCORE_LONG"]; PX={(r.pair,int(pd.Timestamp(r.opened_at).timestamp()*1000)//60000):(r.entry_price,r.pnl_percentage) for r in o.itertuples()}; PX[("SKYAIUSDT",1798305307000//60000)]=(.115315,-10.2)
AG={1797717607000:456,1797638107000:1,1797520506000:36,1796699107000:53,1796231106000:1,1798305307000:180}; rr=[]
for f in sorted(glob.glob("reports/ENCORE_STOP_2026-12-27_data/real_*USDT_*.pkl")):
    p,ts=os.path.basename(f)[5:-4].split("_"); ts=int(ts)
    if ts not in AG: continue
    T=pd.read_pickle(f); G,ft,fr=T[:3]; q=int(np.searchsorted(G["t"],ts)); E,bk=PX[(p,ts//60000)]
    rr.append(dict(pair=p,age=AG[ts],b="LIVE" if ts>1798e9 else "B28",**fe.run(G,q,np.array(ft),np.array(fr),float(E),fe.tops(p,ts))))
R=pd.DataFrame(rr); print(R.round(1).to_string())
d=pd.read_pickle(S+"/fe.pkl"); X=[c for c in d if c in("TP+10","TP+15","TP+20","TP+25","trail3","trail2","lock10>0","lock15>5")]
def dc(y,x=.609375):
    g=(y*x/100).groupby(d.ent_t//D).sum().reindex(range(int(d.ent_t.min()//D),int(d.ent_t.max()//D)+1),fill_value=0).values; w=np.r_[1,np.cumprod(1+g)]; return f"{(w[-1]**(1/len(g))-1)*100:+.2f} DD{(w/np.maximum.accumulate(w)-1).min()*100:.0f}"
print("today",dc(d.TODAY),"best>=+10 share by group:");
for A in(30,90,180):
    m=(d.age>=A); G=d[m]; print(f"\n=== level above last {A}d high: {m.sum()} trades, today avg {G.TODAY.mean():+.2f} WR {(G.TODAY>0).mean():.0%} | eras",{e:int((m&(d.era==e)).sum()) for e in ERA},f"| reached +10 {(G.best>=10).mean():.0%} +20 {(G.best>=20).mean():.0%}; others +10 {(d[~m].best>=10).mean():.0%} +20 {(d[~m].best>=20).mean():.0%}")
    for x in X+[f"TOP{A}"]:
        dl=d[x]-d.TODAY; g=dl[m]; er=[g[d.era==e].mean() for e in ERA]; w3=g.sort_values().iloc[:-3].mean(); nl=[]
        for _ in range(1500):
            s=0;n=0
            for e in ERA: i=np.where(d.era.values==e)[0]; k=int((m&(d.era==e)).sum()); s+=dl.values[rng.choice(i,k,replace=False)].sum(); n+=k
            nl.append(s/n)
        r=R[R.age>=A]; print(f"{x:9s} avg {d[x][m].mean():+6.2f} WR {(d[x][m]>0).mean():.0%} d {g.mean():+6.2f} eras "+" / ".join(f"{v:+.1f}" for v in er)+f" w/o3 {w3:+.1f} | luck {np.mean(np.array(nl)>=g.mean()):.2f} | {dc(d.TODAY.where(~m,d[x]))} | "+" ".join(f"{e}:{dc(d.TODAY.where(~m,d[x])) if 0 else ''}" for e in [])+f"B28 {[(p[:4],round(a,1),round(b_,1)) for p,a,b_,k in zip(r.pair,r.TODAY,r[x],r.b)]}")
print("\nall-trades same exits");
for x in X: print(x,f"{(d[x]-d.TODAY).mean():+.2f}",dc(d[x]))
G=d[d.age>=90].sort_values("TODAY",ascending=False); print("sum of top5 in G90",G.TODAY.head(5).round(0).tolist(),"rest avg",G.TODAY.iloc[5:].mean().round(2))
