# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su3 import *; R9=pd.read_pickle(S+"/od9.pkl"); a=A.loc[R9.index]; w=((a.op>=int(pd.Timestamp("2025-10-01").value//10**6))&(a.op<int(pd.Timestamp("2025-10-09").value//10**6))).values; o1=(a.op<B0).values; OFF=(0,15,30,45,60,90); ok=R9[list(OFF)].notna().all(axis=1).values; f2=lambda y,m:f"{m.sum()}·{(y[m]>0).mean():.0%}·{y[m].mean():+.2f}"
def pb(d,te,n=4000):
    u=pd.DataFrame(dict(k=te//D,d=d)).groupby("k").d.agg(["sum","size"]).values; s=u[rg.integers(0,len(u),(n,len(u)))].sum(1); return (s[:,0]>0).mean()
ALL=dict(rally=mk(),r3=mk(3),r7=mk(7),r10=mk(10),h3=mk(5,3),h10=mk(5,10),noD1=mk(5,5,False),noUp=mk(5,5,True,False))
for nm,z in ALL.items():
    r=on(z,a.op.values)
    for s_ in("DIST","EXH","BOTH"):
        b=ok&r&(np.ones(len(a),bool) if s_=="BOTH" else (a.s==s_).values); 
        for d in((15,30,45,60) if nm=="rally" else (15,)): df=(R9[d]-R9[0]).values; print(f"{nm:6}{s_:5}+{d}m ex week: {f2(R9[0].values,b&~w)} -> {f2(R9[d].values,b&~w)} change [{df[b&~w&o1].mean():+.2f}/{df[b&~w&~o1].mean():+.2f}] P(better) {pb(df[b&~w],a.op.values[b&~w]):.2f} | with week {df[b].mean():+.2f} P {pb(df[b],a.op.values[b]):.2f}")
r=on(ALL["rally"],a.op.values); df=(R9[15]-R9[0]).values; b=ok&r; hh=U.index.values; k0=np.searchsorted(hh,Q0); vv=ALL["rally"].values.astype(bool)[k0:]; ix=np.clip((a.op.values//H*H-H-hh[k0])//H,0,len(vv)-1); dd_=np.where(ok,df,0)
for t,m in(("with week",np.ones(len(a),bool)),("ex week",~w)):
    f=lambda q_:dd_[q_&ok&m].mean()-dd_[~q_&ok&m].mean(); ob=f(vv[ix]); nl=[f(np.roll(vv,s)[ix]) for s in rg.integers(480,len(vv)-480,3000)]; print("rally vs rest, change from waiting,",t,ob.round(2),"time-shift luck",(np.array(nl)>=ob).mean().round(3))
x=a[b].assign(df=df[b]).sort_values("op"); print("episodes",[(pd.Timestamp(c.op.min(),unit="ms").strftime("%y-%m"),len(c),round(c.df.mean(),2)) for _,c in x.groupby((x.op.diff()>14*D).cumsum())])
def acct(ch,z=ALL["rally"],base=True):
    rr=on(z,a.op.values); x=A.copy(); y=x.y.copy(); c=x.cl.copy(); t=x.op.copy()
    for s_,d in ch.items():
        i=a.index[(a.s==s_).values&ok&rr]; y.loc[i]=y.loc[i]+(R9.loc[i,d]-R9.loc[i,0]); c.loc[i]=R9.loc[i,f"x{d}"].astype("int64"); t.loc[i]=t.loc[i]+d*60000
    x["y"]=y; x["cl"]=c.astype("int64"); x["op"]=t; o=[]
    for n,l in LIM.items(): kk,e,_=book(x[(x.op>=l[0])&(x.op<l[1])]); i=ind(e,*l); o.append(f"{n} {len(kk)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    return " · ".join(o)
print("\nwhole account\ntoday       ",acct({}))
for d in(15,30,45,60): print(f"wait {d}m DIST",acct({"DIST":d}),"| EXH",acct({"EXH":d}),"| both",acct({"DIST":d,"EXH":d}))
for nm in("r3","r7","h10","noD1"): print("both 15m,",nm,acct({"DIST":15,"EXH":15},ALL[nm]))
