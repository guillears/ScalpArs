# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,pandas as pd,numpy as np,pickle; S=sys.argv[1]; MIN=60000; D=86400000; FEE=.045
r=pd.read_pickle(S+"/tk.pkl"); d=pd.read_pickle(S+"/fe3.pkl"); import importlib
r=r[r.ch|r.same_min].merge(d[["pair","ent_t","era","TODAY","L15>5","best"]],on=["pair","ent_t"]); e3=pd.read_pickle(S+"/es3.pkl")[["pair","ent_t","1h EMA20_h"]]; r=r.merge(e3,on=["pair","ent_t"]); bw=pd.read_pickle(S+"/bw.pkl")
day=lambda t:pd.Timestamp(t,unit="ms").strftime("%Y-%m-%d"); tk=lambda p,t:np.array(pickle.load(open(f"{S}/tk_{p}_{day(t)}.pkl","rb")))
net=lambda px,E,fee:(px/E-1)*100-fee-fee*px/E
import re; src=open("scripts/ENCORE_TRAIL_CAP_2026-12-18.py").read(); F=None
o=[]
for x in r.itertuples():
    A=None; note=""
    if x.same_min:
        a=tk(x.pair,x.arm_t); m=a[(a[:,0]>=x.arm_t)&(a[:,0]<x.arm_t+MIN)]; i=np.nonzero(m[:,1]>=x.A)[0][0]; j=np.nonzero(m[i:,1]<=x.L)[0]; note=f"same-min fall after +15: {bool(len(j))}"
        if len(j): A,k=a,int(np.searchsorted(a[:,0],m[i+j[0],0]))
    if A is None:
        A=tk(x.pair,x.ex_t); q=np.nonzero((A[:,0]>=x.ex_t)&(A[:,1]<=x.L))[0]; k=int(q[0])
    t0,px0=A[k,0],A[k,1]; g=lambda s:A[min(np.searchsorted(A[:,0],t0+s*1000,side="right")-1,len(A)-1),1]
    row=dict(pair=x.pair,ent_t=x.ent_t,era=x.era,ch=x.ch,today=x.TODAY,sim=x._asdict()["_14"] if False else None,note=note,L=x.L,E=x.E,first=(px0/x.L-1)*100)
    for s in(0,2,8): row[f"d{s}"]=(g(s)*.999/x.E-1)*100-.09
    row["simx"]=(min(x.L,x.ex_open)*.999/x.E-1)*100-.09; xe=x.ent_t+x._asdict().get("_15",0)*3600000 if False else 0; o.append(row)
o=pd.DataFrame(o); o["sim"]=r["L15>5"].values; o["fund"]=o.sim-o.simx; hrs=r["1h EMA20_h"].values; o["re"]=[int(((bw.pair==p)&(bw.ent_t>x)&(bw.ent_t<=e+h*3600000)).sum()) for p,x,e,h in zip(r.pair,r.ex_t,r.ent_t,hrs)]
for s in(0,2,8): o[f"n{s}"]=o[f"d{s}"]+np.where(o.ch,o.fund,0)
print(o[["pair","era","ch","today","sim","simx","n0","n2","n8","first","note","re"]].round(2).to_string())
G=d[d.age>=90]; di=(d.ent_t//D-(d.ent_t//D).min()).values; nd=di.max()+1
def dc(y,m=None,x=.609375):
    g=np.bincount(di,weights=np.asarray(y)*x/100,minlength=nd); w=np.r_[1,np.cumprod(1+g)]; return f"{(w[-1]**(1/nd)-1)*100:+.3f} DD{(w/np.maximum.accumulate(w)-1).min()*100:.0f}"
print("today",dc(d.TODAY)," 1m sim",dc(d.TODAY.where(d.age<90,d["L15>5"])))
for s in(0,2,8):
    y=d.TODAY.copy(); fall=o.ch|o.note.str.contains("True")
    for x in o[fall].itertuples(): y[(d.pair==x.pair)&(d.ent_t==x.ent_t)]=getattr(x,f"n{s}")
    g=y[d.age>=90]; dl=(y-d.TODAY)[d.age>=90]; print(f"ticks delay {s}s: group avg {g.mean():+.2f} WR {(g>0).mean():.0%} change {dl.mean():+.2f} w/o best3 {dl.sort_values().iloc[:-3].mean():+.2f} eras",[(e,round(dl[d.era==e].mean(),2),dc(y.where(d.era==e,0))[:0]) for e in("2021-24","2025","2026")],dc(y),"helped",(dl>.01).sum(),"hurt",(dl<-.01).sum())
o.to_pickle(S+"/tk_o.pkl")
