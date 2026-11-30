#!/usr/bin/env python3
"""ASK_VACUUM deep cell: BTC-return dose, family null (day rotation, 53 cells), untouched fall days. Post-hoc, descriptive. Research only."""
import importlib.util,os,numpy as np,pandas as pd,warnings
warnings.filterwarnings("ignore");R=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
sp=importlib.util.spec_from_file_location("Q",R+"/scripts/ASK_VACUUM_BT_2026-11-30_report.py");Q=importlib.util.module_from_spec(sp);sp.loader.exec_module(Q);MIN=60000
X=pd.read_pickle(Q.D+"/deep_enr.pkl");b5=pd.read_pickle(Q.D+"/btc5m.pkl");bt=b5.t.values+300000;at=lambda t:b5.c.values[np.clip(np.searchsorted(bt,t,"right")-1,0,None)]
for h in (1,2,4,8,12,24): X[f"b{h}"]=(at(X.m.values+MIN)/at(X.m.values+MIN-h*3600000)-1)*100
P=X[X.S];K=Q.one(P[(P.eat>=3.64)&(P.ask>=6000)]).sort_values("m").reset_index(drop=True)
print("dose, 4h"); 
for a,b in ((-99,-3),(-3,-2.5),(-2.5,-2),(-2,-1.5),(-1.5,-1),(-1,-.5),(-.5,0),(0,1),(1,99)):
    g=K[(K.b4>a)&(K.b4<=b)]; print(a,b,len(g),g.day.nunique(),f"{(g.net>0).mean():.0%} {g.net.mean():+.2f}")
g=K[K.b4<=-2]; print(g.groupby(pd.to_datetime(g.day,unit="D").dt.strftime("%m-%d")).net.agg(["size","mean"]).round(2).T.to_string())
# family null: rotate net by whole days; family = 6 horizons x thresholds
tests=[(h,th) for h in (1,2,4,8,12,24) for th in (-.5,-1,-1.5,-2,-3,-4)]+[(h,-t-100) for h in () for t in ()]
M=np.array([K[f"b{h}"].values<=th for h,th in tests]+[K[f"b{h}"].values>=-th for h,th in tests]);M=M[(M.sum(1)>=60)]
dy=K.day.values;y=K.net.values;st=np.unique(dy,return_index=True)[1]
def stat(y):
    out=[]
    for m in M:
        s=pd.Series(y[m]).groupby(dy[m]).mean()   # day-mean, day-unit t
        out.append(s.mean()/(s.std()/np.sqrt(len(s))))
    return np.array(out)
ob=stat(y);nm=[];rng=np.random.default_rng(5)
for k in st[1:]: nm.append(np.nanmax(np.abs(stat(np.roll(y,-k)))))
m0=(K.b4.values<=-2);s=K[m0].groupby("day").net.mean();t0=s.mean()/(s.std()/len(s)**.5)
print("tests",len(M),"b4<=-2 day t",round(t0,2),"max obs",round(np.nanmax(np.abs(ob)),2),"family p of b4<=-2",(np.array(nm)>=abs(t0)).mean(), "null max 95%",np.quantile(nm,.95).round(2))
for h in (1,2,4,8,12,24): 
    for th in (-1,-2): 
        g=K[K[f'b{h}']<=th]; print(h,th,len(g),g.day.nunique(),f"{g.net.mean():+.2f}",end=" | ")
tr=set(np.unique(X.day)); d=pd.DataFrame(dict(t=bt,c=b5.c.values)); d["r"]=(d.c/d.c.shift(48)-1)*100; d["day"]=d.t//86400000
lo=pd.Timestamp("2026-01-20").value//10**6//86400000;hi=pd.Timestamp("2026-11-12").value//10**6//86400000
c=sorted(set(d[(d.r<=-2)&(d.day>=lo)&(d.day<=hi)].day)-tr); print("\nuntouched fall days",len(c),"| all fall days",d[(d.r<=-2)].day.nunique(), [str(pd.Timestamp(x,unit='D').date()) for x in c[:5]])
