# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su3 import *; R9=pd.read_pickle(S+"/od9.pkl"); z=mk(); a=A.loc[R9.index]; w=((a.op>=int(pd.Timestamp("2025-10-01").value//10**6))&(a.op<int(pd.Timestamp("2025-10-09").value//10**6))).values; r=on(z,a.op.values); o1=(a.op<B0).values; OFF=(0,15,30,45,60,90); ok=R9[list(OFF)].notna().all(axis=1).values
for s_ in("DIST","EXH"):
    b=(a.s==s_).values&ok
    for d in OFF: y=R9[d].values; f2=lambda m:f"{(y[m]>0).mean():.0%} {y[m].mean():+.2f}"; print(s_,f"+{d:2}m | week {f2(b&w)} | all ex week {f2(b&~w)} [{y[b&~w&o1].mean():+.2f}/{y[b&~w&~o1].mean():+.2f}] | rally ex week {f2(b&r&~w)}")
def acct(s_,d):
    x=A.copy(); y=x.y.copy(); c=x.cl.copy(); t=x.op.copy(); i=a.index[(a.s==s_).values&ok]; y.loc[i]=R9.loc[i,d]; c.loc[i]=R9.loc[i,f"x{d}"].astype("int64"); t.loc[i]=t.loc[i]+d*60000; x["y"]=y; x["cl"]=c.astype("int64"); x["op"]=t; o=[]
    for n,l in LIM.items(): kk,e,_=book(x[(x.op>=l[0])&(x.op<l[1])]); i=ind(e,*l); o.append(f"{n} {len(kk)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    return " · ".join(o)
for d in OFF: print(f"+{d}m DIST",acct("DIST",d),"| EXH",acct("EXH",d))
