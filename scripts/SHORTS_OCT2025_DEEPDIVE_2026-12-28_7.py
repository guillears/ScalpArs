# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su3 import *; R6=pd.read_pickle(S+"/od6.pkl"); z=mk(); a=A.loc[R6.index]; W0,W1=[int(pd.Timestamp(t).value//10**6) for t in("2025-10-01","2025-10-09")]; w=((a.op>=W0)&(a.op<W1)).values; r=on(z,a.op.values); o1=(a.op<B0).values; ok=R6["10/6"].notna().values
for s_ in("DIST","EXH"):
    b=(a.s==s_).values&ok; print("\n##",s_,"booked: week",g(a.y.values[b&w]),"rally ex week",g(a.y.values[b&r&~w]),"normal",g(a.y.values[b&~r&~w]))
    for sl in(4,6,8,10):
        for tp in(2,3,4,5,6,8,10):
            y=R6[f"{tp}/{sl}"].values; f2=lambda m:f"{(y[m]>0).mean():.0%} {y[m].mean():+.2f}"; print(f"TP {tp:2} SL {sl:2} | week {f2(b&w)} | rally ex week {f2(b&r&~w)} [{y[b&r&~w&o1].mean():+.2f}/{y[b&r&~w&~o1].mean():+.2f}] | normal {f2(b&~r&~w)}")
def acct(ch):
    x=A.copy(); y=x.y.copy(); c=x.cl.copy()
    for s_,k in ch.items(): i=a.index[(a.s==s_).values&r&ok]; y.loc[i]=R6.loc[i,k]; c.loc[i]=R6.loc[i,k+"|x"].astype("int64")
    x["y"]=y; x["cl"]=c.astype("int64"); o=[]
    for n,l in LIM.items(): kk,e,_=book(x[(x.op>=l[0])&(x.op<l[1])]); i=ind(e,*l); o.append(f"{n} {len(kk)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    return " · ".join(o)
print("\nwhole account, exit changed only in a rally\ntoday",acct({})); 
for k in("10/6","8/6","6/6","5/6","4/6","3/6","2/6","4/4","3/4"): print(k,"DIST",acct({"DIST":k}),"| EXH",acct({"EXH":k}),"| both",acct({"DIST":k,"EXH":k}))
