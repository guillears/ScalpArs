# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from rp1 import *
E_=pd.concat([T["G"],T["B"]]).rename(columns={"te":"op"}); E_["op"]=E_.op.astype("int64"); KE={}; KD={}
ka=dict(zip(zip(E_.pair,E_.op),E_.A30)); kr=dict(zip(zip(fd.pair,fd.op),fd.run_pct))
v=np.array([ka.get(k,np.nan) if s=="EXH" else kr.get(k,np.nan) if s=="DIST" else np.nan for s,k in zip(A.s,zip(A.pair,A.op))],float); isE,isD=(A.s=="EXH").values,(A.s=="DIST").values
def acct(sk,h=0):
    o=[]
    for n,l in LIM.items():
        k=((A.op>=l[0])&(A.op<l[1])).values; B=A[k]; m=sk[k]; C_=B[~m] if h==0 else B.assign(y=np.where(m,B.y*h,B.y)); kk,e,_=book(C_); i=ind(e,*l); o.append(f"{n} {len(kk)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    return " · ".join(o)
rz=on(z,A.op.values); print("today              ",acct(np.zeros(len(A),bool))); print("half both rally    ",acct(rz&(isE|isD),.5))
for c in(-.1,-.05,0): print(f"EXH A30>={c} skip ",acct(rz&isE&(v>=c)),"| half",acct(rz&isE&(v>=c),.5))
for c in(35,40,45,50): print(f"DIST run>={c} skip  ",acct(rz&isD&(v>=c)))
two=(rz&isE&(v>=-.05))|(rz&isD&(v>=40)); print("both skip          ",acct(two)); print("EXH skip + DIST half",acct(rz&isE&(v>=-.05)|False,0)); 
x=A.assign(y=np.where(rz&isD,A.y*.5,A.y)); m=rz&isE&(v>=-.05); o=[]
for n,l in LIM.items(): k=((A.op>=l[0])&(A.op<l[1])).values; kk,e,_=book(x[k&~m]); i=ind(e,*l); o.append(f"{n} {len(kk)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
print("EXH skip, DIST half in rally"," · ".join(o))
print("\nEXH rule with other rally definitions"); a=A.assign(v=v)[isE]; 
for nm,zz in dict(r3=mk(3),r7=mk(7),r10=mk(10),h3=mk(5,3),h10=mk(5,10),noD1=mk(5,5,False),noUp=mk(5,5,True,False)).items():
    k=on(zz,a.op.values)&(a.op>=Q0).values; b_=k&(a.v>=-.05).values; print(f"{nm:5} skip {g(a.y.values[b_])} P<0 {pneg(a.y.values[b_],a.op.values[b_]):.2f} kept {g(a.y.values[k&~b_])}")
k=on(z,a.op.values)&(a.op<Q0).values; b_=(a.v>=-.05).values; print("older 2020-23 rally: skip",g(a.y.values[k&b_]),"kept",g(a.y.values[k&(a.v<-.05).values]),"unread",g(a.y.values[k&a.v.isna().values]))
k=on(z,a.op.values)&(a.op>=Q0).values; q_=a[k&b_]; print("episodes",[(pd.Timestamp(c.op.min(),unit="ms").strftime("%y-%m"),len(c),round(c.y.mean(),2)) for _,c in q_.sort_values("op").groupby((q_.sort_values("op").op.diff()>14*D).cumsum())]); print("by half",{h:(g(c.y.values),) for h,c in q_.groupby(pd.to_datetime(q_.op,unit="ms").map(lambda t:f"{t.year}H{1+(t.month>6)}"))}); print("top coin share",q_.pair.value_counts().head(3).to_dict(),"coverage in rally",a.v[k].notna().mean().round(2))
out=(~on(z,a.op.values))&(a.op>=Q0).values; print("no rally: >=-.05",g(a.y.values[out&b_]),"<",g(a.y.values[out&~b_]))
