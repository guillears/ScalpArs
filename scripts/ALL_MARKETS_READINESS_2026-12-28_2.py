# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su3 import *
D_=pd.read_pickle(S+"/dq.pkl"); T=pd.read_pickle(S+"/tp3.pkl"); E_=pd.concat([T["G"],T["B"]])
def col(s_,X,c): m={(str(p),int(t)):v for p,t,v in zip(X.pair,X.te,X[c])}; i=A.index[A.s==s_]; return pd.Series([m.get((p,int(o)),np.nan) for p,o in zip(A.pair[i],A.op[i])],index=i).reindex(A.index)
r24=col("DIST",D_,"ret24h_pct"); a30=col("EXH",E_,"A30"); op=A.op.values; R=pd.Series(on(mk().astype(bool),op),index=A.index); nh=pd.Series(on(N["nath"].astype(float).rolling(72,min_periods=1).max()>0,op),index=A.index)
d=A.s=="DIST"; e=A.s=="EXH"; w=(A.op>=int(pd.Timestamp("2025-10-01").value//10**6))&(A.op<int(pd.Timestamp("2025-10-09").value//10**6))
O={"today":A.y>1e9,"DIST off rally":d&R,"DIST off new highs":d&nh,"DIST off rally or new highs":d&(R|nh),"DIST skip coin>=30% rally":d&R&(r24>=30),"DIST skip coin>=25% rally":d&R&(r24>=25),"EXH A30 rally":e&R&(a30>=-.05),"EXH off rally":e&R}
O["A30 + DIST off rally"]=O["EXH A30 rally"]|O["DIST off rally"]; O["A30 + DIST off new highs"]=O["EXH A30 rally"]|O["DIST off new highs"]; O["A30 + DIST coin>=30%"]=O["EXH A30 rally"]|O["DIST skip coin>=30% rally"]; O["both off rally"]=O["DIST off rally"]|O["EXH off rally"]; O["both off rally or new highs"]=(d|e)&(R|nh)
def go(x):
    o=[]
    for n,(a_,b_) in LIM.items(): k,ev,_=book(x[(x.op>=a_)&(x.op<b_)]); i=ind(ev,a_,b_); o.append((len(k),round(i["dcr"],2),round(i["dd"]),round(i["wd"])))
    return o
for n,m in O.items():
    z=go(A[~m]); z2=go(A[~m&~w]); y=A.y[m&(A.op>=Q0)]; y2=A.y[m&(A.op>=Q0)&~w]; print(f"{n:29} blocked {len(y)} {y.mean():+.2f} (w/o Oct {len(y2)} {y2.mean():+.2f}) | 25-26 {z[0]} 23-25 {z[1]} | Oct removed 25-26 {z2[0]} 23-25 {z2[1]}")
# the deepest falls today: when, which sleeves (what must the bot be ready for)
Cn=pd.read_pickle(S+"/am1.pkl")
for n,(a_,b_) in LIM.items():
    k,ev,_=book(A[(A.op>=a_)&(A.op<b_)]); E=np.r_[1,ev["eq"].values]; t=np.r_[a_,ev.t.values]; used=np.zeros(len(E),bool); print("\nfalls",n)
    for _ in range(5):
        pk=1;best=(0,0,0);p0=0;pk=-1
        for i in range(len(E)):
            if used[i]: pk=-1; continue
            if E[i]>pk: pk=E[i];p0=i
            if E[i]/pk-1<best[0]: best=(E[i]/pk-1,p0,i)
        f_,p,q_=best; used[p:q_+1]=True; c=k[(k.cl>t[p])&(k.cl<=t[q_])]; ct=Cn[(Cn.index>=t[p])&(Cn.index<=t[q_])].value_counts(normalize=True).head(3).round(2).to_dict(); print(f"  {f_*100:.0f}% {pd.Timestamp(t[p],unit='ms').date()} -> {pd.Timestamp(t[q_],unit='ms').date()}",{s:(len(g_),round((g_.y*X0[s]).sum())) for s,g_ in c.groupby("s")},ct)
