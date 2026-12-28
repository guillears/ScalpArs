# Study record (DECISION_LOG 867 / 868): BEAR80 results and direction alone. Reads the session's scratch data (SCRATCH); modules bd1 … bd14 are these files under their scratch names.
import os,numpy as np,pandas as pd,sys; S=os.environ["SCRATCH"]; D=86400000; rng=np.random.default_rng(5); ms=lambda s:int(pd.Timestamp(s).value//10**6)
G=pd.read_pickle(S+"/bd1.pkl"); K=G[G.set=="K"].copy(); z2=pd.read_pickle(S+"/bd2.pkl"); z2=z2[z2.y.notna()&(z2.bf>=0)&~(z2.age>.7501)]; z1=G[(G.set=="Z")&(G.age<=.7501)]; Z=pd.concat([z1,z2]).copy(); bs=[c for c in G if c[0]=="b" and c[1:].isdigit()]
print("BEAR80-only blocked under today's other gates: old",len(z1),"new",len(z2))
for q in(K,Z):
    for m in(30,60,120,240): q[f"d{m}"]=q.b0-q[f"b{m}"]
    q["pk"]=q[[c for c in bs if int(c[1:])<=120]].max(axis=1); q["turn"]=q.pk-q.b0; q["lo"]=q[[c for c in bs if int(c[1:])<=120]].min(axis=1); q["up"]=q.b0-q.lo; q["per"]=np.select([q.te<ms("2023-02-03"),q.te<ms("2025-02-03")],["20-23","23-25"],"25-26")
def boot(q):
    s=q.y.groupby(q.te//D).agg(["sum","count"]).values
    if len(s)<4: return np.nan
    i=rng.integers(0,len(s),(3000,len(s))); return ((s[i,0].sum(1)/s[i,1].sum(1))<0).mean()
st=lambda q:f"{len(q):4d} {(q.y>0).mean()*100:3.0f}% {q.y.mean():+.2f}" if len(q) else "   0"
def line(n,q): print(f"{n:34} {st(q)} P<0 {boot(q):.2f} | "+" | ".join(f"{p} {st(q[q.per==p])}" for p in("20-23","23-25","25-26")))
print("\nA. BEAR80 blocked (only this filter) vs kept"); line("blocked >80",Z); line("kept <=80",K)
for a,b in((80,85),(85,90),(90,101)): line(f"  {a}-{b}",Z[(Z.b0>a)&(Z.b0<=b)])
hy=lambda q:q.y.groupby(pd.to_datetime(q.te,unit="ms").dt.year.astype(str)+"H"+((pd.to_datetime(q.te,unit="ms").dt.month>6)+1).astype(str)).agg(["size","mean"]).round(2); print(hy(Z).T.to_string())
def acct(a,b,extra):
    q=K[["te","ex","y"]].assign(s=0); q=pd.concat([q,Z[["te","ex","y"]].assign(s=1)]) if extra else q; q=q[(q.te>=a)&(q.te<b)]; d=(q.y*.609375/100).groupby((q.ex//D).astype("int64")).sum().reindex(range(a//D,b//D+1),fill_value=0).values; e=np.r_[1,np.cumprod(1+d)]; return f"{len(q)} · {(q.y>0).mean():.0%} · {q.y.mean():+.2f} · {(e[-1]**(1/len(d))-1)*100:+.3f}%/d DD{(e/np.maximum.accumulate(e)-1).min()*100:.0f} wd{d.min()*100:.0f}"
for a,b in(("2020-07-01","2023-02-03"),("2023-02-03","2025-02-03"),("2025-02-03","2026-11-17")): print(a,"filter OFF",acct(ms(a),ms(b),1)," -> ON",acct(ms(a),ms(b),0))
print("\nB. direction, kept trades")
for m in(30,60,120,240):
    for n,f in((f"d{m} falling <=-5",K[f"d{m}"]<=-5),(f"d{m} flat",K[f"d{m}"].abs()<5),(f"d{m} rising >=5",K[f"d{m}"]>=5)): line(n,K[f])
for x in(5,10,15,20,30): line(f"TURN >= {x} under 2h high",K[K.turn>=x]); line(f"   rest",K[K.turn<x])
for x in(5,10,15,20): line(f"TURN >= {x}, high >= 65",K[(K.turn>=x)&(K.pk>=65)])
line("HOLO: high>=65, now 60-80, turn>=5",K[(K.pk>=65)&(K.b0>=60)&(K.turn>=5)])
print("\nC."); w=(K.b0>=60)
for n,f in(("60-80 rising60",w&(K.d60>=5)),("60-80 flat60",w&(K.d60.abs()<5)),("60-80 falling60",w&(K.d60<=-5)),("40-60 rising60",(K.b0>=40)&(K.b0<60)&(K.d60>=5)),("40-60 falling60",(K.b0>=40)&(K.b0<60)&(K.d60<=-5)),("<40 rising60",(K.b0<40)&(K.d60>=5)),("<40 falling60",(K.b0<40)&(K.d60<=-5)),("60-80 new 2h high",w&(K.turn<=0)),("60-80 not at high",w&(K.turn>0))): line(n,K[f])
for n,f in((">80 rising60",Z.d60>=5),(">80 flat60",Z.d60.abs()<5),(">80 falling60",Z.d60<=-5),(">80 turn>=5",Z.turn>=5),(">80 at 2h high",Z.turn<=0),(">80 rising30",Z.d30>=5),(">80 rising30 no",Z.d30<5)): line(n,Z[f])
K.to_pickle(S+"/bd3K.pkl"); Z.to_pickle(S+"/bd3Z.pkl")
