# Study record (reports/ENCORE_LEVEL_AGE_2026-12-28.md, Addendum 1): argument = the session scratch folder with the inputs, not kept.
import pandas as pd,numpy as np,sys; S=sys.argv[1]; D=86400000; q=pd.read_pickle(S+"/lvl2d_q.pkl"); W=pd.read_pickle(S+"/we_F.pkl"); H=pd.read_pickle(S+"/hw_f.pkl")
f=lambda x:f"{len(x):3d} {(x.y>0).mean() if len(x) else 0:4.0%} {x.y.mean() if len(x) else 0:+6.2f} big{(x.y>=30).sum()}"; ERA=["2021-24","2025","2026"]
def dcr(x,a,X=.609375,t="ent_t"):
    da=a[t]//D; g=(x.y*X/100).groupby(x[t]//D).sum().reindex(range(int(da.min()),int(da.max())+1),fill_value=0).values; w=np.r_[1,np.cumprod(1+g)]; return f"{(w[-1]**(1/len(g))-1)*100:+.2f} DD{(w/np.maximum.accumulate(w)-1).min()*100:.0f} wd{g.min()*100:.0f}"
def sh(n,m):
    m=m.fillna(False) if hasattr(m,"fillna") else m; print(f"{n:34s} skip {f(q[m])} | keep {f(q[~m])}");
    for e in ERA: a=q.era==e; print("      ",e,"skip",f(q[a&m]),"| keep",f(q[a&~m]),"|",dcr(q[a],q[a]),"->",dcr(q[a&~m],q[a]))
    print("       ALL",dcr(q,q),"->",dcr(q[~m],q))
sh("A: BTC<EMA20 & buy4>50",(q.b_ve20<=0)&(q.c_buy4>50)); sh("BTC<EMA20 alone",q.b_ve20<=0); sh("buy4>50 alone",q.c_buy4>50); sh("BTC<EMA20 & buy4<=50",(q.b_ve20<=0)&(q.c_buy4<=50))
print("\nneighbours")
for v in(-.25,-.1,0,.1,.25):
    for b in(49,50,51,52): m=(q.b_ve20<=v)&(q.c_buy4>b); print(v,b,f(q[m]),"|"," / ".join(f"{len(q[m&(q.era==e)])} {q[m&(q.era==e)].y.mean():+.1f}" for e in ERA),"|",dcr(q[~m],q))
for p in("ema50 1h",): m=(q.b_ve50<=0)&(q.c_buy4>50); print("EMA50 1h",f(q[m]),"/",[round(q[m&(q.era==e)].y.mean(),1) for e in ERA])
print("distinct days",(q.ent_t[(q.b_ve20<=0)&(q.c_buy4>50)]//D).nunique(),"pairs",q.pair[(q.b_ve20<=0)&(q.c_buy4>50)].nunique())
print("\nREAL ENCORE"); r=W[(W.s=="E")&(W.b!="BT")]; print(r.assign(t=pd.to_datetime(r.te,unit="ms"))[["b","pair","t","y","b_ve20","c_buy4"]].round(2).to_string())
print("\nWILLY");
for b in W.b.unique(): w=W[(W.s=="W")&(W.b==b)]; m=(w.b_ve20<=0)&(w.c_buy4>50); print(b,"skip",f(w[m]),"keep",f(w[~m]))
for k,h in H.items():
    print("HT",k,"cols ok",{"b_ve20","c_buy4"}<=set(h));
    if {"b_ve20","c_buy4"}<=set(h):
        for g,x in (h.groupby("src") if "src" in h else [("BT",h)]): m=(x.b_ve20<=0)&(x.c_buy4>50); print("  ",g,"skip",f(x[m]),"keep",f(x[~m]))
