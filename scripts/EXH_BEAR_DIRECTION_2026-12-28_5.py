# Study record (DECISION_LOG 867 / 868): the frozen rule: parts, neighbours, concentration, account. Reads the session's scratch data (SCRATCH); modules bd1 … bd14 are these files under their scratch names.
import os,sys,itertools,numpy as np,pandas as pd,wb1; S=os.environ["SCRATCH"]; D=86400000; H=3600000; rng=np.random.default_rng(3); K,f,per=pd.read_pickle(S+"/bd10.pkl"); ms=lambda s:int(pd.Timestamp(s).value//10**6); y=K.y.values; T=K.te.values.astype("int64"); day=T//D
def P(m):
    s=pd.DataFrame(dict(y=y[m],d=day[m])).groupby("d").y.agg(["sum","count"]).values; i=rng.integers(0,len(s),(4000,len(s))); return ((s[i,0].sum(1)/s[i,1].sum(1))<0).mean()
st=lambda m:f"{m.sum()}·{(y[m]>0).mean()*100:.0f}%·{y[m].mean():+.2f}" if m.sum() else "0"
line=lambda n,m:print(f"{n:44}{st(m):17} P {P(m):.2f} rest {y[~m].mean():+.2f} | "+"  ".join(st(m&(per==p)) for p in(0,1,2)))
R4,A1,A15=f.ret4_1h.values,f.atrp_1h.values,f.atrp_15m.values; d=lambda k:(K.b0-K[f"b{k}"]).values; F=lambda x=5,k=60:d(k)<=-x; R=F()&(R4>=.25)&(A1>=.75)
if __name__=="__main__":
    line("REVERSAL (frozen)",R); print("\neach part removed"); line("no share condition",(R4>=.25)&(A1>=.75)); line("share NOT falling",~F()&(R4>=.25)&(A1>=.75)); line("share rising >=5",(d(60)>=5)&(R4>=.25)&(A1>=.75)); line("no BTC up",F()&(A1>=.75)); line("BTC down instead",F()&(R4<0)&(A1>=.75)); line("no ATR",F()&(R4>=.25)); line("ATR < .75",F()&(R4>=.25)&(A1<.75)); line("OFF80 & up & vol",((K.pk>80)&(K.b0<=80)).values&(R4>=.25)&(A1>=.75))
    print("\nneighbours")
    for x in(0,10,15,20,30): line(f"share fall >= {x}",F(x)&(R4>=.25)&(A1>=.75))
    for k in(30,120): line(f"share over {k} min",F(5,k)&(R4>=.25)&(A1>=.75))
    for r in(0,.5,1,1.5): line(f"BTC 4h >= {r}",F()&(R4>=r)&(A1>=.75))
    for a in(.5,.6,.7,.8,.9,1.0): line(f"ATR 1h >= {a}",F()&(R4>=.25)&(A1>=a))
    for a in(.3,.4,.5): line(f"ATR 15m >= {a}",F()&(R4>=.25)&(A15>=a))
    e=np.sort(T[R]); ep=1+(np.diff(e)>12*H).sum(); q=pd.DataFrame(dict(y=y[R],p=K.pair.values[R],d=day[R],m=pd.to_datetime(T[R],unit="ms").to_period("Q").astype(str))); print("\ndays",q.d.nunique(),"episodes (12 h gap)",ep,"coins",q.p.nunique(),"| worst day share of loss",round(q.groupby("d").y.sum().min()/q.y.sum(),2),"worst coin",round(q.groupby("p").y.sum().min()/q.y.sum(),2)); g=q.groupby("m").y.agg(["size","mean","sum"]).round(1); print(g.T.to_string()); dd=q.groupby("d").y.agg(["sum","size"]); print("LOO day worst case mean",round(((q.y.sum()-dd["sum"])/(len(q)-dd["size"])).max(),2),"winners blocked",(q.y>4).sum(),"losers",(q.y<0).sum())
    # account
    A=wb1.A.reset_index(drop=True); ks={(p,int(t)) for p,t in zip(K.pair[R],T[R])}; b=np.array([s=="EXH" and (p,int(t)) in ks for s,p,t in zip(A.s,A.pair,A.op)])
    for a_,b_ in(("2020-07-01","2023-02-03"),("2023-02-03","2025-02-03"),("2023-06-30","2025-02-03"),("2025-02-03","2026-11-14")):
        g=A[(A.op>=ms(a_))&(A.op<ms(b_))]
        for n,sub in(("EXH",g[g.s=="EXH"]),("ACCOUNT",g)):
            if n=="ACCOUNT" and a_<"2023-06": continue
            o=[]
            for z in(sub,sub[~b[sub.index]]): k,ev,_=wb1.book(z); I=wb1.ind(ev,ms(a_),ms(b_)); o.append(f"{len(k)}·{(k.y>0).mean():.0%}·{k.y.mean():+.2f}·{I['dcr']:+.2f}%/d DD{I['dd']:.0f} wd{I['wd']:.0f}")
            print(a_,n,o[0]," -> ",o[1])
