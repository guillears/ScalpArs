# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,os,json; S=os.environ["SCRATCH"]; sys.path.insert(0,S); import fe,numpy as np,pandas as pd; from multiprocessing import Pool; C,MIN,DAY=fe.C,fe.MIN,fe.DAY
def ht(a):
    p,te,y=a
    try:
        x=C.k1m(p,te,te+DAY+3600000); t,o,h,l=(np.asarray(x[k]) for k in("t","o","h","l")); k=(t>=te-MIN); t,o,h,l=t[k],o[k],h[k],l[k]; E=o[0]
        z=np.nonzero(h>=E*1.0595)[0] if y>4 else (np.nonzero(l<=E*.9615)[0] if y<-3 else []); return int(t[z[0]]) if len(z) else te+DAY
    except Exception as e: return -1
if __name__=="__main__":
    F=pd.read_pickle(S+"/hw_f.pkl")["b"]; F=F[~((F.b_adx<=20)&(F.c_rng24<=40))]; 
    with Pool(5) as P: xt=P.map(ht,list(zip(F.pair,F.te.astype("int64"),F.y)))
    H=pd.DataFrame(dict(s="HT",pair=F.pair.values,op=F.te.values.astype("int64"),cl=xt,y=F.y.values)); print("HT",len(H),"bad",(H.cl<0).sum(),"at 24h",(H.cl-H.op>=DAY).sum(),"mean",H.y.mean()); H.loc[H.cl<0,"cl"]=H.op+6*3600000
    w=pd.read_pickle(S+"/we_A.pkl"); w=w[(w.s=="W")&(w.b=="BT")]; B=pd.read_csv("reports/BASELINE_TRADES_WILLY_HT_2026-11-18.csv",low_memory=False); B=B[B.sleeve=="FRENZY_WILLY"]; m=w.merge(B[["pair","entry_ms","exit_ms","net"]],left_on=["pair","te"],right_on=["pair","entry_ms"],how="left"); print("WILLY",len(w),"matched",m.exit_ms.notna().sum(),"max |y-net|",(m.y-m.net).abs().max(),"n diff",((m.y-m.net).abs()>.05).sum()); m["exit_ms"]=m.exit_ms.fillna(m.te+6*3600000)
    W=pd.DataFrame(dict(s="WILLY",pair=m.pair,op=m.te.astype("int64"),cl=m.exit_ms.astype("int64"),y=m.y))
    T=pd.read_pickle(S+"/tp3.pkl"); X=pd.concat([T["B"][["pair","te","x","y"]],T["G"][["pair","te","x","y"]]]); print("EXH",len(X),X.y.isna().sum(),"max y",X.y.max(),[round(T[k].y.mean(),2) for k in "BG"]); X=pd.DataFrame(dict(s="EXH",pair=X.pair,op=X.te.astype("int64"),cl=X.x.astype("int64"),y=X.y))
    d=pd.read_pickle(S+"/dd.pkl"); f=pd.read_pickle(S+"/dF.pkl"); ec=["eth_ret24h"]; f=f.reset_index(drop=True); d=d.reset_index(drop=True); z=(f["btc_1h_adx"]<=20)&(f[ec[0]]<=-.5); print("DIST skip",z.sum(),d.y[z].mean(),"keep",(~z).sum(),d.y[~z].mean()); d=d[~z]; Dd=pd.DataFrame(dict(s="DIST",pair=d.pair,op=d.te.astype("int64"),cl=d["CAP_F24_5|x"].astype("int64"),y=d.y))
    e=pd.read_pickle(S+"/es3.pkl"); E=pd.DataFrame(dict(s="ENCORE",pair=e.pair,op=e.ent_t.astype("int64"),cl=(e.ent_t+e["1h EMA20_h"]*3.6e6).astype("int64"),y=e["1h EMA20"])); q=pd.read_pickle(S+"/fe3.pkl"); tk=pd.read_pickle(S+"/tk.pkl"); tk=tk[tk.ch].set_index(["pair","ent_t"]).ex_t; q["yl"]=np.where(q.age>=90,q["L15>5"],q.TODAY); E=E.merge(q[["pair","ent_t","yl"]].rename(columns={"ent_t":"op"}),on=["pair","op"]); E["cll"]=[int(tk.get((p,o),c)) for p,o,c in zip(E.pair,E.op,E.cl)]
    A=pd.concat([H,W,X,Dd,E],ignore_index=True); A["yl"]=A.yl.fillna(A.y); A["cll"]=A.cll.fillna(A.cl).astype("int64"); A.to_pickle(S+"/wb.pkl"); print(A.assign(o=pd.to_datetime(A.op,unit="ms"),hold=(A.cl-A.op)/3.6e6).groupby("s").agg(n=("y","size"),avg=("y","mean"),a=("o","min"),b=("o","max"),hmed=("hold","median"),hmin=("hold","min"),hmax=("hold","max")).round(2).to_string()); print("nan",A.isna().sum().to_dict())
