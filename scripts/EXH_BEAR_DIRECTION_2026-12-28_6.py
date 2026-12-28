# Study record (DECISION_LOG 867 / 868): B28, live, refused signals, DIST. Reads the session's scratch data (SCRATCH); modules bd1 … bd14 are these files under their scratch names.
import os,sys,json,time,urllib.request,numpy as np,pandas as pd; from multiprocessing import Pool; S=os.environ["SCRATCH"]; M5=300000; D=86400000
import bd9,bd1,ox2,frenzy_ta_build as TB
def btc():
    n=TB.load("BTCUSDT"); n=np.c_[tuple(np.asarray(q,float) for q in n[:6])]; a=int(n[-1,0])+M5; out=[]
    while a<time.time()*1000-M5:
        x=json.load(urllib.request.urlopen(f"https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=5m&startTime={a}&limit=1000",timeout=20)); time.sleep(.3)
        if not x: break
        out+=[[float(v) for v in r[:6]] for r in x]; a=x[-1][0]+M5
    h=np.load("reports/HIGH_ATR_2026-11-18_data/k5m/BTCUSDT.npy")[:,:6].astype(float); o=ox2.ld("BTCUSDT"); r=o[7]; o=np.c_[tuple(np.asarray(q,float)[r] for q in o[:6])]; o=o[o[:,0]<h[0,0]]; h=h[h[:,0]<n[0,0]]; z=np.r_[o,h,n,np.array(out)[:-1]]; print("BTC to",pd.to_datetime(z[-1,0],unit="ms"),"gaps",(np.diff(z[:,0])!=M5).sum()); return z
if __name__=="__main__":
    z=btc(); np.save(S+"/btcall.npy",z); B=(z[:,0].astype("int64"),*[z[:,i] for i in range(1,6)]); st=lambda y:f"{len(y)}·{(y>0).mean()*100:.0f}%·{y.mean():+.2f}" if len(y) else "0"
    # real
    r=pd.read_pickle(S+"/ee1b.pkl")["EXHR"][["pair","te","y","src"]]; w=pd.read_pickle(S+"/bd5w.pkl")[["pair","te","b0","d60"]]; r=r.merge(w,on=["pair","te"],how="left"); g=pd.read_pickle(S+"/brlog.pkl"); at=lambda t,k:(lambda q:q.bear.iloc[-1] if len(q) else np.nan)(g[(g.t<=t-k*60000)&(g.t>t-k*60000-600000)])
    m=r.b0.isna(); r.loc[m,"b0"]=[at(t,0) for t in r.te[m]]; r.loc[m,"d60"]=r.b0[m]-[at(t,60) for t in r.te[m]]; f=bd9.feats(*B,r.te.values.astype("int64")//M5*M5); r["r4"]=f.ret4_1h.values; r["atr"]=f.atrp_1h.values; r["a15"]=f.atrp_15m.values; r["R"]=(r.d60<=-5)&(r.r4>=.25)&(r.atr>=.75)
    for s,q in r.groupby("src"): print(s,"all",st(q.y),"| REVERSAL",st(q.y[q.R]),"rest",st(q.y[~q.R]),"| ATR>=.75:",(q.atr>=.75).sum(),"ATR median",q.atr.median().round(2),"| fall&up any ATR",st(q.y[(q.d60<=-5)&(q.r4>=.25)]))
    print(r[r.R|(r.src=="LIVE")].assign(t=pd.to_datetime(r.te,unit="ms")).drop(columns="te").round(2).to_string())
    for a in(.5,.6,.7): q=r[(r.d60<=-5)&(r.r4>=.25)&(r.atr>=a)]; print("ATR>=",a,{s:st(x.y) for s,x in q.groupby("src")})
    # independent signals
    o=pd.read_pickle(S+"/ox3.pkl"); o=o[(o.gate!="")&(o.gate!="EXH_BEAR80")&o.y.notna()][["pair","te","y","gate"]].assign(k="EXH refused"); A=pd.read_pickle(S+"/wb.pkl"); x=A[A.s=="DIST"][["pair","op","y"]].rename(columns=dict(op="te")).assign(k="DIST"); G=pd.concat([o,x],ignore_index=True); G["te"]=G.te.astype("int64"); G=G.sort_values("te").reset_index(drop=True); b=G.te.values//M5*M5-M5; new=G.te.values>=bd1.CUT+20*D
    pn=sorted({q[:-4] for d in TB.K5M_SRC if os.path.isdir(d) for q in os.listdir(d) if q.endswith("USDT.csv") and q.isascii()}); po=sorted({q[:-4] for d,_,_ in ox2.KS if os.path.isdir(d) for q in os.listdir(d) if q.endswith("USDT.csv") and q.isascii()}); G["b0"]=np.nan; G["b60"]=np.nan
    with Pool(6) as P_:
        for era,mm,ps in(("new",new,pn),("old",~new,po)):
            T=np.unique(np.r_[b[mm],b[mm]-12*M5]); q=dict(zip(T,bd1.br(T,era,P_,ps))); G.loc[mm,"b0"]=[q[v] for v in b[mm]]; G.loc[mm,"b60"]=[q[v-12*M5] for v in b[mm]]
    f=bd9.feats(*B,G.te.values//M5*M5); G["r4"],G["atr"]=f.ret4_1h.values,f.atrp_1h.values; G["R"]=(G.b0-G.b60<=-5)&(G.r4>=.25)&(G.atr>=.75); per=np.select([G.te<1675382400000,G.te<1738540800000],["20-23","23-25"],"25-26")
    for k,q in G.groupby("k"): print("\n"+k,"REVERSAL",st(q.y[q.R]),"rest",st(q.y[~q.R]),"| BTC 4h>=.5",st(q.y[q.R&(q.r4>=.5)]),">=1",st(q.y[q.R&(q.r4>=1)]),"|",{p:(st(q.y[q.R&(per[q.index]==p)]),st(q.y[~q.R&(per[q.index]==p)])) for p in("20-23","23-25","25-26")})
    G.to_pickle(S+"/bd12.pkl"); r.to_pickle(S+"/bd12r.pkl"); now=bd9.feats(*B,np.array([B[0][-1]+M5])); h=np.arange(B[0][-1]//3600000*3600000-60*D,B[0][-1],3600000); q=bd9.feats(*B,h); print("BTC 1h ATR now",now.atrp_1h.round(2).tolist(),"share of last 60 days with ATR>=.75:",(q.atrp_1h>=.75).mean().round(2),"and up:",((q.atrp_1h>=.75)&(q.ret4_1h>=.25)).mean().round(2))
