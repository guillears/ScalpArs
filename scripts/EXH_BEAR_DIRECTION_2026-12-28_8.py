# Study record (DECISION_LOG 867 / 868): the engine's code vs the study. Reads the session's scratch data (SCRATCH); modules bd1 … bd14 are these files under their scratch names.
# engine code vs study on every backtest signal
import os,sys,numpy as np,pandas as pd; S=os.environ["SCRATCH"]; sys.path.insert(0,"."); from services import exhaustion as X; from config import trading_config as tc; H=3600000
K,f,per=pd.read_pickle(S+"/bd10.pkl"); z=np.load(S+"/btcall.npy"); t=z[:,0].astype("int64")//H; u,i=np.unique(t,return_index=True); h=np.c_[u*H,z[i,1],np.maximum.reduceat(z[:,2],i),np.minimum.reduceat(z[:,3],i),z[np.r_[i[1:],len(z)]-1,4]]; ix={int(a):n for n,a in enumerate(h[:,0])}; E=[];d=[]
for te,b0,b60,r,a in zip(K.te.astype("int64"),K.b0,K.b60,f.ret4_1h,f.atrp_1h):
    hc=te//H*H; n=ix[hc-H]; x=X.btc_reversal_inputs(h[max(0,n-498):n+1].tolist(),hc); d.append((abs(x["r4"]-r),abs(x["atr"]-a))); E.append(X.reversal_block(x,b0-b60,"FRENZY",tc.thresholds)[0] is not None)
E=np.array(E); R=((K.b0-K.b60<=-5)&(f.ret4_1h>=.25)&(f.atrp_1h>=.75)).values; print("signals",len(E),"engine blocks",E.sum(),"study",R.sum(),"different",(E!=R).sum(),"max diff r4/atr",np.max(d,0),"blocked avg",K.y[E].mean().round(2))
