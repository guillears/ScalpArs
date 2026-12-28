# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys,os,json,importlib,multiprocessing as mp,numpy as np,pandas as pd
R=os.getcwd(); S=os.environ["SCRATCH"]; sys.argv=["x",S+"/none",S+"/none"]; sys.path[:0]=[R+"/scripts",R]; ST=importlib.import_module("ENCORE_STOP_2026-12-27"); C=ST.C; MIN,DAY,FEE=ST.MIN,ST.DAY,ST.FEE; H=3600000; INF=10**9
def run(G,q,ft,fr,E,tops,h1=[],nmax=7200):
    t,o,h,l,c,v,tb=(G[k] for k in("t","o","h","l","c","qv","tb")); n=min(len(t),q+nmax); N=n-q; E=o[q]*1.001 if E is None else E
    px_at=lambda s:E*(100-s+FEE)/(100-FEE); atr=ST.S130.atr1h(dict(t=t,h=h,l=l,c=c)); pk=np.maximum.accumulate(np.r_[E,h[q:n]])[:-1]; best=np.maximum.accumulate(np.r_[E,h[q:n]])[1:]; gain=(best/E-1)*100; gp=(pk/E-1)*100; lo,op,hi=l[q:n],o[q:n],h[q:n]
    def book(i,px,slip=.999):
        px*=slip; m=(ft>t[q])&(ft<=t[q+i]+MIN-1); f=-sum(r*o[min(np.searchsorted(t,x),n-1)]/E*100 for x,r in zip(ft[m],fr[m])); return (px/E-1)*100-FEE-FEE*px/E+f
    cv,cb=np.r_[0,np.cumsum(v)],np.r_[0,np.cumsum(tb)]; net=lambda i,k:2*(cb[i+1]-cb[max(i+1-k,0)])-(cv[i+1]-cv[max(i+1-k,0)])
    e=np.nonzero((t[q:n]+MIN)%(15*MIN)==0)[0]; nh=np.r_[True,best[1:]>best[:-1]]; last=np.maximum.accumulate(np.where(nh,np.arange(N),0)); fade=INF
    for x in e[e>=29]:
        i=q+x
        if gain[x]>=30 and x-last[x]<15 and c[i]>c[max(i-720,0)] and net(i,240)<.5*(net(i,480)-net(i,240)) and net(i,480)-net(i,240)>0: fade=int(x); break
    hh=[b for b in h1 if b[0]+H>t[q]-400*H and b[0]+H<=t[0]]; k1=np.nonzero((t[:n]+MIN)%H==0)[0]; Hh=np.array([[b[0],b[4]] for b in hh]+[[t[i]+MIN-H,c[i]] for i in k1]); g=ST.ema(Hh[:,1],20); jh=np.searchsorted(t,Hh[:,0].astype("int64")+H-MIN); ok=(jh>=q)&(jh<n)&(Hh[:,1]<E)&(Hh[:,1]<g); z=jh[ok]; sig=int(z[0])-q if len(z) else INF
    def ex(k=5,tp=None,lock=None):
        line=np.fmax(pk-k*atr[q:n],px_at(10))
        if lock: line=np.where(gp>=lock[0],np.fmax(line,px_at(-lock[1])),line)
        z=np.nonzero(lo<=line)[0]; a=z[0] if len(z) else INF; b=min(sig,fade); u=INF
        if tp is not None: z=np.nonzero(hi>=tp)[0]; u=z[0] if len(z) else INF
        if u<a and u<=b: return book(u,max(tp,op[u]),1.0)
        if a<INF and a<=b: return book(a,min(line[a],op[a]))
        return book(b+1,op[b+1]) if b+1<N else book(N-1,c[n-1])
    r={"TODAY":ex(),"best":gain.max()}
    for p in(10,15,20,25): r[f"TP+{p}"]=ex(tp=E*(1+p/100))
    r["trail3"]=ex(3); r["trail2"]=ex(2); r["lock10>0"]=ex(lock=(10,0)); r["lock15>5"]=ex(lock=(15,5))
    for A_ in(10,12,15,18,20,25):
        for B_ in(0,3,5,7,10):
            if B_<A_-2: r[f"L{A_}>{B_}"]=ex(lock=(A_,B_))
    for X,T in tops.items(): r[f"TOP{X}"]=ex(tp=T) if T and T>=E*1.05 else r["TODAY"]
    return r
KD=json.load(open(S+"/lvl_1d.json"))
def tops(p,et):
    t0=et//DAY*DAY; k=[z for z in KD.get(p,[]) if z[0]<t0]; return {X:max([z[1] for z in k if z[0]>=t0-X*DAY],default=None) for X in(30,90,180)}
def job(a):
    p,te,et=a; x=C.k1m(p,te-2*DAY,te+10*DAY); x=C.grid(x,max(te-2*DAY,int(x["t"][0])),min(te+10*DAY,int(x["t"][-1])+MIN)); G=dict(t=x["t"],o=x["o"],h=x["h"],l=x["l"],c=x["c"],qv=x["qv"],tb=x["tbq"]); ft,fr=C.funding(p); return dict(pair=p,ent_t=et,**run(G,int(np.searchsorted(G["t"],et)),ft,fr,None,tops(p,et)))
if __name__=="__main__":
    d=pd.read_pickle(S+"/lvl2d_q.pkl")[["pair","ent_t","era","y","age"]]; te=pd.read_pickle(S+"/room_d.pkl")[["pair","ent_t","te"]]; d=d.merge(te,on=["pair","ent_t"])
    with mp.Pool(5) as P: w=pd.DataFrame(P.map(job,[(r.pair,int(r.te),int(r.ent_t)) for r in d.itertuples()],chunksize=4))
    d=d.merge(w,on=["pair","ent_t"]); print("parity",(d.TODAY-d.y).abs().max(),len(d)); d.to_pickle(S+"/fe3.pkl")
    sys.exit()
    import glob; ages=dict(zip([1797717607000,1797638107000,1797520506000,1796699107000,1796231106000,1798305307000],[456,1,36,53,1,180])); rr=[]
    for f in sorted(glob.glob(R+"/reports/ENCORE_STOP_2026-12-27_data/real_*USDT_*.pkl")):
        p,ts=os.path.basename(f)[5:-4].split("_"); ts=int(ts)
        if ts not in ages: continue
        G,ft,fr,e=pd.read_pickle(f); q=int(np.searchsorted(G["t"],ts//MIN*MIN)); rr.append(dict(pair=p,ent_t=ts,age=ages[ts],b="LIVE" if ts>1798000000000 else "B28",**run(G,q,np.array(ft),np.array(fr),e if np.isscalar(e) else None,tops(p,ts))))
    r=pd.DataFrame(rr); r.to_pickle(S+"/fe3_r.pkl"); print(r.round(1).to_string())
