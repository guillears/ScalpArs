# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from su1 import *; from multiprocessing import Pool
W=A[A.op>=Q0]; SH=W[W.s.isin(["DIST","EXH"])]; hh=U.index.values
def mk(r=5,h=5,d1=True,up=True): 
    z=(U.r7>=r)&(U.h90>=-h); z=z&U.d1 if d1 else z; return z&U.up if up else z
def diff(a,m,n=3000):
    dd=a.op.values//D; u=np.unique(dd); j=np.searchsorted(u,dd); T=np.zeros((len(u),4)); y=a.y.values
    np.add.at(T[:,0],j[m],y[m]); np.add.at(T[:,1],j[m],1); np.add.at(T[:,2],j[~m],y[~m]); np.add.at(T[:,3],j[~m],1); s=T[rg.integers(0,len(u),(n,len(u)))].sum(1); return ((s[:,0]/s[:,1]-s[:,2]/s[:,3])<0).mean()
LIM={"25-26":(B0,B1),"23-25":(Q0,B0)}; 
def acc(z,h,which=("DIST","EXH")):
    o=[]
    for n,l in LIM.items():
        B=A[(A.op>=l[0])&(A.op<l[1])]; m=on(z,B.op.values)&B.s.isin(which).values; C_=B[~m] if h==0 else B.assign(y=np.where(m,B.y*h,B.y)); kk,e,_=book(C_); i=ind(e,*l); o.append(f"{n} {len(kk)} {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    return " · ".join(o)
if __name__=="__main__":
    for nm,z in dict(SLOW=mk(),r3=mk(3),r7=mk(7),r10=mk(10),h3=mk(5,3),h10=mk(5,10),noD1=mk(5,5,False),noUp=mk(5,5,True,False),**{"r3h10":mk(3,10),"only r5&h5":mk(5,5,False,False)}).items():
        m=on(z,SH.op.values); o=[]
        for s_ in("DIST","EXH"): a=SH[SH.s==s_]; k=on(z,a.op.values); o.append(f"{s_} {g(a.y.values[k])} vs {a.y.values[~k].mean():+.2f}")
        print(f"{nm:11}",*o,f"| SHORTS {g(SH.y.values[m])} vs {g(SH.y.values[~m])} P(in<out) {diff(SH,m):.3f} episodes {nep(SH.op.values[m])} | skip {acc(z,0)} | half {acc(z,.5)}")
    z=mk(); print("today",acc(z,1)); print("EXH only skip",acc(z,0,("EXH",)),"half",acc(z,.5,("EXH",)))
    v=z.values.astype(bool); k0=np.searchsorted(hh,Q0); vv=v[k0:]; ix=np.clip((SH.op.values//H*H-H-hh[k0])//H,0,len(vv)-1); y=SH.y.values; ob=y[vv[ix]].mean()-y[~vv[ix]].mean(); nl=[]
    for sh in rg.integers(480,len(vv)-480,4000): q_=np.roll(vv,sh)[ix]; nl.append(y[q_].mean()-y[~q_].mean())
    print("shift null: diff",ob.round(2),"p",(np.array(nl)<=ob).mean().round(3))
    SH=SH.assign(m=on(z,SH.op.values)); print("half-years", {h:(g(x.y.values[x.m]),round(x.y[~x.m].mean(),2)) for h,x in SH.groupby(pd.to_datetime(SH.op,unit="ms").map(lambda t:f"{t.year}H{1+(t.month>6)}")) if x.m.any()})
    x=SH[SH.m].sort_values("op"); ep=(x.op.diff()>14*D).cumsum(); print("episodes",[(pd.Timestamp(c.op.min(),unit="ms").strftime("%y-%m-%d"),len(c),round(c.y.mean(),2)) for _,c in x.groupby(ep)])
    for s_ in("HT","WILLY","ENCORE"): a=W[W.s==s_]; k=on(z,a.op.values); print(s_,g(a.y.values[k]),"vs",g(a.y.values[~k]))
    old=A[(A.s=="EXH")&(A.op<Q0)]; k=on(z,old.op.values); print("EXH 2020-23",g(old.y.values[k]),"vs",g(old.y.values[~k])); print("path: state now",bool(z.iloc[-1]),"daily up now",bool(U.d1.iloc[-1]))
