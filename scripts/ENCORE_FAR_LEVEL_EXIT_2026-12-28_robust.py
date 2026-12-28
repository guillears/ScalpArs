# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import pandas as pd,numpy as np,sys; S=sys.argv[1]; D=86400000; d=pd.read_pickle(S+"/fe3.pkl"); rng=np.random.default_rng(11); ERA=["2021-24","2025","2026"]
di=(d.ent_t//D-(d.ent_t//D).min()).values; nd=di.max()+1
def dc(y,x=.609375):
    g=np.bincount(di,weights=np.asarray(y)*x/100,minlength=nd); w=np.r_[1,np.cumprod(1+g)]; return (w[-1]**(1/nd)-1)*100,(w/np.maximum.accumulate(w)-1).min()*100
b=dc(d.TODAY); E=[(d.era==e).values for e in ERA]
print("arm>stop at age>=90: d per trade, eras, w/o3, dcr, dd")
L=[c for c in d if c[0]=="L" and ">" in c]
for A in(60,90,120,180):
    m=(d.age>=A).values; print("X",A,m.sum());
    for x in(L if A==90 else [c for c in("L15>3","L15>5","L15>7","L20>5","L12>5")]):
        dl=(d[x]-d.TODAY).values; g=dl[m]; u=dc(np.where(m,d[x],d.TODAY)); print(f"  {x:7s} {g.mean():+.2f} | "+" / ".join(f"{dl[m&e].mean():+.1f}" for e in E)+f" | w/o3 {np.sort(g)[:-3].mean():+.2f} | {b[0]:+.3f}->{u[0]:+.3f} DD {b[1]:.0f}->{u[1]:.0f} | changed {(abs(g)>.01).sum()} helped {(g>.01).sum()} hurt {(g<-.01).sum()} worst {g.min():+.0f} best {g.max():+.0f}")
C=["TP+10","TP+15","TP+20","TP+25","trail3","trail2","lock10>0","lock15>5"]; DL={x:(d[x]-d.TODAY).values for x in C}
def anyp(age):
    n=[]
    for A in(30,90,180):
        m=age>=A
        for x in C+[f"TOP{A}"]:
            dl=DL.get(x); dl=(d[x]-d.TODAY).values if dl is None else dl; g=dl[m]
            if all(dl[m&e].mean()>0 for e in E) and np.sort(g)[:-3].mean()>0 and dc(np.where(m,d[x],d.TODAY))[0]>b[0]: n.append((A,x,round(g.mean(),2)))
    return n
print("real passes",anyp(d.age.values)); h=0;k15=0
for _ in range(1000):
    a=d.age.values.copy()
    for e in E: i=np.where(e)[0]; a[i]=rng.permutation(a[i])
    p=anyp(a); h+=bool(p); k15+=any(x=="lock15>5" for _,x,_ in p)
print("shuffles with any pass",h/1000,"of which lock15",k15/1000)
m=(d.age>=90).values; ch=m&(abs(d["L15>5"]-d.TODAY)>.01).values; q=d[ch]; print("pessimistic -0.5:",(np.where(ch,d["L15>5"]-.5,d.TODAY)-d.TODAY)[m].mean().round(2)); print(q.assign(t=pd.to_datetime(q.ent_t,unit="ms").dt.strftime("%y-%m"),dl=q["L15>5"]-q.TODAY)[["t","TODAY","L15>5","best","dl"]].round(1).sort_values("dl").to_string())
print("age<90 same lock",(d["L15>5"]-d.TODAY)[~m].mean().round(2));
for lo,hi in((0,30),(30,90),(90,180),(180,1e9),(np.inf,np.inf)): z=(d.age>=lo)&((d.age<hi) if hi!=lo else True); print(lo,hi,z.sum(),(d["L15>5"]-d.TODAY)[z].mean().round(2))
