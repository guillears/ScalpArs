# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
import sys; sys.argv=["x",__import__("os").environ["SCRATCH"]]
import os,numpy as np,pandas as pd; S=os.environ["SCRATCH"]; o=pd.read_pickle(S+"/ee1b.pkl"); D=86400000; ms=lambda s:int(pd.Timestamp(s).value//10**6)
import wb1; A=wb1.A
def st(g,y,x,X,a,b):
    if not len(g): return "0 trades"
    d=pd.Series((y*X/100).values).groupby((x//D).values).sum().reindex(range(ms(a)//D,ms(b)//D+1),fill_value=0).values; e=np.r_[1,np.cumprod(1+d)]
    return f"{len(g)}·{(y>0).mean():.0%}·{y.mean():+.2f}·{(e[-1]**(1/len(d))-1)*100:+.2f}%/d DD{(e/np.maximum.accumulate(e)-1).min()*100:.0f} wd{d.min()*100:.0f}"
def ba(z,c,X,a,b): f=z[c+"|x"]>0; return st(z,z.y,z.ex,X,a,b)+"  ->  "+st(z,z.y+z[c].fillna(0),z.ex.where(~f,z[c+"|x"]),X,a,b)+f"  | fired {f.sum()}: saved {(f&(z.y<-2)).sum()} cut {(f&(z.y>4)).sum()}"
for s,X in(("HT",1.4625),("EXH",.609375)):
    r=o[s+"R"]; z=o[s]; P=[("BT 2023-02..25-02",z[(z.te>=ms("2023-02-03"))&(z.te<ms("2025-02-03"))],"2023-02-03","2025-02-02"),("BT 2025-26",z[z.te>=ms("2025-02-03")],"2025-02-03","2026-11-17"),("MASTER",r[r.src=="MASTER"],"2026-10-30","2026-11-17"),("B28",r[r.src=="B28"],"2026-11-18","2026-12-22"),("LIVE",r[r.src=="LIVE"],"2026-12-22","2026-12-28")]
    for c in("1mE20|BEST4","5mE20|BEST4","5mE50|BEST4"):
        print("\n",s,c); [print(f"  {n:18}",ba(q,c,X,a,b)) for n,q,a,b in P if len(q)]
# whole account 23-25 and 25-26 with both sleeves on the rule
for c in("1mE20|BEST4","5mE20|BEST4","5mE50|BEST4"):
    m={(s,p,t):(d,x) for s in("HT","EXH") for p,t,d,x in zip(o[s].pair,o[s].te,o[s][c],o[s][c+"|x"]) if x>0}
    for a,b in(("2023-02-03","2025-02-03"),("2025-02-03","2026-11-14")):
        g=A[(A.op>=ms(a))&(A.op<ms(b))].copy(); k,e,_=wb1.book(g); q=[m.get(v) for v in zip(g.s,g.pair,g.op)]; h=g.copy(); h["y"]=[y+(v[0] if v else 0) for y,v in zip(g.y,q)]; h["cl"]=[v[1] if v else x for x,v in zip(g.cl,q)]; k2,e2,_=wb1.book(h); print("WHOLE",c,a[:4],wb1.f(k,wb1.ind(e,ms(a),ms(b)))[:75],"->",wb1.f(k2,wb1.ind(e2,ms(a),ms(b)))[:75])
z=o["EXH"]; f=z.best>=4; print("EXH reached +4:",f.sum(),"target",(f&(z.y>4)).sum(),"stop",(f&(z.y<-2)).sum()); z=o["HT"]; f=z.best>=4; print("HT reached +4:",f.sum(),"target",(f&(z.y>4)).sum(),"stop",(f&(z.y<-2)).sum())
for s in("HTR","EXHR"): z=o[s]; f=z.best>=4; print(s,"reached +4",f.sum(),"target",(f&(z.y>4)).sum(),"stop",(f&(z.y<-2)).sum())
