# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys; exec(open(sys.argv[1]+"/am2.py").read().split('O={"today"')[0])
z=mk().astype(bool); m=(d&R)|(e&R&(a30>=-.05)); dy={}
for n,(a_,b_) in LIM.items():
    x=A[(A.op>=a_)&(A.op<b_)]; k0,e0,_=book(x); k1,e1,_=book(x[~m[x.index]]); print("\n##",n,"days",(b_-a_)//D)
    for s_ in("HT","WILLY","ENCORE","EXH","DIST"):
        o=[]
        for src,k in((x,k0),(x[~m[x.index]],k1)):
            y=k.y[k.s==s_].values; aa=src[src.s==s_]
            if not len(aa): o.append("0"); continue
            kk,ev,_=book(aa); i=ind(ev,a_,b_); o.append(f"{g(y)} | alone {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
        print(f"{s_:7}",o[0]," -> ",o[1])
    for l,k,ev in(("ALL before",k0,e0),("ALL after",k1,e1)): i=ind(ev,a_,b_); print(l,g(k.y.values),f"{i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f}")
    h=z[(z.index>=a_)&(z.index<b_)]; t=h.index[h].values; print("rally hours",len(t),"= days",round(len(t)/24,1),"of",round(len(h)/24),f"{len(t)/len(h):.1%}"); 
    st_=[t[0]]; en=[]
    for p,c in zip(t[:-1],t[1:]):
        if c-p>H: en.append(p); st_.append(c)
    en.append(t[-1]); L=np.array([(b-a)/H+1 for a,b in zip(st_,en)]); print("stretches",len(L),"median h",np.median(L),"longest h",L.max(),pd.Timestamp(st_[L.argmax()],unit="ms")); 
    mo=pd.Series(1,index=pd.to_datetime(t,unit="ms")).groupby(lambda q_:q_.strftime("%Y-%m")).sum()/24; print("days off by month",mo.round(1).to_dict())
q_=z[z.index>=int(pd.Timestamp("2026-11-14").value//10**6)]; print("since 11-14 hours in rally",q_.sum(),"of",len(q_)); w1=z[(z.index>=pd.Timestamp("2025-09-20").value//10**6)&(z.index<pd.Timestamp("2025-10-09").value//10**6)]; print("20 Sep-8 Oct 2025 hours",w1.sum(),"first",pd.to_datetime(w1.index[w1][0],unit="ms"),"last",pd.to_datetime(w1.index[w1][-1],unit="ms"))
x=A[d&(A.op>=int(pd.Timestamp("2025-10-01").value//10**6))&(A.op<int(pd.Timestamp("2025-10-09").value//10**6))]; print("Oct DIST blocked",g(x.y[R[x.index]].values),"left",g(x.y[~R[x.index]].values))
