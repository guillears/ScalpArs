# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys; exec(open(sys.argv[1]+"/am2.py").read().split('O={"today"')[0])
F={"DIST before":("DIST",A.y>1e9),"DIST off in rally":("DIST",d&R),"DIST skip >=30% in rally":("DIST",d&R&(r24>=30)),"EXH before":("EXH",A.y>1e9),"EXH A30 filter":("EXH",e&R&(a30>=-.05))}
for nm,(s_,m) in F.items():
    for n,(a_,b_) in LIM.items():
        x=A[(A.s==s_)&(A.op>=a_)&(A.op<b_)&~m]; b=A[(A.s==s_)&(A.op>=a_)&(A.op<b_)&m]; _,ev,_=book(x); i=ind(ev,a_,b_); r=x[R[x.index]]
        print(f"{nm:26}{n} {g(x.y.values)} alone {i['dcr']:+.2f}/{i['dd']:.0f}/{i['wd']:.0f} | blocked {g(b.y.values)} | rally trades left {g(r.y.values)}")
