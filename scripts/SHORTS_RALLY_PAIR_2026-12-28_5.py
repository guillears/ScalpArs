# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import re; from rp1 import *
src=open(S+"/tp1.py").read(); i=src.index("def one(a):"); j=src.index("\n",src.index("return",i)); ns={"__name__":"m","S":S}
import sys; sys.argv=["x",S]; exec(src[:j+1],ns)
x=pd.read_pickle(S+"/ox3.pkl"); x["te"]=x.te.astype("int64"); x=x[(x.gate!="")&x.y.notna()&(x.te>=Q0)]; x=x[on(z,x.te.values)].reset_index(drop=True); print("refused EXH in rally",len(x),g(x.y.values))
from concurrent.futures import ThreadPoolExecutor as TP_
def f1(r):
    try: return ns["one"](r)
    except Exception as e: return {"err":repr(e)[:80]}
with TP_(6) as P: o=list(P.map(f1,[(p,int(t)) for p,t in zip(x.pair,x.te)]))
O=pd.DataFrame([q if isinstance(q,dict) else {} for q in o]); print(O.columns.tolist(), O.get("err",pd.Series(dtype=str)).dropna().head(3).tolist()); x["A30"]=O.get("A30"); x["G30"]=O.get("G30"); x.to_pickle(S+"/rp5.pkl"); x=x[x.A30.notna()]; print("read",len(x))
for c in(-.1,-.05,0): b=(x.A30>=c).values; print(c,"skip",g(x.y.values[b]),"P<0",pneg(x.y.values[b],x.te.values[b]),"kept",g(x.y.values[~b]))
b=(x.A30>=-.05).values; print({k:(g(c.y.values[(c.A30>=-.05).values]),g(c.y.values[(c.A30<-.05).values])) for k,c in x.groupby(x.gate.str.split(",").str[0])})
