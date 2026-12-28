# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
import sys; from nh1 import *
dy=N.iloc[23::24]; 
def eps(m,gap=14):
    t=np.sort(m); br=np.r_[0,np.nonzero(np.diff(t)>gap*D)[0]+1,len(t)]; return [(t[a],t[b-1]) for a,b in zip(br[:-1],br[1:])]
hrs=N.index[(N.ath>=-5)&(N.index>=pd.Timestamp("2023-07-01").value//10**6)].values; ep=eps(hrs)
print("## episodes: BTC within 5% of its ATH"); L=lambda t:pd.Timestamp(t,unit="ms").strftime("%y-%m-%d")
A5=A.assign(near=st(A.op.values).ath.values>=-5)
for a,b in ep:
    z=A5[A5.near&(A5.op>=a)&(A5.op<=b+D)]; kk,e,_=book(A[(A.op>=a)&(A.op<b+H)]) if len(z) else (None,)*3; print(L(a),L(b),"days",round((b-a)/D),{s:g(z.y[z.s==s].values) for s in("DIST","EXH","ENCORE","HT","WILLY")},"| account whole period",fb(kk,ind(e,a,b+H)) if kk is not None else "")
dd=A5[(A5.s=="DIST")]; print("DIST all near ATH incl window",g(dd.y[dd.near].values),"rest",g(dd.y[~dd.near].values))
print("\n## day state -> account"); 
B=A[(A.op>=B0)&(A.op<B1)]; k,ev,_=book(B); i=ind(ev,B0,B1); r=i["r"][:len(range(B0//D,(B1-1)//D+1))]; days=np.arange(B0//D,B0//D+len(r)); sd=N.reindex(days*D-H)
def dc(m): x=r[m]; w=np.r_[1,np.cumprod(1+x)]; return f"{m.sum()} days {(np.exp(np.log1p(x).mean())-1)*100:+.2f} %/day, days<=-10%: {(x<=-.1).sum()}"
bull=(sd.ath.values>=-5); up=(sd.r30.values>=5); print("near ATH(5%)",dc(bull),"| not",dc(~bull)); print("365d high within 5%",dc(sd.h365.values>=-5)); print("BTC 30d>=+5",dc(sd.r30.values>=5),"| -5..5",dc(abs(sd.r30.values)<5),"| <=-5",dc(sd.r30.values<=-5)); print("7d>=5",dc(sd.r7.values>=5))
print("\n## whole account, skip DIST")
s=st(B.op.values); 
def go(n,m): kk,e,_=book(B[~((B.s=="DIST").values&m)]); print(f"{n:34}",fb(kk,ind(e,B0,B1)),"DIST",(kk.s=="DIST").sum())
go("today",np.zeros(len(B),bool)); go("ATH within 5%",s.ath.values>=-5); go("ATH within 5% & 7d>=3",(s.ath.values>=-5)&(s.r7.values>=3)); go("ATH within 3% & 7d>=3",(s.ath.values>=-3)&(s.r7.values>=3)); go("new ATH in 7d",s.nath_7d.values==True); go("30d high in 7d & 7d>=3",(s.n30_7d.values==True)&(s.r7.values>=3))
print("\nolder 2023-07..2025-02 (no HT)"); O=A[(A.op>=pd.Timestamp("2023-07-01").value//10**6)&(A.op<B0)]; so=st(O.op.values); q0=pd.Timestamp("2023-07-01").value//10**6
for n,m in(("today",np.zeros(len(O),bool)),("ATH within 5%",so.ath.values>=-5),("ATH5&7d>=3",(so.ath.values>=-5)&(so.r7.values>=3))): kk,e,_=book(O[~((O.s=="DIST").values&m)]); print(n,fb(kk,ind(e,q0,B0)))
# is Oct-2025 different within near-ATH+rally DIST? alts participation
f2=pd.read_pickle(S+"/dq.pkl"); s2=st(f2.te.values); m=((s2.ath>=-5)&(s2.r7>=3)).values; f2=f2.reset_index(drop=True); 
for c,cu in(("breadth",.5),("ethbtc_7d",0),("btc_4h_adx",40),("btc_ret168h",8)): lo=(f2[c]<cu).values; print(f"near ATH & 7d>=3, {c}<{cu}: window",g(f2.y[m&lo&f2.w].values),"/",g(f2.y[m&~lo&f2.w].values),"| other highs",g(f2.y[m&lo&~f2.w].values),"/",g(f2.y[m&~lo&~f2.w].values))
