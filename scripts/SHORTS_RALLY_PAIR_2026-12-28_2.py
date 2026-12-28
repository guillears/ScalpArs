# Study record 2026-12-28 (research only, never imported by the bot): it reads local working files and modules that are not in the repository.
from rp1 import *
rgg=np.random.default_rng(5)
# transfer null: shuffle outcomes by day inside each half
for nm,(a,C) in dict(DIST=prep(fd),EXH=prep(fe_)).items():
    a=a.sort_values("op").reset_index(drop=True); r=a[on(z,a.op.values)].reset_index(drop=True); V=r[C].values.astype(float); y=r.y.values; day=r.op.values//D; h,l,N_=cells(V,C); o1=r.op.values<B0
    def tr(Y1,Y2):
        t1=tt(h[:,o1],l[:,o1],Y1); t2=tt(h[:,~o1],l[:,~o1],Y2); ok=((h[:,o1].sum(1)>=12)&(l[:,o1].sum(1)>=12)&(h[:,~o1].sum(1)>=8)&(l[:,~o1].sum(1)>=8)); t1,t2=t1[ok],t2[ok]; return np.array([np.corrcoef(np.nan_to_num(t1[:,k]),np.nan_to_num(t2[:,k]))[0,1] for k in range(t1.shape[1])])
    ob=tr(y[o1][:,None],y[~o1][:,None])[0]; nl=tr(blockperm(y[o1],day[o1],1500),blockperm(y[~o1],day[~o1],1500)); print(nm,"agreement of all cells between the two periods: r",ob.round(2),"luck p",(nl>=ob).mean().round(3))
