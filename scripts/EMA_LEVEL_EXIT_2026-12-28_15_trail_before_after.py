# Study record 2026-12-28 (research only, never imported by the bot): reads local working files and scratch modules that are not in the repository.
# run once per sleeve with sys.argv_s set to EXH / DIST / HT
from ee6 import *
if __name__=="__main__":
    s=sys.argv_s; XX=1.4625 if s=="HT" else .609375; o=pd.read_pickle(S+"/tr1.pkl"); z,r=o[s],o[s+"R"]
    for q in(z,r): q[["te","ex"]]=q[["te","ex"]].astype("int64")
    PP=[("2023-25",z[(z.te>=ms("2023-02-03"))&(z.te<ms("2025-02-03"))],"2023-02-03","2025-02-02"),("2025-26",z[z.te>=T0_],"2025-02-03","2026-11-17"),("MASTER",r[r.src=="MASTER"],"2026-10-30","2026-11-17"),("B28",r[r.src=="B28"],"2026-11-18","2026-12-22"),("LIVE",r[r.src=="LIVE"],"2026-12-22","2026-12-28")]
    for c in("T0.67|2","T0.83|1.5","T0.83|3","S4|3|B4","S4|3|BOX")+(("S1|3|B4",) if s=="HT" else ()):
        print("\nBEFORE/AFTER",s,c); [print("  ",n,ba(q,c,XX,a,b)) for n,q,a,b in PP if len(q)]
        for a,b in(("2023-02-03","2025-02-03"),("2025-02-03","2026-11-14")): print("   WHOLE",a[:4],whole(s,z,c,ms(a),ms(b)))
    q=r[r.te>1798400000000]
    for _,w in q.iterrows(): print("TODAY",w.pair,"best",round(w.best,2),"today",round(w.y,2),{c:round(w.y+w[c],2) for c in("T0.67|1","T0.67|2","T0.67|3","T0.83|1","T0.83|1.5","T0.83|3","S3|3|B4","S4|3|B4","S4|3|BOX","S4|any|B4")})
