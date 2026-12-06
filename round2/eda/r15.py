"""Seeds vs. asymptote: CV of a K-seed probability average, fitted as a + b/K."""
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
P,y,fold,row=s2(); n=len(y); rng=np.random.default_rng(0)
fam={"F01":["F01","F01-s1"]+[f"F01-s{i}" for i in range(2,11)],"N04":["N04"]+[f"N04-s{i}" for i in range(2,11)],
     "G08":["G08","G08-s1","G08-gpu","G08-s2","G08-s3"],"F03":["F03","F03-s1","F03-s2","F03-s3"]}
import os
res={}; fig,ax=plt.subplots(figsize=(6.5,4))
for nm,ms in fam.items():
    ms=[m for m in ms if os.path.exists(f"{R}/oof/{m}.npz")]
    Ps=[]
    for m in ms:
        d=np.load(f"{R}/oof/{m}.npz"); assert np.array_equal(d["row"],row); Ps.append(d["proba"].astype(np.float32))
    Ps=np.stack(Ps); Kmax=len(Ps); pts=[]
    for k in range(1,Kmax+1):
        vals=[]
        for r in range(min(8,1 if k==Kmax else 8)):
            sub=rng.choice(Kmax,k,replace=False); q=Ps[sub].mean(0); vals.append(-np.log(np.clip(q[np.arange(n),y],1e-12,1)).mean())
        pts.append((k,np.mean(vals)))
    pts=np.array(pts); (a,b),_=curve_fit(lambda k,a,b:a+b/k,pts[:,0],pts[:,1])
    res[nm]=(Kmax,pts[0,1],pts[-1,1],a,b); ax.plot(pts[:,0],pts[:,1],"o-",label=f"{nm}: asymptote {a:.4f}")
    print(nm,"K",Kmax,"single",round(pts[0,1],4),"all",round(pts[-1,1],4),"asymptote a",round(a,4),"b",round(b,4),flush=True)
ax.set_xlabel("number of seeds averaged"); ax.set_ylabel("CV log loss"); ax.legend(); ax.set_title("Seed averaging: diminishing returns")
plt.tight_layout(); plt.savefig(FIG+"/r15_seed_asymptote.png",dpi=110)
pd.DataFrame(res,index=["K","single","allK","asymptote","b"]).T.to_csv("r15_seed_asymptote.csv")
