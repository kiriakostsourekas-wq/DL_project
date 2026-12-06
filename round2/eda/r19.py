"""Where do the families differ? Per-slice loss of F01xK (GRU), F03xK, N04xK (TCN), G08xK, T05 and S2."""
from common import *
P,y,fold,row=s2(); d=pd.read_pickle("/tmp/ef_s2d.pkl"); n=len(y); Lg=np.load("/tmp/ef_lagmat.npy")
M={"S2":P}
for m in ["F01xK","F03xK","N04xK","G08xK","T05","R09"]:
    z=np.load(f"{R}/oof/{m}.npz"); assert np.array_equal(z["row"],row); M[m]=z["proba"].astype(float)
L={k:-np.log(np.clip(v[np.arange(n),y],1e-12,1)) for k,v in M.items()}
seen=np.zeros(n,bool)
for j in range(20): seen|=Lg[:,j]==y
sl={"all":np.ones(n,bool),"run=1":d.rl.values==1,"run>=4":d.rl.values>=4,"target seen in last 20":seen,"novel target":~seen,
    "prefix 90-130":d.plen.values<=130,"prefix 180-220":d.plen.values>=180,"longest gap decile":np.log(d.gap.values)>0.822}
t=pd.DataFrame({s:{k:v[m].mean() for k,v in L.items()} for s,m in sl.items()}).T
t["frac"]=[m.mean() for m in sl.values()]; print(t.round(4).to_string())
# correlation of per-row loss differences vs S2 (diversity)
print("corr of per-row log-prob between families:"); lp=pd.DataFrame({k:-v for k,v in L.items()}); print(lp.corr().round(3).to_string())
# oracle: per-row best family (upper bound of perfect gating) and per-slice best
fam=["F01xK","F03xK","N04xK","G08xK"]; print("mean of per-row min over families (oracle gating, not achievable):", np.min(np.stack([L[f] for f in fam]),0).mean().round(4))
t.to_csv("r19_family_slices.csv")
