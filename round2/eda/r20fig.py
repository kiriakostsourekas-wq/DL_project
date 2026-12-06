from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
tr=train(); te=D.load_test()
etr=tr.groupby("sequence_id",sort=False)["event_id"].apply(lambda s:s.to_numpy())
ete=te.groupby("sequence_id",sort=False)["event_id"].apply(lambda s:s.to_numpy())
freq=np.stack([np.bincount(t,minlength=14)/len(t) for t in etr])
ftest=np.stack([np.bincount(t,minlength=14)/len(t) for t in ete])
# min L1 train-train and test-train
def min_l1(A,B,same=False):
    out=np.empty(len(A))
    for i0 in range(0,len(A),500):
        sl=A[i0:i0+500]
        d=np.abs(sl[:,None,:]-B[None,:,:]).sum(-1)
        if same:
            for j in range(len(sl)):
                d[j,i0+j]=99
        out[i0:i0+len(sl)]=d.min(1)
    return out
Ltr=min_l1(freq,freq,same=True)
Lte=min_l1(ftest,freq,same=False)
# also: longest exact prefix match between each test prefix and any train seq (event-level)
# hash first k for k=10,20,...,90 of train, see max k at which a test prefix hits
from hashlib import blake2b
def hh(t): return blake2b(np.asarray(t,dtype=np.int8).tobytes(),digest_size=8).digest()
ks=[10,20,30,40,50,60,70,80,90,100,120,150]
hit={k:0 for k in ks}
# build train sets
sets={}
for k in ks:
    sets[k]=set(hh(t[:k]) for t in etr if len(t)>=k)
for t in ete:
    for k in ks:
        if len(t)>=k and hh(t[:k]) in sets[k]:
            hit[k]+=1
print("test prefixes whose first k events exactly equal some train prefix:", {k:f"{hit[k]}/900" for k in ks})
# train-train: shared first-k
for k in [20,40,60,90]:
    v=pd.Series([hh(t[:k]) for t in etr if len(t)>=k]).value_counts()
    print(f"train first-{k}: unique {v.size}/6500, seqs in a shared group {int((v[v>1]*1).sum() if (v>1).any() else 0)}")

fig,ax=plt.subplots(1,2,figsize=(10,3.5))
ax[0].hist(Ltr,bins=40,color="C0"); ax[0].axvline(0.05,ls="--",c="gray",label="L1=0.05")
ax[0].set_title("Train: L1 event-mix distance to nearest other train seq")
ax[0].set_xlabel("L1"); ax[0].legend()
ax[1].hist(Lte,bins=40,color="C1"); ax[1].axvline(0.05,ls="--",c="gray")
ax[1].set_title("Test prefix: L1 event-mix distance to nearest train seq")
ax[1].set_xlabel("L1")
plt.tight_layout(); plt.savefig(FIG+"/r18_duplicates.png",dpi=110)
print("L1 train nearest", pd.Series(Ltr).describe().round(4).to_dict())
print("L1 test nearest", pd.Series(Lte).describe().round(4).to_dict())
print("wrote fig")
