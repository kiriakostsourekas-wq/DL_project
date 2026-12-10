from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df=train(); P,y,fold,row=s2(); d=pd.read_pickle("/tmp/ef_s2d.pkl")
ll=d.ll.values; seq=d.sequence_id.values
g=pd.DataFrame({"seq":seq,"ll":ll}).groupby("seq").ll.agg(["mean","size"])
print("per-seq mean loss", g["mean"].describe().round(4).to_dict())
# expected spread if model were the truth: sample y~P, 20 sims
rng=np.random.default_rng(0); sims=[]
cum=P.cumsum(1)
for r in range(20):
    u=rng.random(len(y))[:,None]; ys=(u>cum).sum(1).clip(0,13)
    ls=-np.log(P[np.arange(len(y)),ys]); sims.append(pd.Series(ls).groupby(seq).mean().std())
print("observed sd of per-seq mean loss", g["mean"].std().round(4), " model-implied sd", np.mean(sims).round(4), "+-", np.std(sims).round(4))
# model-implied mean loss = entropy; compare per seq (actual - expected)
H=-(P*np.log(P+1e-15)).sum(1); ex=pd.Series(ll-H).groupby(seq).mean()
print("per-seq (actual-entropy) sd", ex.std().round(4))
# split-half reliability: does a sequence's excess loss in first half of its scored rows predict the second half?
dd=pd.DataFrame({"seq":seq,"x":ll-H,"plen":d.plen.values})
dd["half"]=dd.groupby("seq").plen.rank(pct=True)>0.5
a=dd.groupby(["seq","half"]).x.mean().unstack()
print("split-half corr of excess loss", a.corr().iloc[0,1].round(4))
# per-seq excess vs seq attributes
sb=df.groupby("sequence_id").agg(L=("event_id","size"),tempo=("gap","mean"),fam=("device_family","first"),fw=("firmware_channel","first"),
     rec=("event_id",lambda s:(s==D.EVENT_TO_ID["RECOVERY"]).mean()))
sb["excess"]=ex; sb["loss"]=g["mean"]
print(sb[["L","tempo","rec","excess","loss"]].corr().round(3).to_string())
print(sb.groupby("fam").loss.mean().round(4).to_dict(), sb.groupby("fw").loss.mean().round(4).to_dict())
fig,ax=plt.subplots(1,2,figsize=(10,3.5))
ax[0].hist(g["mean"],bins=60); ax[0].set_title("per-sequence mean S2 loss"); ax[1].scatter(sb.rec,sb.loss,s=3,alpha=.4); ax[1].set_xlabel("share of RECOVERY in sequence"); ax[1].set_ylabel("mean loss")
plt.tight_layout(); plt.savefig(FIG+"/r05_per_sequence.png",dpi=110)
