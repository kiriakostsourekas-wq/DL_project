from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = train(); P,y,fold,row = s2(); ev=np.array(sorted(D.EVENT_TO_ID,key=D.EVENT_TO_ID.get))
ll = -np.log(np.clip(P[np.arange(len(y)),y],1e-15,1))
print("S2 OOF logloss", ll.mean().round(4))
d = df.iloc[row][["sequence_id","event_id","plen","gap","severity"]].copy(); d["y"]=y; d["ll"]=ll; d["fold"]=fold
# run length of current event
e=df.event_id.values; s=df.sequence_id.values
rl=np.ones(len(df),int)
same=(e[1:]==e[:-1])&(s[1:]==s[:-1])
for i in np.flatnonzero(same)+1: rl[i]=rl[i-1]+1
df["rl"]=rl; d["rl"]=np.minimum(rl[row],6)
np.save("/tmp/ef_rl.npy", rl)
tot=ll.sum()
def tab(key, name):
    t=d.groupby(key).agg(n=("ll","size"),loss=("ll","mean")); t["share"]=d.groupby(key).ll.sum()/tot; t["frac"]=t.n/len(d)
    print("\n== by",name); print(t.round(4).to_string()); return t
t1=tab(pd.Series(ev[y],index=d.index),"TRUE next class")
t2=tab(pd.Series(ev[d.event_id.values],index=d.index),"CURRENT event")
tab("rl","run length (cap 6)")
tab(pd.cut(d.plen,[89,110,130,150,170,190,220]),"prefix length")
tab(pd.qcut(np.log(d.gap),10),"current gap decile")
tab("severity","current severity")
# was target seen in last 20 events?
seen=np.zeros(len(row),bool)
for k in range(0,20):
    idx=row-k; seen |= (e[idx]==y)
d["seen20"]=seen; tab("seen20","target seen in last 20 events (incl current)")
# confidence: entropy of prediction / max prob
H=-(P*np.log(P+1e-15)).sum(1); print("\nmean pred entropy",H.mean().round(4),"vs logloss",ll.mean().round(4))
tab(pd.qcut(P.max(1),10),"max-prob decile")
# confusion pairs: mass assigned to wrong classes, avg prob given to predicted class
pred=P.argmax(1); print("accuracy",(pred==y).mean().round(4))
cm=pd.crosstab(ev[y],ev[pred],normalize='index').round(3); print(cm.to_string())
# figure
fig,ax=plt.subplots(1,2,figsize=(12,4))
t1.sort_values("share").share.plot.barh(ax=ax[0],color="C0"); ax[0].set_title("Share of S2 OOF loss by true next event")
ax2=ax[0].twiny(); 
t1.sort_values("share").loss.plot(ax=ax[1],kind="barh",color="C3"); ax[1].set_title("Mean S2 OOF loss by true next event")
plt.tight_layout(); plt.savefig(FIG+"/r03_loss_by_class.png",dpi=110)
d.to_pickle("/tmp/ef_s2d.pkl")
