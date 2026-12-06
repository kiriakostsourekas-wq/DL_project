from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df=train(); E=D.EVENT_TO_ID; inv={v:k for k,v in E.items()}
e=df.event_id.values; s=df.sequence_id.values; n=len(df)
J=E["RECOVERY"]; A=E["COMPONENT_REPLACED"]
nxt=df.next_event_id.values
print("P(next | COMPONENT_REPLACED):", pd.Series(nxt[(e==A)&(nxt>=0)]).map(inv).value_counts(normalize=True).head(5).round(3).to_dict())
prev=np.r_[-1,e[:-1]]; prev[np.r_[True,s[1:]!=s[:-1]]]=-1
jstart=(e==J)&(prev!=J)
print("event before a RECOVERY run starts:", pd.Series(prev[jstart&(prev>=0)]).map(inv).value_counts(normalize=True).head(6).round(3).to_dict())
# episodes: split each sequence at starts of RECOVERY runs of length>=3
rl_end=[]; rows=[]
for sid,g in df.groupby("sequence_id",sort=False):
    x=g.event_id.values; i=0; runs=[]
    while i<len(x):
        j=i
        while j<len(x) and x[j]==x[i]: j+=1
        runs.append((x[i],i,j-i)); i=j
    cuts=[st for (v,st,l) in runs if v==J and l>=3]
    b=[0]+cuts+[len(x)]
    for k in range(len(b)-1):
        seg=x[b[k]:b[k+1]]; nonj=seg[(seg!=J)&(seg!=E["MAINTENANCE_CHECK"])]
        typ=np.bincount(nonj,minlength=14).argmax() if len(nonj) else -1
        rows.append((sid,k,b[k],len(seg),typ,b[k+1]==len(x)))
ep=pd.DataFrame(rows,columns=["seq","k","start","len","type","last"]); ep["typ"]=ep.type.map(inv)
full=ep[(ep.k>0)&(~ep["last"])]
print("episodes per seq", ep.groupby("seq").size().describe().round(2).to_dict())
print("complete-episode length", full.len.describe().round(2).to_dict())
print("episode dominant type share:", full.typ.value_counts(normalize=True).round(3).to_dict())
# type transitions between consecutive complete episodes
ep["prev_typ"]=ep.groupby("seq").typ.shift(1); ep["prev2_typ"]=ep.groupby("seq").typ.shift(2)
t=ep[ep.k>=2].dropna(subset=["prev_typ"])
same1=(t.typ==t.prev_typ).mean(); 
t2=ep[ep.k>=3].dropna(subset=["prev2_typ"]); same2=(t2.typ==t2.prev2_typ).mean()
pt=full.typ.value_counts(normalize=True); base=(pt**2).sum()
print(f"P(type == previous episode type) {same1:.3f}, P(type == type two episodes ago) {same2:.3f}, chance {base:.3f}")
ct=pd.crosstab(t.prev_typ,t.typ,normalize="index").round(2); print(ct.to_string())
ep.to_pickle("/tmp/ef_episodes.pkl")
fig,ax=plt.subplots(1,2,figsize=(11,3.5)); ax[0].hist(full.len,bins=np.arange(0,120,3)); ax[0].set_title("episode length (events, RECOVERY-run delimited)")

im=ax[1].imshow(ct.values,cmap="viridis"); ax[1].set_xticks(range(len(ct.columns))); ax[1].set_xticklabels([c[:6] for c in ct.columns],rotation=90,fontsize=7); ax[1].set_yticks(range(len(ct.index))); ax[1].set_yticklabels([c[:6] for c in ct.index],fontsize=7); plt.colorbar(im,ax=ax[1]); ax[1].set_title("episode type: previous → next"); plt.tight_layout(); plt.savefig(FIG+"/r09_episodes.png",dpi=110)
