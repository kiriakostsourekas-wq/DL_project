from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = train(); m = df.next_event_id>=0
# shift_code vs timestamp
for per in [8,12,24,1]:
    ph = (df.timestamp % per)/per
    b = (ph*12).astype(int)
    ct = pd.crosstab(b, df.shift_code, normalize="index").round(2)
    print("period",per,"shift_code by phase bin\n", ct.to_string())
# shift change frequency within seq
sc = df.groupby('sequence_id').shift_code.apply(lambda s:(s.diff()!=0).sum()-1)
print("shift changes per seq", sc.describe().round(2).to_dict())
oc = df.groupby('sequence_id').operator_group.apply(lambda s:(s!=s.shift()).sum()-1)
print("operator changes per seq", oc.describe().round(2).to_dict())
print(pd.crosstab(df.shift_code, df.operator_group, normalize='index').round(2))
# next event vs shift_code, operator, MI
def mi(a,b):
    ct = pd.crosstab(a,b).values.astype(float); p=ct/ct.sum(); pa=p.sum(1,keepdims=True); pb=p.sum(0,keepdims=True)
    nz=p>0; return (p[nz]*np.log(p[nz]/(pa@pb)[nz])).sum()
d = df[m & (df.plen.between(90,220))]
for c in ["shift_code","operator_group"]:
    print("MI next vs",c, round(mi(d[c],d.next_event_id),5))
# phase of timestamp for several periods vs next event MI (12 bins)
res=[]
for per in [1,2,4,6,8,12,24,48,100]:
    b=((d.timestamp%per)/per*12).astype(int)
    res.append((per, mi(b,d.next_event_id), mi(b.astype(str)+"_"+d.event_id.astype(str), d.next_event_id)-mi(d.event_id,d.next_event_id)))
print(pd.DataFrame(res,columns=["period","MI","CMI|event"]).round(5))
# null MI for 12 random bins
rng=np.random.default_rng(0); print("null MI", round(mi(rng.integers(0,12,len(d)), d.next_event_id.values),5))
# gap distribution fit: exponential? clipping at 0.05 and 7.5
g=df.gap.dropna(); print("frac at min 0.05", (g<=0.0501).mean(), "frac at max 7.5", (g>=7.499).mean())
fig,ax=plt.subplots(1,2,figsize=(10,3.5))
ax[0].hist(g,bins=150,log=True); ax[0].set_title("inter-event gap (train)"); ax[0].set_xlabel("gap")
ax[1].hist(np.log(g),bins=150); ax[1].set_title("log gap")
plt.tight_layout(); plt.savefig(FIG+"/r02_gaps.png",dpi=110)
# shift_code over timestamp
fig,ax=plt.subplots(figsize=(8,3)); s=df[df.sequence_id==df.sequence_id.iloc[0]]
ax.step(s.timestamp,s.shift_code); ax.set_xlabel("timestamp"); ax.set_ylabel("shift_code"); plt.tight_layout(); plt.savefig(FIG+"/r02_shift_example.png",dpi=110)
print(s[["timestamp","shift_code","operator_group"]].iloc[::10].head(25).to_string())
