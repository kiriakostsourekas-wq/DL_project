from common import *; from resid import *
df=train(); P,y,fold,row=s2(); e=df.event_id.values.astype(int); pos=df.pos.values; ts=df.timestamp.values
n=len(row)
# lag matrix: events at lags 0..249 for scored rows (14 = before start)
Lg=np.full((n,250),14,np.int8)
for k in range(250):
    ok=pos[row]>=k; Lg[ok,k]=e[row[ok]-k]
np.save("/tmp/ef_lagmat.npy",Lg)
def counts(a,b):  # counts per class of lags a..b-1
    W=Lg[:,a:b]; return np.stack([(W==k).sum(1) for k in range(14)],1)
res=[]
for W in [5,10,15,20,25,30,50,100]:
    C=counts(0,W); g,_=perclass_gain(np.minimum(C,15),P,y,fold); res.append((f"count last {W}",g))
for a,b in [(20,40),(40,60),(20,60),(60,120),(0,250)]:
    C=counts(a,b); g,_=perclass_gain(np.minimum(C,15),P,y,fold); res.append((f"count lags {a}-{b}",g))
# events since last occurrence of class k (0..249, capped bins)
since=np.full((n,14),250)
for k in range(249,-1,-1):
    for c in range(14): since[Lg[:,k]==c,c]=k
bins=np.array([0,1,2,3,4,5,7,10,15,20,25,30,40,50,70,100,150,250])
g,_=perclass_gain(np.digitize(since,bins),P,y,fold); res.append(("events since last occurrence",g))
# hours since last occurrence
tsL=np.full((n,14),np.nan)
cur_t=ts[row]
for k in range(249,-1,-1):
    for c in range(14):
        m=Lg[:,k]==c; tsL[m,c]=cur_t[m]-ts[row[m]-k]
tb=np.nan_to_num(tsL,nan=999); hb=np.array([0,1,2,4,8,12,16,24,36,48,72,999])
g,_=perclass_gain(np.digitize(tb,hb),P,y,fold); res.append(("hours since last occurrence",g))
# occurrence count since last COMPONENT_REPLACED / RECOVERY run start (phase position)
r=pd.DataFrame(res,columns=["feature","OOF gain over S2"]); print(r.round(6).to_string()); r.to_csv("r10_window_features.csv",index=False)
print("null per-class (random 16 bins):", round(perclass_gain(np.random.default_rng(0).integers(0,16,(n,14)),P,y,fold)[0],6))
np.save("/tmp/ef_since.npy",since)
