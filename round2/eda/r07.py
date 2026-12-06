from common import *; from resid import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df=train(); P,y,fold,row=s2(); e=df.event_id.values.astype(int); pos=df.pos.values; s=df.sequence_id.values
# tool sensitivity check on a weak model (T07 logistic regression OOF)
t7=np.load(R+"/oof/T07.npz"); assert np.array_equal(t7["row"],row); P7=t7["proba"].astype(float)
def lag(k): r=row-k; return np.where(pos[row]>=k, e[np.maximum(r,0)], 14)
print("sensitivity: T07 + lag1xcurrent gain", round(cat_gain(lag(1)*15+e[row],P7,y,fold)[0],5), " T07 + lag30xcurrent", round(cat_gain(lag(30)*15+e[row],P7,y,fold)[0],5))
# fine-grained recurrence: P(next == event k back) / baseline(shuffled within seq), for test-like rows, k=1..200
nxt=df.next_event_id.values
# all rows with plen>=90 & next known for more data
m=(df.plen.values>=90)&(nxt>=0); idx=np.flatnonzero(m)
pnext=np.bincount(nxt[idx],minlength=14)/len(idx)
rec=[];mis=[]
def mi(a,b):
    ct=np.zeros((15,14)); np.add.at(ct,(a,b),1); p=ct/ct.sum(); pa=p.sum(1,keepdims=True); pb=p.sum(0,keepdims=True); nz=p>0
    return (p[nz]*np.log(p[nz]/(pa@pb)[nz])).sum()
for k in range(1,201):
    ok=pos[idx]>=k-1; ii=idx[ok]; lagged=e[ii-(k-1)]  # k=1 -> current event
    same=(lagged==nxt[ii]).mean(); base=(np.bincount(lagged,minlength=14)/len(ii)*np.bincount(nxt[ii],minlength=14)/len(ii)).sum()
    rec.append(same/base); mis.append(mi(lagged,nxt[ii]))
rec=np.array(rec); mis=np.array(mis); k=np.arange(1,201)
pd.DataFrame({"k":k,"recurrence_ratio":rec,"MI":mis}).to_csv("r07_recurrence.csv",index=False)
# detrended: residual of log MI from smooth fit -> peaks
lm=np.log(mis); sm=pd.Series(lm).rolling(15,center=True,min_periods=3).median().values; resid=lm-sm
top=np.argsort(-resid)[:10]; print("largest positive MI bumps (k, MI, ratio to local median):", [(int(k[i]),round(mis[i],5),round(float(np.exp(resid[i])),2)) for i in top])
print("MI k=1..60:", np.round(mis[:60],4).tolist())
print("recurrence ratio k=1..60:", np.round(rec[:60],3).tolist())
# FFT of detrended recurrence over k=20..200
x=rec[19:]-pd.Series(rec[19:]).rolling(21,center=True,min_periods=5).mean().values; x=np.nan_to_num(x)
F=np.abs(np.fft.rfft(x)); fr=np.fft.rfftfreq(len(x)); j=np.argsort(-F[1:])[:5]+1; print("dominant periods in recurrence (k=20..200):", [(round(1/fr[i],1),round(F[i],4)) for i in j])
fig,ax=plt.subplots(1,2,figsize=(12,3.6)); ax[0].semilogy(k,mis); ax[0].set_title("MI(next, event k back), k=1..200"); ax[0].set_xlabel("k")
ax[1].plot(k,rec); ax[1].axhline(1,c="gray",ls="--"); ax[1].set_title("P(next = event k back) / chance"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.savefig(FIG+"/r07_recurrence.png",dpi=110)
