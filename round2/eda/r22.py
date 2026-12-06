"""Round 20: how much CV do we need to expect test < 1.43, and what's left on the table."""
from common import *
P,y,fold,row=s2()
# sequence-level OOF loss for S2 and nearby stacks
seqs=train().sequence_id.values[row]
def seqloss(path):
    d=np.load(path); assert np.array_equal(d["row"],row)
    q=d["proba"].astype(float)
    ll=-np.log(np.clip(q[np.arange(len(y)),y],1e-15,1))
    return pd.Series(ll,index=seqs).groupby(level=0).mean()
s2=seqloss(R+"/blends/S2_stack.npz")
# nearby candidates
cands={}
for tag in ["S1_stack","S3_stack","S4_stack","S2_geo"]:
    p=R+f"/blends/{tag}.npz"
    try:
        cands[tag]=seqloss(p)
    except Exception as e:
        print("skip",tag,e)
# 900-sequence one-cut sd of a score, and paired sd
rng=np.random.default_rng(0)
def one_cut_sd(s, n=900, draws=2000):
    # s is a series of per-sequence mean losses (all scored rows). Test is 1 row per seq.
    # Better: use actual per-row? For test, 1 cut per seq. The diag used 900-seq one-cut.
    return None
# Use row-level: pick one random scored row per sequence, mean over 900 random seqs, many draws — but we have 6500 seqs.
# The relevant number: sd of the mean of 900 independent sequence-level losses (one row each).
# Use one random row per seq, then bootstrap 900 of them.
ll=-np.log(np.clip(P[np.arange(len(y)),y],1e-15,1))
# one random row per sequence
idx=pd.Series(np.arange(len(y))).groupby(seqs).apply(lambda v: int(v.iloc[int(rng.integers(len(v)))]))
one=ll[idx.values]
print("one-row-per-seq loss: mean", one.mean().round(4), "sd", one.std().round(4),
      "sd of 900-mean", (one.std()/np.sqrt(900)).round(4),
      "2.5-97.5 of 2000 draws of 900:", np.round(np.quantile([one[rng.choice(len(one),900,replace=True)].mean() for _ in range(2000)],[0.025,0.975]),4))

# paired S2 vs other stacks: sd of (loss_A - loss_B) over 900-seq one-row means
for tag,s in cands.items():
    d=(s-s2)
    print(tag, "CV-like seq-mean diff", (s.mean()-s2.mean()).round(5), "sd of seq-mean diff", d.std().round(4),
          "sd of 900-seq mean diff", (d.std()/np.sqrt(900)).round(5))

# For a NEW model whose OOF row-losses differ from S2 by a given amount, we need the paired test sd.
# Empirically from existing close stacks:
print("---")
# How large a CV gain is needed so that P(test_new < 1.43) is high,
# assuming test_new = test_S2 + (CV_new-CV_S2) + eps, eps ~ N(0, sig_paired^2)
# We don't observe eps for a new model; for close stacks sig_paired ≈ sd/sqrt(900) of seq diffs.
# Use the S1/S2/S3 numbers (very close models).
# Also a more conservative sig from G08 vs S2 if I load G08xK
g=seqloss(R+"/oof/G08xK.npz")
d=g-s2
print("G08xK vs S2: seq-mean diff", (g.mean()-s2.mean()).round(4), "sd seq", d.std().round(4), "sd 900-mean", (d.std()/np.sqrt(900)).round(4))

# S2 test was 1.4322, CV 1.4100, gap +0.0222
# If a new model is similar, test_new ≈ 1.4322 + (cv_new-1.4100) + N(0, sig^2)
# sig for a moderately different model: interpolate? For very close, sig~0.001; for G08 vs stack maybe ~0.004-0.006
# Report a table: needed CV for 50% / 80% chance of test<1.43 under sig=0.003 and 0.006
import numpy as np
from scipy.stats import norm
print("Needed CV so P(test<1.43) = p, under test=1.4322+(CV-1.4100)+N(0,sig^2)")
for sig in [0.002,0.003,0.005,0.008]:
    row={}
    for p in [0.5,0.8,0.9]:
        # 1.4322+(cv-1.41)+z_p*sig = 1.43  => cv-1.41 = 1.43-1.4322 - z_p*sig
        # For P(X<1.43)=p, need 1.4322+(cv-1.41)+sig*z < 1.43 at the p-quantile of X...
        # X ~ N(1.4322+delta, sig^2), P(X<1.43)=p => 1.43 = mean + sig*z_p => mean = 1.43 - sig*z_p
        # 1.4322+delta = 1.43 - sig*z_p => delta = -0.0022 - sig*z_p,  delta=cv-1.41, cv=1.41-0.0022-sig*z_p
        z=norm.ppf(p)
        cv=1.4100 + (1.43-1.4322) - sig*z
        row[p]=round(cv,4)
    print("sig",sig, "needed CV for P=",row, "  (50% at", round(1.4100-0.0022,4), ")")
