"""Round 18/20: exact and near-duplicate sequences (train vs train, train vs test prefixes). No test labels."""
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from collections import defaultdict

tr = train()
te = D.load_test()

def seq_events(df):
    return df.groupby("sequence_id", sort=False)["event_id"].apply(lambda s: tuple(s.astype(int).tolist()))

etr = seq_events(tr)
ete = seq_events(te)
print("train seqs", len(etr), "unique event-tuples", etr.nunique(),
      "exact event-sequence dups (extra copies)", int(len(etr)-etr.nunique()))
# groups of exact dups
vc = etr.value_counts()
dups = vc[vc>1]
print("exact-duplicate groups", len(dups), "seqs involved", int(dups.sum()), "sizes", dups.value_counts().to_dict())
# are exact dups also equal in timestamps/sensors, or only events?
if len(dups):
    ex = dups.index[0]
    ids = etr[etr==ex].index.tolist()
    print("example exact-event-dup ids", ids[:6])
    a,b = tr[tr.sequence_id==ids[0]], tr[tr.sequence_id==ids[1]]
    print("  same timestamps?", np.allclose(a.timestamp.values, b.timestamp.values))
    print("  same severity?", np.array_equal(a.severity.values, b.severity.values))
    print("  same device/fw?", a.device_family.iloc[0], b.device_family.iloc[0], a.firmware_channel.iloc[0], b.firmware_channel.iloc[0])

# test prefixes: is any test prefix an exact prefix of a train sequence, or equal to a train prefix of the same length?
# For each test prefix of length L, hash the event tuple and look up train prefixes of length L
from hashlib import blake2b
def h(t):
    return blake2b(np.asarray(t, dtype=np.int8).tobytes(), digest_size=8).digest()

# Build train prefix hashes at every test-relevant length? Test prefixes are 90-220. That's a lot.
# Instead: for each train seq, store hashes of prefixes at lengths that appear in test, but first collect test lengths.
tlen = te.groupby("sequence_id", sort=False).size()
print("test prefix length range", int(tlen.min()), int(tlen.max()))

# Hash all train prefixes at each unique test length would be 131 lengths * 6500 = 850k hashes — fine.
lengths = sorted(tlen.unique())
# Build dict: (length, hash) -> list of train seq ids
inv = defaultdict(list)
for sid, evs in etr.items():
    L = len(evs)
    # store every prefix length in the test set that this train seq can provide
    # only store if L >= ell
    # that's 131 * 6500 hashes still
    for ell in lengths:
        if L >= ell:
            inv[(ell, h(evs[:ell]))].append(sid)

n_exact = 0
n_multi = 0
hits_per = []
for sid, evs in ete.items():
    ell = len(evs)
    hits = inv.get((ell, h(evs)), [])
    hits_per.append(len(hits))
    if hits:
        n_exact += 1
        if len(hits) > 1: n_multi += 1
print("test prefixes that exactly match a train prefix of the same length:", n_exact, "/", len(ete),
      "of which match >1 train seq", n_multi)
print("hit-count distribution", pd.Series(hits_per).value_counts().sort_index().head(10).to_dict())

# Near-duplicates among train: hash of first 90 events, and of the full event tuple "signature" of counts
sig90 = etr.map(lambda t: h(t[:90]))
print("unique first-90 event hashes", sig90.nunique(), "train seqs sharing a first-90 with another",
      int((sig90.map(sig90.value_counts())>1).sum()), "groups", int((sig90.value_counts()>1).sum()))

# event-count signatures (14-dim) — identical mix
cnt = np.stack([np.bincount(t, minlength=14) for t in etr])
# identical count vectors
key = [tuple(r.tolist()) for r in cnt]
kvc = pd.Series(key).value_counts()
print("identical event-count vectors: groups", int((kvc>1).sum()), "seqs", int(kvc[kvc>1].sum()))

# cosine / L1 near-duplicates of event mixes: pairwise is 6500^2/2 too big? 6500^2 * 14 is fine in numpy actually
# compute max cosine similarity of each seq to any other (event-frequency vectors)
freq = cnt / cnt.sum(1, keepdims=True)
# use a cheap blocking: compare within device_family
fam = tr.groupby("sequence_id", sort=False).device_family.first().reindex(etr.index)
# all-pairs cosine in one matmul 6500x6500
S = freq @ freq.T
np.fill_diagonal(S, -1)
mx = S.max(0)
print("max cosine similarity of event-mix to another train seq:",
      pd.Series(mx).describe(percentiles=[.5,.9,.99,.999]).round(4).to_dict())
print("frac with a neighbour cosine >= 0.99 / 0.95 / 0.90:",
      float((mx>=0.99).mean()).round(4), float((mx>=0.95).mean()).round(4), float((mx>=0.90).mean()).round(4))

# Train vs test event-mix: max cosine of each test prefix's event mix to any train (full or prefix of same length)?
# Use full train frequencies vs test prefix frequencies — slightly apples-to-oranges but a shift check
ctest = np.stack([np.bincount(t, minlength=14) for t in ete]); ftest = ctest/ctest.sum(1,keepdims=True)
ST = ftest @ freq.T
mx_te = ST.max(1)
print("test prefix: max cosine to a train seq event-mix",
      pd.Series(mx_te).describe(percentiles=[.5,.9,.99]).round(4).to_dict())
print("frac test with a train neighbour >=0.99/0.95:", float((mx_te>=0.99).mean()).round(4), float((mx_te>=0.95).mean()).round(4))

# If exact prefix matches exist, check whether S2 is unusually confident / low-entropy on those test rows — no labels
if n_exact:
    d = np.load(R+"/blends/S2_stack.npz", allow_pickle=True)
    T = d["test_proba"].astype(float); tseq = d["test_seq"]
    H = -(T*np.log(T+1e-15)).sum(1)
    matched = np.array(hits_per)>0
    # align tseq order with ete.index
    order = pd.Index(ete.index)
    # test_seq should match
    print("test_seq equals ete index", np.array_equal(tseq, order.to_numpy()) if len(tseq)==len(order) else "len mismatch", len(tseq), len(order))
    # map
    pos = pd.Series(np.arange(len(tseq)), index=tseq)
    m = pos.reindex(ete.index).to_numpy()
    print("S2 pred-entropy: matched prefixes", H[m[matched]].mean().round(4), "unmatched", H[m[~matched]].mean().round(4))

fig, ax = plt.subplots(1,2,figsize=(10,3.5))
ax[0].hist(mx, bins=40, range=(0.7,1.0)); ax[0].set_title("train: max event-mix cosine to another train seq")
ax[0].set_xlabel("cosine")
ax[1].hist(mx_te, bins=40, range=(0.7,1.0), color="C1"); ax[1].set_title("test prefix: max event-mix cosine to a train seq")
ax[1].set_xlabel("cosine")
plt.tight_layout(); plt.savefig(FIG+"/r18_duplicates.png", dpi=110)
print("wrote figs/r18_duplicates.png")
