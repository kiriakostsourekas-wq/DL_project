"""Score finished folds in oof/parts/<id>/ against full-run references (same protocol). python scripts/partial.py F04,L02"""
import sys, os; sys.path.insert(0,'src')
from pathlib import Path
RUNS=Path(os.environ.get('EVENTFLOW_RUNS','round2_runs'))
import numpy as np
from eventflow import data as D
from eventflow.validation import assign_folds, eval_mask
tr=D.add_next_event(D.load_train()); fr=tr['sequence_id'].map(assign_folds(tr['sequence_id'])).to_numpy(); y=tr['next_event_id'].to_numpy()
ll=lambda p,yy: float(-np.log(np.clip(p[np.arange(len(yy)),yy],1e-15,1)).mean())
refs=['G08','F01','F01-s1','F03']
R={n:{k:ll((d:=np.load(f'{RUNS}/oof/{n}.npz'))['proba'][d['fold']==k],d['y'][d['fold']==k]) for k in range(5)} for n in refs}
print('fold '+' '.join(f'{n:>8s}' for n in refs+sys.argv[1].split(',')))
P={}
for n in sys.argv[1].split(','):
    for k in range(1,6):
        f=f'{RUNS}/oof/parts/{n}/fold{k}.npz'
        if os.path.exists(f):
            rows=np.flatnonzero(fr==k-1); m=eval_mask(tr.iloc[rows]); P[(n,k-1)]=ll(np.load(f)['va'][:len(rows)][m],y[rows][m])
for k in range(5):
    print(f'{k:4d} '+' '.join(f'{R[n][k]:8.4f}' for n in refs)+' '+' '.join(f"{P.get((n,k),float('nan')):8.4f}" for n in sys.argv[1].split(',')))
