"""Smoke test for round-2 additions on a small real subset: lookahead guard + shapes."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, torch
from eventflow import data as D
from eventflow.experiments import cross_validate
from eventflow.registry import build_model
torch.set_num_threads(2)
train = D.add_next_event(D.load_train())
ids = np.sort(train.sequence_id.unique())[:250]
sub = train[train.sequence_id.isin(ids)].reset_index(drop=True)
del train
for e in sys.argv[1].split(","):
    def fp(tr, va, e=e):
        m = build_model(e)
        if hasattr(m, "device"):
            m.device = torch.device("cpu"); m.max_epochs = 2
        if hasattr(m, "params") and "max_iter" in m.params:
            m.params["max_iter"] = 30
        return m.fit(tr).predict_proba(va)
    t = time.time()
    cv = cross_validate(fp, sub, n_folds=2)
    print(e, np.round(cv.fold_scores, 4), cv.leak_check, f"{time.time()-t:.0f}s", flush=True)
