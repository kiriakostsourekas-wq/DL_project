# GPU queue proposal (for when the MBZUAI cluster is reachable)

Status: cluster SSH is still blocked. a one-time ssh-copy-id from the user's Mac is needed:
`ssh-copy-id -i ~/.ssh/<agent key>.pub mbzu-cluster` (one time). After that the box can drive
the cluster through the Mac (`ssh -i ~/.ssh/<agent key> -o IdentitiesOnly=yes mbzu-cluster`).

Code to ship: local branch `round2-cpu` (worktree this folder). Data: copy
`eventflow_train.csv` and `eventflow_test.csv` only (NOT the test labels) to the cluster.
The current trainer picks MPS or CPU; on the cluster add `device="cuda"` (one-line change in
`seqmodels/trainer.py::default_device`, cuda > mps > cpu) before launching.

Every job below writes `oof/<id>.npz` with `scripts/cpu_oof.py <id>` (works on GPU once the device
line is changed), then `scripts/blend.py` combines on the box. Selection is on nested CV only.

## Tier 1 (highest value, ~8-12 GPU-h)

| id | what | why | est. cost |
|---|---|---|---|
| G08 x4 seeds | G08 seeds 1-4 with OOF | seed averaging of the strongest member; cheap, reliable 0.002-0.005 | 4 x ~0.5 h |
| F01 x3 seeds | late-fusion GRU (if CPU F01 beats G08) | best single-model candidate | 3 x ~0.6 h |
| F02 | F01 + decay counts at the head | combines F01 and W03 | ~0.6 h |
| K03 | GRU d=256, lr 1e-3, 80 epochs, patience 8 | bigger GRU without G09's lr change | ~1 h |
| L01 | LSTM on the G08 recipe | architecture diversity for the blend | ~0.6 h |
| R09 x2 seeds | Transformer seeds | blend diversity | 2 x 0.2 h |

## Tier 2 (~10-20 GPU-h)

| id | what |
|---|---|
| F03 | late-fusion GRU, d=256, plus trends/system_norm features at the head |
| N02/N03 | causal TCN (receptive field ~29; multi-scale kernels 3+5) for diversity |
| H02 | R09 + log-time attention bias |
| X02 | regime-gated blend (weights depend on prefix position / recent event mix), fit on OOF |
| distillation | train a GRU on the soft OOF targets of the best blend (in-fold only) |

## Rules

- No test labels on the cluster. Score the test set at most once, for one frozen final candidate,
  and record it in `EXPERIMENTS.md` (and disclose in the report).
- Keep the same folds (seed 2210) so cluster OOF files blend with the box ones.

## Update 5 Dec 22:15 (after test scoring #1 and gap diagnosis)

The CV→test gap is test-sample noise (sd ≈ 0.042 on 900 labels), so the only lever is a better CV.
Target: ~1.40 CV for a likely ≤1.43 test. Priority on GPU (all with `scripts/cpu_oof.py <id> [--seed s]`,
resumable per fold, outputs blend directly with the box OOFs):

1. F01 seeds 1–4 and F03 seeds 0–2 (richer late-fusion head): seed averaging of the best members.
2. F01-d256: `net_kwargs={"d_model":256}`, 80 epochs, patience 8 (bigger late-fusion GRU, lr 1e-3).
3. L02 (late-fusion LSTM) seeds 0–2: diversity.
4. Late-fusion Transformer (R09 tokens + same late head) — currently not implemented; ~0.5 day of code.
5. In-fold distillation: train F01 on soft targets from the stack's OOF (fold-correct), 1 seed.
Each job ≈ G08 cost on CPU (1.5–3 h); expected ~10–20 min each on one GPU.

## Update 6 Dec 18:40 — cluster running (see EXPERIMENTS.md "GPU arm")

Access: from a team member's Mac, key `~/.ssh/<agent key>`, host iskhak.tazhibaev@login-student-lab.mbzu.ae. Folder `~/eventflow_gpu` only.
Jobs (all named ef_*): smoke 354152 (done, ok); `ef_pool` 354153 (running, gpu-01, 1 GPU), then 354169 → 354170 (afterany chain, 8 h each).
Task list = `~/eventflow_gpu/tasks.tsv` (copy: `round2/gpu/tasks.tsv`), worked top-down, resumable per fold:
N04 s2–s10, N06 s2–s8, F01 s2–s10, G08 s2–s6, N04-d256, F01-d256, G08-d256, F01-d256-e80, N04-d192-k5, F03 s1–s5,
N05 s2–s4, L02 s1–s2, R09 s1–s3 (F05 dropped: rejected on box). Edit tasks.tsv to add work; the pool re-reads it.
Pull: cluster `runs/oof/*.npz` → Mac (scp) → box `oof/gpu/` (CopyToBox, ≤100 MB per file; tar+split for batches).
Pool 354153 finished its first list; 354169 running (gpu-01), 354170 queued behind it.

## Update 6 Dec 20:35
Pool 354386 running on gpu-01 (4 procs), after finishing 354296 (28 tasks). Queued now (tasks.tsv): NF3 s5–s8, NF3K5 s1–s3 (TCN k5/d112 + F03 head), HF100 s5–s6, RF s5–s6, F03D3 s4–s5, F03W s4–s5 (17 tasks, ETA ≈ 21:05).
No more N04/N06/L02/G08/d256 seeds (saturated, per stack worker). Rejected: RF50, HF (block 30). Status file on cluster: ~/eventflow_gpu/STATUS.md.
oof/gpu/ on the box holds 77 files (all format-checked). Next pull = the 17 queued tasks.

## Update 6 Dec 21:45 (DLE-2)
Pool 354446 running on gpu-01 since 21:30 (waited until 21:39 for a free GPU), then chained 354447 → 354448 (afterany). Tasks, F03-head only: F03D3-s5, F03W-s4, NF3 s8–s10, F03D3 s6–s10, F03W s6–s10,
F03L s1–s6 (new: F03 head with an LSTM), NF3K5 s1–s3 (last). Removed: RF, HF*. Not added: SWA/checkpoint averaging — not supported by the trainer (would need a trainer change); skipped.
Expected ETA ≈ 22:30 if the GPU stays free (4 procs, ≈5 min/model). Pull the finished ones afterwards (≈24 files ≈ 780 MB ≈ 9 chunks).

## Update 6 Dec 23:05 (DLE-2)
All 24 retry tasks done and pulled (oof/gpu/ = 106 files). Cluster survey: partition `gpu` (gpu-01..04, 8× RTX 5000 Ada each) has QOS gpu-1 = 1 GPU / 16 CPU per user → only ONE ef_pool job allowed; `ws-ia` has 38 idle nodes but QOS ia-std = 2 jobs/user, Claude's slots, not used.
Other users' processes fill parts of gpu-01…03 GPUs even when Slurm shows them free (e.g. GPU 0 on gpu-03: ~25 GB used by someone else), so our pool checks free memory first.
Pool 354576 (--exclude=gpu-01,gpu-02 → landed on gpu-03) for F03L s7–s10 is waiting for ≥10 GB free (7.6 GB free); it gives up at ~23:14. Low value (F03L already has 6 seeds); re-submit with `sbatch --exclude=gpu-01,gpu-02 ef_pool.sh` if wanted.
No more tasks queued.
