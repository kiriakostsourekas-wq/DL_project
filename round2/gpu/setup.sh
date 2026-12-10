#!/bin/bash
# Runs on the login node. Creates only ~/eventflow_gpu/{code,data,env,logs,runs}.
set -euo pipefail
B=$HOME/eventflow_gpu
mkdir -p $B/data $B/logs $B/runs/oof $B/runs/logs $B/conda_pkgs
chmod 700 $B $B/data
cd $B
tar xzf code.tgz -C $B && mv -f $B/eventflow_code $B/code.new && rm -rf $B/code && mv $B/code.new $B/code
tar xzf data.tgz -C $B/data && rm -f data.tgz && chmod 600 $B/data/*
ls -la $B/data
if [ ! -x $B/env/bin/python ]; then
  CONDA_PKGS_DIRS=$B/conda_pkgs ~/miniconda3/bin/conda create -y -q -p $B/env -c conda-forge --override-channels python=3.13 pip >/dev/null
fi
P=$B/env/bin/python
$P -m pip install -q --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu128 \
 || $P -m pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128 \
 || $P -m pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
$P -m pip install -q --no-cache-dir numpy==2.5.3 pandas==3.1.0 scipy==1.18.1 scikit-learn==1.9.1 \
 || $P -m pip install -q --no-cache-dir numpy pandas scipy scikit-learn
$P -c "import torch,numpy,sklearn,pandas;print('versions',torch.__version__,torch.version.cuda,numpy.__version__,sklearn.__version__,pandas.__version__)"
