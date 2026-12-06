#!/bin/bash
cd "$(git rev-parse --show-toplevel)"
python scripts/avg_oof.py N04N05 N04,N05
python scripts/blend.py G08x2,F01F03,R09,W03,T05,T07,N04,N05 --only geo,stack
python scripts/blend.py G08x2,F01F03,R09,W03,T05,T07,N04N05 --only geo,stack
