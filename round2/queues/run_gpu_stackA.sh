#!/bin/bash
cd "$(git rev-parse --show-toplevel)"
python scripts/blend.py G08xK,F01xK,F03xK,N04xK,N06xK,L02xK,N05,R09,W03,T05,T07 --tag S1 --only geo,stack
python scripts/blend.py G08xK,F01xK,F03xK,N04xK,N05,R09,W03,T05,T07 --tag S2 --only geo,stack
