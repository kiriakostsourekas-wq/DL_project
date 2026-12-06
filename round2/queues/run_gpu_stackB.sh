#!/bin/bash
cd "$(git rev-parse --show-toplevel)"
python scripts/blend.py GRUfam,TCNfam,L02xK,R09,W03,T05,T07 --tag S3 --only geo,stack
python scripts/blend.py G08xK,F01xK,F03xK,N04xK,N06xK,L02xK,N05,R09,W03,T05,T07,F01d256x2,N04-d256,G08-d256 --tag S4 --only geo,stack
