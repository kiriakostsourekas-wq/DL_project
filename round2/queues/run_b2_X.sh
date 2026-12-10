#!/bin/bash
cd "$(git rev-parse --show-toplevel)"
python scripts/blend.py G08xK2,F01xK2,F03xK2,N04xK2,N05xK,R09xK,W03,T05,T07 --tag cA --only stack,geo
python scripts/blend.py G08xK2,F01xK2,F03xK2,N04xK2,N05xK,R09xK,W03,T05,T07,NF3xK --tag cB --only stack,geo
python scripts/blend.py G08xK2,F01xK2,F03xK2,N04xK2,N05xK,R09xK,W03,T05,T07,NF3xK,HFxK,RFxK --tag cE --only stack,geo
