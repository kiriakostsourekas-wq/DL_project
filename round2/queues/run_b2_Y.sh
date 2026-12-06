#!/bin/bash
cd "$(git rev-parse --show-toplevel)"
python scripts/blend.py G08xK2,F01xK2,F03xK2,N04xK2,N05xK,R09xK,W03,T05,T07,HFxK,RFxK --tag cC --only stack,geo
python scripts/blend.py G08xK2,F01xK2,F03famK,N04xK2,NF3xK,N05xK,N06xK2,RFxK,HFxK,L02xK2,R09xK,W03,T05,T07 --tag cD --only stack,geo
