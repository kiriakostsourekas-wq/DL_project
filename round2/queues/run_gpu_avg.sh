#!/bin/bash
cd "$(git rev-parse --show-toplevel)"
A="python scripts/avg_oof.py"
$A G08xK G08,G08-s1,G08-gpu,G08-s2,G08-s3
$A F01xK F01,F01-s1,F01-s2,F01-s3,F01-s4,F01-s5,F01-s6,F01-s7,F01-s8,F01-s9,F01-s10
$A F03xK F03,F03-s1,F03-s2,F03-s3
$A N04xK N04,N04-s2,N04-s3,N04-s4,N04-s5,N04-s6,N04-s7,N04-s8,N04-s9,N04-s10
$A N06xK N06-s2,N06-s3,N06-s4,N06-s5
$A L02xK L02-s1
$A F01d256x2 F01-d256,F01-d256-e80
$A GRUfam G08xK,F01xK,F03xK
$A TCNfam N04xK,N06xK,N05
