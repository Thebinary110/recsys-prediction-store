#!/bin/bash
export BASEHARD=novec; NV=$(cat loop/novec_drop.txt)
loop/exp.sh cold10 hard DROP=$NV COLDSIM=0.10
loop/exp.sh cold25 hard DROP=$NV COLDSIM=0.25
echo Q5DONE
