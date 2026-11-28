#!/bin/bash
# Round 6 #25: logit-regression distillation screen (seed 0, 3 folds, 2 arms). Never submits.
cd $HOME/Desktop/kca-data_eng/sharechat; O=loop/out_queue10.log; D=$(cat loop/novec_drop.txt)
loop/fold.sh dlg75 "0" dist PARAMS='{"min_child_weight": 1000}' DROP="$D" LOGIT=1 >> $O 2>&1 && echo DLG75_DONE >> $O
loop/fold.sh dlg100 "0" dist PARAMS='{"min_child_weight": 1000}' DROP="$D" LOGIT=1 SOFT=1.0 >> $O 2>&1 && echo DLG100_DONE >> $O
echo QUEUE10_DONE >> $O
