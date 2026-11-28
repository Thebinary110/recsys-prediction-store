#!/bin/bash
# loop queue 2: waits for queue 1 (by its done marker), then feature experiments + CatBoost
until grep -q Q1DONE loop/out_queue1.log 2>/dev/null; do sleep 30; done
.venv/bin/python loop/prep_top.py > loop/out/top300_prep.txt 2>&1
loop/exp.sh top300 hard DROP=$(cat loop/top300_drop.txt)
for x in pca pvdev hada rowst; do XS=$x loop/exp.sh $x hard; done
TRAIN=loop/train_cat.py PARAMS='{}' loop/exp.sh cat add
echo Q2DONE
