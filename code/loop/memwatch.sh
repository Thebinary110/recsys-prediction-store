#!/bin/bash
# Logs system available memory each minute; if it drops below 12 GB, kills AutoGluon / HGB / train_* jobs (never the paused MUSCLE_SAM run).
L=loop/memwatch.log
while true; do
  a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); s=$(free -g | awk 'NR==3{print $3}')
  echo "$(date '+%F %T') avail ${a}G swap ${s}G" >> $L
  if [ "$a" -lt 12 ]; then echo "$(date '+%F %T') LOW MEMORY -> killing ShareChat jobs" >> $L; pkill -f "work/ag_fold.py|work/train_hgb.py|work/train_xgb.py|work/train_tabm.py|work/train_excelformer.py|tissues-ml-run-graph"; fi
  sleep 60
done
