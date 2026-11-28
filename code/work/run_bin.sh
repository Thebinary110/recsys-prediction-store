#!/bin/bash
for D in 27 28; do
  VALDAY=2026-10-$D .venv/bin/python work/train_bin.py bin_$D
  VALDAY=2026-10-$D EXTRA=1 .venv/bin/python work/train_bin.py binx_$D
done
echo BINDONE
