#!/bin/bash
# compute-matched supervised baseline: same number of optimizer updates as WatchCL (4 joint + 1 fine-tune = 5 epochs)
until ! pgrep -f run_wcl.sh >/dev/null; do sleep 60; done
for D in 27 28; do MODE=sup EPOCHS=5 VALDAY=2026-10-$D .venv/bin/python work/train_watchcl.py wsup5_$D; done
MODE=sup EPOCHS=5 X2=x2g VALDAY=2026-10-28 SKIPDAY=2026-10-27 .venv/bin/python work/train_watchcl.py g_wsup5
echo WSUP5DONE
