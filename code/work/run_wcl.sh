#!/bin/bash
# WatchCL vs supervised Transformer: 27 Oct, 28 Oct, gap fold (gap waits for nn_x2g.npz from the gap queue)
for D in 27 28; do
  MODE=sup EPOCHS=4 VALDAY=2026-10-$D .venv/bin/python work/train_watchcl.py wsup_$D
  MODE=cl EPOCHS=4 FT=1 VALDAY=2026-10-$D .venv/bin/python work/train_watchcl.py wcl_$D
done
until [ -f work/cache/nn_x2g.npz ] && ! pgrep -f "train_nn.py" >/dev/null; do sleep 60; done
MODE=sup EPOCHS=4 X2=x2g VALDAY=2026-10-28 SKIPDAY=2026-10-27 .venv/bin/python work/train_watchcl.py g_wsup
MODE=cl EPOCHS=4 FT=1 X2=x2g VALDAY=2026-10-28 SKIPDAY=2026-10-27 .venv/bin/python work/train_watchcl.py g_wcl
echo WCLDONE
