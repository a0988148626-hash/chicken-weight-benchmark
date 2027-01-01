#!/bin/bash
cd "${CWB_WORKDIR:-/home/user/work}"
# args: model tag lr
for s in 0 1 2; do
  [ -f pred_$2_seed$s.npz ] || python3 scripts/ft_weight_bb.py $1 8 $s $3 $2 > ft_$2_$s.log 2>&1
done
echo DONE >> ft_$2_done.log
