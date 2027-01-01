#!/bin/bash
cd "${CWB_WORKDIR:-/home/user/work}"
while pgrep -f ft_weight_bb.py >/dev/null || ! [ -f ft_convnext_done.log ]; do sleep 60; done
for a in none strong; do for s in 0 1 2; do
  [ -f pred_aug${a}_seed$s.npz ] || python3 scripts/ft_weight_aug.py resnet18.a1_in1k 8 $s $a > ft_aug${a}_$s.log 2>&1
done; done
echo DONE > ft_aug_done.log
