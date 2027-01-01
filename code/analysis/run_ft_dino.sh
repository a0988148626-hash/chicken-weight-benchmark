#!/bin/bash
cd "${CWB_WORKDIR:-/home/user/work}"
for s in 0 1 2; do
  [ -f pred_dino_seed$s.npz ] || python3 scripts/ft_weight_bb.py vit_small_patch14_dinov2.lvd142m 8 $s 5e-5 dino > ft_dino_$s.log 2>&1
done
echo DONE > ft_dino_done.log
