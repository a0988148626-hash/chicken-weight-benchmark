#!/bin/bash
cd "${CWB_WORKDIR:-/home/user/work}"
for m in resnet18.a1_in1k efficientnet_b0.ra_in1k convnext_tiny.fb_in22k_ft_in1k vit_small_patch14_dinov2.lvd142m vit_base_patch32_clip_224.openai; do
  if [ ! -f feats_$m.npy ]; then
    s=$(date +%s); python3 -I scripts/weight_feat.py data_hf feats_$m.npy $m > feat_$m.log 2>&1; echo "$m exit=$? $(( $(date +%s)-s ))s" >> backbones.log
  fi
done
echo ALLDONE >> backbones.log
