#!/usr/bin/env bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate umvp
DS="/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2"
for c in "$@"; do
  d="$DS/${c}_nopose_recentered"
  n=0
  for m in hisi finesplat_orbit mvp umvp; do
    [ -f "$d/$m/orbit/orbit.mp4" ] && n=$((n+1))
  done
  if [ "$n" = "4" ]; then
    echo "=== $c ==="
    ~/miniconda3/envs/umvp/bin/python /mnt/c/code/media_code/umvp/22_make_fourway.py --case-dir "$d" --layout 1x4 2>&1 | tail -2
  else
    echo "=== $c 未完成 ($n/4) ==="
  fi
done
