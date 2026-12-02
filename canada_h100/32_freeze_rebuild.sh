#!/bin/bash
# 32 号：干净副本重建冻结清单（W0 最后一项「可重复部署」实测）
#
# 证明目标：从 GitHub 冻结 commit 干净 clone → 统一部署链 → 与现网工作副本
# 逐文件哈希对拍全部一致。这才能说明冻结清单描述的是可重建状态，
# 而不是手工堆出来的快照。
#
# 在登录节点跑（不占 GPU，不提交作业）：clone 约 2GB、deploy 秒级、hash 约 1 分钟。
# 用法:
#   bash 32_freeze_rebuild.sh                 # 全流程
#   bash 32_freeze_rebuild.sh --reuse         # 复用已建副本，只重跑对拍
set -u
FSDIR=/data/00950754/code/media_code/finesplat
PY=/data/00950754/envs/mvp/bin/python
WORK=/data/00950754/output/freeze_rebuild
DATA=/data/sata/00950754/dl3dv/dl3dv_480_fs

echo "=== 0. 前置：本机提交已在服务器 pull 到位 ==="
git -C /data/00950754/code/media_code log -1 --format="media_code %H %s"
for f in freeze_rebuild_verify.py collect_freeze_manifest.py stage1_deploy.py; do
  if [ -f "$FSDIR/$f" ]; then echo "  ✅ $f"; else echo "  ❌ 缺 $FSDIR/$f"; exit 1; fi
done

echo ""
echo "=== 1. 判据自检（差异必被检出）==="
"$PY" "$FSDIR/freeze_rebuild_verify.py" --selftest || { echo "SELFTEST_FAIL"; exit 1; }

echo ""
echo "=== 2. 干净副本重建 + 对拍（含实际启动 YAML）==="
# --run-yaml-dir：GPT 第三轮复核 P2 —— 源模板哈希相等只证明"两份相同的模板"，
# 真正喂给 trainer 的是 24/33 号运行时生成的 1a/1b/1c.yaml（含 stop_steps 等覆盖）。
# 把它们一并冻结并记录相对源模板的覆盖差异，才算证明"那次训练用的是哪份配置"。
"$PY" "$FSDIR/freeze_rebuild_verify.py" \
  --work "$WORK" \
  --scene-json-list "$DATA/train_scenes.txt" \
  --scene-json-dir "$DATA/train" \
  --run-yaml-dir /data/00950754/output/stage1_8card/yaml \
  --run-yaml-dir /data/00950754/output/stage1_2xp_resume/yaml \
  --python "$PY" "$@"
RC=$?
echo ""
echo "REBUILD_RC=$RC"
if [ "$RC" = "0" ]; then
  echo "FREEZE_REBUILD: PASS"
else
  echo "FREEZE_REBUILD: FAIL —— 看 $WORK/freeze_rebuild_report.json"
fi
exit "$RC"
