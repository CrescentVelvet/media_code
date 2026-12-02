#!/bin/bash
# 验证 monitor31 接入：清单可用性 + 条数硬断言（能失败才有判别力）
set -u
FSDIR=/data/00950754/code/media_code/finesplat
PY=/data/00950754/envs/mvp/bin/python
FS=/data/00950754/repos/FineSplat
DATA=/data/sata/00950754/dl3dv/dl3dv_480_fs
CK="$FS/pretrained_weights/train/stage1_224res.pt"

echo "=== 1. 清单格式 ==="
wc -l "$FSDIR/monitor31_scenes.txt"
sha256sum "$FSDIR/monitor31_scenes.txt" | cut -c1-16

echo "=== 2. 判据核算：31 个是否全部可用 ==="
"$PY" - <<'PYEOF'
import importlib.util, json, os
d = "/data/00950754/code/media_code/finesplat"
spec = importlib.util.spec_from_file_location("m", os.path.join(d, "evaluate_stage1.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
want = [l.strip() for l in open(os.path.join(d, "monitor31_scenes.txt"), encoding="utf-8") if l.strip()]
print("清单条数:", len(want), "唯一:", len(set(want)))
fx = json.load(open("/data/00950754/repos/FineSplat/src/data/DL3DV/eval_ctx6_tgt8.json", encoding="utf-8"))
good, bad = m.check_scenes("/data/sata/00950754/dl3dv/dl3dv_480_fs", want, fx)
print(f"可用 {len(good)}/{len(want)}  rejected={bad}")
print("VERDICT:", "PASS 31/31" if len(good) == 31 and not bad else "FAIL")
PYEOF

echo "=== 3. 负例：30 项清单喂给 monitor31，必须被拒（exit!=0） ==="
head -30 "$FSDIR/monitor31_scenes.txt" > /tmp/bad30.txt
"$PY" "$FSDIR/evaluate_stage1.py" --repo "$FS" --ckpt "$CK" --ref-ckpt "$CK" \
  --data-root "$DATA" --protocol main --views 6 \
  --scene-set monitor31 --scenes-file /tmp/bad30.txt \
  --out-base /tmp/m31_neg 2>&1 | tail -5
RC=${PIPESTATUS[0]}
echo "RC=$RC"
[ "$RC" != "0" ] && echo "NEG_PASS 30项被拒" || echo "NEG_FAIL 30项竟然通过"

echo "=== 4. 正例：31 项（用 sta 目录做 out-base），应能进入推理阶段 ==="
# 只验到场景校验通过（推理需要 GPU，这里在登录节点跑会失败，故只看校验段）
"$PY" "$FSDIR/evaluate_stage1.py" --repo "$FS" --ckpt "$CK" --ref-ckpt "$CK" \
  --data-root "$DATA" --protocol main --views 6 \
  --scene-set monitor31 --out-base /tmp/m31_pos 2>&1 | grep -E "scenes:|scene_list_sha256|REJECT" | head -4
echo "(能看到 scenes: want=31 usable=31 即校验段通过)"
