#!/usr/bin/env bash
# verify_ema_patch.sh —— EMA 条件化补丁落位核验（只读）
set -u
for f in /data/00950754/repos/MVP/train_stage3.py /data/00950754/repos/2Xplat/src/commands/train.py; do
    echo "== $f =="
    grep -n -B2 -A4 "keep EMA restored" "$f"
done
/data/00950754/envs/mvp/bin/python - <<'PYEOF'
import ast
for p in ("/data/00950754/repos/MVP/train_stage3.py",
          "/data/00950754/repos/2Xplat/src/commands/train.py"):
    ast.parse(open(p, encoding="utf-8").read(), filename=p)
    print("AST OK", p)
PYEOF
echo VERIFY_DONE
