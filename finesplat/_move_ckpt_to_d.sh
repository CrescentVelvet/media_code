#!/usr/bin/env bash
# 逐个迁移：cp → 校验大小 → 删源；跨 fs 的 mv 中途断了会留下半截文件
set -o pipefail
SRC=/home/velvet/ckpt/stage1_1a_ema
DST=/mnt/d/output/model/finesplat
EXPECT=1531859806

echo "=== 清理 D 盘残缺文件（大小不符才删） ==="
for f in "$DST"/*.pt; do
    [ -f "$f" ] || continue
    sz=$(stat -c%s "$f")
    if [ "$sz" != "$EXPECT" ]; then
        echo "  🗑️ 残缺 $(basename "$f")  $sz != $EXPECT  → 删除"
        rm -f "$f"
    fi
done

echo "=== 逐个迁移 ==="
for f in "$SRC"/*.pt; do
    [ -f "$f" ] || continue
    b=$(basename "$f")
    t="$DST/$b"
    if [ -f "$t" ] && [ "$(stat -c%s "$t")" = "$EXPECT" ]; then
        echo "  ⏭️  $b 已在 D 盘且完整 → 删源"
        rm -f "$f"
        continue
    fi
    echo "  📦 $b 复制中..."
    cp "$f" "$t.part" || { echo "  ❌ cp 失败"; continue; }
    if [ "$(stat -c%s "$t.part")" = "$EXPECT" ]; then
        mv "$t.part" "$t"
        rm -f "$f"
        echo "  ✅ $b 完成并删除源"
    else
        echo "  ❌ $b 大小不符，保留源文件"
        rm -f "$t.part"
    fi
done

echo "=== 最终 ==="
echo "D 盘:"
ls -la "$DST"/*.pt | awk '{printf "  %12d  %s\n", $5, $9}'
echo "WSL 残留:"
ls -A "$SRC" 2>/dev/null || echo "  (空)"
du -sh "$SRC" 2>/dev/null
df -h /home /mnt/d | tail -2
