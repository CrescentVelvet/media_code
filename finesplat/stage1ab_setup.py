# -*- coding: utf-8 -*-
"""stage1ab_setup.py —— 服务器侧 MVP 仓 Stage-1 (1-a/1-b) 适配部署（幂等）。

做四件事，全部可重复执行：
  1. 复制 finesplat/mvp_offset.py -> $MVP_ROOT/model/mvp_offset.py（1-b 缺失模型）；
  2. 修补 $MVP_ROOT/model/mvp.py 的 stage-1 Prope 注意力硬编码（公开版写死
     480x256/patch8 的 RoPE 表，与官方 1-a/1-b 配置 resize=224 patch=4 不符；
     按 FineSplat stage1.py 的参数化公式对齐，见 finesplat/STAGE1_ALIGNMENT.md）；
  3. 生成 $MVP_ROOT/configs/api_keys.yaml 占位 key（wandb 离线模式用）；
  4. --data-txt 给定 scene 清单时生成 MVP data_path（逐行 opencv_cameras.json 路径）。

除以上外不修改任何官方文件；修补带一次性 .bak_stage1 备份与幂等标记。
所有改动可用 --check 核验。

用法：
  python stage1ab_setup.py --mvp-root /data/00950754/repos/MVP \
      --data-txt /data/00950754/repos/MVP/data/dl3dv_train.txt \
      --scene-json-list /data/sata/00950754/dl3dv/dl3dv_480_fs/train_scenes.txt \
      --scene-json-dir /data/sata/00950754/dl3dv/dl3dv_480_fs/train
  python stage1ab_setup.py --mvp-root ... --check
"""
import argparse
import hashlib
import os
import shutil
import sys

PATCH_MARKER = "[stage1-repro]"

OLD_ATTENTION = """            if config.training.train_stage == 1:
                self.attention2 = PropeDotProductAttention(
                head_dim=64, patches_x=30, patches_y=16,
                image_width=480, image_height=256,
                num_register_tokens=self.num_register_tokens)

                self.attention3 = PropeDotProductAttention(
                    head_dim=64, patches_x=15, patches_y=8,
                    image_width=480, image_height=256,
                    num_register_tokens=self.num_register_tokens)"""

NEW_ATTENTION = """            if config.training.train_stage == 1:
                # [stage1-repro] 按 FineSplat stage1.py 口径参数化（patches_x=width//
                # (patch_size*2)）；公开版硬编码 480x256 对应 patch8，与官方 1-a/1-b
                # 配置 resize=224 patch=4 不符，直接跑会 RoPE 表长不匹配。
                # 注意官方 1-a/1-b yaml 只有 resize_h（square_crop 恒真、res_dict 全 224²），
                # resize_w 仅 1-c stage1.yaml 带；故缺省回退 resize_h，与官方语义一致。
                _resize_w = config.data.get("resize_w", config.data.resize_h)
                self.attention2 = PropeDotProductAttention(
                head_dim=64,
                patches_x=_resize_w // (config.model.patch_size * 2),
                patches_y=config.data.resize_h // (config.model.patch_size * 2),
                image_width=_resize_w, image_height=config.data.resize_h,
                num_register_tokens=self.num_register_tokens)

                self.attention3 = PropeDotProductAttention(
                    head_dim=64,
                    patches_x=_resize_w // (config.model.patch_size * 4),
                    patches_y=config.data.resize_h // (config.model.patch_size * 4),
                    image_width=_resize_w, image_height=config.data.resize_h,
                    num_register_tokens=self.num_register_tokens)"""

API_KEYS_YAML = "wandb: offline-dummy-key-stage1-repro\n"


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deploy_mvp_offset(mvp_root, media_code_finesplat, check=False):
    src = os.path.join(media_code_finesplat, "mvp_offset.py")
    dst = os.path.join(mvp_root, "model", "mvp_offset.py")
    if check:
        ok = os.path.isfile(dst) and sha256_of(src) == sha256_of(dst)
        print(f"{'✅' if ok else '❌'} model/mvp_offset.py 与 media_code 源一致: {dst}")
        return ok
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isfile(dst) and sha256_of(src) == sha256_of(dst):
        print(f"⏭️  model/mvp_offset.py 已是最新（{sha256_of(src)[:12]}）")
        return True
    shutil.copyfile(src, dst)
    print(f"✅ 已部署 model/mvp_offset.py（sha256 {sha256_of(dst)[:12]}）")
    return True


def patch_attention(mvp_root, check=False):
    target = os.path.join(mvp_root, "model", "mvp.py")
    with open(target, encoding="utf-8") as f:
        content = f.read()
    if PATCH_MARKER in content:
        print("⏭️  model/mvp.py 注意力参数化补丁已生效（幂等跳过）")
        return True
    if OLD_ATTENTION not in content:
        print(f"❌ model/mvp.py 中找不到预期硬编码块，拒绝盲目修补: {target}", file=sys.stderr)
        return False
    if check:
        print("❌ model/mvp.py 未打补丁")
        return False
    backup = target + ".bak_stage1"
    if not os.path.exists(backup):
        shutil.copyfile(target, backup)
        print(f"📦 备份 -> {backup}")
    new_content = content.replace(OLD_ATTENTION, NEW_ATTENTION, 1)
    if new_content == content:
        print("❌ 替换未生效（内容未变化）", file=sys.stderr)
        return False
    # LF 写回，防 CRLF 污染
    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write(new_content)
    print("✅ model/mvp.py stage-1 注意力已参数化（224² 口径）")
    return True


def ensure_api_keys(mvp_root, check=False):
    path = os.path.join(mvp_root, "configs", "api_keys.yaml")
    if check:
        ok = os.path.isfile(path)
        print(f"{'✅' if ok else '⚠️ '} configs/api_keys.yaml: {path if ok else '缺失（wandb 离线需占位 key）'}")
        return ok
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.isfile(path):
        print(f"⏭️  configs/api_keys.yaml 已存在（不覆盖用户文件）")
        return True
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(API_KEYS_YAML)
    print(f"✅ 已生成占位 configs/api_keys.yaml（WANDB_MODE=offline 下不联网）")
    return True


def write_data_txt(data_txt, scene_json_list, scene_json_dir, check=False):
    if scene_json_list is None:
        return True  # 未要求
    if check:
        ok = os.path.isfile(data_txt)
        n = sum(1 for _ in open(data_txt)) if ok else 0
        print(f"{'✅' if ok else '❌'} data_path 清单: {data_txt}（{n} 行）")
        return ok
    with open(scene_json_list, encoding="utf-8") as f:
        scenes = [ln.strip() for ln in f if ln.strip()]
    lines = []
    missing = []
    for s in scenes:
        p = os.path.join(scene_json_dir, s, "opencv_cameras.json")
        (lines if os.path.isfile(p) else missing).append(p if os.path.isfile(p) else s)
    os.makedirs(os.path.dirname(data_txt), exist_ok=True)
    with open(data_txt, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"✅ 已生成 {data_txt}：{len(lines)} 行，缺 json {len(missing)} 个")
    if missing:
        print(f"   缺失示例: {missing[:5]}")
    return len(missing) == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--mvp-root", required=True, help="MVP 仓工作副本根目录")
    ap.add_argument("--media-code-finesplat", default=here,
                    help="media_code/finesplat 目录（含 mvp_offset.py 源）")
    ap.add_argument("--data-txt", default=None, help="要生成的 MVP data_path 清单")
    ap.add_argument("--scene-json-list", default=None, help="逐行 scene_id 清单")
    ap.add_argument("--scene-json-dir", default=None, help="scene_id -> <dir>/<id>/opencv_cameras.json")
    ap.add_argument("--check", action="store_true", help="只核验不修改")
    args = ap.parse_args()

    ok = True
    ok &= deploy_mvp_offset(args.mvp_root, args.media_code_finesplat, check=args.check)
    ok &= patch_attention(args.mvp_root, check=args.check)
    ok &= ensure_api_keys(args.mvp_root, check=args.check)
    ok &= write_data_txt(args.data_txt, args.scene_json_list, args.scene_json_dir, check=args.check)
    print("== check 通过 ==" if ok else "== 存在未就绪项 ==")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
