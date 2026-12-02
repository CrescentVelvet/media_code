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

# ---- 2026-12-02 长训前复审修复（见 finesplat/STAGE1_ALIGNMENT.md 顶部）----
# 三个补丁均为精确字符串替换（锚点缺失/不唯一即拒绝），幂等标记 [stage1-repro]。

# P1-4 终止条件：train_stage3.py 外层 range(1000000) 在达到 train_steps 后只退内层，
# 进程空转到作业超时。改为同步退出外层循环，正常走 dist 收尾。
OLD_TERM_LOOP = "for epoch in range(1000000):"
NEW_TERM_LOOP = (
    "training_done = False  # [stage1-repro] 达到 train_steps 后同步退出外层循环\n"
    "for epoch in range(1000000):"
)
OLD_TERM_BREAK = (
    "    for data_dict in data_loader:\n"
    "        if cur_train_step == total_train_steps:\n"
    "            break\n"
)
NEW_TERM_BREAK = (
    "    for data_dict in data_loader:\n"
    "        if cur_train_step == total_train_steps:\n"
    "            training_done = True  # [stage1-repro] 原实现只退内层，外层继续空转\n"
    "            break\n"
)
OLD_TERM_END = "\ndist.barrier()\ndist.destroy_process_group()\n"
NEW_TERM_END = (
    "\n    if training_done:\n"
    "        break\n"
    "\n"
    "dist.barrier()\ndist.destroy_process_group()\n"
)

# P1-3a 恢复时连 EMA 一起恢复：trainer 把 ema 传入 auto_resume_job。
OLD_RESUME_CALL = (
    "optimizer, lr_scheduler, cur_train_step, cur_param_update_step = auto_resume_job(\n"
    "    ckpt_load_path,\n"
    "    model,\n"
    "    optimizer,\n"
    "    lr_scheduler,\n"
    "    reset_training_state,\n"
    ")\n"
)
NEW_RESUME_CALL = (
    "optimizer, lr_scheduler, cur_train_step, cur_param_update_step = auto_resume_job(\n"
    "    ckpt_load_path,\n"
    "    model,\n"
    "    optimizer,\n"
    "    lr_scheduler,\n"
    "    reset_training_state,\n"
    "    ema=ema,  # [stage1-repro] resume 时恢复 ckpt 内 EMA，不用当前 model 重建\n"
    ")\n"
)

# P1-3b auto_resume_job：显式文件缺失/损坏即终止；resume 时恢复 EMA。
OLD_AR_SIG = (
    "def auto_resume_job(\n"
    "    load_path,\n"
    "    model,\n"
    "    optimizer,\n"
    "    lr_scheduler,\n"
    "    reset_training_state\n"
    "):"
)
NEW_AR_SIG = (
    "def auto_resume_job(\n"
    "    load_path,\n"
    "    model,\n"
    "    optimizer,\n"
    "    lr_scheduler,\n"
    "    reset_training_state,\n"
    "    ema=None,  # [stage1-repro] 传入则恢复 ckpt 内 EMA（仅 resume 情形）\n"
    "):"
)
OLD_AR_EMPTY = (
    "    all_ckpt_paths = find_checkpoints(load_path)\n"
    "    if len(all_ckpt_paths) == 0:\n"
    '        print_rank0(f"No checkpoint found in {load_path}, we will start from scratch")\n'
    "        return optimizer, lr_scheduler, forward_pass_step, param_update_step\n"
    "    try:\n"
    "        ckpt_path = all_ckpt_paths[-1]\n"
    "        checkpoint = torch.load(ckpt_path, map_location=\"cpu\")\n"
    "    except:\n"
    "        traceback.print_exc()\n"
    '        print_rank0(f"Failed to load {ckpt_path}, we will start from scratch")\n'
    "        return optimizer, lr_scheduler, forward_pass_step, param_update_step\n"
)
NEW_AR_EMPTY = (
    "    all_ckpt_paths = find_checkpoints(load_path)\n"
    "    if len(all_ckpt_paths) == 0:\n"
    "        # [stage1-repro] 显式指定的初始化文件缺失必须终止：静默回退随机初始化会让\n"
    "        # 1-b 漏接 1-a 权重整段白跑；目录为空仍是合法的从零初始化。\n"
    "        if str(load_path).endswith(\".pt\"):\n"
    "            raise RuntimeError(f\"[stage1-repro] 指定的初始化 checkpoint 不存在: {load_path}\")\n"
    '        print_rank0(f"No checkpoint found in {load_path}, we will start from scratch")\n'
    "        return optimizer, lr_scheduler, forward_pass_step, param_update_step\n"
    "    try:\n"
    "        ckpt_path = all_ckpt_paths[-1]\n"
    "        checkpoint = torch.load(ckpt_path, map_location=\"cpu\")\n"
    "    except Exception:\n"
    "        traceback.print_exc()\n"
    '        raise RuntimeError(f"[stage1-repro] 加载 checkpoint 失败（禁止静默回退）: {ckpt_path}")\n'
)
OLD_AR_STATE = (
    "    # resume training state\n"
    "    if not reset_training_state:\n"
    "        try:\n"
    "            optimizer.load_state_dict(checkpoint[\"optimizer\"])\n"
    "            lr_scheduler.load_state_dict(checkpoint[\"lr_scheduler\"])\n"
    "            forward_pass_step = checkpoint[\"fwdbwd_pass_step\"]\n"
    "            param_update_step = checkpoint[\"param_update_step\"]\n"
    '            print_rank0(f"Resumed optimizer and lr_scheduler from {ckpt_path}")\n'
    "        except:\n"
    "            traceback.print_exc()\n"
    '            print_rank0(f"Failed to load optimizer and lr_scheduler from {ckpt_path}")\n'
)
NEW_AR_STATE = (
    "    # resume training state\n"
    "    if not reset_training_state:\n"
    "        # [stage1-repro] 恢复不完整必须终止：optimizer/scheduler/步数/EMA 任一失败\n"
    "        # 都会使断点恢复不等价于连续训练，不允许静默继续。\n"
    "        optimizer.load_state_dict(checkpoint[\"optimizer\"])\n"
    "        lr_scheduler.load_state_dict(checkpoint[\"lr_scheduler\"])\n"
    "        forward_pass_step = checkpoint[\"fwdbwd_pass_step\"]\n"
    "        param_update_step = checkpoint[\"param_update_step\"]\n"
    '        print_rank0(f"Resumed optimizer and lr_scheduler from {ckpt_path}")\n'
    "        if ema is not None:\n"
    "            if \"ema\" not in checkpoint:\n"
    '                raise RuntimeError(f"[stage1-repro] checkpoint 缺少 EMA 状态: {ckpt_path}")\n'
    '            ema.load_state_dict(checkpoint["ema"])\n'
    '            print_rank0(f"Resumed EMA from {ckpt_path}")\n'
)

# P1-2 预处理：data/dataset.py 直接拉伸到桶分辨率（宽高比畸变、忽略 square_crop）。
# 与官方 train.py 入口（MVP/dataset.py）对齐：按 960:540 保纵横比缩放到 patch 倍数，
# 再中心裁正方形并平移主点。2Xplat dataset_utils 同为 cover+crop 口径。
OLD_PP_SIG = "def resize_and_crop(image, target_size, fxfycxcy):"
NEW_PP_SIG = "def resize_and_crop(image, target_size, fxfycxcy, square_crop=False):  # [stage1-repro]"
OLD_PP_TAIL = (
    "    resized_image = cv2.resize(image, (target_width, target_height))\n"
    "    new_fx = fx * (target_width / w)\n"
    "    new_fy = fy * (target_height / h)\n"
    "    new_cx = cx * (target_width / w)\n"
    "    new_cy = cy * (target_height / h)\n"
    "        \n"
    "    return resized_image, [new_fx, new_fy, new_cx, new_cy]\n"
)
NEW_PP_TAIL = (
    "    resized_image = cv2.resize(image, (target_width, target_height))\n"
    "    new_fx = fx * (target_width / w)\n"
    "    new_fy = fy * (target_height / h)\n"
    "    new_cx = cx * (target_width / w)\n"
    "    new_cy = cy * (target_height / h)\n"
    "\n"
    "    # [stage1-repro] square_crop：中心裁正方形并平移主点（与官方 train.py 的\n"
    "    # MVP/dataset.py resize_and_crop 逐行一致）\n"
    "    if square_crop:\n"
    "        min_size = min(target_width, target_height)\n"
    "        start_h = (target_height - min_size) // 2\n"
    "        start_w = (target_width - min_size) // 2\n"
    "        resized_image = resized_image[start_h:start_h+min_size, start_w:start_w+min_size, :]\n"
    "        new_cx -= start_w\n"
    "        new_cy -= start_h\n"
    "\n"
    "    return resized_image, [new_fx, new_fy, new_cx, new_cy]\n"
)
OLD_PP_PROC = (
    "    def process_frames(self, frames, image_base_dir, resolution):\n"
    "        fxfycxcy_list = []\n"
    "        image_list = []\n"
    "\n"
    "        resize_w, resize_h = int(resolution[1]), int(resolution[0])\n"
    "\n"
    "        for frame in frames:\n"
    "            image = np.array(Image.open(os.path.join(image_base_dir, frame[\"file_path\"])))\n"
    '            fxfycxcyhw = [frame["fx"], frame["fy"], frame["cx"], frame["cy"], frame["h"], frame["w"]]\n'
    "\n"
    "            image, fxfycxcy = resize_and_crop(image, (resize_w, resize_h), fxfycxcyhw)\n"
)
NEW_PP_PROC = (
    "    def process_frames(self, frames, image_base_dir, resolution):\n"
    "        fxfycxcy_list = []\n"
    "        image_list = []\n"
    "\n"
    "        # [stage1-repro] 与官方 train.py 入口（MVP/dataset.py process_frames）对齐：\n"
    "        # square_crop=true 时按 resize_h/540*960 保纵横比缩放到 patch 倍数，再中心裁\n"
    "        # 正方形（原实现直接拉伸到 resolution，宽高比畸变，且忽略 square_crop）。\n"
    "        # 2Xplat src/utils/dataset_utils.py 同为 cover+crop 口径。\n"
    "        square_crop = self.config.data.get(\"square_crop\", False)\n"
    "        if square_crop:\n"
    "            patch = self.config.model.patch_size * self.config.model.get(\"patch_factor\", 2)\n"
    "            resize_h = int(round(self.config.data.resize_h / patch)) * patch\n"
    "            resize_w = int(round(int(self.config.data.resize_h / 540 * 960) / patch)) * patch\n"
    "        else:\n"
    "            resize_w, resize_h = int(resolution[1]), int(resolution[0])\n"
    "\n"
    "        for frame in frames:\n"
    "            image = np.array(Image.open(os.path.join(image_base_dir, frame[\"file_path\"])))\n"
    '            fxfycxcyhw = [frame["fx"], frame["fy"], frame["cx"], frame["cy"], frame["h"], frame["w"]]\n'
    "\n"
    "            image, fxfycxcy = resize_and_crop(image, (resize_w, resize_h), fxfycxcyhw, square_crop)\n"
)

# (文件名, [(old, new), ...])；同一文件多处替换在一次读写内完成
MVP_PATCHES = {
    "train_stage3.py": [
        (OLD_TERM_LOOP, NEW_TERM_LOOP),
        (OLD_TERM_BREAK, NEW_TERM_BREAK),
        (OLD_TERM_END, NEW_TERM_END),
        (OLD_RESUME_CALL, NEW_RESUME_CALL),
    ],
    "training_utils.py": [
        (OLD_AR_SIG, NEW_AR_SIG),
        (OLD_AR_EMPTY, NEW_AR_EMPTY),
        (OLD_AR_STATE, NEW_AR_STATE),
    ],
    os.path.join("data", "dataset.py"): [
        (OLD_PP_SIG, NEW_PP_SIG),
        (OLD_PP_TAIL, NEW_PP_TAIL),
        (OLD_PP_PROC, NEW_PP_PROC),
    ],
}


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


def patch_mvp_files(mvp_root, check=False):
    """2026-12-02 复审修复：终止条件 / auto_resume fail-fast+EMA / 预处理 crop。

    每处替换要求锚点在文件中唯一；任一缺失/不唯一即整体拒绝（防盲目错改）。
    幂等：文件已含 [stage1-repro] 且所有 new 锚点在位则跳过。
    """
    all_ok = True
    for rel, pairs in MVP_PATCHES.items():
        target = os.path.join(mvp_root, rel)
        with open(target, encoding="utf-8") as f:
            content = f.read()
        already = all(new in content for _, new in pairs)
        if already:
            print(f"⏭️  {rel} 复审补丁已生效（幂等跳过）")
            continue
        if check:
            print(f"❌ {rel} 未打复审补丁")
            all_ok = False
            continue
        if PATCH_MARKER in content:
            print(f"❌ {rel} 含部分补丁标记但锚点不齐，拒绝叠加（需人工核对）: {target}",
                  file=sys.stderr)
            all_ok = False
            continue
        new_content = content
        for old, new in pairs:
            n = new_content.count(old)
            if n != 1:
                print(f"❌ {rel} 锚点出现 {n} 次（要求唯一），拒绝修补: {old[:60]!r}...",
                      file=sys.stderr)
                all_ok = False
                new_content = None
                break
            new_content = new_content.replace(old, new, 1)
        if new_content is None:
            continue
        backup = target + ".bak_stage1"
        if not os.path.exists(backup):
            shutil.copyfile(target, backup)
            print(f"📦 备份 -> {backup}")
        with open(target, "w", encoding="utf-8", newline="\n") as f:
            f.write(new_content)
        print(f"✅ {rel} 复审补丁已应用（{len(pairs)} 处）")
    return all_ok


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
    # 先算出「按当前 scene 清单应该得到的清单内容」，让 --check 能比对内容而不仅是行数
    with open(scene_json_list, encoding="utf-8") as f:
        scenes = [ln.strip() for ln in f if ln.strip()]
    lines, missing = [], []
    for s in scenes:
        p = os.path.join(scene_json_dir, s, "opencv_cameras.json")
        (lines if os.path.isfile(p) else missing).append(p if os.path.isfile(p) else s)
    expect = "\n".join(lines) + "\n"
    expect_sha = hashlib.sha256(expect.encode("utf-8")).hexdigest()
    if check:
        ok = os.path.isfile(data_txt)
        if not ok:
            print(f"❌ 数据清单缺失: {data_txt}")
            return False
        with open(data_txt, encoding="utf-8") as f:
            got = f.read()
        same = got == expect
        print(f"{'✅' if same else '❌'} 数据清单内容与 scene 清单一致: {data_txt}"
              f"（期望 {len(lines)} 行 sha {expect_sha[:12]}）")
        if not same:
            got_lines = [l for l in got.splitlines() if l.strip()]
            print(f"   实际 {len(got_lines)} 行；差异行数 "
                  f"{abs(len(got_lines) - len(lines))}+")
        if missing:
            print(f"   ⚠️ 缺 opencv_cameras.json {len(missing)} 个，示例 {missing[:3]}")
        return same and not missing
    d = os.path.dirname(data_txt)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(data_txt, "w", encoding="utf-8", newline="\n") as f:
        f.write(expect)
    print(f"✅ 已生成 {data_txt}：{len(lines)} 行 sha {expect_sha[:12]}，缺 json {len(missing)} 个")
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
    ap.add_argument("--only-data", action="store_true",
                    help="只生成/核验数据清单（部署链在 setup 之外单独调，避免重复跑补丁）")
    args = ap.parse_args()

    if args.only_data:
        if not args.data_txt or not args.scene_json_list or not args.scene_json_dir:
            ap.error("--only-data 需要 --data-txt / --scene-json-list / --scene-json-dir")
        ok = write_data_txt(args.data_txt, args.scene_json_list, args.scene_json_dir,
                            check=args.check)
        print("== 数据清单就绪 ==" if ok else "== 数据清单有缺失 ==")
        sys.exit(0 if ok else 1)

    ok = True
    ok &= deploy_mvp_offset(args.mvp_root, args.media_code_finesplat, check=args.check)
    ok &= patch_attention(args.mvp_root, check=args.check)
    ok &= patch_mvp_files(args.mvp_root, check=args.check)
    ok &= ensure_api_keys(args.mvp_root, check=args.check)
    ok &= write_data_txt(args.data_txt, args.scene_json_list, args.scene_json_dir, check=args.check)
    print("== check 通过 ==" if ok else "== 存在未就绪项 ==")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
