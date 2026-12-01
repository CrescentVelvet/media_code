"""build_train_config.py — 由官方训练 yaml 派生「自有数据」训练配置。

纪律（和 build_run_config.py 同一条底线）：**架构键一律继承，绝不重写**。
官方两份训练配置各自带 `inference:` 段——train_finesplat.py 用它做两件事：
  a) `inference.ckpt_path` 加载冻结 Stage 1 底座（load_model → model.load_ckpt）；
  b) `hasattr(config,"inference")` 使 `inference_mode=True`，`camera_mode` 生效
     （stage1.py:728-731）。stage2.yaml 用 gt_pose_gt_intr（predict_cameras 在
     stage1.py:131 早退，吃【数据集已归一化】的 c2w）；end_to_end.yaml 用
     pred_pose_pred_intr（DA3 训练时走 input+target 单次联合 pass）。
所以本脚本只动这四类键：

  data.root / data.split / data.scene_list   —— 自有 opencv_cameras.json 落点
  training.num_views/target_views/batch_size_per_gpu/res_dict —— 按场景帧数裁桶
  train.run / train.num_steps / train.lr 等 —— 运行参数（可 env 覆盖）
  train.wandb —— 无 api_key 时整段去掉（init_wandb 见 conf 无 project 即跳过）

`stage2:` 段【只做嵌套覆盖】（如 num_steps），绝不整段替换——官方该段的
`network.patch_size: 8` / `error.image_embed: mvp_s1` / `error.stride: 4` 与 Stage-2
权重形状绑定（img_proj 输入维 = model.dim1 = 256），丢了会在 load_state_dict 时炸
（历史踩坑：256→48 size mismatch）。

裁桶规则（dynamic_dataset.py:105-112 的 assert 原样复刻）：
  min_dist = min(_FRAME_DIST[nv][0], n_frames-1)
  min_required = max(nv,tv)-1 (target_has_input) 否则 nv+tv-1
  需要 min_dist <= min(_FRAME_DIST[nv][1], n_frames-1) 且 min_dist >= min_required
自有 DA3 场景通常 32 帧 → 官方 [6,12,24,32] 桶里 32 不可用（32+1-1=32 > min_dist=31）。

    REPO=~/repos/FineSplat BASE=src/configs/DL3DV/train/stage2/stage2.yaml \
    DATA_ROOT=~/datasets/finesplat_human_tr SPLIT=train \
    SCENE_LIST=~/datasets/finesplat_human_tr/train_scenes.txt \
    OUT=src/configs/DL3DV/train/stage2/stage2_human.yaml python build_train_config.py
"""
from __future__ import annotations

import json
import os
import sys

from omegaconf import OmegaConf

# 官方 _FRAME_DIST_BY_NUM_INPUTS（dynamic_dataset.py:24-30），裁桶判定用
FRAME_DIST = {2: (30, 50), 6: (30, 50), 12: (50, 100), 24: (100, 150), 32: (150, 200)}


def env(name, default=None, required=False):
    v = os.environ.get(name, default)
    if required and not v:
        sys.exit(f"❌ 缺少环境变量 {name}")
    return v


def bucket_ok(nv: int, tv: int, n_frames: int, target_has_input: bool) -> bool:
    if nv not in FRAME_DIST:
        return False
    mn, mx = FRAME_DIST[nv]
    mn = min(mn, n_frames - 1)
    mx = min(mx, n_frames - 1)
    need = (max(nv, tv) - 1) if target_has_input else (nv + tv - 1)
    # 窗口还需 num_frames_total - frame_dist >= 1（_pick_frame_window 的 randint 上界）
    return mn <= mx and mn >= need and (n_frames - mx) >= 1


def main() -> None:
    repo = env("FINESPLAT_REPO", os.path.expanduser("~/repos/FineSplat"))
    base = env("BASE_CONFIG", os.path.join(repo, "src/configs/DL3DV/train/stage2/stage2.yaml"))
    out = env("CFG_OUT", required=True)
    data_root = os.path.abspath(os.path.expanduser(env("DATA_ROOT", required=True)))
    split = env("SPLIT", "train")
    scene_list = os.path.abspath(os.path.expanduser(env("SCENE_LIST", required=True)))
    if not os.path.isfile(scene_list):
        sys.exit(f"❌ scene list 不存在：{scene_list}（先跑 19_convert_train_data.py --scene-list-out）")

    cfg = OmegaConf.load(base)

    # ---- data.*：只换落点；其余（select_type/square_crop/scene_scale/seed/resize）保持官方 ----
    cfg.data.root = data_root
    cfg.data.split = split
    cfg.data.scene_list = scene_list

    # ---- 按场景帧数裁桶（同时裁 num_views/target_views/batch_size_per_gpu/res_dict）----
    ids = [l.strip() for l in open(scene_list) if l.strip()]
    if not ids:
        sys.exit("❌ scene list 为空")
    n_frames_min = None
    for sid in ids:
        jp = os.path.join(data_root, split, sid, cfg.data.get("scene_file", "opencv_cameras.json"))
        if not os.path.isfile(jp):
            sys.exit(f"❌ 缺 {jp}——scene_list 与 DATA_ROOT 对不上")
        with open(jp, "r", encoding="utf-8") as f:
            n = len(json.load(f)["frames"])
        n_frames_min = n if n_frames_min is None else min(n_frames_min, n)

    th = bool(cfg.data.get("target_has_input", False))
    nv_list = list(cfg.training.num_views)
    tv_list = list(cfg.training.target_views)
    bs_list = list(cfg.training.batch_size_per_gpu)
    res_list = list(cfg.training.res_dict)
    keep = [i for i, (nv, tv) in enumerate(zip(nv_list, tv_list)) if bucket_ok(nv, tv, n_frames_min, th)]
    if not keep:
        sys.exit(f"❌ 最短场景 {n_frames_min} 帧，任何官方桶都跑不了；换更长的采集序列")
    dropped = [nv_list[i] for i in range(len(nv_list)) if i not in keep]
    cfg.training.num_views = [nv_list[i] for i in keep]
    cfg.training.target_views = [tv_list[i] for i in keep]
    cfg.training.batch_size_per_gpu = [bs_list[i] for i in keep]
    cfg.training.res_dict = [res_list[i] for i in keep]

    # ---- 单卡小显存：BATCH_SCALE 缩 batch（不动 lr；正式训练别开）----
    bs_scale = env("BATCH_SCALE")
    if bs_scale:
        f = float(bs_scale)
        cfg.training.batch_size_per_gpu = [max(1, int(round(b * f))) for b in cfg.training.batch_size_per_gpu]

    # ---- train.*：运行参数 ----
    run = env("RUN_NAME")
    if run:
        cfg.train.run = run
    if env("NUM_STEPS"):
        cfg.train.num_steps = int(env("NUM_STEPS"))
    if env("LR"):
        cfg.train.lr = float(env("LR"))
    if env("WARMUP_STEPS"):
        cfg.train.warmup_steps = int(env("WARMUP_STEPS"))
    if env("CKPT_EVERY"):
        cfg.train.ckpt_every = int(env("CKPT_EVERY"))
    if env("NUM_WORKERS"):
        cfg.train.num_workers = int(env("NUM_WORKERS"))
    if env("TRAIN_OUT_DIR"):
        cfg.train.out_dir = os.path.abspath(os.path.expanduser(env("TRAIN_OUT_DIR")))
    # 官方 ckpt 落点写死在仓 sibling（eval_paths.py:22 REPO_ROOT.parent/analysis）。
    # 服务器 /data 紧张（722G 剩、e2e ckpt 22.5G/次）→ TRAIN_EXPERIMENTS 重定向，
    # 保持官方 <EXPERIMENTS>/<repo_basename>/train/<run>/ 布局，20 号自检与训练进程共用。
    exp = env("TRAIN_EXPERIMENTS")
    if exp:
        exp = os.path.abspath(os.path.expanduser(exp))
        os.makedirs(exp, exist_ok=True)
        cfg.train.out_dir = os.path.join(exp, os.path.basename(repo), "train", str(cfg.train.run))
    # wandb：无 src/configs/api_keys.yaml 时整段去掉（不是置 null，init_wandb 用 .get 判断）
    key_path = os.path.join(repo, str(cfg.train.get("wandb", {}).get("api_key_path", "src/configs/api_keys.yaml")))
    if env("WANDB", "auto") == "off" or (env("WANDB", "auto") == "auto" and not os.path.exists(key_path)):
        if "wandb" in cfg.train:
            del cfg.train.wandb
        print("ℹ️ 未启用 wandb（无 api_keys.yaml 或 WANDB=off）；训练指标走 stdout")

    # ---- stage2.*：只允许点名的嵌套覆盖，缺省全继承 ----
    if env("STAGE2_STEPS"):
        cfg.stage2.num_steps = int(env("STAGE2_STEPS"))
    if env("UNPOSED_RATIO"):
        cfg.train.unposed_ratio = float(env("UNPOSED_RATIO"))
    if env("EMA"):
        cfg.train.ema = env("EMA") == "1"

    # ---- 冒烟：SMOKE=1 强制单桶小资源（数据够 6 桶即可）----
    if env("SMOKE", "0") == "1":
        cfg.training.num_views = [6]
        cfg.training.target_views = [6]
        cfg.training.batch_size_per_gpu = [1]
        cfg.training.res_dict = [[224, 224]]
        cfg.train.num_steps = int(env("NUM_STEPS", "20"))
        cfg.train.log_every = 1
        cfg.train.image_every = 10 ** 9      # 冒烟不画图
        cfg.train.ckpt_every = 10 ** 9       # 冒烟不覆盖正式 last.pt
        cfg.train.num_workers = int(env("NUM_WORKERS", "2"))
        cfg.train.warmup_steps = 5
        if "out_dir" in cfg.train and not exp:
            del cfg.train.out_dir
        cfg.train.run = (run or "finesplat_smoke")
        cfg.train.resume = False

    # ---- 最终结构自检：stage2 段与权重形状绑定的键必须原样保留 ----
    # （build_finesplat 的 _deep_merge 语义：整段替换会丢这些键 → img_proj 256→48 炸）
    s2 = OmegaConf.to_container(cfg.stage2, resolve=True)
    if s2.get("network", {}).get("patch_size") != 8:
        sys.exit(f"❌ stage2.network.patch_size 丢了或被改（当前 {s2.get('network')}）——须保持官方 8")
    err = s2.get("error", {})
    if err.get("image_embed") != "mvp_s1" or err.get("stride") != 4:
        sys.exit(f"❌ stage2.error 丢了或被改（当前 {err}）——image_embed=mvp_s1/stride=4 与 ckpt 绑定")

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    OmegaConf.save(cfg, out)
    print(f"✅ 训练配置写入 {out}")
    print(f"   base={base}")
    print(f"   data.root={data_root} split={split} scenes={len(ids)} 最短帧数={n_frames_min}")
    print(f"   桶 num_views={list(cfg.training.num_views)} target_views={list(cfg.training.target_views)} "
          f"bs={list(cfg.training.batch_size_per_gpu)}" + (f"（丢弃 {dropped}）" if dropped else ""))
    print(f"   train.run={cfg.train.run} steps={cfg.train.num_steps} lr={cfg.train.lr} "
          f"schedule={cfg.train.get('lr_schedule')} camera_mode={cfg.inference.camera_mode} "
          f"ckpt={cfg.inference.ckpt_path}")
    print(f"   stage2 段: {s2}")


if __name__ == "__main__":
    main()
