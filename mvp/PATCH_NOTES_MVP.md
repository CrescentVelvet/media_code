# PATCH_NOTES — 本地补丁记录（非官方）

本仓是 `github.com/Gynjn/MVP` 的官方代码，**本文件记录的改动均非上游内容**，为复现期修复的 bug。
来源：FineSplat Stage-1 复现（`media_code/finesplat/`）期间的排错，标记 `[stage1-repro]` / `[stage1c-w5]`。

> ⚠️ **本文件与下列改动必须保留**：MVP 增训实验（`media_code/finesplat/ADAPT_UE_PORTRAIT_448.md`）的 A1/A2 臂依赖其中 3 项。
> 详见表后「对本实验的影响」。删除或回滚会导致续训等价性失效、冒烟无法提前停止、A1 数据读不到。

## 提交基线

- 上游 HEAD：`a2030d4`（`update`）
- 补丁提交：见 `git log` 中含本文件的那次 commit

## 5 项改动

### 1. `training_utils.py` — `auto_resume_job` 恢复 EMA + 禁止静默回退

```python
def auto_resume_job(..., reset_training_state, ema=None):
```

- **新增 `ema` 参数**：`reset_training_state=false` 时从 ckpt 恢复 EMA（原版不恢复，导致 resume 后 EMA 从当前 model 重建，等价性被破坏）。
- **禁止静默回退**：原版 ckpt 加载失败走 `except: print(...); return` → 悄悄从随机初始化训练。改为 `raise RuntimeError`。同样地，若 `load_path` 是显式 `.pt` 文件却不存在，也直接报错（目录为空仍是合法的从零初始化）。
- `except:` 收窄为 `except Exception:`（避免吞掉 `KeyboardInterrupt`）。
- 恢复 optimizer/scheduler/步数时，任一缺失即抛出，不再打印一行继续。

**动机**：FineSplat 曾出现「续训看似正常、实际权重全丢」的假通过；MVP 增训的「断点恢复」模式同样依赖此行为。

### 2. `train_stage3.py` — `stop_steps` 提前结束 + `training_done` 退外层 + EMA 保护

- `training.stop_steps`（可选）：截断 `total_forward_limit`，用于冒烟（100 更新）而不改 lr 日程。
- `training_done` 标志：原版到步数只 `break` 内层 `for data_dict`，外层 `for epoch in range(1000000)` 继续空转（记为一次完整 epoch，日志误导）。现在设标志后同步退出外层。
- `if cur_train_step > 0: keep EMA restored` —— 原版无条件 `update_ema(ema, model, decay=0)`，会把刚恢复的 EMA 用当前 model 覆盖。`cur_train_step>0` 仅出现在真断点恢复；`reset_training_state` 的交接步为 0，按 model 重建 EMA 是预期语义。

### 3. `data/dl3dv_train.txt` — 相对路径改绝对路径，9995 → 10347 行

- 上游版本每行形如 `dl3dv_undistort_hr/<hash>/opencv_cameras.json`（**相对路径，且该目录在本机不存在**）。
- 本版改为绝对路径 `/data/sata/00950754/dl3dv/dl3dv_480_fs/train/<hash>/opencv_cameras.json`，与 `data/dataset.py:45-50` 的 `data_folder` 拼接规则兼容（绝对路径直接使用）。
- 行数 9995 → 10347（补齐实际下载到的场景）。

**动机**：不改则该清单一行都读不到，A1（纯 DL3DV 对照臂）无法启动。

### 4. `data/dataset.py` — `square_crop` 分支（**本实验不启用**）

- `resize_and_crop(image, target_size, fxfycxcy, square_crop=False)` 新增中心裁正方形 + 主点平移。
- `process_frames` 在 `square_crop: true` 时按 `resize_h/patch` 对齐取整后再裁，与官方 `train.py` 入口 / 2Xplat 的 `cover+crop` 口径一致。
- **默认 `false` 时行为与原版完全一致**（直接 `cv2.resize` 拉伸）。

**本实验约束**：`square_crop: false`（§6.1 口径），该分支不生效。若改用 `true` 等于更换预处理口径，结果不可与本轮 A0/A1/A2 横向比较。

### 5. `model/mvp.py` — stage1 Prope attention 参数化（**本实验无关**）

- 原版硬编码 `patches_x=30, patches_y=16, image_width=480, image_height=256`（对应 480×256 / patch 8）。
- 改为按 `resize_w // (patch_size*2)`、`resize_h // (patch_size*2)` 计算，缺 `resize_w` 时回退 `resize_h`。
- 仅 `training.train_stage == 1` 分支执行；本实验 `train_stage: 3`，**不执行**。

## 对本实验（A1/A2）的影响

| # | 文件 | 必需？ | 说明 |
|---|---|---|---|
| 1 | `training_utils.py` | **必需** | 「断点恢复」模式要靠它恢复 optimizer/scheduler/EMA；没有它，resume 与首次增训无法区分 |
| 2 | `train_stage3.py` | **必需** | `stop_steps` 是冒烟模式的唯一实现；`training_done` 修掉外层空转；EMA 保护防 resume 被覆盖 |
| 3 | `data/dl3dv_train.txt` | **必需** | A1 臂唯一数据来源 |
| 4 | `data/dataset.py` | 不启用 | `square_crop: false`，行为同原版 |
| 5 | `model/mvp.py` | 无关 | `train_stage: 3` 不走该分支 |

## 未入库的调试残留（保留在磁盘，勿提交）

- `*.bak_stage1`（4 个原文件备份）
- `_probe_scene/`（探针图与相机）
- `data/dl3dv_train_smoke.txt`（64 行冒烟清单）

均未被 `.gitignore` 覆盖，提交时勿用 `git add -A`。
