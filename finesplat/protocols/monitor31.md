# monitor31 —— 31 场景固定评测协议（v1，2026-12-02 冻结）

## 一句话

**monitor31 = 官方 monitor32 去掉 1 个上游不可用场景，其余 31 个逐字保留。**
用于 Stage-1 训练链的周期评测与「自训 vs 官方」对照；引用时必须写明是 **31 场景**。

## 为什么不用 32

`monitor32` 取官方 `src/data/DL3DV/test_scenes.txt` 排序后前 32 个。
其中 **`1de58be515696102c364b767f296600ffff853d4145a60dd30ece9d935317654`**
在本集群数据里缺 `opencv_cameras.json`（`test/<id>/` 目录不存在或未转换）。

- 该缺项属**上游 zip 本身缺 transforms.json**（与 test 全覆盖盘点里 6 个缺失同批），
  HF 重下不能补（已实测，见 NOTES 8d-15）。
- 因此 32 场景在可预见期内**不可能凑齐**；一直标 `INCOMPLETE` 会让「协议通过」
  这个判据永远为假，等于把验收挂在别人仓库的完整性上。
- 31 vs 32 的统计差异：少 1 个场景，PSNR/LPIPS/SSIM 的均值标准误变化远小于
  场景间差异（单场景对 32 场景均值的最大拉动力约 1/32，且该场景指标并不极端）。
  结论：**不影响横向比较与回归判断**；只在需要与论文表逐位对齐时才需 32。

## 怎么用

```bash
python finesplat/evaluate_stage1.py \
  --repo /path/FineSplat --ckpt <stage1 ckpt> --ref-ckpt <官方 stage1_224res.pt> \
  --data-root <含 test/<id>/opencv_cameras.json 的根> \
  --protocol main --views 6 --scene-set monitor31 --out-base <输出根>
```

- 报告里会出现：`scene_set="monitor31"`、`protocol_family="monitor31"`、
  `scene_list_sha256`（入仓清单的哈希）、`protocol_note`（本文件的摘要）。
- `monitor31` 自身完整时 `complete_protocol=true`（31/31 全可用）——
  这是**对 31 场景协议**的完整，不是对官方 32 的完整；两者不可混引用。
- 加 `--strict` 时，31 个里再有任何一个不可用就整体失败（推荐用于正式对照轮）。

## 清单不可运行时推导

`finesplat/monitor31_scenes.txt`（31 行、已排序、LF、SHA256 记在报告里）是
**唯一真相源**。`evaluate_stage1.py` 读它，不从 `test_scenes.txt` 现推——
否则上游一改数据，协议就静默改名（「判据漂移」类坑，见 NOTES 8f）。

生成方式（需重算时）：

```bash
# 判据直接复用 evaluate_stage1.check_scenes，不另写一套
python finesplat/pin_monitor31.py <finesplat 目录> <FineSplat 根> <data_root> 6 \
  finesplat/monitor31_scenes.txt
```

脚本会打印全部不可用场景及原因；若可用数 ≠ 31（例如补上了 1de58be5，或又坏了一个），
**必须人工确认再改清单并记录版本**，不要盲目覆盖。

## 升级到 32 的条件

上游补齐 `1de58be5…`（或提供等价可用的 transforms.json）后：

1. 跑 `pin_monitor31.py`，确认 32/32；
2. 新增 `monitor32_frozen_scenes.txt`（显式 32 行清单），协议名 `monitor32`；
3. 用**同一 ckpt** 各跑一遍 31 与 32，出一份差异对照（这是唯一能回答
   「31 是否代表性足够」的实证）；
4. 此文件保留，标 `superseded by monitor32`，历史结果仍按 31 引用。

## 当前证据

- 定位（2026-12-02，判据复用 `evaluate_stage1.check_scenes`）：
  `want=32 usable=31 rejected=1`，唯一剔除 `1de58be5… <- no_converted_json`。
- 清单：`finesplat/monitor31_scenes.txt`，31 行、64 hex、唯一、已排序、无 CRLF。
- 已有的四组真实评测（main/gt × official/ours_1c_step200）均为 31 可用场景，
  指标可作 monitor31 的基线（PSNR main 23.34/gt 26.14、ours 12.04/11.89）。
