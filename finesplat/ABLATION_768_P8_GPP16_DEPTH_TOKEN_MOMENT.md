# ABLATION_768_P8_GPP16_DEPTH_TOKEN_MOMENT.md — E6-4：token 级深度矩监督（均值 + 方差）

> 编号：**E6-4**（2026-12-26 启用。原 E6-4「深度梯度正则」已于 2026-12-25 改号 E6-3，本编号重新使用）。
> 来源：领导建议——「把像素级深度监督改为 token 级，监督 token 内深度的均值和方差，看能否提升精度、消除边缘毛刺」。
> 本文档 2026-12-26 立，**方案阶段，未实现、未跑**。先读 `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md`（E6-2）
> 与 E6-1 `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md` §11.2 / §11.4（同一思路在 2026-12-22 的分析记录）。
> 结论先行，推导在后；本机核算的数字标「本机核算」，需上机实测的标【待实测】。

---

## 0. 结论速览

| 问题 | 结论 | 出处 |
|---|---|---|
| 要回答什么 | 领导方案的两个预期——**提升精度**、**消除边缘毛刺**——在 E6-2 的 A 段配方上是否成立。把「像素级 → token 级」作为**替换臂**正式跑，同时跑一个**补充臂**（保留像素 L1，方差项只加在边缘 token 上），两者用同一套指标对照 | §1 / §3 |
| 机制 | 每个 token（p8 → 8×8 像素）内，对高斯的 `dist` 算均值 μ 与标准差 σ，与 GT 在同一 token 内的 μ、σ 做 L1。均值保留米制绝对尺度（÷max_dist），方差编码「token 内有深度跳变」 | §2 |
| 与 §11.4 的关系 | §11.4 已论证：替换是**放松**（64 个约束 → 2 个），E6-1 已收敛则矩自动满足；方差项可作边缘补充。**本次按领导要求用数据验证**，成本 ≈ 4.5 h GPU，两种结果都有用：替换臂赢 → 推翻 §11.4 的容量判断，是重要新信息；输 → 用数据结案，不再靠论证 | §1.2 |
| 它看不见什么 | token 内 16 个高斯**谁近谁远**——置换不变。深度-only（A2）没有 RGB 纠正，B 段 V1 下 RGB 不能动 xyz，这两处替换风险最大。自检 ①f 会把这一点做成可演示的用例 | §2.4 |
| 怎么判 | 新增三个边缘指标（边缘带 MAE / 边缘带坏点率 / 物体侧边缘召回）+ 像素 MAE + token 统计量 MAE + PSNR。替换臂要在边缘指标上赢 ≥10% 且像素 MAE 不劣于 5%、PSNR 不掉 0.3 dB 才算成立 | §6 |
| 成本 | 6K 冒烟 ×3 臂 ≈ 4.3 h + 标定 9 min（A1 0.86 s/step 本机核算）；A1 正式作业若已开跑，对照臂可直接用它的 2K/4K/6K，省 1.4 h | §7 |
| 最大风险 | 替换臂的像素精度回退（预注册预测：像素 MAE 变差 ≥10%），且边缘毛刺可能**更多**——token 内排列自由后，近处像素可以放远高斯 | §6.4 |

---

## 1. 定位

### 1.1 三个命题

| 命题 | 领导表述 | 可测量 | 指标 |
|---|---|---|---|
| ① 精度 | 「提升精度」 | 像素 MAE、token 均值 MAE | 输入视角 `depth_mae_m`（像素）、`token_mean_mae` |
| ② 边缘毛刺 | 「消除边缘毛刺」 | 边缘带内的深度坏点率、物体侧边缘召回、边缘带渲染 PSNR | §6.1 |
| ③ 渲染 | 隐含：不能掉点 | 海思 34 例 self PSNR、Hypersim 输入视角 PSNR | 43/44/62b、23 号 |

### 1.2 为什么明知 §11.4 的结论还跑

§11.4（2026-12-22）对照海思「patch 均值/方差」方案的结论是：不为「好训」立臂；方差项作为 pixel L1 的边缘补充，条件化保留。
它的依据是**推理**（约束数、梯度形态、E6-1 已收敛的 MAE），没有跑过替换臂。领导的方案是一个可以直接做对照实验的问题，
E6-2 的 r0 管线已经把起点、清单、评测都备好了，补 3 个 6K 冒烟就能给出带数字的答案。本臂的产出是**一份对照表**，
不是新配方：替换臂与补充臂 whichever 赢，才谈 60K。

### 1.3 一句话

**E6-4 回答「深度监督的粒度该是像素还是 token」；E6-3 回答「要不要在深度图上加平滑」。两者互斥地占用同一批边缘像素，不能同时开。**

---

## 2. 机制

### 2.1 token、高斯、GT 的几何对应

| 配方 | 图像 | patch | 每 token 像素 | gpp / stride | 每 token 高斯 | token / 视角 |
|---|---|---|---|---|---|---|
| E6-1（448²） | 448² | 8 | 64 | 64 / 1 | **64**（逐像素） | 56×56 = 3,136 |
| **E6-2 r0（本臂）** | 768² | 8 | 64 | 16 / **2** | **16**（一个高斯管 2×2 像素） | 96×96 = 9,216（×10 视角 = 92,160） |

高斯 j 的射线起点在 cell 中心 `(j+0.5)·stride`；现有 pixel L1 的 GT 取 cell 中心像素（`downsample_gt_to_cells`，NEAREST）。
token 边在高斯网格上 = `patch / stride` 个高斯（r0 为 4）。实现时从 `config.model.patch_size` 与 `gaussian_stride` 读，不写死。

### 2.2 矩的定义与归一化

对 token p（16 个高斯 d₁..d₁₆，GT 64 个像素 g）：

```
μ_p = mean(dᵢ)          σ_p = std(dᵢ)            # 预测侧：token 内 16 个 dist
μ_g = mean(g|raw_valid)  σ_g = std(g|raw_valid)  # GT 侧：token 内 64 个像素，**腐蚀前**的 valid
L_mean = mean_p |μ_p − μ_g| / max_dist
L_var  = mean_p |σ_p − σ_g| / max_dist
```

- **绝对尺度**：两项都 ÷max_dist，与 pixel L1 同量纲。不做 patch 内减均值除 σ（§11.3 C 类否决 DET-GS 的两条理由：丢米制尺度、偏离暖启约定）。
- **GT 用腐蚀前的 valid**（`isfinite & >0 & <0.95·max_dist`，直接从 `di["depth"]` 算）。`di["depth_valid"]` 是单侧腐蚀后的，若拿它算 GT 方差，边缘 token 的 σ_g 会被抹掉——这正是 §11.4 强调的点。
- **σ 用 L1 不用 var 的 L2**，且权重低于均值项：防止模型在 token 里放一两个极远 / 极近的高斯「凑方差」。

### 2.3 梯度形态（决定权重怎么标）

| 项 | 对 token 内第 i 个高斯的梯度 | 行为 |
|---|---|---|
| pixel L1 | `sign(eᵢ)/N` | 每个高斯按**自己**的误差方向走 |
| 均值项 | `sign(μ_p−μ_g)/(16·T)` | 16 个高斯拿到**同一个**方向 |
| 方差项 | `sign(σ_p−σ_g)·(dᵢ−μ_p)/(16·T·σ_p)` | 与偏离均值的方向成比例；σ_p→0 时数值不稳定，σ_p 加 eps 下限 |

平坦 token 内三者方向一致；边缘 token 内 pixel L1 把两侧拉向各自的 GT，均值项只要求**总和**对——这是替换臂的全部差别所在。

### 2.4 它看不见什么：token 内排列（自检 ①f）

把 token 内 16 个高斯的 dist 任意置换，`L_mean` / `L_var` **逐位不变**，pixel L1 变化。也就是说替换臂允许
「近处像素放远高斯、远处放近高斯」这种均值正确、几何错误的解。两处没有别的信号来纠正它：
A2（depth-only）没有 RGB；B 段 V1 截断 RGB→xyz 后深度锚是唯一几何教师。所以本臂只在 **A 段配方**上测，B 段不替换。

### 2.5 与 E6-3（TV 平滑）的关系

E6-3 惩罚相邻 dist 的差分，方差项奖励边缘 token 内**保留**差分。两者在边缘 token 上方向相反，E6-4 全程 `depth_grad_weight: 0`；
若日后两者都要进配方，TV 必须改成 edge-aware（E6-3b：GT 深度梯度大处降权）。

---

## 3. 配方：三臂 + 一个可选臂

共同项：起点 E8-1-A1 50K（`stage1_768b_p8g16_step_0050000.pt`，只载权重）、r0 四源清单、lr 1e-5 / warmup 2000 / cosine horizon 60K 不改、
`exp768_p8_gpp16_e6_2_depth.yaml` 派生、6K 步、`--ckpt-every 2000`、`depth_erode_px: 1`、E6-3 β=0。**唯一变量 = 深度监督的粒度。**

| 臂 | 深度项 | `depth_loss_weight` | `depth_moment_mean_weight` | `depth_moment_var_weight` | 作用 |
|---|---|---|---|---|---|
| **E6-4-0**（对照） | pixel L1 | 1000 | 0 | 0 | 与 E6-2-A1 同口径；A1 正式作业若在跑，直接用其 2K/4K/6K ckpt |
| **E6-4-R**（替换，领导原案） | token 均值 + 方差 | **0**（像素 L1 只记日志） | 标定值（§5） | 标定值 | 回答命题 ①②③ |
| **E6-4-S**（补充，§11.4 版） | pixel L1 + **仅边缘 token** 的方差项 | 1000 | 0 | 标定值 | 像素级不动，用方差把腐蚀丢掉的「token 内有跳变」信息补回来 |
| E6-4-Rd（可选，机制验证） | 同 R，但 `HISI_B200_DEPTH_ONLY=1`（A2 配方） | 0 | 标定值 | 标定值 | 去掉 RGB 这根拐杖，对照 A2 的 2K/4K/6K；若 R 输了而 Rd 输得更多，说明 RGB 在替替换臂收拾排列 |

**边缘 token 判据**（S 臂的 gate；与数据集腐蚀同一条阈值）：token 内 raw-valid GT 满足 `(max − min) > max(0.1 m, 0.02·min)`
且 raw-valid 像素 ≥ 8/64。R 臂不用 gate（全部 token 都算矩）。

---

## 4. 实现（12d 改动清单）

### 4.1 插入位置与数据流

`12d_register_depth_supervision_model.py` 的 `_add_depth_loss`（line 193–254）。现有流程在 12d:198–204 把 GT 降到高斯网格；
矩项需要**降采样前**的像素级 GT，所以在 `downsample_gt_to_cells` 之前留一份引用：

```python
gt_pix = di["depth"].float()                       # (B, V, 1, H, W) 像素级，腐蚀前
raw_valid = torch.isfinite(gt_pix) & (gt_pix > 0) & (gt_pix < 0.95 * self.max_dist)
gt, valid = downsample_gt_to_cells(gt, valid, _stride)
dist_map = recover_dist_map(gaussians.xyz, cameras.pred_i_c2w, h, w)
loss_pix, mae, delta1, n_valid = depth_supervision(dist_map, gt.squeeze(2), valid.squeeze(2), self.max_dist)
l_mean, l_var, diag = token_moment_loss(dist_map, gt_pix.squeeze(2), raw_valid.squeeze(2), self.max_dist,
                                        stride=_stride, patch=self._patch, edge_only=..., gt_mode=...)
# 三种模式的组装见 4.3；depth_mae_m / depth_delta1 日志在所有模式下都记，保证三臂可比
```

### 4.2 新纯函数（可独立自检）

```python
def token_moment_loss(dist_map, gt_pix, raw_valid, max_dist, stride, patch, edge_only, gt_mode):
    """token 内 dist 的均值 / 标准差 vs GT 同 token 的均值 / 标准差，返回 (l_mean, l_var, diag)。

    dist_map: (B, V, h, w) 高斯网格；gt_pix / raw_valid: (B, V, H, W) 像素级，**腐蚀前**。
    一个 token = patch×patch 像素 = (patch/stride)² 个高斯。统计只在 raw-valid 像素上做。
    """
    g = patch // stride                                   # r0: 2；448/gpp64: 1
    B, V, h, w = dist_map.shape
    P = dist_map.view(B, V, h // g, g, w // g, g)
    mu_p, sd_p = P.mean(dim=(3, 5)), P.std(dim=(3, 5), unbiased=False)
    G = gt_pix.view(B, V, h // g, stride * g, w // g, stride * g)
    M = raw_valid.view(B, V, h // g, stride * g, w // g, stride * g).float()
    n = M.sum(dim=(3, 5)).clamp(min=1)
    mu_g = (G * M).sum(dim=(3, 5)) / n
    var_g = ((G - mu_g[..., None, None]) ** 2 * M).sum(dim=(3, 5)) / n
    sd_g = var_g.clamp(min=0).sqrt()
    gmax = (G * M).amax(dim=(3, 5))
    gmin = torch.where(M > 0, G, torch.inf).amin(dim=(3, 5))
    edge = ((gmax - gmin) > torch.clamp(0.02 * gmin, min=0.1)) & (n >= 8)   # 与数据集腐蚀同阈值
    keep = edge if edge_only else torch.ones_like(edge)
    keep &= n >= 8
    denom = keep.sum().clamp(min=1)
    l_mean = ((mu_p - mu_g).abs() * keep).sum() / denom / max_dist
    l_var = ((sd_p.clamp(min=1e-6) - sd_g).abs() * keep).sum() / denom / max_dist
    diag = {"token_mean_mae": l_mean.detach(), "token_std_mae": l_var.detach(),
            "edge_token_frac": edge.float().mean().detach()}
    return l_mean, l_var, diag
```

⚠️ `gt_mode` 留一个开关：`full_token`（默认，64 像素）| `cell_centers`（只取 16 个 cell 中心像素）。原因见 4.4。

### 4.3 模式组装与配置键

| yaml 键（`training` 段） | 默认 | 含义 |
|---|---|---|
| `depth_supervision_mode` | `pixel_l1` | `pixel_l1` \| `token_moment`（R）\| `pixel_l1+token_var`（S） |
| `depth_moment_mean_weight` | `0.0` | 均值项权重（R 臂标定值） |
| `depth_moment_var_weight` | `0.0` | 方差项权重（R / S 标定值） |
| `depth_moment_edge_only` | `true` | S 臂 true；R 臂设 false（全部 token） |
| `depth_moment_gt` | `full_token` | 见 4.4 |

```python
loss = 0.0
if mode == "pixel_l1":                 loss = self._depth_w * loss_pix
elif mode == "token_moment":           loss = self._mean_w * l_mean + self._var_w * l_var
elif mode == "pixel_l1+token_var":     loss = self._depth_w * loss_pix + self._var_w * l_var
```

**默认值必须让现有行为逐位不变**：三键默认 `pixel_l1 / 0 / 0`，E6-2 的 A1 / A2 / A3 不受影响。

🔴 **两处守卫要改**：12d:132 与 12d:189 的 `self._depth_w > 0` 在 R 臂（`depth_loss_weight: 0`）下会把深度块整个关掉、并在启动时报
「总损失将为 0」。改为 `(depth_w > 0 or mean_w > 0 or var_w > 0)`。R 臂的 yaml 显式写 `depth_loss_weight: 0.0`，
避免日志被误读成「像素 L1 还开着」。

| 层 | 改动 |
|---|---|
| 12d | 上表纯函数 + 模式组装 + 守卫 + 日志键 `depth_mean_loss` / `depth_var_loss` / `token_mean_mae` / `token_std_mae` / `edge_token_frac` |
| 13b | 加 `--depth-mode` / `--depth-mean-w` / `--depth-var-w` / `--depth-moment-edge-only`（与 `--depth-w` 同款 `_setk`） |
| 01g | 01g:546–558 要求 `data.depth_mode=on` 与 `training.depth_loss_weight>0` 成对，新键直接透传；R 臂 `depth_loss_weight: 0` 会被它拒——改为「`depth_supervision_mode=token_moment` 时改校验 `depth_moment_mean_weight>0`」 |
| 12d 自检 | ①e 解析用例：两级 token（f 比例近 / 远）→ μ、σ 已知值；常数 token → σ=0、l_var=0 |
| | ①f **置换不变**：token 内 16 个高斯随机置换 → `l_mean`/`l_var` 逐位相同、`loss_pix` 改变（打印两者，作为汇报用例） |
| | ①g **像素精确 ⇒ 矩为零**：448/gpp64（stride 1，无采样差）下 `loss_pix=0 ⇒ l_mean=l_var=0`；768/gpp16 下同一用例给出 stride-2 的 σ 偏差（4.4 的实测值） |
| | ③ 端到端：三种模式各跑 2 步，检查 `loss` 有限、梯度到达 xyz、默认模式与改前日志逐位相同 |

### 4.4 GT 口径的一个细节：64 像素 vs 16 个 cell 中心

r0 下预测侧只有 16 个样本，GT 侧若用 64 个像素，边缘不落在 2 px 网格上时，**像素完全正确的预测**其 16 样本 σ 也与 64 像素 σ 有差
（两级 token 解析式 σ = |d₁−d₂|·√(f(1−f))；f=0.5 时最坏约 −7%，f=0.1 时最坏约 −19%，本机核算）。这个差是替换臂
**无法通过学习消除的地板**，会直接进 `token_std_mae`。处置：先用 `full_token`（细结构在 stride 2 下可能不被任何 cell 中心采到，
用 64 像素才能把「token 内有细结构」这个信息保留下来）；自检 ①g 量出地板后，若边缘 token 上地板 >10%，切 `cell_centers`
重标一次权重，并在汇报里写明用的哪种。

---

## 5. 权重标定（不沿用 1000）

与 `DEPTH_W` 同款协议（E6 §3.3 / E6-2 §1.8 表 A）：200 步冒烟、探针在 `xyz`、目标梯度范数落在 RGB 的 0.1–0.4 倍。

| 项 | 标定目标 | 依据 |
|---|---|---|
| R 臂均值项 `mean_w` | `‖∂L_mean/∂xyz‖` ≈ 0.1–0.4 × `‖∂l2/∂xyz‖` | 与 pixel L1 同档，保证「深度项强度可比」是唯一变量之外的常量 |
| R 臂方差项 `var_w` | ≈ 0.5 × 均值项的梯度范数 | §11.4「权重低于均值项」 |
| S 臂方差项 `var_w` | ≈ 0.3 × pixel L1（w=1000）的梯度范数 | 边缘 token 占比小【待实测，室内场景预计 5–15%】，per-token 梯度会被放大，按总范数配平 |

σ_p→0 时方差项梯度按 `(dᵢ−μ)/σ` 发散，纯函数里 `clamp(min=1e-6)` 只护住前向；标定时若见梯度尖峰，改用 `clamp(min=1e-3·max_dist)`。

---

## 6. 判定

### 6.1 指标

| 指标 | 定义 | 口径 | 回答 |
|---|---|---|---|
| `depth_mae_m`（像素） | 输入视角逐高斯 \|dist−GT\| | 训练日志（按源分桶）+ 23 号 Hypersim test | 命题 ① |
| `token_mean_mae` / `token_std_mae` | 同 token 的 μ、σ 误差 | 新评测脚本（同 4.2 公式，评测模式） | 命题 ①（统计量是否学会） |
| **`edge_band_mae`** | 距 GT 深度边缘 ≤2 px 的像素带内 MAE | GT 边缘 = 相邻差 > max(0.1 m, 2%·min)（与腐蚀同阈值），两侧都算 | 命题 ② |
| **`edge_band_bad_rate`** | 带内 \|Δ\| > max(0.1 m, 10%·GT) 的像素占比 | 同上；混合深度（毛刺）像素会落在这里 | 命题 ② |
| **`obj_edge_recall`** | 边缘**近侧**（物体侧）带内，\|Δ\| ≤ 10%·GT 的占比 | 直接对应 §11.2「灯管消失」 | 命题 ② |
| `edge_psnr` / `psnr` | 边缘带（膨胀 4 px，高斯会外溢）/ 全图 | Hypersim test 输入视角，GT RGB | 命题 ③ |
| 海思 34 例 self PSNR | 704² · 10 输入 | 43/44/62b | 命题 ③ |
| 91 号 DL3DV AbsRel | 跨视角一致性 | 黄区 / 本机 | 几何是否回退 |
| floater 占比 | 90 号 | 本机 | 替换臂是否制造孤立深度点 |

评测脚本：边缘三个指标需要新脚本（编号取立项时最大号 +1，当前为 `finesplat/115_eval_depth_edges.py`，被占则顺延），
输入 = 23 号的预测深度 + GT，复用腐蚀补丁的边缘判定逻辑。

### 6.2 6K 冒烟判据（相对 E6-4-0）

| 指标 | R 臂「成立」需满足 | S 臂「成立」需满足 |
|---|---|---|
| `edge_band_bad_rate` 或 `obj_edge_recall` | **改善 ≥10%**（相对） | 改善 ≥5% |
| `depth_mae_m`（像素） | 不劣于 ×1.05 | 不劣于 ×1.02 |
| `token_mean_mae` | 不劣于 ×1.05 | — |
| 海思 PSNR | ≥ 对照 −0.3 dB | ≥ 对照 −0.3 dB |
| Hypersim `psnr` | ≥ 对照 −0.1 dB | ≥ 对照 −0.1 dB |
| floater / NaN / 步时 | 不反弹 / 无 / 增量 <3% | 同左 |

### 6.3 决策

- **R 过** → 推翻 §11.4 的容量判断，写进 E6-1 §11.4 修订记录；待 E6-2 闸门 1 通过后跑 60K（≈14.3 h），与 A1-60K 同口径评。
- **S 过、R 不过** → 方差项作为「Chamfer 之前的廉价边缘项」进入 E6-2 下一轮 A 段配方，Chamfer 冒烟顺延。
- **都不过** → 判负归档，结论写 EXPERIMENTS；边缘毛刺转 E6-3b（edge-aware）或 Chamfer（A3）。
- **中间态**（边缘指标好但像素 MAE 变差 >5%）→ 说明方差项在「凑方差」，降 `var_w` 一档重跑 6K，不加臂。

### 6.4 可证伪预测（先写下来）

| 臂 | 预测 | 依据 | 若相反 |
|---|---|---|---|
| R | `token_mean_mae` ≈ 对照；`token_std_mae` ↓ | 矩是直接监督量 | 若 `token_mean_mae` 也变差 → 优化问题（权重 / σ 数值），先查标定 |
| R | **像素 `depth_mae_m` 变差 ≥10%** | 置换自由（§2.4） | 若像素 MAE 不变 → 单 token 内排列由 RGB / 先验决定，深度粒度不是瓶颈——这是比「R 赢」更有意思的结果 |
| R | `obj_edge_recall` 持平或下降 | 均值项抓不住只占几个像素的细结构 | 若上升 → 方差项对细结构的保护强于预期 |
| R | 海思 PSNR ≤ 对照 −0.3 dB | E6-1 同款「几何↑渲染↓」再加排列噪声 | 若 ≥ 对照 → 直接进 60K |
| S | 像素 MAE ≈ 对照（±2%）；`obj_edge_recall` ↑ | 像素级不动，方差只补边缘 | 若像素 MAE 变差 → S 的 `var_w` 标得太大 |

### 6.5 汇报口径（给领导的表）

| 行 | `depth_mae_m` | `token_mean_mae` | `token_std_mae` | `edge_band_bad_rate` | `obj_edge_recall` | 海思 PSNR |
|---|---|---|---|---|---|---|
| E6-4-0 像素级（现方案） | | | | | | |
| E6-4-R token 级替换 | | | | | | |
| E6-4-S 像素级 + 边缘方差 | | | | | | |

配 2 页图：Hypersim test 边缘带预测深度 × GT（三臂同例同色标），海思 34 例边缘裁切 PLY（73d 同款）。
两种结论的话术：R 赢 → 「token 级监督在边缘指标上优于像素级，已进入 60K 验证」；
R 输 → 「token 级监督学会了统计量（均值 / 方差误差下降），但像素级深度与边缘坏点率变差，原因是 token 内排列无约束；保留像素级，
方差项作为边缘补充（S）继续」。

---

## 7. 成本（本机核算，A1 实测 0.86 s/step、A2 0.46 s/step）

| 项 | 时长 |
|---|---|
| 12d 实现 + 自检 ①e/①f/①g/③ + 13b | 半天（本机可做，不需要卡） |
| 200 步标定 ×2（R 的均值 / 方差，S 的方差） | ≈ 9 min |
| 6K 冒烟 R / S | ≈ 86 min × 2 |
| 6K 对照（A1 正式作业未开跑时） | ≈ 86 min（A1 在跑则为 0） |
| 6K Rd（可选） | ≈ 46 min |
| 评测（23 号 + 115 号 + 43/44/62b + 90/91） | ≈ 1 h |
| **合计** | **≈ 4.5 h GPU**（对照复用则 ≈ 3 h）；60K 若过 ≈ 14.3 h |

显存：矩项新增张量为 `(B,V,96,96)` 级，增量可忽略【待实测】。

---

## 8. 启动条件与前置

| # | 条件 | 现状 |
|---|---|---|
| 1 | 12d 实现 + 自检 + 13b 覆写 | ⬜ 未实现（§4 是实现清单） |
| 2 | 200 步标定 | ⬜ |
| 3 | GPU：E6-2 r0 管线所在的机器（迪拜 H100 节点准入待管理员；A1 若开跑，对照臂复用其 ckpt） | ⬜ 2026-12-25 起卡在节点准入 |
| 4 | 23 号 Hypersim test GT 到位；未到位则退路 = 训练日志按源分桶 + 本机 90/91 号 | ⬜ H100 raw 排队中 |

**不以 E6-2 闸门 1 为前置**：E6-4 是监督粒度的对照实验，起点、清单与 A1 相同，闸门 1 判的是「深度项有没有学进去」，
与粒度无关。但 **60K 升格以闸门 1 通过为前置**——基底配方没验证通过之前，不在它上面加 60K。

---

## 9. 本轮不做什么

| 项 | 理由 |
|---|---|
| patch 内减均值除 σ（DET-GS 式归一化） | §11.3 C 类：丢米制尺度；E6 两源都是米制 GT，该问题不存在 |
| 只监督均值、不监督方差 | 均值正确、几何可以全错（§11.4），比 R 更弱，没有信息量 |
| 方差用 var 的 L2 | 梯度随 σ 线性增长，大 σ token 主导；L1-on-σ 更稳 |
| 在 B 段（V1 下）替换 | B 段 RGB 不能动 xyz，深度锚是唯一几何教师，替换后 token 内排列无任何信号纠正（§2.4） |
| 与 E6-3 TV 同开 | 边缘 token 上方向相反（§2.5） |
| 换 log 深度 / 逆深度算矩 | 改 `max_dist` 语义，破 ckpt 兼容；与 E6 全系口径不可比 |

---

## 10. 执行顺序（一页速查）

```
0. 12d：token_moment_loss + 三模式 + 守卫 + 日志；13b 四个覆写；01g 放行 R 臂
   自检 ①e / ①f / ①g / ③（①f 的置换用例留作汇报图）
1. 200 步标定：R 的 mean_w / var_w，S 的 var_w（探针 xyz，目标见 §5）
2. 6K 冒烟：R / S / 对照（或复用 A1 2K/4K/6K），可选 Rd vs A2
3. 评测：23 号（像素 / token 矩 / 边缘三项 / edge_psnr）+ 43/44/62b + 90/91
4. 按 §6.2 判、§6.3 决策；结果表回填 §6.5 与 EXPERIMENTS 索引
```

---

## 11. 修订记录

| 日期 | 改动 | 原因 |
|---|---|---|
| 2026-12-26 | 立项：token 级深度矩监督（替换臂 R + 补充臂 S + 可选 Rd） | 领导建议「像素级深度改 token 级，监督均值与方差」；§11.4 已有推理结论但无对照实验，用 6K 冒烟给出带数字的答案 |
