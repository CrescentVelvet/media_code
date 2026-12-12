# 70_eval_abc_dl3dv.py 评测渲染视角错位 —— 现象报告

> 写给外部探查者。**每条都带 file:line，可回原文核对。**
> 报告日期：2026-12-12。仓库：`C:\code\media_code`（Windows 本机），目标运行机：黄区 B200（Linux，sm_100）。

> ## ✅ 2026-12-12 17:33 根因已确证并修复 —— 本报告仅作过程归档
>
> **根因**：`pick_indices` 的 heldout 取帧**没对齐官方 `target_has_input: true`**。
> 448 yaml:102 是 `target_has_input: true` → 官方语义是 **target 与 input 允许重叠**、
> 两路**独立**从同一候选池选（`dynamic_dataset.py:165-182`）。而本脚本强制剔除 target
> 后再选 input，导致**输入视角分布偏离训练分布** → 几何推断错位 → 大块颜色位置与 GT 不一致。
>
> **峰哥实测确认**：修复后 `uniform__<场景>.png` **转偏已解决**（commit `fc86de9`）。
>
> **⚠️ 本报告中的两条结论已被推翻，不要再引用**：
> 1. **「顺序污染」不存在** —— 峰哥补充「换顺序后正常那次，我看的是 **self**，没关注 heldout」，
>    而 **self 本来就没问题**（`out_idx == in_idx`，不走剔除分支）。据它加的
>    `--point-order` / 默认顺序改动属于**基于误判的防御**（无害但多余）。
> 2. **「审计通过 = 渲染管线干净」不成立** —— 审计只验「gsplat 收到的 == `tgt["c2w"]` 的逆」，
>    **输入本身选错时照样通过**。同理「视角一致性自检」只验跨点一致，各点都错时也"通过"。
>
> **附带发现（改名）**：`uniform`+`uniform` 下 **target 的 4 帧全部落在 input 的 10 帧里
> （4/4 重叠）**，所谓 heldout 评的是「输入子集重渲染」而非真留出 —— 故 `heldout` 改名
> `uniform`（commit `a1e4e02`），`heldout` 保留为兼容别名；真留出需 `--heldout-mode strict`。
>
> ---
>
> **2026-12-12 复查**　下文一至九节保留原始观察与当时行号（`2cff019`）。新增的[对照结果与诊断步骤](#复查与诊断)见文末。

---

## 一、结论摘要

评测脚本 `finesplat/70_eval_abc_dl3dv.py` 在**同时评测多个评测点**时，排在后面的点会出现
**heldout 口径渲染视角错误**；调整评测顺序后错误消失。

**根因未定位。** 已排除的嫌疑见第五节。**本报告只陈述现象与已排除项，不给结论。**

---

## 二、现象（按可复现性排列）

### 现象 1：同时评 6 格时，后面的点 heldout 视角错

- 评测点：**A**（官方 224² 基线）、**B**（迁移未训练 448²）、**C**（续训 40K）、
  **C5K**（续训 5K）、**C10K**（续训 10K）
- 评测顺序：`a → b → c → x0 → x1`（即 A → B → 40K → 5K → 10K）
- **C5K 与 C10K 的 heldout 拼图视角错**，C（40K）正常

### 现象 2：四格时不出现

只评 `a, b, c`（四格 = GT + A/B/C）时，**40K 正常**。

### 现象 3：单独评 10K 也不出现

用 `ABC_EXTRA_STEPS=10000`（此时仍是四格：GT + A/B/C/10K 之一）时，**10K 正常**。

> ⚠️ 现象 2、3 是**用户口述的实验记录**，AI 未亲自复现。

### 现象 4：换评测顺序后错误消失（用户已实测确认）

把顺序改成 `x0, x1, a, b, c`（5K/10K 先跑）后，**5K 和 10K 都没错**。

### 现象 5（关键）：self 口径正常，只有 heldout 错

- `self` 口径（自重建）**图像正常**
- `heldout` 口径（留出视角）**视角错**

**这两个口径的唯一差别**在 `pick_indices`（`70_eval_abc_dl3dv.py:218-224`）：

```python
if heldout:
    tgt = uniform(cand, num_target)
    cand_in = [x for x in cand if x not in tgt]      # 剔除后才选输入
    inp = uniform(cand_in, num_input)
else:
    inp = uniform(cand, num_input)
    tgt = list(inp)                                   # 自重建：target ≡ input
```

→ `self` 时 **`out_idx == in_idx`**；`heldout` 时 **两者不相交**。

**推断（未经证实）**：`self` 模式下即使渲染错用了**输入相机**，画面也看不出异常；
`heldout` 模式下目标相机与输入相机不同，立刻暴露。
即现象等价于「**渲染时用的目标相机位姿被换成了输入相机位姿**」。

---

## 三、相关代码路径

### 3.1 评测主循环（每点重建模型）

`70_eval_abc_dl3dv.py:725-802`
（⚠️ 行号会随防御代码变动，**以函数名/变量名为准**；下表行号取自 2026-12-12 版本）

```python
for pname, pinfo in points.items():          # 725  顺序 = points 插入顺序
    model, cfg, loadinfo = build_model(      # 728  每点重新构建
        args.repo, args.cfg_448, pinfo["ckpt"], pinfo["in_res"],
        pinfo["is_a"], dev)
    results[pname] = {}                       # 731
    for mode in modes:                       # 732  self, heldout
        n_tgt = NUM_TARGET_HELDOUT if mode == "heldout" else NUM_INPUT  # 733
        per_scene = {}
        for cjp in cam_paths:                # 737  逐场景
            frames = load_frames(cjp)        # 739  每点每场景重读 JSON
            in_idx, out_idx = pick_indices(  # 740  固定 SEED=777
                len(frames), NUM_INPUT, n_tgt,
                heldout=(mode == "heldout"), seed=SEED)
            raw, gt = render_scene(...)      # 743
            ...
            sheets[pname][mode][scene_name] = (   # 771  存 uint8 供拼图
                (raw.clamp(0,1)*255).round().to(torch.uint8).cpu().numpy(),
                (gt.clamp(0,1)*255).round().to(torch.uint8).cpu().numpy(),
            )
    del model                                # 795
    del cfg
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
```

### 3.2 取帧（确定性）

`pick_indices` 用 `np.random.RandomState(seed)`，seed 固定为常量 `SEED = 777`（`70_eval_abc_dl3dv.py:107`）。
**各评测点用同一个 seed、同一份 `frames`、同一 `n_tgt`** → 理论上各点 `in_idx`/`out_idx` 应完全相同。

### 3.3 渲染（每点每场景独立调用）

`70_eval_abc_dl3dv.py:363-430`

```python
def render_scene(model, cfg, frames, scene_dir, in_idx, out_idx, dev,
                 in_res: int, tgt_res: int):
    def load(idx, res):
        ...   # 读图 + 内参 + _w2c_stack_to_c2w([frames[i] for i in idx])

    im_in,  kk_in,  c2w_in  = load(in_idx,  in_res)    # 407
    im_out, kk_out, c2w_out = load(out_idx, tgt_res)   # 409

    # 归一化只用**输入相机**                                      # 411
    w2a   = torch.inverse(_build_avg_camera_frame(c2w_in))   # 412
    in_n  = torch.matmul(w2a.unsqueeze(0), c2w_in)           # 413
    out_n = torch.matmul(w2a.unsqueeze(0), c2w_out).clone()  # 414
    scale = 1.0 / (float(cfg.data.get("scene_scale", 1.0))
                   * in_n[:, :3, 3].abs().max())            # 415-416
    in_n[:, :3, 3]  *= scale                                # 417
    out_n[:, :3, 3] *= scale                                # 418

    inp = {"image": im_in[None].to(dev), "fxfycxcy": kk_in[None].to(dev),
           "c2w": in_n[None].to(dev)}                       # 420-421
    tgt = {"image": im_out[None].to(dev), "fxfycxcy": kk_out[None].to(dev),
           "c2w": out_n[None].to(dev)}                      # 422-423

    with torch.no_grad():                                   # 425
        out = model(inp, tgt)                               # 426
    raw = out["render"][0].detach().float()                 # 427
    gt  = im_out.to(dev).float()                            # 428
    return raw, gt
```

### 3.4 薄壳（已知相机，不预测位姿）

`finesplat/11_known_camera_two_expert.py:113-147`

```python
def _gt_cameras(self, input_data_dict, target_data_dict):
    gi_f = input_data_dict["fxfycxcy"].float()
    gi_c = input_data_dict["c2w"].float()
    gt_f = target_data_dict["fxfycxcy"].float()
    gt_c = target_data_dict["c2w"].float()
    return CameraBundle(
        pred_i_fxfycxcy=gi_f, pred_i_c2w=gi_c,
        pred_t_fxfycxcy=gt_f, pred_t_c2w=gt_c,
        gt_i_fxfycxcy=gi_f,   gt_i_c2w=gi_c,
        gt_t_fxfycxcy=gt_f,   gt_t_c2w=gt_c,
    )

def forward(self, input_data_dict, target_data_dict):
    cameras = self._gt_cameras(input_data_dict, target_data_dict)
    raymap_images, Ks, i_w2c = self._build_raymap_input(
        input_data_dict, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w)
    gaussians = self.appearance_expert.predict_gaussians(
        raymap_images, i_w2c, Ks,
        cameras.pred_i_fxfycxcy, cameras.pred_i_c2w, cameras.pred_t_c2w)
    if not self.inference_mode:
        return self._training_forward(gaussians, cameras, target_data_dict, input_data_dict)
    return self._inference_forward(gaussians, cameras, target_data_dict, input_data_dict)
```

官方 `_inference_forward`（`2Xplat/src/model/model.py:1016-1044`）：

```python
h, w = target_data_dict["image"].shape[-2:]
if self.use_pose_optimization:
    ...
else:
    renderings = self._render_target_views(
        gaussians, cameras.pred_t_c2w, cameras.pred_t_fxfycxcy, w, h)
```

### 3.5 模型构建（每点都重新注册类）

`70_eval_abc_dl3dv.py:230-350` 的 `build_model`：

```python
if repo not in sys.path:
    sys.path.insert(0, repo)
os.chdir(repo)

# 每次都重新 exec_module + register
spec = importlib.util.spec_from_file_location("_exp448_reg", reg_path)
reg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reg)
dotted = reg.register(repo, verbose=False)
...
model = ModelClass(cfg)
model = model.to(dev)
model.eval()

ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
sd = ck.get("ema", ck.get("model", ck))
missing, unexpected = model.load_state_dict(sd, strict=False)
```

`register()`（`finesplat/12_register_known_camera_model.py:79-114`）每次都新建类并**覆盖**
`sys.modules[ENTRY_MODULE]`：

```python
kc = _load_kc()
ModelClass = kc._make_class(repo)          # 每次动态生成新类
mod = types.ModuleType(ENTRY_MODULE)
mod.KnownCameraTwoExpert = ModelClass
sys.modules[ENTRY_MODULE] = mod
```

`_import_two_expert`（`finesplat/11_known_camera_two_expert.py:77-82`）：

```python
def _import_two_expert(repo):
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.model.model import CameraBundle, TwoExpertModel   # 走 sys.modules 缓存
    return TwoExpertModel, CameraBundle
```

→ **官方模块只 import 一次**，各评测点共用**同一个 `TwoExpertModel` 类对象**；
但每个点通过 `_make_class` 动态生成**不同的子类**。

---

## 四、配置注入（每个点都重做）

`70_eval_abc_dl3dv.py:255-270`

```python
cfg = OmegaConf.load(cfg_path)
cfg = OmegaConf.to_container(cfg, resolve=True)
cfg["inference"] = {
    "if_inference": True,
    "camera_mode": "gt_pose_gt_intr",   # 已知相机：位姿与内参都用 GT
    "pose_optimization": False,          # 评测不做位姿精炼
    "amp_dtype": "bf16",
    "use_amp": False,
}
cfg["model"]["class_name"] = dotted
```

A 点额外 override（`A_CFG_OVERRIDES`，`70_eval_abc_dl3dv.py:140-146`）：
`patch_size=4` / `gaussians_per_patch=4` / `opacity_degree=0` / `opacity_bias=4.0` / `scale_bias=-5.5137`

B/C/额外点：448 配置（`finesplat/configs/stage1/exp448_p8_gpp64_2xplat.yaml`）：
`patch_size=8` / `gaussians_per_patch=64` / `opacity_degree=0` / `opacity_bias=4.0` / `scale_bias=-6.9`

---

## 五、已排除的嫌疑（逐个查证过）

| 嫌疑 | 查证方式 | 结果 |
|---|---|---|
| `load_frames` 有缓存 | 读实现（`70_eval_abc_dl3dv.py:load_frames`） | ❌ 每点每场景重读 JSON，无缓存 |
| `register()` 复用类 | 读 `12_register_known_camera_model.py:79-114` | ❌ 每次新建类，无缓存 |
| `_w2c_stack_to_c2w` 原地修改入参 | 读 `2Xplat/src/utils/dataset_utils.py:77-84` | ❌ 纯函数，`np.linalg.inv` 返回新数组 |
| `_build_avg_camera_frame` 副作用 | 读 `dataset_utils.py:98-112` | ❌ 纯函数 |
| 官方 `model.py` 模块级可变状态 | grep 模块级赋值 | ❌ 无 |
| `TwoExpertModel` 类属性 | grep 类体 4 空格缩进赋值 | ❌ 无 |
| PROPE `forward_with_kv_cache` 跨 forward 复用 | `2Xplat/src/model/prope_custom.py:432`；全仓搜调用方 | ❌ **存在但未被任何地方调用** |
| 薄壳 `_gt_cameras` 有状态 | 读实现 | ❌ 纯函数，直接透传 |
| `use_pose_optimization` 被污染 | `model.py:704-707` 从 `config.inference` 读 | ❌ 实例属性，每点从自己的 cfg 读 |
| `pick_indices` 各点结果不同 | 读实现，seed 为常量 777 | ❌ 确定性函数，各点输入相同 |

---

## 六、已加的防御（不是修复）

1. **视角一致性自检**（`70_eval_abc_dl3dv.py:809-840`）：记录
   `(mode, scene) → {点: (in_idx, out_idx)}` 与 `{点: raw.shape}`，
   汇总前核对是否各点一致，不一致则明确报出是哪个场景哪个点。
   ⚠️ **该自检在出错的运行里报告"全部一致"** —— 说明它**没覆盖到真实问题**，
   帧索引确实相同，问题出在更下游。
2. **heldout 硬断言**（`70_eval_abc_dl3dv.py:755-763`）：`out_idx` 与 `in_idx` 必须不相交。
3. **强化跨点清理**：`del model` + `del cfg` + `gc.collect()` + `empty_cache()` + `synchronize()`。
4. **默认评测顺序改为额外点优先**（`x0,x1,a,b,c`）—— 用户实测该顺序不报错。
   ⚠️ **这只是选了已验证安全的一侧，不是根因修复**；任何顺序变更都可能再次触发。

---

## 七、待探查的方向（AI 的猜测，未经证实）

1. **`sheets` 字典里存的 `raw` 是否被后续点覆盖**。
   `sheets[pname][mode][scene_name] = (...)`（`:771`）存的是 `.cpu().numpy()`，
   理论上已脱离计算图；但 `gt` 来自 `im_out`（`:427`），
   而 `im_out` 由 `load(out_idx, tgt_res)` 产生（`:409`），需确认有无共享存储。
2. **动态子类与官方父类的 `__class__` 闭包**。
   `_make_class` 的 docstring（`11_known_camera_two_expert.py:86-92`）说明它依赖
   `__class__` 单元。**多个子类实例共存时**（前一个点的模型未彻底回收），
   零参 `super()` 是否可能解析到错误的类？
3. **`torch.load(..., weights_only=False)` 的副作用**。
   pickle 反序列化可能执行任意代码，若 ckpt 里存了带状态的对象，是否会污染全局？
4. **`os.chdir(repo)` 在 `build_model` 里反复调用**（`:240`），
   而 `load_frames` 用的是绝对路径（`args.scenes_file` 已在 `:603` 转绝对），
   需确认有无相对路径读取受 cwd 变化影响。
5. **`torch.no_grad()` 下 `_render_target_views` 的 CUDA 状态**（cuBLAS workspace / 随机数状态）
   是否跨调用残留。
6. **官方 `predict_gaussians` / DPT head 内部是否有未 grep 到的实例级缓存**
   （例如 `nn.Module` 的 `register_buffer` 在 `load_state_dict` 时的行为）。

---

## 八、如何复现

黄区 B200（Linux）：

```bash
# 复现错误（旧的默认顺序）
python finesplat/70_eval_abc_dl3dv.py \
  --repo <2Xplat 仓根> \
  --scenes-file <测试场景清单> \
  --ckpt-a ~/w00950754/model/stage1_224res.pt \
  --ckpt-b ~/w00950754/model/exp448/stage1_448_p8_gpp64.pt \
  --ckpt-c ~/w00950754/model/exp448/4gpu_b2/ckpt_formal/ckpt_0000000000040000.pt \
  --ckpt-extra C5K=~/.../ckpt_0000000000005000.pt \
  --ckpt-extra C10K=~/.../ckpt_0000000000010000.pt \
  --out /tmp/abc.json --sheet-dir /tmp/sheets \
  --point-order a,b,c,x0,x1        # ← 报错

# 不报错（额外点先跑）
  --point-order x0,x1,a,b,c
```

**判读要点**：
- 报错时看 `--sheet-dir` 里 `heldout__<场景>.png`，5K/10K 格子的视角与 GT/A/B/40K 不同
- `self__<场景>.png` 全部正常
- 汇总段会打印「视角一致性自检」，**出错那次报告"全部一致"**

---

## 九、给探查者的请求

1. 根因是什么？**具体到 file:line 与机制**。
2. 为什么**只有排在后面的点**出错，而先跑的点正常？
3. 为什么 **self 口径正常、heldout 口径错**？
4. 长期方案是否为**每点独立子进程**？还是有更轻量的修法？
5. 当前的「视角一致性自检」为什么没抓到问题——**该加什么检查才能抓到**？

## 复查与诊断

**能够复现的是自检误报。** 原版 70 号第 775–777、814–828 行只收集成功项，空集合与仅一个成功点都无法产生“不一致”。本机故意保留缺帧场景时，10 项全部失败，仍打印“完全一致”（进程最终返回 2）。此外，第 930–935 行只为共同成功的场景写图，17 号第 241、283 行默认复用目录并统计全部旧 PNG。旧图只能解释整张拼图过期，无法解释本轮写出的单张图中只有两格错误。

**原始对照缺少三个控制条件。**

- `d78a8da` 同时引入换序参数与额外清理，除非同一提交上两种顺序都重跑过，否则无法分辨影响。第 4、5 位换成 B 和 C 后也没有明确记录它们是否出错。
- 17 号第 108–111、135–151 行保留基础 C，再追加额外点。当前仅设置 `ABC_EXTRA_STEPS=10000`，权重齐全时是 GT+A+B+C+10K 五格。C 未指定时会选最大步数，旧版 70 号固定写 40K。新版按标准文件名取步数。
- self 与 heldout 除了目标不同，输入帧、平均相机坐标系、缩放和目标数量也可能变化。默认展示的 heldout 第 0 帧在窗口起点，首个输入是下一帧。深度偏差会影响新视角的视差，仅靠目测不能判定用了输入相机。

**实际路径。** 11 号 `_gt_cameras` 透传目标相机。2Xplat 的 `src/model/model.py:985–987,1042–1044` 逐目标调用 `GaussianRenderer.render`，`src/model/gaussians.py:72–76` 对该目标的 c2w 求逆并构造 K。旧检查没有观察这两个矩阵，也没有检查返回顺序。

**本机控制实验。** WSL、RTX 3090、PyTorch 2.8.0、gsplat 1.5.3、2Xplat `40e7a22` 加本地模型补丁。用本地 DL3DV 480 两个场景实际存在的 43、14 帧重建临时清单。A 用官方 224 权重，B/C/x0/x1 都用同一份 10 号迁移权重，以隔离加载顺序。两种顺序各 20 项通过，逐帧渲染指纹相同，4 对拼图逐字节一致。这只检验程序顺序，不能当作 5K、10K、40K 的实测或 B200 结论。

### 在原环境对照

固定同一提交、同一场景清单、同一张卡及同一组不再写入的权重。若训练仍在产出新权重，先将 `ABC_CKPT_C` 指向要比较的 40K 文件。以下在仓根执行，沿用 17 号的其他环境设置，只在本机新目录中保存本轮结果。要覆盖原始出错场景，默认不截断清单。

```bash
(
    set -o pipefail
    git rev-parse HEAD
    root=$(mktemp -d "$HOME/abc_views.XXXXXXXX") || exit 1
    echo "$root"
    export ABC_AUDIT_VIEWS=1 ABC_STRICT_MISSING=1 ABC_LIMIT=0 ABC_ONLY=""
    export ABC_EXTRA="" ABC_EXTRA_STEPS=5000,10000
    for order in a,b,c,x0,x1 x0,x1,a,b,c; do
        ABC_POINT_ORDER="$order" ABC_OUT="$root/$order.json" ABC_SHEET_DIR="$root/$order" \
            bash yellow_hisi_b200/17_eval_abc.sh 2>&1 | tee "$root/$order.log" || exit 1
        grep -F '[audit]' "$root/$order.log" | LC_ALL=C sort > "$root/$order.txt" || exit 1
    done
    diff -u "$root/a,b,c,x0,x1.txt" "$root/x0,x1,a,b,c.txt"
)
```

先核对两份 JSON 的 `config.ckpt`。用同一点、同一场景和同一模式比较下表。诊断会额外复制张量并同步设备，可能改变时序。若只在普通运行中出错，应保留独立目录做关闭诊断的对照。

| 首个异常 | 能定位到的范围 |
|---|---|
| `w2c` 或 `K` 报错 | gsplat 实际收到的外参或内参与该位置的目标不符 |
| `RGB` 报错 | gsplat 逐帧返回值与模型返回的相应帧不同 |
| `in` 或 `tgt` 变化 | 预处理后的图像或相机变化，先查数据和归一化 |
| `gs0` 变化 | 第一个目标的高斯参数变化，先查实际权重、缺键及模型前向 |
| 上述相同，`rgb` 变化 | 对照逐帧渲染和数值差异。浮点微差也会改变指纹，不能直接定为错位 |
| `rgb` 和 `tgt` 相同 | 同一视角的模型输出及 GT 相同，检查实际打开的文件、标签及拼图位置 |

现阶段保留单进程。只有同权重、同相机在同一版本换序后稳定出现明显差异，才值得用独立进程进一步定位。诊断核对到 gsplat 的调用边界，不保证内核内部投影或重建几何正确。
