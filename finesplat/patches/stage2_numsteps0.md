# 官方仓实验补丁：`num_steps=0`（纯 Stage-1 出口）+ 渲染相机诊断

**什么时候需要**：想在不跑 Stage-2 的情况下拿 Stage-1 的高斯输出（例如扫推理分辨率、或者
想要一条不经过 refiner 的基线）。官方 `src/model/stage2.py` 在 `num_steps=0` 时会崩两处。

**作用范围**：只改 `src/model/stage2.py`，只碰「日志」和「0 步时的兜底渲染」，
`num_steps>=1` 的行为一位不变（此时 `renders` 非空，兜底分支不进入）。

**官方仓位置**：`~/repos/FineSplat`（是解压的源码，不是 git 仓库，所以这里用文字记录改动，
没法给 `git apply` 的 diff）。

---

## 改动 1：`n_vis` 在 0 步时为 `None`

位置：`src/model/stage2.py`，`forward()` 末尾的 `if not self._logged:` 块。

```python
# 改前
        if not self._logged:
            print(f"flat PTv3 ({self.mode}): {K} points/scene, attention window "
                  f"{self.stage2.window}, {self.num_steps} step(s) (batch of {B}); "
                  f"tokens visible in {n_vis.mean():.2f} views on average", flush=True)

# 改后
        if not self._logged:
            _nvis = f"{n_vis.mean():.2f}" if n_vis is not None else "n/a"
            print(f"flat PTv3 ({self.mode}): {K} points/scene, attention window "
                  f"{self.stage2.window}, {self.num_steps} step(s) (batch of {B}); "
                  f"tokens visible in {_nvis} views on average", flush=True)
```

`n_vis` 由 `ErrorLifter` 返回，而 lifter 只在 `for _ in range(self.num_steps)` 里调用，
所以 0 步时是 `None`。

## 改动 2：`renders` 在 0 步时为空 → 返回处 `IndexError`

```python
# 改前
        if not self._logged:
            ...

        return {"render": renders[-1], ...}

# 改后（插在 `if not self._logged` 之前）
        if not renders:  # num_steps == 0: 纯 Stage-1 出口，补一次无梯度渲染
            import os as _os
            _mix = _os.environ.get("FS_RENDER_MIX", "ii")
            _c2w = cameras.pred_i_c2w if _mix[0] == "i" else cameras.pred_t_c2w
            _k = cameras.pred_i_fxfycxcy if _mix[1] == "i" else cameras.pred_t_fxfycxcy
            print(f"[diag] render mix={_mix}", flush=True)
            rgb0, _ = self._render_views(g, _c2w, _k, with_grad=True)
            renders = [rgb0]
```

`FS_RENDER_MIX` 两位分别选**外参**（`i`=context 分支、`t`=target 分支）和**内参**，
默认 `ii`。这个开关就是 `EXPERIMENTS.md` 里「自一致评测的 4 dB」那组对照用的；
不做诊断时保持 `tt` 才与官方 `out["render"]` 同口径。

渲染必须走 `with_grad=True` 分支（`GaussianRenderer.apply`），否则即使高斯完全相同，
`with_grad=False` 的逐视角 `.render` 也会给出另一个数（在 224 上是 27.47 对 23.40）——
两分支不是同一实现，**不能混着比**。

---

## 验证

打完补丁后：

```bash
env IMAGES_DIR=<case>/images SCENE_NAME=probe NUM_VIEWS=10 RESIZE=224 \
    STAGE1_ONLY=1 STAGE1_CKPT=$MODEL_DIR/stage1_from_finesplat_224res.pt \
    STAGE2_STEPS=0 FS_RENDER_MIX=tt OUT_DIR=/tmp/probe_tt \
    bash finesplat/02_run_inference.sh
```

应得到与 `13_case_quad.sh` 里 `s1_np`（4 步、零初始化头）**逐位相同**的指标
（case2：PSNR 23.40414810180664 / LPIPS 0.1259765625 / SSIM 0.7992942333221436），
即 0 步兜底路径没有引入额外差异。
