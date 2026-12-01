# -*- coding: utf-8 -*-
"""probe_da3_memory.py —— DA3-giant 显存解剖（1-c OOM 定位，2026-12-02）。

在 GPU 节点实测 twoxplat env 中 DepthAnything3('da3-giant')：
  1. fp32 SDPA 各后端（flash/mem_efficient/cudnn/math）可用性；
  2. 真实训练形状 (B场景, 12视角, 3, 224, 224) 前向+反向峰值显存（模拟 b6 桶 bs=4）；
  3. grad_ckpt_every=1（官方 FineSplat 支持的路径）后的峰值显存对比；
  4. trainable 参数显存构成（params/grads/Adam 预估）。

不改任何文件，只读探针。用法（twoxplat env、GPU 节点）：
  python probe_da3_memory.py
"""
import torch

from src.model.depth_anything.da_model.da3 import DepthAnything3


def sdpa_backend_report():
    dev = "cuda"
    q = torch.randn(48, 24, 256, 64, device=dev)  # 本地注意力形状 fp32
    k, v = q.clone(), q.clone()
    print("== fp32 SDPA 后端可用性（48×24heads×256tok×64dim） ==")
    for name, ctx in [("flash", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION)),
                      ("mem_efficient", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION)),
                      ("cudnn", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.CUDNN_ATTENTION)),
                      ("math", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH))]:
        try:
            with ctx:
                o = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            torch.cuda.synchronize()
            print(f"  {name}: OK")
        except Exception as e:
            print(f"  {name}: FAIL {str(e)[:100]}")
    del q, k, v
    torch.cuda.empty_cache()
    # 默认自动选择下实际可用集合
    print("  默认启用: flash=%s mem_eff=%s cudnn=%s math=%s" % (
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.cudnn_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled()))


def run_peak(model, x, tag):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated() / 2**30
    out = model(x)
    torch.cuda.synchronize()
    fwd_peak = torch.cuda.max_memory_allocated() / 2**30
    loss = sum(o.sum() for o in out.values() if torch.is_tensor(o))
    loss.backward()
    torch.cuda.synchronize()
    bwd_peak = torch.cuda.max_memory_allocated() / 2**30
    model.zero_grad(set_to_none=True)
    print(f"  [{tag}] base={base:.2f}G fwd_peak={fwd_peak:.2f}G fwd+bwd_peak={bwd_peak:.2f}G")
    return fwd_peak, bwd_peak


def main():
    torch.cuda.init()
    print(f"torch={torch.__version__} gpu={torch.cuda.get_device_name(0)} "
          f"mem={torch.cuda.get_device_properties(0).total_memory/2**30:.1f}G")
    sdpa_backend_report()

    model = DepthAnything3(model_name="da3-giant").cuda()
    model.prune_layers()
    n_all = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"== DA3-giant 参数: total={n_all/1e9:.2f}B trainable={n_tr/1e9:.2f}B "
          f"(fp32 params={n_all*4/2**30:.2f}G, grads={n_tr*4/2**30:.2f}G, "
          f"Adam≈{n_tr*8/2**30:.2f}G)")

    # b6 桶真实形状：4 场景 × (6 context + 6 target) 视角
    for b in (1, 4):
        x = torch.randn(b, 12, 3, 224, 224, device="cuda")
        run_peak(model, x, f"bs={b}×12v fp32 无ckpt")

    # 官方 FineSplat 支持的梯度检查点路径
    ckpt_holder = model.model.backbone.pretrained
    if hasattr(ckpt_holder, "grad_ckpt_every"):
        ckpt_holder.grad_ckpt_every = 1
        print(f"== grad_ckpt_every=1（官方 stage1.py:867 同款路径） ==")
        for b in (4,):
            x = torch.randn(b, 12, 3, 224, 224, device="cuda")
            run_peak(model, x, f"bs={b}×12v fp32 ckpt=1")
    else:
        print("!! backbone.pretrained 无 grad_ckpt_every 属性，2Xplat 该路径缺失")


if __name__ == "__main__":
    main()
