"""从真实模型调用采集 A7 零步、保护期及解锁证据。只在诊断前向启用 RGB+ED。"""
from contextlib import ExitStack
from unittest.mock import patch
import json
from pathlib import Path

import torch

from a7_model import KEY, DC, DIRECTION, activate, clear_color, packed, require, split_head

CHECKS = {0, 1, 10, 100, 200, 500, 1000}


def background_probe(device):
    """黑、白、固定彩色直绘与白底重合成的值和 VJP，含 156 自定义重算反向。"""
    from a7_model import base
    from gsplat import rasterization
    from src.utils.camera_utils import fxfycxcy_to_K
    x = torch.tensor([[[-.02,.01,2.]]], device=device, requires_grad=True)
    q = torch.tensor([[[1.,0.,0.,0.]]], device=device)
    s = torch.tensor([[[-1.4,-1.5,-1.6]]], device=device, requires_grad=True)
    op = torch.ones(1,1,1,1,device=device,requires_grad=True)
    f = torch.full((1,1,4,3),.2,device=device,requires_grad=True)
    view = torch.eye(4,device=device).view(1,1,4,4)
    intr = torch.tensor([[[32.,32.,16.,16.]]],device=device)
    result = {}
    for label, color in (("black",[0.,0.,0.]),("white",[1.,1.,1.]),("fixed",[.2,.75,.45])):
        bg = x.new_tensor([color])
        rgb, alpha = base.GaussianRendererA6.apply(x,f,s,q,op,view,intr,32,32,1,.01,100.)
        actual = base.recompose_with_background(rgb.permute(0,1,4,2,3),alpha[...,0],
            torch.ones_like(alpha[...,0],dtype=torch.bool),bg[None]).permute(0,1,3,4,2)[0]
        direct, a, _ = rasterization(x[0],q[0],s[0].exp(),op.sigmoid().reshape(1),f[0],
            view[0],fxfycxcy_to_K(intr[0]),32,32,sh_degree=1,near_plane=.01,far_plane=100.,
            packed=False,backgrounds=bg)
        params = (x,f,s,op)
        gs = [torch.autograd.grad(t.square().mean(),params) for t in (actual,direct)]
        errors = [float((u-v).detach().abs().max()) for u,v in
                  zip((actual,alpha[0],*gs[0]),(direct,a,*gs[1]))]
        require(all(e <= 1e-5 for e in errors) and all(t.isfinite().all() and t.any() for t in gs[0]),
                f"{label} 随机背景重算或梯度不一致 {errors}")
        result[label] = errors
    return result


def write(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def stats(x):
    x = x.detach().flatten().float()
    require(x.numel() and torch.isfinite(x).all(), "empty/nonfinite difference")
    # quantile 在 >2^24 元素时会报错。第 99 百分位按 nearest rank。
    return dict(mean=x.mean().item(), max=x.max().item(),
                p99=x.kthvalue((x.numel()*99 + 99)//100).values.item(), count=x.numel())


def weights(reference, current, allowed=()):
    require(reference.keys() == current.keys(), f"参数键差异 {reference.keys() ^ current.keys()}")
    for name, x in current.items():
        y = reference[name]
        require(x.shape == y.shape and x.dtype == y.dtype, name + " shape/dtype")
        if name == KEY and allowed:
            keep = [i for i in range(23) if i not in allowed]
            x, y = (t.view(16, 23, 1024)[:, keep] for t in (x, y))
        if not torch.equal(x, y):
            delta = (x.float() - y.float()).abs()
            raise ValueError(f"冻结参数变化 {name} {stats(delta)}")
    return len(current)


@torch.no_grad()
def capture(model, pair, original=False, native_dc=False):
    import gsplat
    from src.model import gaussians
    from a7_model import base

    inp, tgt = pair
    result, depths, alphas = {}, [], []
    render = gaussians.rasterization if original else gsplat.rasterization
    actual_depth = base.A4.rasterize_depth_or_z
    decode = model.appearance_expert._decode_gaussians

    def trace_rgb(*args, **kw):
        if kw.get("sh_degree") is None:
            return render(*args, **kw)
        require(kw["render_mode"] == "RGB", "unexpected rasterization")
        if native_dc:
            require(not args[4][:,1:].any(), "native SH0 with nonzero direction")
            args = (*args[:4], args[4][:,:1].contiguous(), *args[5:])
            kw["sh_degree"] = 0
        kw["render_mode"] = "RGB+ED"
        image, alpha, meta = render(*args, **kw)
        require(image.shape[-1] == 4, "missing ED")
        depths.append(image[..., 3])
        alphas.append(alpha[..., 0])
        return image[..., :3], alpha, meta

    def trace_ray(*args, **kw):
        ed, a, info = actual_depth(*args, **kw)
        result.update(ray_ed=ed, ray_alpha=a)
        return ed, a, info

    def trace_head(_layer, _args, output):
        require("depth" not in result, "多次 decoder")
        raw = output.view(-1, 16, 23)
        result.update(depth=raw[..., 0].clone(), image_offset=raw[..., 1:3].clone())

    def trace_field(*args, **kw):
        g = decode(*args, **kw)
        for name in ("xyz", "scale", "rotation", "opacity", "feature"):
            result[name] = getattr(g, name)
        result["point_alpha"] = g.opacity_precompute[:, 0].sigmoid()
        return g

    from a7_state import rng_state, restore_rng
    with ExitStack() as stack:
        stack.callback(restore_rng, rng_state())
        training = model.training
        stack.callback(model.train, training)
        # no_grad 下可训标记仍会改变 CUDA 算子选择。对拍统一使用部署冻结状态，
        # 离开时恢复原参数组，绝不把 EMA、VGG 或被保护的参数解冻。
        for param in model.parameters():
            if param.requires_grad:
                stack.callback(param.requires_grad_, True)
                param.requires_grad_(False)
        stack.callback(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled(),
                       warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
        torch.use_deterministic_algorithms(True)
        stack.enter_context(torch.backends.cudnn.flags(enabled=True, benchmark=False,
                                                       deterministic=True, allow_tf32=False))
        stack.callback(torch.backends.cuda.matmul.__setattr__, "allow_tf32",
                       torch.backends.cuda.matmul.allow_tf32)
        stack.callback(torch.backends.cudnn.__setattr__, "allow_tf32", torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        model.eval()
        stack.enter_context(patch.object(gaussians if original else gsplat, "rasterization", trace_rgb))
        stack.enter_context(patch.object(base.A4, "rasterize_depth_or_z", trace_ray))
        stack.enter_context(patch.object(model.appearance_expert, "_decode_gaussians", trace_field))
        stack.enter_context(model.gaussian_decoder[1].register_forward_hook(trace_head))
        with torch.autocast("cuda", enabled=False):
            result["rgb"] = model(inp, tgt).render
        require(len(depths) == len(alphas) == 15, "缺实际 RGB/alpha/ED 调用")
        result.update(ed=torch.cat(depths), alpha=torch.cat(alphas))
        if not original:
            require(torch.equal(result["alpha"], torch.cat(
                (model._a6_alpha_c, model._a6_alpha_n), 1)[0]), "渲染 alpha 捕获错位")
            if int(inp["source_id"].item()) != base.DL3DV_ID:
                require(result["ray_ed"].shape[0] == 5, "缺真实 N 射线 ED")
        for name in ("ed", "ray_ed"):
            if name in result:
                result[name+"_valid"] = result[name.replace("ed", "alpha")] > .05
        return result


def compare(a, b, allow_color=False, compare_ray=True):
    rows = {}
    for name in ("xyz", "depth", "image_offset", "scale", "rotation", "opacity", "point_alpha",
                 "feature", "rgb", "alpha", "ed", "ray_alpha", "ray_ed"):
        if name.startswith("ray") and not compare_ray:
            continue
        x, y = a[name], b[name]
        require(x.shape == y.shape, f"{name} shape")
        d = (x - y).abs()
        rows[name] = stats(d)
        if name in ("ed", "ray_ed"):
            key = name+"_valid"
            require(torch.equal(a[key], b[key]), key + " 有效区域变化")
            rows[key] = stats(d[a[key]])
        if allow_color and name in ("feature", "rgb"):
            continue
        require(rows[name]["max"] <= 1e-5, f"{name} {rows[name]}")
    return rows


@torch.no_grad()
def zero(original, model, state, pair, out):
    report = {"status": "blocked", "head": KEY, "layout": [16, 23, 1024],
              "ed": "gsplat RGB+ED camera z, alpha>0.05", "views": 15}
    try:
        original.load_state_dict(state, strict=True)
        model.load_state_dict(state, strict=True)
        original._depth_only = True
        original._render_detach = False
        report["same_keys"] = weights(packed(original), packed(model))
        s0 = capture(original, pair, True)
        s1 = capture(model, pair)
        report["S0_S1"] = compare(s0, s1, compare_ray=False)
        del s0
        clear_color(model)
        activate(model)
        head = split_head(model)
        report["preserved_keys"] = weights(packed(original), packed(model), DC+DIRECTION)
        require(not head.dc.any() and not head.direction.any(), "颜色未清零")
        s2 = capture(model, pair)
        require(not s2["feature"].any(), "非零 S2 feature")
        report["S1_S2"] = compare(s1, s2, True)
        report["status"] = "ok"
        return s2
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        write(out, report)


@torch.no_grad()
def drift(model, reference, baseline, pair, step, out):
    report = {"status": "blocked", "step": step}
    try:
        current = packed(model)
        report["keys"] = weights(reference, current, DC)
        w = current[KEY].view(16, 23, 1024)
        require(not w[:, DIRECTION].any(), "SH1 非零")
        report["dc_norm"] = w[:, DC].norm().item()
        require((report["dc_norm"] > 0) == (step > 0), "DC 未按预期更新")
        now = capture(model, pair)
        report["fields"] = compare(baseline, now, True)
        report["white_mse"] = float((now["rgb"] - pair[1]["image"]).square().mean())
        report["status"] = "ok"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        write(out, report)
    return report


def transition(before, after, limits):
    """Report the first update, allowing mask changes within registered bounds."""
    result = {}
    for name, x in before.items():
        y = after[name]
        require(x.shape == y.shape, name)
        if name.endswith("_valid"):
            require(x.any() and y.any(), "empty ED")
            row = stats((x != y).float())
            row.update(before=int(x.sum()), after=int(y.sum()))
            value = row["mean"]
        else:
            row = stats((x-y).abs())
            value = row["max"]
            if name in ("ed","ray_ed"):
                mask = before[name+"_valid"] & after[name+"_valid"]
                row["common"] = stats((x-y).abs()[mask])
        require(0 <= value <= limits[name] < float("inf"), f"T3 exceeds {name}: {row}")
        result[name] = row
    return result
