#!/usr/bin/env python3
"""A4 backward controls. Run alone on synthetic tensors or attach to 144b's exact graph."""
import argparse
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F


@contextmanager
def capture():
    """Keep live references only during the probe. Do not change any forward value."""
    resize, attention = [], []
    interpolate, sdpa = F.interpolate, F.scaled_dot_product_attention

    def observe_resize(input, *args, **kwargs):
        y = interpolate(input, *args, **kwargs)
        if y.requires_grad and kwargs.get("mode") == "bilinear" and kwargs.get("align_corners"):
            resize.append((input, y))
        return y

    def observe_attention(query, key, value, *args, **kwargs):
        out = sdpa(query, key, value, *args, **kwargs)
        if out.requires_grad:
            attention.append(((query, key, value), out))
        return out

    with patch.object(F, "interpolate", observe_resize), patch.object(
            F, "scaled_dot_product_attention", observe_attention):
        yield resize, attention


def _grad(out, inputs, seed):
    return torch.autograd.grad(out, inputs, seed, retain_graph=True)


def _delta(a, b):
    delta = a.float() - b.float()
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite kernel gradient difference")
    return {"changed": int(delta.count_nonzero()), "max_abs": float(delta.abs().max()),
            "relative_l2": float(delta.norm() / a.float().norm().clamp_min(1e-30))}


def _transpose_bilinear(grad, shape):
    # Interpolate unit basis vectors to obtain the two 1D weight matrices.
    # For Y = H X W^T, the adjoint is H^T (dL/dY) W. No scatter or atomic sum.
    dtype = torch.float64 if grad.dtype == torch.float64 else torch.float32

    def weights(n, m):
        basis = torch.eye(n, device=grad.device, dtype=dtype)[None]
        return F.interpolate(basis, size=m, mode="linear", align_corners=True)[0]

    h = weights(shape[-2], grad.shape[-2])
    w = weights(shape[-1], grad.shape[-1])
    return (h @ grad.to(dtype) @ w.T).to(grad.dtype)


def _replace_adjoint(stack, pair):
    x, y = pair
    pending = {}

    def remember(dy):
        # CUDA autocast can promote the interpolation output to FP32.
        pending["dx"] = _transpose_bilinear(dy, x.shape).to(x.dtype)

    # x is used only by this interpolation in 2Xplat's FeatureFusionBlock.
    stack.callback(y.register_hook(remember).remove)
    stack.callback(x.register_hook(lambda _: pending.pop("dx")).remove)


@contextmanager
def _deterministic_backward():
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(mode)


def _repeat(out, inputs, seed, repeats=1):
    ref = _grad(out, inputs, seed)
    return [[_delta(a, b) for a, b in zip(ref, _grad(out, inputs, seed))] for _ in range(repeats)]


def check_dpt(resize, output, s3, upstream):
    shapes = [(tuple(x.shape[-2:]), tuple(y.shape[-2:])) for x, y in resize]
    if shapes != [((24, 24), (48, 48)), ((48, 48), (96, 96))]:
        raise ValueError(f"unexpected DPT resizes {shapes}")
    fixed_seeds = _grad(output, [y for _, y in resize] + [s3], upstream)
    result = {}
    for (x, y), dy in zip(resize, fixed_seeds):
        native = _grad(y, [x], dy)[0]
        # Isolate the FP32 CUDA backward before the cast back to the activation dtype.
        promoted = x.detach().float().requires_grad_()
        enlarged = F.interpolate(promoted, size=y.shape[-2:], mode="bilinear", align_corners=True)
        result[f"op_{x.shape[-1]}"] = {
            "input_dtype": str(x.dtype), "output_dtype": str(y.dtype),
            "kernel": type(y.grad_fn).__name__,
            "repeat": _delta(native, _grad(y, [x], dy)[0]),
            "isolated_fp32": _repeat(enlarged, [promoted], dy.float())[0][0],
            "native_vs_transpose": _delta(native, _transpose_bilinear(dy, x.shape).to(x.dtype))}
    for tag, indices in [("native", []), ("fix_48", [1]), ("fix_24", [0]), ("fix_both", [0, 1])]:
        with ExitStack() as stack:
            for idx in indices:
                _replace_adjoint(stack, resize[idx])
            result[tag] = [r[0] for r in _repeat(output, [s3], upstream, 3)]
    return result, fixed_seeds[-1]


def check_attention(inputs, out, seed):
    result = {"kernel": type(out.grad_fn).__name__, "shape": list(out.shape),
              "dtype": str(out.dtype), "native_qkv": _repeat(out, inputs, seed)[0]}
    with _deterministic_backward():
        result["deterministic_qkv"] = _repeat(out, inputs, seed)[0]
    return result


def check_live(ops, loss, feats, params):
    resize, attention = ops
    if len(attention) != 8:
        raise ValueError(f"expected 8 S3 attention calls, captured {len(attention)}")
    dpt, s3 = feats["dpt_out"], feats["s3_patch_tokens"]
    # Freeze dL/dDPT to cut off both the decoder and all rendering losses.
    dpt_grad = _grad(loss, [dpt], None)[0]
    report, s3_grad = check_dpt(resize, dpt, s3, dpt_grad)
    result = {"dpt": report, "sdpa": []}
    seeds = _grad(s3, [out for _, out in attention], s3_grad)
    for (qkv, out), seed in zip(attention, seeds):
        result["sdpa"].append(check_attention(qkv, out, seed))
    weight = params["stage3.1.attn.to_qkv.weight"]
    result["s3_native"] = _repeat(s3, [weight], s3_grad)[0][0]
    with _deterministic_backward():
        result["s3_deterministic"] = _repeat(s3, [weight], s3_grad)[0][0]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True, help="local 2Xplat checkout")
    ap.add_argument("--out", type=Path, required=True, help="new diagnostic JSON")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from src.model.dpt_head import DPTHead
    from src.model.prope_custom import PropeDotProductAttention
    from src.model.transformer import TransformerBlock
    torch.manual_seed(201)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    # Match the 768/p8 Stage 3 and DPT dimensions, using synthetic tokens and cameras.
    views = 10
    blocks = torch.nn.ModuleList([TransformerBlock(1024, False, 64, 4, True) for _ in range(8)]).cuda()
    attn = PropeDotProductAttention(head_dim=64, patches_x=24, patches_y=24, image_width=768,
                                   image_height=768, num_register_tokens=4).cuda()
    head = DPTHead().cuda()
    K = torch.tensor([[700., 0., 384.], [0., 700., 384.], [0., 0., 1.]], device="cuda")
    poses = torch.eye(4, device="cuda").repeat(1, views, 1, 1)
    poses[0, :, 0, 3] = torch.arange(views, device="cuda") * .1
    info = dict(num_input_views=views, attn3=attn, w2c=poses, Ks=K.repeat(1, views, 1, 1))
    x = torch.randn(1, views * 580, 1024, device="cuda", requires_grad=True)
    xs = [torch.randn(views, h*h, c, device="cuda") for h, c in ((96, 256), (48, 512))]
    with capture() as ops, torch.autocast("cuda", torch.bfloat16):
        for i, block in enumerate(blocks):
            x = block(x.view(1 if i % 2 else views, -1, 1024), bool(i % 2), 3, info)
        s3 = x.reshape(views, 580, 1024)[:, 4:]
        output = head([*xs, s3], [768, 768], 8)
    loss = (output * torch.randn_like(output)).sum()
    result = check_live(ops, loss, dict(dpt_out=output, s3_patch_tokens=s3),
                        {"stage3.1.attn.to_qkv.weight": blocks[1].attn.to_qkv.weight})
    result.update(scope="synthetic", torch=torch.__version__, gpu=torch.cuda.get_device_name())
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f"✅ A4 synthetic kernel diagnostics saved to {args.out}")


if __name__ == "__main__":
    main()
