"""A7 的训练头、EMA 迁移及推理激活。保存时始终使用原始 Linear 布局。"""
import hashlib
import importlib
import importlib.util
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "configs/stage1/exp768_p8_gpp16_e6_2_a7.yaml"
KEY = "gaussian_decoder.1.weight"
ACTIVATION = "sh_2tanh_v1"
A2_DIGESTS = {
    "8ab32b83f1ed50aec31cfea5481de2456e09ba8c2819c7894219f5e372415066",
    "05e1152e313c2ebdabf91d0cf4ee0a8f36ca647ad41fd23c64e9c1314d7954c6",
}
DC = (3, 7, 11)
DIRECTION = (4, 5, 6, 8, 9, 10, 12, 13, 14)
GEO = (0, 1, 2, 15, 16, 17, 18, 19, 20, 21, 22)


def private_module(name):
    spec = importlib.util.spec_from_file_location("_a7_" + name, HERE / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def a2_ema(path):
    digest = sha(path)
    require(digest in A2_DIGESTS, f"非核定 A2-60K 文件 SHA256={digest}")
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(ck["param_update_step"] == ck["fwdbwd_pass_step"] == 60000, "A2 step")
    state = ck["ema"]
    require(len(state) == 229 and state["_image_offset_version"].item() == 1, "A2 layout")
    require(state[KEY].shape == (368, 1024) and "gaussian_decoder.1.bias" not in state, KEY)
    return state, digest


def validate(cfg):
    m, d, t, p = cfg.model, cfg.data, cfg.training, cfg.a7
    g = m.gaussians
    require((m.patch_size, m.gaussians_per_patch, d.resize_h, d.resize_w,
             g.sh_degree, g.opacity_degree, g.scale_bias, g.opacity_bias, m.mvp_weights_path)
            == (8, 16, 768, 768, 1, 0, -6.9, -2., ""), "A7 结构或起点不符")
    require(t.a5_target_coverage_weight == 0 and t.a6_input_distance_weight > 0
            and t.a6_target_depth_weight == t.a6_chamfer_weight == 0, "必须单独标定 A7")
    require((d.a6_context_views, d.a6_novel_views, t.a6_context_weight, t.a6_novel_weight,
             t.perceptual_loss_weight, t.a6_perceptual_weight, t.a6_coverage_weight,
             t.a6_random_bg_prob, t.a6_chamfer_start_step, t.a6_chamfer_ramp_end)
            == (10, 5, .6, .4, .2, .2, 0, .25, 3000, 4000), "A7 loss 配方不符")
    require(p.activation == ACTIVATION and p.protect == 1000 and 0 < p.refine_steps <= 20000
            and p.protect_warmup == 200 and p.transition == 500 and 0 < p.ema_decay < 1
            and list(t.batch_size_per_gpu) == [1] and t.grad_accum_steps == 1,
            "A7 schedule/activation")
    for k, v in p.items():
        if k.endswith("_lr"):
            require(0 < v < 1, k)


@torch.no_grad()
def clear_color(model):
    h = model.gaussian_decoder[1]
    require(isinstance(h, nn.Linear) and h.bias is None and h.weight.shape == (368, 1024), KEY)
    h.weight.view(16, 23, 1024)[:, 3:15].zero_()


class Rows(nn.Module):
    """对三组叶参数分别建 AdamW 状态，拼接后仍然只有一次矩阵乘法。"""
    def __init__(self, linear):
        super().__init__()
        require(linear.bias is None and linear.weight.shape == (368, 1024), KEY)
        w = linear.weight.detach().view(16, 23, 1024)
        for name, ids in (("geo", GEO), ("dc", DC), ("direction", DIRECTION)):
            self.register_parameter(name, nn.Parameter(w[:, ids].contiguous()))
        order = torch.tensor(GEO + DC + DIRECTION, device=w.device).argsort()
        self.register_buffer("order", order, persistent=False)
        self.direction_enabled = False

    def assemble(self, enabled):
        parts = (self.geo, self.dc, self.direction if enabled else torch.zeros_like(self.direction))
        return torch.cat(parts, 1).index_select(1, self.order).reshape(368, 1024)

    @property
    def weight(self):
        return self.assemble(self.direction_enabled)

    def forward(self, tokens):
        return F.linear(tokens, self.weight)


def split_head(model):
    model.gaussian_decoder[1] = Rows(model.gaussian_decoder[1])
    return model.gaussian_decoder[1]


@torch.no_grad()
def packed(model):
    sd = model.state_dict()
    head = model.gaussian_decoder[1]
    if isinstance(head, Rows):
        for name in ("geo", "dc", "direction"):
            del sd["gaussian_decoder.1." + name]
        # 检查与保存底层真值，不能用 SH0 掩码隐藏漂移。
        sd[KEY] = head.assemble(True)
    return sd


def _activate(_module, _inputs, raw):
    # 元素级变换与后续的空间/RGB 重排可交换。先升 FP32，避免在 bf16 上限幅。
    x = raw.float().unflatten(-1, (16, 23))
    return torch.cat((x[..., :3], 2 * x[..., 3:15].tanh(), x[..., 15:]), -1).flatten(-2)


def activate(model):
    decoder = model.gaussian_decoder
    require(not hasattr(decoder, "_a7_activation"), "重复安装 2*tanh")
    decoder.register_forward_hook(_activate)
    decoder._a7_activation = ACTIVATION


# 只给本模块私有的 156 实例注入策略。历史注册器和共享源码均不改。
base = private_module("156_register_a6_model")
_original_geometry = base.compute_a6_geometry


@torch.no_grad()
def coverage_stats(ac, an, opaque, novel, vc, vn, code, *_):
    # 保留 156 日志接口，仅统计面积。没有任何 hinge/alpha 目标进入计算图。
    mc, mn = opaque & vc, vn
    zero = ac.new_zeros(())
    nc, nn_ = int(mc.sum()), int(mn.sum())
    return dict(total=zero, c=zero, n=zero, c_valid=bool(nc), n_valid=bool(nn_),
                c_pixels=nc, n_pixels=nn_, n_enhanced_pixels=0, n_standard_pixels=nn_,
                c_needed_pixels=0, n_needed_pixels=0, n_enhanced_needed_pixels=0,
                c_low_frac=float((ac[mc] < .9).float().mean()) if nc else None,
                n_low_frac=float((an[mn] < .9).float().mean()) if nn_ else None)


def geometry(model, g, cameras, inputs, targets, c, n, step, weights):
    # 保护期照常记录两个方向的误差，但不接入图，也不提前开始 ramp。
    diagnostic_step = int(weights["chamfer_ramp_end"]) if model.protected else step
    with torch.set_grad_enabled(torch.is_grad_enabled() and not model.protected):
        result = _original_geometry(model, g, cameras, inputs, targets, c, n, diagnostic_step, weights)
    if model.protected:
        result["stats"].update(step=step, chamfer_ramp=0.)
        result["weighted"] = {k: v.new_zeros(()) for k, v in result["weighted"].items()}
    return result


base.coverage_loss = coverage_stats
base.compute_a6_geometry = geometry


def classes(repo):
    kc = importlib.import_module("11_known_camera_two_expert")._make_class(str(repo))
    original = importlib.import_module("12d_register_depth_supervision_model")._make_depth_class(kc)
    parent = base._make_a6_class(base.A5._make_a5_class(kc))

    class A7TwoExpert(parent):
        protected = True

        def __init__(self, cfg):
            validate(cfg)
            super().__init__(cfg)
            self._a6_parity = self._a6_calibrate = False

        def forward(self, inp, tgt):
            require("source_id" in inp and "sample_seed" in inp, "缺来源或随机种子")
            if int(inp["source_id"].item()) == base.DL3DV_ID:
                for data in (inp, tgt):
                    require("depth_valid" not in data or not data["depth_valid"].any(), "DL 出现 GT")
                inp = {k: v for k, v in inp.items() if k not in ("depth", "depth_valid")}
                tgt = {k: v for k, v in tgt.items() if k not in ("depth", "depth_valid")}
            return super().forward(inp, tgt)

        def _render_and_compute_loss(self, g, cameras, images):
            self._a6_parity = not self.training
            from unittest.mock import patch
            from a7_audit import background
            original_bg = base.apply_random_background_mse
            extra = {}

            def logged(rgb, alpha, mask, gt, *args, **kwargs):
                err, info = original_bg(rgb, alpha, mask, gt, *args, **kwargs)
                with torch.no_grad():
                    extra.update(background(info,mask,err,rgb,gt))
                return err, info

            with patch.object(base, "apply_random_background_mse", logged):
                out, metrics = super()._render_and_compute_loss(g, cameras, images)
            self._a6_last_stats["bg"].update(extra)
            stats = self._a6_last_stats
            stats["coverage"]["c_grad_active"] = stats["coverage"]["n_grad_active"] = False
            with torch.no_grad():
                valid = base._as_bvt(self._a5_target_depth.get("valid"))
                stats["n_ed_supported"] = 0
                if valid is not None:
                    z = base._as_bvt(self._a5_target_depth["depth"])[:, 10:]
                    support = valid[:, 10:].bool() & torch.isfinite(z) & (z > 0) & (z < .95*self.max_dist)
                    stats["n_ed_supported"] = int((
                        support & (self._a6_alpha_n > self._a6_weights["depth_alpha_min"])).sum())
                stats.update(opacity_mean=float(g.opacity_precompute[:, 0].sigmoid().mean()),
                             dc_saturated=float((g.feature[..., 0, :].abs() >= 1.98).float().mean()),
                             sh1_saturated=float((g.feature[..., 1:, :].abs() >= 1.98).float().mean()),
                             rgb_over=float((out > 1).float().mean()), rgb_under=float((out < 0).float().mean()),
                             alpha_lt_090=float((self._a6_alpha_n < .9).float().mean()),
                             alpha_lt_099=float((self._a6_alpha_n < .99).float().mean()))
            return out, metrics

    return original, A7TwoExpert
