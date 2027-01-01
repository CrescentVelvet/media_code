"""Train-only A8 adapter. Original state_dict and deployed 2Xplat stay unchanged."""

import importlib
from types import SimpleNamespace

import torch

import a8_geometry as geo
import a8_loss as L
import a8_stream as stream
from a8_data import SOURCE_NAMES, legacy_bg, require, hand

base = importlib.import_module("156_register_a6_model")
A5_SHA = "f7798377b23063b59f8b758edc30731080582ca37a8982479b8d8ab176606f48"


def unfold(head, h, w, c=10):
    require(head.shape == (1, c * (h // 8) * (w // 8), 16 * 23), "unexpected decoder")
    return head.float().reshape(c, h // 8, w // 8, 4, 4, 23).permute(0, 1, 3, 2, 4, 5).reshape(c, -1, 23)


def decode(raw, cameras, h, w):
    c = raw.shape[0]
    depth = raw[..., 0].sigmoid() * 500
    uv = geo.coordinates(h, w, depth, 2).reshape(-1, 2) + raw[..., 1:3].tanh()
    poses = cameras.pred_i_c2w[0]
    rays = torch.stack([geo.xyzray(uv[i], cameras.pred_i_fxfycxcy[0, i], poses[i, :3, :3]) for i in range(c)])
    return depth, rays, poses[:, :3, 3][:, None] + depth[..., None] * rays


def combine(terms, p, k):
    return (
        terms["rgb"]
        + p["input"] * terms["input"]
        + p["ed"] * terms["ed"]
        + L.ramp(k, 2000, 3000) * p["ch"] * (terms["pg"] + terms["gp"]) / 2
        + L.ramp(k, 0, 500) * (p["surface"] * terms["surface"] + p["source"] * terms["source"])
        + p["ray"] * terms["ray"]
        + L.ramp(k, 500, 1000) * p["edge"] * terms["edge"]
    )


def predict(net, inp, tgt):
    cams = net._gt_cameras(inp, tgt)
    images, Ks, w2c = net._build_raymap_input(inp, cams.pred_i_fxfycxcy, cams.pred_i_c2w)
    return net.appearance_expert.predict_gaussians(
        images, w2c, Ks, cams.pred_i_fxfycxcy, cams.pred_i_c2w, cams.pred_t_c2w
    )


def make(repo):
    kc = importlib.import_module("11_known_camera_two_expert")._make_class(str(repo))
    parent = base._make_a6_class(base.A5._make_a5_class(kc))

    class A8(parent):
        reference = None
        intervention = None
        collect = None
        diagnostics = False
        parity = False

        def forward(self, inp, tgt):
            if self.parity or self.inference_mode:
                return super().forward(inp, tgt)
            self.extra = inp["a8_regions"][0]
            self.bg = inp["a8_bg"][0]
            with torch.no_grad():
                self.frozen = predict(self.reference[0], inp, tgt)

            def capture(module, args, head):
                if self.intervention is not None:
                    head = self.intervention(head.float())
                self.head = head
                return head

            token = self.gaussian_decoder.register_forward_hook(capture)
            try:
                return super().forward(inp, tgt)
            finally:
                token.remove()
                self.frozen = None

        def _render_and_compute_loss(self, g, cams, gt):
            if self.parity:
                return super()._render_and_compute_loss(g, cams, gt)
            with torch.autocast(device_type=gt.device.type, enabled=False):
                return self.compute(g, cams, gt.float())

        def compute(self, g, cams, gt):
            from easydict import EasyDict

            h, w = gt.shape[-2:]
            p = self.options
            require(
                gt.shape == (1, 15, 3, h, w) and torch.isfinite(gt).all(), "expected single 10+5 RGB window"
            )
            require(
                all(
                    torch.isfinite(getattr(g, k)).all()
                    for k in ("xyz", "feature", "scale", "rotation", "opacity")
                ),
                "nonfinite Gaussian",
            )
            src = SOURCE_NAMES[int(self._a6_source_id.item())]
            dl = src == "dl3dv"
            poses, K = cams.pred_t_c2w.float(), cams.pred_t_fxfycxcy.float()
            rgb, A = base.render_rgb_alpha(g, poses, K, w, h, self)
            z = g.opacity_precompute[0, 0].reshape(-1)
            raw = unfold(self.head, h, w)
            distance, rays, xyz = decode(raw, cams, h, w)
            require(torch.allclose(g.xyz[0], xyz.flatten(0, 1), rtol=2e-5, atol=2e-5), "subcell mismatch")
            require(
                torch.allclose(z, (raw[..., 22].flatten() - 2) * 0.28209479177387814, atol=1e-5),
                "opacity path mismatch",
            )
            bits = self._a6_region_bits[0]
            v = base._as_bvt(self._a5_target_depth["valid"])[0].bool()
            d = base._as_bvt(self._a5_target_depth["depth"])[0].float()
            require(torch.equal(self.bg, legacy_bg(bits, v)), "A8 background isolation failure")
            if dl:
                require(not v.any(), "DL GT forbidden")
                vis = base.dl3dv_soft_weight(A[:, 10:], 0.2)
            else:
                scale = float(self._a6_scale_f.flatten()[0])
                ta, tr = float(self._a6_tau_abs[src]), float(self._a6_tau_rel[src])
                visibility = base.compute_gt_visibility(
                    d[None, 10:],
                    v[None, 10:],
                    d[None, :10],
                    v[None, :10],
                    poses[:, 10:],
                    K[:, 10:],
                    poses[:, :10],
                    K[:, :10],
                    scale,
                    500.0,
                    ta,
                    tr,
                    1.0,
                    0.7,
                    0.2,
                    1.0,
                )
                vis = visibility["weight"]
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            err, bgi = base.apply_random_background_mse(
                rgb[:, :10],
                A[:, :10],
                self.bg[None],
                gt[:, :10],
                0.25,
                777,
                self._a6_step,
                rank,
                self._a6_sample_seed,
            )
            pc = self.loss_computer.perceptual_loss_module
            require(pc is not None, "missing VGG")
            group = base.grouped_rgb_loss(
                base._equal_view_mean(err),
                base.weighted_mse((rgb[:, 10:] - gt[:, 10:]).square().mean(2), vis),
                pc(rgb[0, :10], gt[0, :10]),
                pc(rgb[0, 10:], gt[0, 10:]),
                0.6,
                0.4,
                0.2,
            )
            zero = g.xyz.sum() * 0
            terms = {
                key: zero
                for key in (
                    "input",
                    "source",
                    "ray",
                    "surface",
                    "pg",
                    "gp",
                    "ed",
                    "radial",
                    "direction",
                    "guard",
                )
            }
            terms.update(rgb=group["total"], rgb_c=group["c"], rgb_n=group["n"])
            color = SimpleNamespace(
                xyz=g.xyz.detach(),
                rotation=g.rotation.detach(),
                scale=g.scale.detach(),
                opacity_precompute=g.opacity_precompute.detach(),
                feature=g.feature,
            )
            edge_rgb, _ = base.render_rgb_alpha(color, poses, K, w, h, self)
            require(torch.allclose(rgb, edge_rgb, atol=p["atol"], rtol=0), "color replay")
            weights = torch.cat([torch.ones_like(A[:, :10]), vis], 1)[0].detach()
            edge_parts = []
            self.edge_info = {}
            self.features = g.feature
            views = []
            for j in range(15):
                ext = self.extra[j]
                fine = {
                    "hand": hand(bits[j], ext),
                    "frame": (ext & 16) != 0,
                    "gap": (ext & 32) != 0,
                    "reflect": (ext & 64) != 0,
                }
                edge, info = L.edge(
                    edge_rgb[0, j],
                    gt[0, j],
                    torch.isfinite(gt[0, j]).all(0) & ((self.extra[j] & 8) == 0),
                    weights[j],
                    dl,
                    p["edge_noise"],
                    p["gb"],
                    p["gf"],
                    clear_mask=None if dl or j < 10 else visibility["code"][0, j - 10] == 0,
                    regions=fine if self.diagnostics else None,
                )
                edge_parts.append(edge)
                self.edge_info[j] = info
                if dl:
                    continue
                material = ((bits[j] & 128) != 0) | ((ext & (4 | 64 | 8)) != 0)
                regions = {}
                if src == "hypersim":
                    regions = {"wall": (ext & 1) != 0, "floor": (ext & 2) != 0}
                elif src == "ue":
                    regions = {"person": (bits[j] & 39) != 0}
                opaque = sum(regions.values(), torch.zeros_like(v[j], dtype=torch.int32)) > 0
                t = geo.view(d[j], v[j], K[0, j], poses[0, j], ta * scale, tr, material, opaque, p["eps"])
                t.regions = regions
                t.audit_regions = dict(
                    material=material,
                    excluded=~t.ok,
                    hand=hand(bits[j], ext),
                    thin_frame=(ext & 16) != 0,
                    finger_gap=(ext & 32) != 0,
                    reflection=(ext & 64) != 0,
                    rgb_invalid=(ext & 8) != 0,
                    **regions,
                )
                views.append(t)
            terms["edge"] = (
                0.6 * torch.stack(edge_parts[:10]).mean() + 0.4 * torch.stack(edge_parts[10:]).mean()
            )
            self.log = dict(
                source=src,
                bg=int(bgi["enabled_views"]),
                eligible=int(bgi["eligible_views"]),
                bg_rgb=bgi["background"].flatten().tolist(),
                selection=bgi["enabled"].flatten().tolist(),
                low=float((A < 0.99).float().mean()),
                edge_area=int(sum(info["n"] for view in self.edge_info.values() for info in view.values())),
            )
            self.opacity_paths = {}
            if not dl:
                geo.verify_views(views, 10)
                ref = self.frozen.xyz[0].reshape(10, -1, 3)
                aa = geo.anchors(views, ref, 10)
                self.anchor_tol = torch.stack([t.tau[1::2, 1::2].flatten() for t in views[:10]])
                self.anchor_ok = torch.stack([a.good for a in aa])
                self.log["anchor_n"] = int(self.anchor_ok.sum())
                audit = [] if self.diagnostics else None
                if self.diagnostics:
                    edge_grad = torch.autograd.grad(terms["edge"], edge_rgb, retain_graph=True)[0].detach()
                    for j, t in enumerate(views):
                        t.edge_active = edge_grad[0, j].abs().sum(0) > 0
                inp, source, rv, num = geo.source_terms(
                    views, aa, distance, rays, p["margin"], p["gamma_v"], audit
                )
                self.log["anchors"] = audit
                terms.update(input=inp, source=source, radial=rv[0], direction=rv[1])

                def render(j, is_ref):
                    ed, alpha, metas = base.A4.rasterize_depth_or_z(
                        self.frozen if is_ref else g,
                        poses[:, j : j + 1],
                        K[:, j : j + 1],
                        h,
                        w,
                        self.near_plane,
                        self.far_plane,
                        0,
                        mode="ray",
                        return_meta=True,
                    )
                    return ed[0], alpha[0], metas[0]

                out, logs, paths = stream.replay(
                    views, aa, g.xyz[0], z, ref, render, dict(p, collect=self.collect), self.diagnostics
                )
                terms.update(out)
                self.opacity_ok = paths.pop("eligible").bool().view_as(distance)
                self.opacity_paths = {k: (z * value).sum() for k, value in paths.items()}
                self.log.update(
                    pairs=num, views=logs, conflicts=int((paths["allow"] * paths["full"] < 0).sum())
                )
            terms["coverage"] = terms["surface"] - p["gamma_a"] * terms["guard"]
            terms["ch"] = (terms["pg"] + terms["gp"]) / 2
            self.terms = terms
            loss = combine(terms, p, self._a6_step)
            return rgb, EasyDict(loss=loss, rgb_loss=terms["rgb"].detach())

    return parent, A8
