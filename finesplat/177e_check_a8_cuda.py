#!/usr/bin/env python3
"""Native CUDA regressions. Requires the real gsplat backend and upstream import path."""

import unittest
import importlib
from types import SimpleNamespace as N
import torch
import a8_geometry as G
import a8_model as M
import a8_stream as S
import a8_parity as P
import a8_resources as R

T = importlib.import_module("177_check_a8")


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import gsplat

        torch.backends.cuda.matmul.allow_tf32 = False
        print(torch.cuda.get_device_name(), torch.__version__, gsplat.__version__)

    def test_planes(self):
        for h, f in ((64, 60.0), (768, 700.0), (768, 500.0)):
            with self.subTest(h=h, f=f):
                k = torch.tensor([f, f, h / 2.0, h / 2.0], device="cuda")
                v = G.xyzray(G.coordinates(h, h, k), k, torch.eye(3, device="cuda"))
                d = 2 / v[..., 2]
                ok = torch.ones_like(d, dtype=torch.bool)
                t = G.view(d, ok, k, torch.eye(4, device="cuda"), 0.01, 0.005, ~ok, ok)
                self.assertEqual(int(t.plane.sum()), (h - 4) ** 2)
                self.assertTrue(torch.allclose(t.n[..., 2].abs(), torch.ones_like(d), atol=1e-6, rtol=0))
                if h == 768 and f == 700:
                    # Chunk 4, local index 3397 in the failing FP32 batch.
                    points = t.x[130:135, 323:328].double().reshape(25, 3)
                    centered = points - points.mean(0)
                    eig = torch.linalg.eigvalsh(centered.T @ centered)
                    self.assertLess(float(eig[0].abs()), 2e-13)
                    torch.testing.assert_close(
                        eig[1:], eig.new_tensor([4.08162565e-4, 4.08166061e-4]), rtol=1e-5, atol=0.0
                    )
                print("plane", h, f, int(t.plane.sum()))

    def test_oracle(self):
        with R.trace_bins(dict(intersections=1000000, chain=100000)):
            report = P.oracle("cuda", T.options(), 1e-5)
        print(report)
        self.assertEqual(report["backend"], "gsplat")

    def test_physical(self):
        self.physical_case(16, 60, 0.001)

    def test_physical_large_focal(self):
        self.physical_case(64, 700, 0.1)

    def physical_case(self, h, focal, step):
        # Only the decoder is synthetic. W.physical re-renders 15 RGB and 5 ED cameras per row.
        from unittest.mock import patch

        W = importlib.import_module("176_train_a8")
        pose = torch.eye(4, device="cuda").repeat(1, 15, 1, 1)
        pose[0, :, 0, 3] = torch.arange(15, device="cuda") * step
        k = pose.new_tensor([focal, focal, h / 2, h / 2]).repeat(1, 15, 1)
        cams = N(pred_i_c2w=pose[:, :10], pred_i_fxfycxcy=k[:, :10], pred_t_c2w=pose, pred_t_fxfycxcy=k)
        net = N(
            gaussian_decoder=torch.nn.Identity(),
            _gt_cameras=lambda *_: cams,
            sh_degree=1,
            near_plane=0.01,
            far_plane=1e6,
            _a6_tau_abs={"ue": 0.01},
            _a6_tau_rel={"ue": 0.005},
        )

        def field(*_):
            head = pose.new_zeros(1, 10 * (h // 8) ** 2, 368)
            head[..., ::23] = -5.0
            raw = M.unfold(net.gaussian_decoder(head), h, h)
            with torch.autocast("cuda", enabled=False):
                _, _, x = M.decode(raw, cams, h, h)
            n = 10 * (h // 2) ** 2
            op = x.new_full((1, n, 1, 1), -2.0)
            return N(
                xyz=x.reshape(1, n, 3),
                rotation=x.new_tensor([1.0, 0, 0, 0]).repeat(1, n, 1),
                scale=x.new_full((1, n, 3), -5.0),
                opacity=op,
                feature=x.new_full((1, n, 4, 3), 0.15),
                opacity_precompute=(op * 0.28209479177).reshape(1, 1, n, 1).expand(1, 15, n, 1),
            )

        d = pose.new_full((1, 15, 1, h, h), 3.0)
        tgt = dict(depth=d, depth_valid=d.bool(), image=d.expand(1, 15, 3, h, h) / 5)
        inp = dict(depth=d[:, :10], depth_valid=d[:, :10].bool(), depth_scale_f=d.new_ones(1))
        w = dict(source="ue")
        with (
            patch.object(M, "predict", field),
            R.trace_bins(dict(intersections=1000000, chain=100000)) as bins,
        ):
            rows = list(W.physical(net, (inp, tgt), w))
        self.assertEqual(len(rows), 19)
        self.assertEqual(bins["calls"], 19 * 20)
        orig = rows[0]["effect"]["hashes"]
        for r in rows:
            W.E.check_change(r, orig, dict(endpoint_atol=1e-5))
        self.assertNotEqual(rows[1]["mse"], rows[0]["mse"])
        print("physical", bins, max(r["effect"]["error"] for r in rows))

    def test_disposable_snapshot(self):
        from pathlib import Path
        from unittest.mock import patch
        from omegaconf import OmegaConf
        import src
        import a8_data as D
        import a8_state as state
        from src.model.loss import PerceptualLoss

        W = importlib.import_module("176_train_a8")
        cfg = OmegaConf.load(D.CONFIG)
        repo = Path(next(iter(src.__path__))).parent
        _, A8 = M.make(repo)
        # Match the real parameter layout, without loading any weights or running a student forward.
        with patch.object(PerceptualLoss, "_load_weights", lambda self: None):
            net = A8(cfg).cuda()
        net.loss_computer.requires_grad_(False)
        run = W.state(net, cfg, {}, True)
        R.synthetic_moments(run)
        proof = state.fingerprint(run.state())
        torch.cuda.reset_peak_memory_stats()
        snapshot = R.snapshot_probe(run)
        self.assertEqual(state.fingerprint(run.state()), proof)
        self.assertEqual(snapshot["bytes"], 3833127560)
        self.assertEqual(snapshot["commit"], 101)
        print("isolated snapshot", snapshot, R.stamp())

    def test_replay(self):
        torch.manual_seed(341)
        w = h = 64
        n = 2048
        x = torch.randn(1, n, 3, device="cuda")
        x[..., 2] = x[..., 2].abs() + 1.3
        k = x.new_tensor([60.0, 60.0, 32.0, 32.0])
        q = x.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(1, n, 4).contiguous()
        pose = torch.eye(4, device="cuda")[None]
        z = torch.rand(1, n, 1, 1, device="cuda") * 4 - 2
        f = N(xyz=x, rotation=q, scale=torch.full_like(x, -4.5), opacity=z / 0.28209479177)
        for scale in [-4.5, -1.2]:
            f.scale[..., 0] = scale
            with R.trace_bins(dict(intersections=1000000, chain=100000)) as bins:
                ed, A, m = M.base.A4.rasterize_depth_or_z(
                    f, pose, k[None], h, w, 0.01, 1e6, 0, mode="ray", return_meta=True
                )
                meta = m[0]
                rays = G.xyzray(G.coordinates(h, w, k), k, pose[0, :3, :3])
                d = 3.0 / rays[..., 2]
                ok = torch.ones_like(d, dtype=torch.bool)
                t = G.view(d, ok, k, pose[0], 0.01, 0.005, ~ok, ok)
                G.verify_views([t, t], 2)
                a = N(x=x[0], uv=meta["means2d"][0], good=x[0, :, 2] > 0)
                ass = S.layer(t, [t], [a], x)
                opts = T.options()
                S.certify_extent(t, ass, meta, opts)
                m, bad = S.reduce_view(t, ass, x[0], meta, opts)
                diff = (m["raw"] - ed[0]).abs()
                mask = diff > opts["atol"] * (ed[0].abs() + 1)
                print(
                    scale,
                    bins,
                    "ED outside nominal tolerance before ULP accounting",
                    int(mask.sum()),
                    "A>0.05",
                    int((mask & (A[0] > 0.05)).sum()),
                    "max err",
                    float(diff.max()),
                    "max A",
                    float((m["A"] - A[0]).abs().max()),
                )
                legacy = m["numerator"] / m["A"].clamp_min(1e-6)
                print(
                    "legacy ED differences",
                    int(((legacy - ed[0]).abs() > opts["atol"] * (1 + ed[0].abs())).sum()),
                )
                self.assertFalse((mask & (A[0] > 0.05)).any())
                S.check_replay(m, ed[0], A[0], opts)
                for key in ("raw", "A", "numerator", "trans_alpha"):
                    broken = dict(m)
                    broken[key] = m[key].clone()
                    broken[key].flatten()[3753] += 0.001
                    with self.assertRaises(ValueError):
                        S.check_replay(broken, ed[0], A[0], opts)
                damaged = ed[0].clone()
                damaged.flatten()[3753] += 0.001
                with self.assertRaises(ValueError):
                    S.check_replay(m, damaged, A[0], opts)


if __name__ == "__main__":
    unittest.main()
