"""Independent native index, pixel weight and ED regression for the fourth review."""

import importlib
import unittest
from types import SimpleNamespace as N

import torch

import a8_geometry as G
import a8_model as M
import a8_stream as S
import a8_resources as R

T = importlib.import_module("177_check_a8")


class Chains(unittest.TestCase):
    def test_joint_render_count(self):
        """A8.compute on synthetic decoder data. Use the actual two renderer backwards."""
        import src
        from pathlib import Path

        torch.manual_seed(777)
        torch.backends.cuda.matmul.allow_tf32 = False
        A8 = M.make(Path(next(iter(src.__path__))).parent)[1]
        pose = torch.eye(4, device="cuda").repeat(1, 15, 1, 1)
        pose[0, :, 0, 3] = torch.arange(15, device="cuda") * 0.01
        k = pose.new_tensor([60, 60, 8, 8]).repeat(1, 15, 1)
        cams = N(pred_i_c2w=pose[:, :10], pred_i_fxfycxcy=k[:, :10], pred_t_c2w=pose, pred_t_fxfycxcy=k)
        head = pose.new_full((1, 40, 368), 0.1)
        head[..., ::23] = -5.0
        head.requires_grad_()
        raw = M.unfold(head, 16, 16)
        _, _, x = M.decode(raw, cams, 16, 16)
        rows = raw.reshape(1, -1, 23)
        op = rows[..., 22:] - 2
        f = N(
            xyz=x.reshape(1, -1, 3),
            rotation=rows[..., 18:22],
            scale=rows[..., 15:18] - 6.9,
            opacity=op[..., None],
            feature=rows[..., 3:15].reshape(1, -1, 3, 4).transpose(2, 3).contiguous(),
            opacity_precompute=(op[:, None] * 0.28209479177387814).expand(-1, 15, -1, -1),
        )
        gt = torch.rand(1, 15, 3, 16, 16, device="cuda")
        rays = G.xyzray(G.coordinates(16, 16, k), k[0, 0], pose[0, 0, :3, :3])
        depth = (3.0 / rays[..., 2]).expand(1, 15, 1, 16, 16)
        bits = torch.zeros(1, 15, 16, 16, dtype=torch.uint8, device="cuda")
        net = N(
            head=head,
            frozen=N(**{k: v.detach() for k, v in vars(f).items()}),
            options=dict(
                T.options(),
                margin=0.05,
                gamma_v=0.1,
                edge_noise=0.001,
                gb=0.2,
                gf=0.01,
                input=100.0,
                ray=1.0,
                source=1.0,
                edge=0.1,
                surface=1.0,
                tile_entries=180000,
            ),
            sh_degree=1,
            near_plane=0.01,
            far_plane=1e6,
            collect={},
            diagnostics=True,
            _a6_tau_abs={"hypersim": 0.01},
            _a6_tau_rel={"hypersim": 0.005},
            _a6_step=3000,
            _a6_source_id=torch.tensor([0]),
            _a6_sample_seed=torch.tensor([10]),
            _a6_scale_f=pose.new_ones(1),
            _a6_region_bits=bits,
            extra=bits[0] + 1,
            bg=bits[0, :10].bool(),
            _a5_target_depth=dict(valid=depth.bool(), depth=depth),
            loss_computer=N(perceptual_loss_module=lambda x, y: (x - y).abs().mean()),
        )
        with R.trace_bins(dict(intersections=1000000, chain=100000)) as bins:
            _, result = A8.compute(net, f, cams, gt)
            self.assertEqual(len(net.collect), 30)
            self.assertEqual(bins["calls"], 60)
            grad = torch.autograd.grad(result.loss, head)[0]
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
            self.assertEqual(bins["calls"], 90)
            print("joint", bins, float(grad.norm()))

    def check_chain(self, seed, scale, rotate, h, n):
        import a8_parity as P

        opts = T.options()
        row, m, ed, A = P.cutoff_case(opts, seed, scale, rotate, h, n)
        print("chain", row)
        self.assertEqual(row["trans"], 0.0)
        if h == 128:
            self.assertEqual(row["boundary"], [0.0] * 4)
        broken = m["raw"].clone()
        broken.flatten()[3894] += 0.001
        with self.assertRaises(ValueError):
            S.check_replay(dict(m, raw=broken), ed[0], A[0], opts)

    def test_low(self):
        self.check_chain(15, -4.5, False, 64, 2048)

    def test_cutoff(self):
        self.check_chain(341, -1.2, True, 128, 3500)

    def test_rotated(self):
        for seed, scale in [(1, -4.5), (2, -1.2), (4, -2.0)]:
            with self.subTest(seed=seed):
                self.check_chain(seed, scale, True, 64, 2048)


if __name__ == "__main__":
    unittest.main(verbosity=2)
