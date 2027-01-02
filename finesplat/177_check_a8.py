#!/usr/bin/env python3
"""CPU 反例。通过只说明被测路径，不签发训练许可。"""

import unittest

import torch
import torch.nn.functional as F
from torch.autograd import grad

import a8_loss as L


class Risk(unittest.TestCase):
    def test_T37_both_directions(self):
        u = (torch.linspace(0, 767, 24).round() + 0.5 - 384) / 700
        y, x = torch.meshgrid(u, u, indexing="ij")
        v = torch.nn.functional.normalize(torch.stack([x, y, torch.ones_like(x)], -1), dim=-1)
        d = 3 / (v[..., 2] - 1.5 * v[..., 0])
        ok = torch.ones_like(d, dtype=torch.bool)
        graph = L.grid_graph(ok, ok, 24)
        self.assertEqual(int(graph.sum()), 576)
        old = L.grid_graph(ok, ~ok, 24, labels=ok.long())
        for dx in [-0.20, -0.18, 0.18, 0.20]:
            bad = 0
            for i in range(24):
                z = d.clone()
                z[i, 11] += dx
                z.requires_grad_()
                for g in (old, graph):
                    f, b = L.chamfer(z, d, v, ok, ok, g)
                    gf, gb = [grad(t, z, retain_graph=True)[0][i, 11] for t in (f, b)]
                    if g is old:
                        bad += int(dx * (151.98 * (gf + gb) / 2 + 232.13 * dx / 250 / 768**2) < 0)
                    else:
                        self.assertGreater(float(dx * gf), 0)
                        self.assertGreater(float(dx * gb), 0)
            if dx > 0:
                self.assertEqual(bad, 24)

    def test_T39_both_leaks(self):
        # Foreground thinning and background-only growth are different failures.
        a = torch.tensor([0.95, 0.98], requires_grad=True)
        w = L.weights(a)
        P = L.protect(w.sum(), w[0], 0.9998, 0.99, 0.005, 0.005)
        self.assertAlmostEqual(P.item(), 0.035, 6)
        torch.testing.assert_close(grad(P, a)[0], a.new_tensor([-1.0, 0.0]))
        self.assertEqual(L.protect(w.sum(), w[0], 0.955, 0.95, 0.005, 0.005), 0)
        self.assertTrue(L.leak_alarm(0.955, 0.999, 0.95, 0.95, 0.005, 0.049, 0.001))
        self.assertFalse(L.leak_alarm(0.955, 0.999, 0.95, 0.995, 0.005, 0.004, 0.001))

    def test_grid_concentration(self):
        self.assertAlmostEqual(L.grid_ratio(768**2, 576, 232.13, 151.98), 670.4326024, 6)


from types import SimpleNamespace

import a8_data as D
import a8_geometry as G
import a8_stream as S


def scene(size=16, slope=0.0, n=3):
    k = torch.tensor([60.0, 60.0, size / 2, size / 2])
    views = []
    for i in range(n):
        pose = torch.eye(4)
        pose[0, 3] = i * 0.01
        uv = G.coordinates(size, size, k)
        ray = G.xyzray(uv, k, pose[:3, :3])
        d = (3 + slope * pose[0, 3]) / (ray[..., 2] - slope * ray[..., 0])
        ok = torch.ones_like(d, dtype=torch.bool)
        t = G.view(d, ok, k, pose, 0.01, 0.005, ~ok, ok)
        t.regions = {"wall": ok}
        views.append(t)
    G.verify_views(views, n - 1)
    return views


def centers(views):
    points = []
    for t in views[:-1]:
        uv = G.coordinates(*t.d.shape, t.d, 2).reshape(-1, 2)
        ray = G.xyzray(uv, t.k, t.R)
        points.append(t.o + ray * (3 / ray[:, 2:]))
    return torch.stack(points)


def synthetic(views, base, x, z):
    def render(j, is_ref):
        t = views[j]
        loc = base.flatten(0, 1) if is_ref else x
        u, d = G.project(loc, t.R, t.o, t.k)
        a = torch.full_like(z, 0.88) if is_ref else z.sigmoid()
        order = d.argsort(stable=True)
        meta = dict(
            means2d=u,
            opacities=a,
            flatten_ids=order,
            isect_offsets=torch.tensor([0]),
            conics=u.new_tensor([2.0, 0.0, 2.0]).repeat(len(z), 1),
            radii=torch.full_like(z, 3.0),
        )
        r = (u[order] - t.uv[:, :, None]).square().sum(-1)
        alpha = (-r).exp() * a[order]
        w = L.weights(alpha.masked_fill(alpha < 1 / 255, 0))
        return (w @ (loc[order] - t.o).norm(dim=-1)) / w.sum(-1).clamp_min(1e-6), w.sum(-1), meta

    return render


def options():
    return dict(
        tile_entries=32768,
        eps=0.15,
        large_px=12.0,
        floor=0.1,
        atol=2e-6,
        leak_tol=0.001,
        da=0.005,
        dm=0.005,
        gamma_a=1.0,
        noise=1e-9,
        ed=232.13,
        ch=151.98,
        grid_shift=1,
        q25={k: dict(wall=0.4, floor=0.4, person=0.4) for k in ("C", "N")},
    )


class Geometry(unittest.TestCase):
    def test_T1_T6_T16_T29_T38_stream(self):
        views = scene()
        ref = centers(views)
        aa = G.anchors(views, ref, 2)
        x = ref.flatten(0, 1).clone().requires_grad_()
        z = torch.full((len(x),), 1.0, requires_grad=True)
        render = synthetic(views, ref, x, z)
        opts = options()
        before = S.replay(views, aa, x, z, ref, render, opts, True)
        terms, logs, paths = before
        self.assertGreater(logs[0]["mg"], 0)
        self.assertGreater(terms["surface"], 0)
        self.assertGreater(grad(terms["surface"], z, retain_graph=True)[0].abs().sum(), 0)
        self.assertEqual(grad(terms["ray"], z, allow_unused=True, retain_graph=True)[0], None)
        self.assertTrue(torch.isfinite(grad(sum(terms.values()), x)[0]).all())
        opts["tile_entries"] = 2048
        other, _, p = S.replay(views, aa, x, z, ref, render, opts, True)
        for k in terms:
            torch.testing.assert_close(other[k], terms[k])
        for k in paths:
            torch.testing.assert_close(p[k], paths[k], atol=1e-7, rtol=1e-5)

    def test_T7_T8_T10_T17_T24_T32(self):
        v = scene(slope=1.0)
        ref = centers(v)
        aa = G.anchors(v, ref, 2)
        u = torch.tensor([0.5, 0.1], requires_grad=True)
        rays = torch.stack([G.xyzray(a.centers + u, t.k, t.R) for a, t in zip(aa, v)])
        d = torch.stack([a.d for a in aa]).requires_grad_()
        inp, source, rv, n = G.source_terms(v, aa, d, rays, 0.1, 1.0)
        self.assertGreater(n, 0)
        self.assertGreater(grad(inp, d)[0].abs().sum(), 0)
        du = grad(rv[0], u, retain_graph=True)[0]
        self.assertEqual(du.abs().sum(), 0)
        self.assertGreater(grad(rv[1], u)[0].abs().sum(), 0)
        for z in (0.005, 0.0, -0.01):
            x = torch.tensor([[0.1, 0.0, z]], requires_grad=True)
            loss = L.position(
                x,
                torch.tensor([[0.1, 0.0]]),
                torch.eye(3),
                torch.zeros(3),
                torch.tensor([1.0, 1.0, 0.0, 0.0]),
                torch.ones(1),
            )
            self.assertLess(float(grad(loss, x)[0][0, 2]), 0)

    def test_T18_fixed_support(self):
        ok = torch.ones(3, 3, dtype=torch.bool)
        v = torch.ones(3, 3, 3)
        d = torch.ones(3, 3)
        pred = (d * 1.1).requires_grad_()
        old = torch.zeros(2)
        for n in range(9, -1, -1):
            hit = (torch.arange(9) < n).view(3, 3)
            vals = torch.stack(L.chamfer(pred, d, v, ok, hit, L.grid_graph(ok, ok)))
            self.assertTrue((vals >= old).all())
            old = vals
        torch.testing.assert_close(old, torch.full((2,), 0.1995))
        self.assertEqual(grad(old.sum(), pred)[0].abs().sum(), 0)
        self.assertIsNone(L.chamfer(pred, d, v, hit, hit, L.grid_graph(ok, ok)))

    def test_T2_T3_T21_T30(self):
        a = torch.tensor([0.25, 0.9], requires_grad=True)
        b = torch.tensor([0.352, 1.0])
        ti = SimpleNamespace(
            shape=(1, 1, 2),
            loc=(torch.tensor([0, 0]), torch.tensor([0, 0]), torch.arange(2)),
            a=a,
            weight=L.weights(a),
        )
        expected = grad((ti.weight * b).sum(), a)[0]
        torch.testing.assert_close(S.sensitive(ti, b), expected)
        self.assertLess(expected[0], 0)
        self.assertEqual(
            L.veto(torch.tensor([-0.033, 0.2, 0.0]), torch.tensor([0.051375, 0.3, 0.1]), 1e-7).tolist(),
            [False, True, False],
        )
        torch.testing.assert_close(
            L.kernel(torch.tensor([0.0, 0.5, 0.8, 1.0, 2.0])), torch.tensor([1.0, 1.0, 0.352, 0.0, 0.0])
        )

    def test_T4_T5_T22_T33(self):
        for a, b, expected in [(0.991, 0.987, 0.003), (0.999, 0.95, 0.044), (0.9, 0.9, 0.0)]:
            self.assertAlmostEqual(
                float(L.protect(torch.tensor(b), torch.tensor(b), a, a, 0.005, 0.005)), expected, 6
            )
        d = torch.ones(3, requires_grad=True)
        hit = torch.tensor([0.051, 0.05, 0.049]) > 0.05
        loss = L.depth_loss(d, d.detach(), torch.ones_like(hit), hit)
        self.assertAlmostEqual(loss.item(), 0.9995 * 2 / 3, 6)
        self.assertEqual(grad(loss, d)[0].abs().sum(), 0)

    def test_T38_mixed_support(self):
        # Frozen synthetic support injection, not a threshold for real GT.
        x, y = torch.meshgrid(torch.arange(-10.0, 11, 2), torch.arange(-10.0, 11, 2), indexing="xy")
        px, py = torch.meshgrid(torch.arange(-3.5, 4.0), torch.arange(-3.5, 4.0), indexing="xy")
        r = ((px.flatten()[:, None] - x.flatten()) ** 2 + (py.flatten()[:, None] - y.flatten()) ** 2).sqrt()
        for k, expected in [(1.5, -4.79054), (3.0, -9.51162)]:
            v = F.normalize(
                torch.stack([px.flatten() / 700, py.flatten() / 700, torch.ones(64)], 1).double(), dim=-1
            )
            D = 3 / (v[:, 2] - k * v[:, 0])
            z = 3 / (1 - k * x.double().flatten() / 700)
            X = torch.stack([z * x.flatten() / 700, z * y.flatten() / 700, z], 1)
            n = F.normalize(z.new_tensor([-k, 0, 1]), dim=0)
            order = z.argsort(stable=True)
            a = 0.8 * (-(r[:, order].double() ** 2) / 8).exp()
            w = L.weights(a * (a >= 1 / 255))
            for bound in (4, 10):
                ok = r[:, order] <= bound
                shift = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
                pt = X[order] + n * shift
                corr = L.plane_distance(
                    pt, D[:, None, None] * v[:, None], n, v[:, None], ok, pt.norm(dim=-1), D[:, None]
                )
                err = (w * corr).sum(1) / w.sum(1) - D
                self.assertAlmostEqual(err.mean().item() * 1000, expected if bound == 4 else 0.0, 4)
                g = grad(err.square().mean(), shift)[0]
                if bound == 4:
                    self.assertLess(g, 0)
                else:
                    self.assertAlmostEqual(float(g), 0.0, 10)


import importlib
import sys
import tempfile
from pathlib import Path


class Loader(unittest.TestCase):
    def test_plan(self):
        cats = ["cake", "cellphone", "razor", "keyboard", "stuffed_toy"] + [f"{i}" for i in range(41)]
        pools = {s: [s + "/" + str(i) for i in range(c)] for s, c in D.COUNTS.items()}
        paths = {s: [] for s in cats}
        for i in range(D.COUNTS["wildrgbd"]):
            s = cats[i % 46]
            paths[s].append(f"wild/{s}/{i}/scene.json")
        pools["wildrgbd"] = sum(paths.values(), [])
        ordered = sum(pools.values(), [])
        m = dict(
            experiment="E6-2-A8",
            target_weights=D.RECIPE,
            source_scene_lists=pools,
            wildrgbd_categories=paths,
            validations=dict(wildrgbd_original=list(range(30)), wildrgbd_expanded=list(range(30, 460))),
            windows32=[],
            order_sha=D.digest(ordered),
        )
        sampler = D.Sampler(m, ordered)
        self.assertTrue(D.audit_plan(sampler))
        self.assertEqual(len(D.fixed_windows(sampler)), 32)
        self.assertEqual(len(sampler.probes()), 46)
        for i in range(8):
            self.assertEqual(
                list(D.Sampler(m, ordered, i, 20, 25)), list(D.Sampler(m, ordered, i, 0, 25))[20:]
            )
        with self.assertRaises(ValueError):
            D.Sampler(m, ordered[::-1])
        paths.pop("cake")
        with self.assertRaises(ValueError):
            D.Sampler(m, ordered)

    def test_T20_T43_patched_dataloader(self):
        import h5py
        import numpy as np
        from omegaconf import OmegaConf
        from PIL import Image

        test = importlib.import_module("159_check_a6")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = test._fresh_repo(root)
            r = test._run_patch(repo)
            self.assertEqual(r.returncode, 0, r.stderr)
            for mod in list(sys.modules):
                if mod == "src" or mod.startswith("src."):
                    del sys.modules[mod]
            sys.path.insert(0, str(repo))
            self.addCleanup(sys.path.remove, str(repo))
            from src.commands.train import build_input_target_dicts
            from src.datasets.dynamic_dataset import DynamicInputDataset

            # Inspect the real upstream layout on CPU. VGG is not part of this layout test.
            layout = OmegaConf.load(D.CONFIG)
            layout.training.perceptual_loss_weight = 0.0
            old_cls, new_cls = M.make(repo)
            old_net = old_cls(layout)
            keys = {k: tuple(v.shape) for k, v in old_net.state_dict().items()}
            del old_net
            net = new_cls(layout)
            self.assertEqual(keys, {k: tuple(v.shape) for k, v in net.state_dict().items()})
            self.assertEqual(keys["gaussian_decoder.1.weight"], (368, 1024))
            u = torch.randn(1, 40, 368)
            raw = M.unfold(u, 16, 16)
            K = torch.tensor([60.0, 60.0, 8.0, 8.0]).expand(1, 10, 4)
            poses = torch.eye(4).expand(1, 10, 4, 4)
            cam = SimpleNamespace(pred_i_fxfycxcy=K, pred_i_c2w=poses)
            _, rays, _ = M.decode(raw, cam, 16, 16)
            _, old_rays = net.appearance_expert._compute_offset_rays(
                K, poses, 16, 16, raw[..., 1:3].reshape(1, -1, 2)
            )
            torch.testing.assert_close(old_rays.reshape_as(rays), rays, atol=1.0e-6, rtol=0.0)
            del net
            fx = test._make_loader_fixture(root)
            old = Path(fx["paths"]["hypersim"][0])
            p = old.with_name("ai_001_001__cam_00.json")
            obj = D.read(old)
            obj["scene_name"] = "ai_001_001_cam_00"
            images = root / "ai_001_001/images"
            preview = images / "scene_cam_00_final_preview"
            raw = images / "scene_cam_00_geometry_hdf5"
            raw.mkdir(parents=True)
            preview.mkdir()
            for i, fr in enumerate(obj["frames"]):
                key = f"frame.{i:04d}"
                src = old.parent / fr["file_path"]
                dst = preview / (key + ".tonemap.jpg")
                with Image.open(src) as im:
                    im.save(dst)
                fr["file_path"] = str(dst)
                del fr["opaque_regions"]
                seg = np.ones((64, 64), dtype=np.int16)
                seg[32:] = 2
                for ext, array in [
                    ("semantic", seg),
                    ("depth_meters", np.load(old.parent / fr["depth_path"])),
                ]:
                    with h5py.File(raw / (key + "." + ext + ".hdf5"), "w") as f:
                        f.create_dataset("dataset", data=array)
            D.write(p, obj)
            cfg = OmegaConf.load(D.CONFIG)
            for name, key in [("a6_manifest", "manifest"), ("data_path", "train_list")]:
                path = Path(fx[key])
                path.write_text(path.read_text().replace(str(old), str(p)))
                cfg.data[name] = str(path)
            ds = D.Dataset.__new__(D.Dataset)
            ds.ds = DynamicInputDataset(cfg)
            ds.data_path = ds.ds.data_path
            ds.root = root
            entry = D.hs_annotations(p, root, root)
            ds.hs = {str(p): entry}
            indices = [(i, 0, 42) for i in (0, 2, 6)]
            samples = list(torch.utils.data.DataLoader(ds, sampler=indices, num_workers=2))
            for s, i in zip(samples, indices):
                inp, tgt = build_input_target_dicts(s, torch.device("cpu"))
                self.assertEqual(inp["image"].shape, (1, 10, 3, 768, 768))
                self.assertEqual(tgt["image"].shape, (1, 15, 3, 768, 768))
                self.assertEqual(s["a8_bg"].shape, (1, 10, 768, 768))
                self.assertEqual(s["a8_regions"].shape, (1, 15, 768, 768))
                self.assertEqual(len(set(tgt["image_indices"].flatten().tolist())), 15)
                if i[0] == 0:
                    self.assertFalse(s["a8_bg"].any())
                    self.assertTrue((s["a8_regions"][:, :, 100] == 1).all())
                    self.assertTrue((s["a8_regions"][:, :, 600] == 2).all())
                if i[0] == 2:
                    self.assertTrue(s["a8_bg"].any())
            w = D.window(ds[indices[0]], "hypersim", indices[0])
            # Exercise the external overlay through the patched, two-worker loader.
            base = ds[indices[1]]
            targets = D.frame_inventory(base, "ue")
            sidecar = root / "sidecar"
            sidecar.mkdir()
            labels = []
            for target in (targets[0], targets[10]):
                file = sidecar / (target["id"] + ".frame.png")
                img = Image.new("L", tuple(target["size"]))
                img.paste(255, (28, 28, 36, 36))
                img.save(file)
                labels.append(dict(id=target["id"], name="frame", sha=D.sha(file)))
            D.write(
                sidecar / "manifest.json",
                dict(schema="A8-overlay-v1", inventory=D.digest(targets), origin="fixture", labels=labels),
            )
            # The HS fixture uses root itself as the HS folder.
            ds.root = root / "hs_train"
            ds.annotations = D.import_labels(sidecar / "manifest.json", targets, root)
            extra = next(iter(torch.utils.data.DataLoader(ds, sampler=[indices[1]], num_workers=2)))
            self.assertTrue(torch.equal(extra["a8_bg"][0], base["a8_bg"]))
            self.assertTrue(torch.equal(extra["region_bits"][0], base["region_bits"]))
            for j in (0, 10):
                self.assertEqual(int(extra["a8_regions"][0, j, 384, 384]) & 16, 16)
            ds.root = root
            key = f"frame.{w['targets'][0]:04d}"
            entry["entries"][key]["index"] += 1
            with self.assertRaisesRegex(ValueError, "frame binding"):
                ds[indices[0]]
            entry["entries"][key]["index"] -= 1
            Image.new("L", (64, 64), 2).save(root / entry["camera"] / (key + ".png"))
            with self.assertRaisesRegex(ValueError, "frame binding"):
                ds[indices[0]]


import copy
from unittest.mock import patch

import torch.distributed as dist

import a8_calibration as C
import a8_model as M
import a8_state as State


class Counterexamples(unittest.TestCase):
    def test_T11_T12_T25_T26_T27_T34_T41(self):
        for s in (1, 2, 4):
            support = 9 * s * s
            w = (1 - 0.8 * torch.eye(support)).view(support, 3 * s, 3 * s)
            v, ok = L.reliability(w.requires_grad_(), w > 0, s, False)
            self.assertTrue(ok.all())
            torch.testing.assert_close(v, torch.full_like(v, 0.2))
            self.assertFalse(v.requires_grad)
            old, _ = L.reliability(w, w > 0, s, True)
            self.assertTrue((old > 0.2).all() if s > 1 else (old <= 0.2).all())
            self.assertFalse(L.reliability(w, w == 1, s, False)[1].any())
        y = torch.zeros(3, 24, 24)
        w = torch.ones(24, 24)
        x = y.clone().requires_grad_()
        z = x.detach().clone()
        z[:, :, 12:] = 1.0
        for value in (x, z):
            loss, info = L.edge(value, y, w.bool(), w, False, 0.0, 0.5, 0.1)
            self.assertEqual(info[1, "core"]["n"], 0)
            self.assertEqual(bool(loss > 0), value is z)
        checker = ((torch.arange(24)[:, None] + torch.arange(24)) % 2).float().expand_as(x)
        self.assertEqual(L.edge(checker, y, w.bool(), w, False, 0.0, 1.0, 0.1)[0], 0.0)
        self.assertGreater(torch.diff(checker).abs().sum(), 0)
        clear = L.edge(x, z, w.bool(), w, False, 0.0, 1.0, 0.1)[0]
        for witnessed in (False, True):
            _, diag = L.edge(x, z, w.bool(), w, False, 0.0, 1.0, 0.1, clear_mask=w.bool() & witnessed)
            self.assertEqual(bool(diag[1, "all"]["clear"]), witnessed)
        occ = L.edge(x, z, w.bool(), 0.2 * w, False, 0.0, 1.0, 0.1)[0]
        torch.testing.assert_close(occ, clear * 0.2)
        for a in (0.05, 0.5, 1.0):
            alpha = (w * a).requires_grad_()
            sh = torch.tensor(0.0, requires_grad=True)
            val = L.edge(sh * z * alpha.detach(), z, w.bool(), 0.2 + 0.8 * alpha, True, 0.0, 1.0, 0.1)[0]
            du, da = grad(val, (sh, alpha), allow_unused=True)
            self.assertIsNone(da)
            torch.testing.assert_close(-du, clear * a * (0.2 + 0.8 * a))
        for width in range(1, 7):
            band = torch.zeros_like(w, dtype=torch.bool)
            band[:, 10 : 10 + width] = True
            self.assertEqual(int((~G.dilate(~band, 2)).sum()), 24 * max(0, width - 4))

    def test_T23_T9_T13_T16_T29(self):
        for a in (0.0, 0.004, 0.01, 0.099, 0.1, 0.101, 0.5, 0.99):
            self.assertAlmostEqual(a / max(0.1, a), min(1, a / 0.1))
        z = torch.tensor([0.95, 0.98], dtype=torch.float64, requires_grad=True)
        w = L.weights(z)
        x = torch.tensor([2.0, 4.0], dtype=z.dtype, requires_grad=True)
        self.assertAlmostEqual(float((x @ w / w.sum()).detach()), 2.098098098, 7)
        g = torch.tensor([1.0, 0.0])
        m = (w * g).detach()
        ed = m @ x / m.sum()
        self.assertEqual(ed, 2.0)
        dx, da = grad(ed, (x, z), allow_unused=True)
        torch.testing.assert_close(dx, dx.new_tensor([1.0, 0.0]), rtol=0, atol=1e-14)
        self.assertIsNone(da)
        a, b = torch.tensor([0.98, 0.97], dtype=torch.float64, requires_grad=True).unbind()
        q = L.protect(a, b, 0.99, 0.98, 0.0, 0.0)
        self.assertEqual([float(y) for y in grad(q, (a, b))], [-0.5, -0.5])
        self.assertFalse(L.leak_alarm(0.999, 0.998, 0.95, 0.951, 0.049, 0.048, 0.0001))
        bg = []
        for a in (0.1, 0.98):
            w = L.weights(torch.tensor([0.95, a]))
            bg.append([float(w @ w.new_tensor([2.0, 4.0]) / w.sum()), float((1 - w.sum()) ** 2)])
        self.assertTrue(bg[1][0] > bg[0][0] and bg[1][1] < bg[0][1])
        d = torch.zeros(16, 16)
        t = G.view(d, d.bool(), torch.tensor([5, 5, 8, 8]), torch.eye(4), 0.01, 0.01, d.bool(), ~d.bool())
        G.verify_views([t], 1)
        self.assertFalse(t.ms.any() or t.mg.any())

    def test_T28_T37_graph(self):
        d = torch.full((24, 24), 2.0)
        d[:, 12:] = 4.0
        ok = d.bool()
        labels = d.long()
        g = L.grid_graph(ok, ~ok, labels=labels)
        self.assertFalse(g[11, 12])
        for plane in (11, 12):
            q = ~ok
            q[:, plane] = True
            mask = L.grid_graph(ok, q, labels=torch.ones_like(labels))
            self.assertFalse(mask[11, 12] or mask[12, 11])
        p = d.clone()
        p[:, 11] = 3.5
        p.requires_grad_()
        v = torch.zeros(24, 24, 3)
        v[..., 2] = 1.0

        def signal(graph):
            f, b = L.chamfer(p, d, v, ok, ok, graph)
            return grad(f + b, p)[0][:, 11]

        self.assertTrue((signal(g) > 0).all())
        self.assertTrue((signal(torch.ones_like(g)) < 0).all())
        t = scene()[0]
        z = torch.zeros_like(t.d)
        with self.assertRaises(ValueError):
            S.depth_terms(t, dict(A=z, m=z, ED=z), z + float("nan"))

    def test_T31_T42_activation(self):
        for key, x, target, f in (
            ("distance", -5.0, 5.0, lambda z: 500 * z.sigmoid()),
            ("opacity", 2.0, 0.95, lambda z: ((z - 2) * 0.28209479177387814).sigmoid()),
            ("offset", 0.1, 0.85, torch.tanh),
            ("scale", 5.8, 0.22, lambda z: (z - 6.9).clamp_max(-1.2).exp()),
        ):
            t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
            delta = L.shifts(t, t.new_tensor(target), key)
            p = f(t + delta)
            self.assertAlmostEqual(float(p.detach()), target)
            d = grad(p, t)[0]
            numeric = (f(t + delta + 1e-6) - f(t + delta - 1e-6)) / 2e-6
            self.assertAlmostEqual(float((numeric - d).detach()), 0.0, 6)
            self.assertNotAlmostEqual(float(d), float(grad(f(t), t)[0]))
        for val in (0.0, 0.9, float("nan"), torch.exp(torch.tensor(-1.2)).item()):
            with self.assertRaises(ValueError):
                L.shifts(torch.tensor(1.0), torch.tensor(val), "scale")
        y = torch.tensor([5.4, 5.7, 5.8], requires_grad=True)
        a = (y - 6.9).clamp_max(-1.2).exp()
        b = grad(a.sum(), y)[0]
        self.assertAlmostEqual(b[0].item(), 0.223130, 6)
        self.assertIn(b[1], (0.0, a[1]))
        self.assertEqual(b[2], 0.0)

    def test_T35_T36(self):
        ev = importlib.import_module("178_eval_a8")
        a = torch.tensor([[0.95, 0.0], [0.0, 0.99]])
        self.assertEqual(ev.tv(a, a * 0.99)["mean"], 0.0)
        self.assertEqual(ev.tv(a, a.flip(1))["mean"], 1.0)
        self.assertIsNone(ev.tv(a, a * 0.1)["mean"])
        with self.assertRaises(ValueError):
            ev.tv(a, a[:, :1])
        s = (a.sum(1), torch.tensor([0, 3]), torch.ones(2))
        u = (a.sum(1), torch.tensor([3, 0]), torch.ones(2))
        self.assertEqual(ev.sparse_tv(s, u, 2)["mean"], 0.0)
        self.assertEqual(ev.moments(a, a, a)["cancellation"], 1.0)
        self.assertEqual(ev.moments(a, a, a * 0)["cancellation"], 0.0)
        self.assertIsNone(ev.moments(a * 0, a * 0, a * 0)["abs_m"])

    def test_T40_parameter_reversal(self):
        u, v = torch.tensor([1.0, 3.0]), torch.tensor([3.0, 1.0])
        self.assertEqual(C.compare(u, v)["dot"], 6.0)
        self.assertIsNone(C.compare(u, v * 0)["cos"])
        j = torch.tensor([[1.0, -1.0]])
        self.assertEqual(C.compare(j @ u, j @ v)["dot"], -4.0)

    def test_T43_background(self):
        valid = torch.ones(10, 1, 16, 16, dtype=torch.bool)
        bits = torch.zeros((15, 16, 16), dtype=torch.uint8)
        extra = bits.clone()
        extra[:] = 1
        self.assertFalse(D.legacy_bg(bits, valid).any())
        bits[:, :, 8:] = 1
        bits[:, :3] = 128
        x = torch.full((1, 10, 3, 16, 16), 0.6, requires_grad=True)
        a = torch.full((1, 10, 16, 16), 0.8, requires_grad=True)

        def run(prob):
            mask = D.legacy_bg(bits, valid)[None]
            loss, info = M.base.apply_random_background_mse(x, a, mask, x.detach() * 0, prob, 777, 42, 1, [3])
            return [loss, info["enabled"], info["background"], *grad(loss.sum(), (x, a))]

        for prob in (0.0, 0.25, 1.0):
            before = run(prob)
            extra.fill_(2)
            after = run(prob)
            self.assertTrue(all(torch.equal(i, j) for i, j in zip(before, after)))
            if prob in (1.0, 0.0):
                self.assertEqual(bool(after[-1].abs().sum()), bool(prob))
        bits |= extra
        self.assertFalse(torch.equal(before[0], run(1.0)[0]))


def tiny():
    net = torch.nn.Linear(3, 2)
    torch.nn.init.ones_(net.weight)
    torch.nn.init.zeros_(net.bias)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
    return State.State(
        net, opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1.0), {"id": "fixture"}, True
    )


def gloo(rank, root):
    dist.init_process_group("gloo", init_method="file://" + str(root / "rdzv"), rank=rank, world_size=2)
    try:
        run = tiny()
        token = State.fingerprint(run.state())
        x = run.model.weight
        loss = (x - 1).sum()
        if rank:
            loss = loss.sqrt()  # finite zero, infinite local derivative
        try:
            run.update(loss)
        except ValueError as exc:
            if "nonfinite local gradient" not in str(exc):
                raise
        else:
            raise AssertionError("committed abnormal step")
        D.require(State.fingerprint(run.state()) == token, "bad step advanced")
    finally:
        dist.destroy_process_group()


class Gates(unittest.TestCase):
    def test_candidate_reject(self):
        worker = importlib.import_module("176_train_a8")
        doc = dict(search_max=5.0, search_tol=0.00001, search_steps=24)
        x, y, status = worker.search_mass(lambda x: x * 0.1, 0.05, doc)
        self.assertEqual(status, "ok")
        self.assertAlmostEqual(y, 0.05, 4)
        self.assertAlmostEqual(x, 0.5, 3)
        self.assertEqual(worker.search_mass(lambda x: 0.0, 0.05, doc)[2], "unreachable")
        self.assertEqual(worker.search_mass(lambda x: 0.1 if x == 5 else 0.2, 0.05, doc)[2], "nonmonotone")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            D.write(
                path,
                dict(
                    identity={"mask": "a"},
                    stage="data",
                    evidence="token",
                    reviewer="fixture",
                    reason="test",
                    accepted=True,
                    checks={},
                ),
            )
            for identity, token in [({"mask": "b"}, "token"), ({"mask": "a"}, "wrong")]:
                with self.assertRaises(ValueError):
                    worker.review(path, identity, "data", token, [])
            with self.assertRaises(KeyError):
                worker.review(path, {"mask": "a"}, "data", "token", ["T43"])

    def test_full_chain_difference(self):
        # Local allowed derivative freezes the rejected front alpha only in the surrogate.
        a = torch.tensor([0.13, 0.77, 0.24], dtype=torch.float64, requires_grad=True)
        b = a.new_tensor([0.352, 1.0, 0.05])
        wa = L.weights(a)
        tile = SimpleNamespace(
            shape=(1, 1, 3),
            loc=(torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.long), torch.arange(3)),
            a=a,
            weight=wa,
        )
        df = S.sensitive(tile, b)
        for i in range(3):
            step = torch.eye(3, dtype=a.dtype)[i] * 1.0e-6
            d = (L.weights(a + step) @ b - L.weights(a - step) @ b) / 2.0e-6
            torch.testing.assert_close(d, df[i], atol=1.0e-6, rtol=0.0)
        self.assertLess(df[0], 0)
        self.assertGreater(df[1], 0)
        self.assertAlmostEqual(float(wa.detach().sum()), 1 - float((1 - a.detach()).prod()))

    def test_T38_signed_proxy(self):
        for slope in (-3.0, -1.5, 0.0, 1.5, 3.0):
            n = F.normalize(torch.tensor([-slope, 0.0, 1.0], dtype=torch.float64), dim=0)
            v = n.new_tensor([0.0, 0.0, 1.0])
            y = 3 * v
            for offset in (-0.01, 0.0, 0.01, -4.0):
                x = (y + offset * n).requires_grad_()
                yes = torch.tensor(True)
                u = L.plane_distance(x, y, n, v, yes, x.norm(), y.norm())
                w = L.plane_distance(x, y, -n, v, yes, x.norm(), y.norm())
                torch.testing.assert_close(u, w)
                torch.testing.assert_close(grad(u, x, retain_graph=True)[0], n / (n @ v))
                direction = grad(L.smooth((u - 3) / 500), x)[0] @ n
                self.assertEqual(direction.sign(), torch.sign(torch.tensor(offset)))
                if offset == -4.0:
                    self.assertLess(u, 0)
        v = scene()[0]
        idx = (8, 8)
        outside = v.x[idx] + torch.tensor([1.0, 0.0, 0.0])
        dist, _ = S.finite_distance(
            outside[None], v.n[idx][None], v.y[idx][None], v.v[idx][None], v.k, v.R, v.o, v.uv[idx][None]
        )
        self.assertGreater(dist, 0.8)

    def test_bad_step_both_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(gloo, args=(Path(tmp),), nprocs=2)

    def test_checkpoint_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            import shutil

            a, b = Path(tmp) / "a.pt", Path(tmp) / "new" / "b.pt"
            run = tiny()
            # Fabricate a nonempty optimizer fixture. No training.
            for p in run.params.values():
                run.opt.state[p] = dict(
                    step=torch.tensor(100.0), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p)
                )
            run.step = run.schedule.last_epoch = 100
            run.schedule._step_count = 101
            run.save(a)
            b.parent.mkdir()
            shutil.copyfile(a, b)
            other = tiny()
            other.restore(b)
            self.assertEqual(State.fingerprint(run.state()), State.fingerprint(other.state()))
            other.identity["id"] = "tampered"
            with self.assertRaises(ValueError):
                other.restore(b)
            ck = torch.load(b, weights_only=True)
            ck["step"] = 99
            torch.save(ck, b)
            with self.assertRaisesRegex(ValueError, "corrupt"):
                State.load(b)

    def test_T14_T19_gate(self):
        rows = []
        for i, (src, n) in enumerate(zip(D.SOURCE_NAMES, [4, 6, 4, 4, 3, 6, 5])):
            for _ in range(n):
                vals = {t: dict.fromkeys(C.GROUPS, 1.0) for t in ("rgb", "pg", "gp", "radial", *C.TERMS)}
                vals["input"] = dict.fromkeys(C.GROUPS, i + 1.0)
                rows.append(dict(log={"source": src}, groups=vals, kind="A", model="A5", window=len(rows)))
        doc = dict(
            min_active=0.2,
            min_norm=1.0e-9,
            options=dict(input=1.0),
            budget={t: dict.fromkeys(C.GROUPS, 1.0) for t in C.TERMS},
        )
        C.active(rows, doc)
        self.assertAlmostEqual(
            C.budget(rows, doc)["input"]["trial"],
            1 / sum((i + 1) * v for i, v in enumerate(D.RECIPE.values())),
        )
        for r in rows[:4]:
            r["groups"]["gp"]["head"] = 0.0
        with self.assertRaisesRegex(ValueError, "hypersim"):
            C.active(rows, doc)
        rows[-1]["kind"] = "B"
        with self.assertRaisesRegex(ValueError, "mixed"):
            C.budget(rows, doc)
        limits = dict.fromkeys(C.RISKS, 0.1)
        for risk in C.RISKS:
            for v in (0.11, float("nan"), None):
                with self.assertRaises(ValueError):
                    C.check_limits([dict(risk=dict(limits, **{risk: v}))], limits)
        C.check_limits([dict(risk=limits)], limits)

    def test_external_calibration_evidence(self):
        worker = importlib.import_module("176_train_a8")
        base = D.read(D.CONFIG.parent / "a8_review_policy.example.json")
        with self.assertRaises((ValueError, TypeError)):
            C.policy(base)
        p = dict(
            options(),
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
        )
        del p["q25"]
        doc = dict(
            base,
            reviewer="CPU fixture",
            resource_limits=dict(
                gpu_allocated=10000, gpu_reserved=10000, host_total=10000, intersections=10000, chain=100
            ),
            options=p,
            min_norm=1.0e-7,
            min_active=0.2,
            search_max=5.0,
            search_steps=20,
            search_tol=0.0001,
            grad_atol=0.00001,
            endpoint_atol=1e-5,
            state_atol=dict.fromkeys(base["state_atol"], 1e-6),
            edge_min=0.1,
            edge_suppressed_max=0.3,
            sh_novel_gap=0.1,
            shadow_limits=dict.fromkeys(base["shadow_limits"], 0.01),
            q_min=1,
            sh_delta=0.1,
            restart_atol=dict.fromkeys(base["restart_atol"], 1.0e-6),
            limits=dict.fromkeys(C.RISKS, 0.1),
            budget={k: dict.fromkeys(C.GROUPS, 0.1) for k in base["budget"]},
        )
        C.policy(doc)
        records = []
        for s, n in zip(D.SOURCE_NAMES, [4, 6, 4, 4, 3, 6, 5]):
            for _ in range(n):
                row = dict(
                    window=len(records),
                    kind="A",
                    model="A5",
                    log=dict(
                        source=s,
                        bg_rgb=[0.0],
                        selection=[False],
                        views=[
                            dict(
                                ms=1,
                                surface_A=0.98,
                                surface_m=0.9,
                                surface=0.1,
                                protection=0.1,
                                all=dict(mg=6, S=0.9, A=0.99, m=0.95, raw_error=0.01, leak=0.01),
                            )
                        ],
                    ),
                    groups={
                        k: dict.fromkeys(C.GROUPS, 0.3)
                        for k in ("rgb", "pg", "gp", "guard", "radial", "direction", *C.TERMS)
                    },
                    risk=dict.fromkeys(C.RISKS, 0.01),
                )
                row["edge"] = {
                    f"{g}.{k}.core": dict(
                        n=20, clear=10, suppressed=0, R=[0.7, 0.8], unit=[1.0, 1.0], weighted=[0.7, 0.8]
                    )
                    for k in (1, 2, 4)
                    for g in ("C", "N")
                }
                row["shadow"] = {
                    k: dict(
                        lr=0.001, delta=0.003, history=False, B={"head": 0.0}, log=copy.deepcopy(row["log"])
                    )
                    for k in ("joint", "surface", "without")
                }
                axes = (*C.GROUPS, *("row_" + k for k in C.ROWS))
                for term in ("coverage", "rgb_c", "rgb_n", *row["groups"]):
                    row["groups"][term] = dict.fromkeys(axes, 0.3)
                row["direct"] = {k: dict.fromkeys(C.ROWS, 0.0) for k in ("rgb", *C.DIRECT)}
                row["D"] = {}
                log = row["log"]
                log["thin"] = {g: dict.fromkeys(("hand", "frame", "gap", "reflect"), 20) for g in ("C", "N")}
                log["decoder_activity"] = {
                    k: dict(
                        area=10 * 768**2 if k == "all" else 20,
                        ray=1,
                        source=1,
                        surface=1,
                        edge=1,
                        none=0,
                        edge_only=0,
                    )
                    for k in ("all", "hand", "frame", "gap", "reflection", "wall", "floor", "excluded")
                }
                if s != "dl3dv":
                    for t in ("full", "allow", "used"):
                        row["groups"][t] = dict.fromkeys(axes, 0.3)
                    row["D"] = {g: dict(dot=0.09, cos=1.0) for g in axes}
                    log["anchor_n"] = 10
                    log["anchors"] = [
                        dict(
                            valid=2,
                            grid=1,
                            fixed=1,
                            dynamic=0,
                            paired=1,
                            local_only=0,
                            pairs=[dict(n=1, target=10, behind=0, outside=0, pixel_mae=0.0, pixel_p95=0.0)],
                            old_grid_mae=0.1,
                            anchor_mae=0.1,
                            intersection_shift=0.0,
                            offset=0.1,
                        )
                    ] * 10
                    view = log["views"][0]
                    view["all"].update(alarm=0, mixed=1, mixed_error=dict(maximum=0.01))
                    region = {
                        k: dict(area=2, mg=0, ms=0)
                        for k in ("thin_frame", "finger_gap", "hand", "reflection")
                    }
                    view["reach"] = dict(all=dict(area=768**2), **region)
                    novel = {k: dict(v, area=4) for k, v in region.items()}
                    grid = {k: dict(n=1, reverse=0, dense=1.0, sparse=0.01) for k in ("plane", "other")}
                    log["views"] = [view] * 10 + [
                        dict(view, reach=dict(all=dict(area=768**2), **novel), grid={"0": grid, "1": grid})
                    ] * 5
                else:
                    log.pop("views")
                row["risk"] = C.risk(log, row["D"])
                row.update(shadow_step=0, shadow_lr=0.001)
                for branch in row["shadow"].values():
                    branch.update(
                        log=log, step=0, probe=True, B={} if s == "dl3dv" else dict.fromkeys(axes, 0.0)
                    )
                for key, val in list(row["edge"].items()):
                    for label in ("frame", "gap", "hand", "reflect"):
                        row["edge"][key.replace("core", "thin_" + label)] = dict(val)
                records.append(row)
        # Use the actual nonlinear decoder mapping for the small signed ledger.
        probe = SimpleNamespace(
            head=torch.zeros(1, 10, 368),
            log=dict(source="ue"),
            anchor_ok=torch.zeros(10, 16, dtype=torch.bool),
            anchor_tol=torch.ones(10, 16),
        )
        probe.anchor_ok[0, :5] = True
        probe.head[..., ::23] = -4.0
        for natural in records.copy():
            for name, axis, v in worker.E.plan(natural["log"]["source"], doc):
                kind = {"guard": "guard", "offset": "direction"}.get(name, "B")
                spec = dict(
                    name=name,
                    axis=axis,
                    requested=v,
                    eligible=5,
                    skipped=10 * 384**2 - 5,
                    rows=D.digest(C.ROWS),
                    layer="raw_pre_activation",
                    actual=v,
                    delta=D.digest(v),
                    indices=D.digest(axis),
                    endpoint_error=0.0,
                )
                if kind == "guard":
                    spec.update(name="logit", axis=0, mass=axis, drop=v, achieved=v, requested=-v, actual=-v)
                spec.update(
                    target_mean=spec["actual"], absolute=abs(v), units=[spec["requested"]] * 2, tau_min=1.0
                )
                if name.startswith("sh"):
                    spec.update(actual=0.0, target_mean=0.0)
                if name == "scale":
                    n = 0 if v == 5.8 else 5
                    spec["clamp"] = dict(
                        before=[5, 0, 0], after=[n, 0, 5 - n], saturated=5 - n, nonzero=n, returned=0
                    )
                item = dict(copy.deepcopy(natural), kind=kind, intervention=spec, response=1.0)
                term, axis_name = worker.E.response_axis(spec)
                saturated = name == "scale" and v > 5.7
                item["direct"][term][axis_name] = 0.0 if saturated else 1.0
                item["excitation"] = dict(
                    term=term, row=axis_name, delta_norm=2.0, grad_norm=0.0 if saturated else 1.0
                )
                if kind == "guard" or name.startswith("sh"):
                    norm = abs(v) * (len(C.ROWS[axis_name]) * 5) ** 0.5
                    norm = norm / 0.28209479177387814 if kind == "guard" else norm
                    item["excitation"]["delta_norm"] = norm
                    item["response"] = norm / 2
                else:
                    measured, hook = C.intervention(probe, name, v, axis)
                    spec.update(measured, skipped=10 * 384**2 - 5)
                    norm = float(hook.delta.double().norm())
                    item["excitation"]["delta_norm"] = norm
                    item["response"] = norm / 2
                if saturated:
                    item["response"] = 0.0
                item.pop("edge")
                item.pop("shadow")
                if kind == "guard":
                    for j, view in enumerate(item["log"]["views"]):
                        item["log"]["views"][j] = dict(view, **{axis: view[axis] - v})
                item["binding"] = worker.E.binding(item)
                records.append(item)
        trials = worker.summarize(records, doc)
        self.assertEqual(len(trials["guard"]), 6)
        records[-1]["intervention"]["layer"] = "physical"
        with self.assertRaisesRegex(ValueError, "untrusted"):
            worker.summarize(records, doc)
        with self.assertRaisesRegex(ValueError, "reachable"):
            worker.summarize(records[:-1], doc)
        records[0]["risk"]["bg_leak"] = 0.11
        with self.assertRaisesRegex(ValueError, "bg_leak"):
            worker.summarize(records, doc)

    def test_restart_trace(self):
        worker = importlib.import_module("176_train_a8")
        rows = [
            dict(
                k=i,
                lr=1.0,
                window=i,
                log=dict(source="ue", bg_rgb=[0.3], selection=[1]),
                raw=dict(edge=0.5),
                total=1.0,
                grad=2.0,
            )
            for i in range(200)
        ]
        other = copy.deepcopy(rows[100:])
        threshold = dict(edge=1.0e-6, total=1.0e-6, grad=1.0e-6)
        other[0]["raw"]["edge"] += 1.0e-7
        self.assertLess(worker.compare_restart(rows, other, threshold)["edge"], 1.0e-6)
        other[0]["log"]["selection"] = [0]
        with self.assertRaisesRegex(ValueError, "background"):
            worker.compare_restart(rows, other, threshold)
        other[0]["log"]["selection"] = [1]
        other[0]["grad"] += 0.01
        with self.assertRaisesRegex(ValueError, "noise exceeded"):
            worker.compare_restart(rows, other, threshold)

    def test_T15_cpu_A8_forward(self):
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(D.CONFIG)
        torch.manual_seed(777)
        v = scene(n=15)
        pose = torch.eye(4).repeat(1, 15, 1, 1)
        pose[0, :, 0, 3] = torch.arange(15) * 0.01
        intr = v[0].k.repeat(1, 15, 1)
        cams = SimpleNamespace(
            pred_i_c2w=pose[:, :10], pred_i_fxfycxcy=intr[:, :10], pred_t_c2w=pose, pred_t_fxfycxcy=intr
        )

        class Base(torch.nn.Module):
            inference_mode = False
            near_plane = 0.01
            far_plane = 1000.0

            def __init__(self, cfg):
                super().__init__()
                self.shared = torch.nn.Linear(8, 8)
                self.dpt_head = torch.nn.Linear(8, 8)
                self.gaussian_decoder = torch.nn.Sequential(
                    torch.nn.Identity(), torch.nn.Linear(8, 368, bias=False)
                )
                self.loss_computer = SimpleNamespace(perceptual_loss_module=lambda x, y: (x - y).abs().mean())
                self.tokens = torch.rand(1, 40, 8)
                with torch.no_grad():
                    self.dpt_head.bias[0] = 1.0
                    self.dpt_head.weight[0].zero_()
                    self.gaussian_decoder[1].weight[::23].zero_()
                    self.gaussian_decoder[1].weight[::23, 0] = torch.logit(torch.tensor(3.0 / 500))

            def decode_field(self):
                raw = M.unfold(self.gaussian_decoder(self.dpt_head(self.shared(self.tokens))), 16, 16)
                _, _, x = M.decode(raw, cams, 16, 16)
                f = raw.view(1, -1, 23)
                op = f[..., 22:] - 2
                return SimpleNamespace(
                    xyz=x.reshape(1, -1, 3),
                    opacity=op,
                    scale=f[..., 15:18],
                    rotation=f[..., 18:22],
                    feature=f[..., 3:15].reshape(1, -1, 3, 4).transpose(2, 3),
                    opacity_precompute=(op[:, None] * 0.28209479177387814).expand(-1, 15, -1, -1),
                )

            def forward(self, i, t):
                return self._render_and_compute_loss(self.decode_field(), cams, t["image"])

        def rgb(g, *_):
            a = g.opacity_precompute.sigmoid().mean(2)[..., None].expand(-1, -1, 16, 16)
            f = g.feature[0, :256].sum(1).T.reshape(1, 1, 3, 16, 16)
            return f.sigmoid() * a[:, :, None] + (1 - a[:, :, None]), a

        def depth(g, c2w, *args, **kw):
            j = round(float(c2w[0, 0, 0, 3]) * 100)
            x = g.xyz[0]
            z = g.opacity_precompute[0, 0, :, 0]
            ed, al, meta = synthetic(v, None, x, z)(j, False)
            return ed[None], al[None], [meta]

        bits = torch.zeros((1, 15, 16, 16), dtype=torch.uint8)
        d = torch.stack([t.d for t in v])[None, :, None]
        inp = dict(
            region_bits=bits,
            a8_regions=bits + 1,
            source_id=torch.tensor([0]),
            sample_seed=torch.tensor([10]),
            depth_scale_f=torch.tensor([1.0]),
            a8_bg=torch.zeros((1, 10, 16, 16), dtype=torch.bool),
        )
        tgt = dict(image=torch.rand(1, 15, 3, 16, 16), depth=d, depth_valid=d.bool())
        kc = importlib.import_module("11_known_camera_two_expert")
        with (
            patch.object(kc, "_make_class", return_value=Base),
            patch.object(M, "predict", lambda model, *_: model.decode_field()),
            patch.object(M.base, "render_rgb_alpha", rgb),
            patch.object(M.base.A4, "rasterize_depth_or_z", depth),
        ):
            net = M.make(".")[1](cfg)
            net.reference = (copy.deepcopy(net).requires_grad_(False),)
            net.options = dict(
                options(),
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
            )
            net.diagnostics = True
            net.set_training_step(3000)
            _, loss = net(inp, tgt)
            self.assertTrue(torch.isfinite(loss.loss))
            row, vec = C.gradients(net, edge=True)
            direct = row["log"]["decoder_activity"]["all"]
            self.assertEqual(direct["area"], 10 * 16 * 16)
            self.assertGreater(direct["edge"], 0)
            self.assertGreater(direct["ray"], 0)
            self.assertGreater(row["groups"]["rgb"]["shared"], 0)
            self.assertGreater(row["groups"]["pg"]["head"], 0)
            self.assertGreater(row["direct"]["edge"]["sh1"], 0)
            self.assertEqual(float(net.terms["guard"].detach()), 0)
            self.assertEqual(row["log"]["bg"], 0)
            self.assertIsNotNone(row["risk"]["grid_ratio"])
            before = State.fingerprint(net.state_dict())
            opt = torch.optim.AdamW(net.parameters(), lr=0.0)
            schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
            run = State.State(net, opt, schedule, {}, True)
            proof = State.fingerprint(run.state())
            trial = State.shadow(run, net, lambda other: {"parameters": len(other)}, vec["full"])
            self.assertEqual(set(trial), {"joint", "surface", "without"})
            self.assertTrue(all(b == 0 for q in trial.values() for b in q["B"].values()))
            self.assertEqual(State.fingerprint(run.state()), proof)
            self.assertEqual(State.fingerprint(net.state_dict()), before)
            worker = importlib.import_module("176_train_a8")
            copy_opt = torch.optim.AdamW(net.parameters(), lr=1e-6)
            copy_sched = torch.optim.lr_scheduler.LambdaLR(copy_opt, lambda _: 0.0)
            run = State.State(net, copy_opt, copy_sched, {}, True)
            proof = State.fingerprint(run.state())
            actual = worker.shadow(run, net, (inp, tgt), 3000, vec, probe=True)
            self.assertGreater(actual["joint"]["delta"], 0)
            self.assertEqual(len(actual["joint"]["log"]["views"]), 15)
            self.assertEqual(State.fingerprint(run.state()), proof)
            self.assertEqual(State.fingerprint(net.state_dict()), before)
            self.assertTrue(all("reach" in record for record in net.log["views"]))
            spec, net.intervention = C.intervention(net, "offset", 0.25, 1)
            self.assertGreater(spec["eligible"], 0)
            net(inp, tgt)
            self.assertGreater(net.terms["direction"].detach(), 0)
            response = worker.record_intervention(net, {"source": "hypersim"}, spec, "direction")
            self.assertGreater(response["response"], 0)
            worker.E.response(response)
            worker.E.endpoint(spec, dict(endpoint_atol=1.0e-5))
            net.intervention = None
            inp["a8_bg"].fill_(True)
            with self.assertRaisesRegex(ValueError, "background"):
                net(inp, tgt)
            inp["a8_bg"].zero_()
            inp["source_id"].fill_(6)
            tgt["depth_valid"].zero_()
            net(inp, tgt)
            self.assertEqual(net.terms["ch"], 0.0)
            self.assertGreater(net.terms["edge"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
