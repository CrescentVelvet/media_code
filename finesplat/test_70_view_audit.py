"""CPU 回归测试。保持帧号和输出形状不变，只替换相机、内参或返回顺序。"""
import contextlib
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


spec = importlib.util.spec_from_file_location(
    "abc_eval", Path(__file__).with_name("70_eval_abc_dl3dv.py"))
abc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(abc)


class ViewAuditTests(unittest.TestCase):
    def check_forward(self, fault=None):
        def cameras(x):
            pose = torch.eye(4).repeat(1, 2, 1, 1)
            pose[0, :, 0, 3] = torch.tensor([x, x+1])
            return dict(c2w=pose, image=torch.zeros(1, 2, 3, 4, 4),
                        fxfycxcy=torch.tensor([4., 5., 2., 3.]).repeat(1, 2, 1))

        def rasterize(*args):
            return torch.ones(1, 4, 4, 3) * args[5][0, 0, 3], None, None

        renderer = SimpleNamespace(rasterization=rasterize)

        def model(inp, tgt):
            poses = (inp if fault == "w2c" else tgt)["c2w"][0]
            k = torch.tensor([[[4., 0., 2.], [0., 5., 3.], [0., 0., 1.]]])
            if fault == "K":
                k[0, 0, 0] *= 2
            images = [renderer.rasterization(
                *([torch.ones(1)] * 5), p.inverse()[None], k, 4, 4)[0]
                for p in poses]
            if fault == "RGB":
                images.reverse()
            return {"render": torch.cat(images).permute(0, 3, 1, 2)[None]}

        audit = {}
        try:
            abc._audit_forward(model, cameras(1), cameras(3), renderer, audit)
        finally:
            self.assertIs(renderer.rasterization, rasterize)
        self.assertEqual(len(set(audit["rgb"])), 2)

    def test_correct_views(self):
        self.check_forward()

    def test_checkpoint_label(self):
        self.assertIn("10K", abc._finetuned_label("C", "ckpt_0000000000010000.pt"))
        self.assertNotIn("40K", abc._finetuned_label("C", "custom.pt"))

    def test_wrong_camera_intrinsics_or_order(self):
        for fault in ("w2c", "K", "RGB"):
            with self.subTest(fault=fault), self.assertRaisesRegex(RuntimeError, fault):
                self.check_forward(fault)

    def test_incomplete_coverage(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            scenes = Path(folder) / "test.txt"
            scenes.write_text(str(Path(folder) / "scene" / "missing.json"), encoding="utf-8")
            args = ["70", "--repo", folder, "--scenes-file", str(scenes),
                    "--ckpt-b", "b.pt", "--out", str(Path(folder) / "report.json"),
                    "--audit-views"]
            buf = io.StringIO()
            with patch("sys.argv", args), contextlib.redirect_stdout(buf), patch.object(
                    abc, "build_model", return_value=(None, None, {})):
                self.assertEqual(abc.main(), 2)
            self.assertIn("仅 0/2", buf.getvalue())
            self.assertNotIn("检查通过", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
