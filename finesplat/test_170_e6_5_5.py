#!/usr/bin/env python3
"""在小尺寸合成相机上用真实 A1、2Xplat、VGG 和 gsplat 验证 170 号。仅本机回归测试。"""
import importlib
import os
import tempfile
from pathlib import Path

import torch

c = importlib.import_module("170_e6_5_5_branch")
m = c.base
t = importlib.import_module("171_train_e6_5_5")
diagnostic = importlib.import_module("172_diagnose_e6_5_5")


def main():
    repo = Path(os.environ["E655_REPO"]).resolve()
    init = Path(os.environ["E655_INIT"]).resolve()
    path = Path(__file__).resolve().parent / "configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml"
    torch.manual_seed(777)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    cfg = m.load_config(path, path, repo)
    # 仅测试缩小网格；正式入口拒绝任何非 B4 配置、非原始 A1 权重。
    cfg.data.resize_w = cfg.data.resize_h = 128
    model = m._model_class(repo)(cfg)
    missing, extra = model.load_state_dict(m.load_a1_state(init), strict=False)
    assert all(k.startswith("loss_computer.") for k in missing) and not extra, (missing, extra)
    model.cuda().requires_grad_(False)
    model.eval()
    branch = c.ColorBranch(model)
    manifest = branch.manifest(model)
    print("✅", manifest["total"], manifest["tensors"], manifest["groups"])
    state = branch.state_dict()
    for corrupt in (dict(list(state.items())[1:]), dict(state, unknown=state["rgb"])):
        try:
            c.validate_state(branch, corrupt)
        except RuntimeError:
            pass
        else:
            raise AssertionError("非法参数白名单未拒绝")
    cam = torch.eye(4, device="cuda").repeat(1, 10, 1, 1)
    cam[0, :, 0, 3] = torch.linspace(-.1, .1, 10)
    intr = torch.tensor([1., 1., .5, .5], device="cuda").repeat(1, 10, 1)
    inp = dict(image=torch.rand(1, 10, 3, 128, 128, device="cuda"), fxfycxcy=intr, c2w=cam)
    tgt = {k: t.clone() for k, t in inp.items()}
    tgt["c2w"][..., 0, 3] += .02
    pair = (inp, tgt, {"scene": "synthetic", "inputs": list(range(10)), "targets": list(range(10, 20))})
    with torch.no_grad():
        baseline = m.build_baseline(model, pair)
        c.probe(model, branch, baseline, 0, full_c=model)
    print("✅ step0 完整双路径、合并、渲染、alpha、ED")
    stats = diagnostic.window(model, branch, pair)
    assert all(p.grad is None for p in branch.parameters())
    print("✅ 监督梯度", diagnostic.summarize([stats])["novel"]["sh"])
    batch = dict(scene_name=["synthetic"])
    for name, data, offset in (("input", inp, 0), ("target", tgt, 10)):
        batch.update({name + "_" + k: v for k, v in data.items()})
        batch[name + "_indices"] = torch.arange(10) + offset
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        torch.distributed.init_process_group("nccl", rank=0, world_size=1,
                                            init_method=(out / "init").as_uri(), device_id=branch.rgb.device)
        try:
            opt, ema = t.optimizer(branch), t.snapshot(branch)
            first = t.one_step(model, branch, opt, ema, batch, 1, True)
            print("✅ gradients", first["grad"])
            ref = c.probe(model, branch, baseline, 1)
            assert ref["feature_max_abs_vs_a1"] > 0 and ref["render_heldout_max_abs_vs_a1"] > 0
            print("✅ post-update", ref["geometry_max_abs"], ref["feature_max_abs_vs_a1"],
                  ref["render_heldout_max_abs_vs_a1"])
            assert all(p.grad is None for p in model.parameters())
            assert m.lr_factor(200, c.SCHEDULE) == 2 / 3
            if os.environ.get("E655_TEST_RESUME") == "1":
                for step in range(2, 201):
                    last = t.one_step(model, branch, opt, ema, batch, step, step in (2, 200))
                spec = {"test": True}
                t.save_resume(out, branch, opt, ema, 200, spec, last["ranks"][0]["hashes"])
                saved = out / "test.pt"
                m.atomic_save(dict(format=c.CKPT, spec=spec, step=200,
                                   row_ids=branch.row_ids.tolist(), ema=ema), saved)
                c.load_ema(branch, saved, spec, 200)
                ref = c.probe(model, branch, baseline, 200)
                ema = t.restore(out, branch, opt, spec)
                t.one_step(model, branch, opt, ema, batch, 201, True)
                print("✅ 合成回归 200/12000、EMA、恢复 201", ref["geometry_max_abs"])
        finally:
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
