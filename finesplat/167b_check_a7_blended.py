#!/usr/bin/env python3
"""163b 回归。--snapshot 指向原 5K snapshot，需在私有 repo 环境中执行。"""
import argparse
import importlib
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from a6_data import MaskError, fetch
from a6_step_sampler import A6StepSampler, stable_seed
from a7_model import CONFIG, require

entry = importlib.import_module("163b_train_a7_blended")
ITEM = (0, 0, 1120588260)


class Fixture:
    a6_mode = True
    config = SimpleNamespace(a7=True)
    data_path = ["original", "other"]

    def __init__(self, errors, source="blendedmvs"):
        self.errors = list(errors)
        self.calls = []
        self.a6_scene_meta = {os.path.abspath("original"): {"source": source}}

    def __getitem__(self, item):
        return fetch(self, item)

    def _getitem_fn(self, key):
        self.calls.append((key, self._a6_sample_seed))
        value = np.random.random()
        if self.errors:
            raise self.errors.pop(0)
        return {"value": value}


def empty(n):
    return [ValueError(entry.MISSING) for _ in range(n)]


class RetryTest(unittest.TestCase):
    def test_baseline(self):
        for errors in ([], empty(1), [OSError("read")], [ValueError("pose")]):
            self.assertEqual(Fixture(errors)[ITEM], entry.SameScene(Fixture(errors))[ITEM])
        with self.assertRaisesRegex(RuntimeError, "A6 exhausted"):
            Fixture(empty(2))[ITEM]

    def test_seeds_and_budget(self):
        for n in range(2, 6):
            ds = Fixture(empty(n))
            np.random.seed(11)
            batch = entry.SameScene(ds)[ITEM]
            self.assertEqual(np.random.random(), np.random.RandomState(11).random())
            seeds = [ITEM[2]]+[stable_seed(ITEM[2], i) % 2**32 for i in range(1, n+1)]
            self.assertEqual(ds.calls, [((0, 0), s) for s in seeds])
            self.assertEqual(int(batch["sample_seed"]), seeds[-1])
            self.assertEqual(batch["value"], np.random.RandomState(seeds[-1]).random())
            self.assertEqual(json.loads(batch["retries"]), [
                dict(attempt=i, path="original", reason="ValueError: "+entry.MISSING)
                for i in range(1, n+1)])
        ds = Fixture(empty(6))
        with self.assertRaisesRegex(RuntimeError, "A7 exhausted"):
            entry.SameScene(ds)[ITEM]
        self.assertEqual(len(ds.calls), 6)

    def test_only_depth(self):
        for ex in (OSError("read"), ValueError("pose"), ValueError(entry.MISSING+"!"),
                   AssertionError("invalid")):
            for n, seq in [(2, [ex]+empty(1)), (2, empty(1)+[ex]), (3, empty(2)+[ex])]:
                ds = Fixture(seq)
                with self.assertRaises(RuntimeError):
                    entry.SameScene(ds)[ITEM]
                self.assertEqual(len(ds.calls), n)
        for ex in (MaskError(entry.MISSING), torch.linalg.LinAlgError("singular"), RuntimeError("oom")):
            ds = Fixture(empty(2)+[ex])
            with self.assertRaises(type(ex)):
                entry.SameScene(ds)[ITEM]
            self.assertEqual(len(ds.calls), 3)

    def test_other_sources(self):
        for source in ("hypersim", "ue", "gobjaverse", "scannetpp", "wildrgbd", "dl3dv"):
            ds = Fixture(empty(2), source)
            with self.assertRaisesRegex(RuntimeError, "A6 exhausted"):
                entry.SameScene(ds)[ITEM]
            self.assertEqual(len(ds.calls), 2)

    def test_workers(self):
        ds = Fixture(empty(4))
        loader = torch.utils.data.DataLoader(entry.SameScene(ds), batch_sampler=[[ITEM]], num_workers=1)
        batch = next(iter(loader))
        self.assertEqual(len(json.loads(batch["retries"][0])), 4)
        self.assertEqual(batch["scene_path"], ["original"])

    def test_scope(self):
        for start, stop in ((1000, 5000), (15000, 15000), (40000, 45000)):
            with self.assertRaisesRegex(ValueError, "15K"):
                entry.training_loader(Fixture([]), batch_sampler=SimpleNamespace(
                    start_step=start, stop_steps=stop))
        ds = Fixture([])
        ds.config = SimpleNamespace(a7=False)
        with self.assertRaisesRegex(ValueError, "A7"):
            entry.SameScene(ds)


def replay(snapshot):
    from omegaconf import OmegaConf
    from src.datasets.dynamic_dataset import DynamicInputDataset

    cfg = OmegaConf.load(CONFIG)
    cfg.data.data_path = str(snapshot/"train.txt")
    cfg.data.a6_manifest = str(snapshot/"manifest.json")
    ds = DynamicInputDataset(cfg)
    # 取训练计划真实的步号、rank 和种子，连同 4 个正常对照走同一 loader。
    expected = {15282: (1, 3, 1899183140), 20760: (4, 5, 844937357),
                37642: (1, 3, 3337722221), 16701: (1, 2, 323043970)}
    plan = A6StepSampler(ds, cfg, 8, 0)
    cases = []
    controls = set()
    for r in plan.iter_records(15000, 40000):
        step, rank = r["global_step"]+1, r["rank"]
        if step in expected and expected[step][0] == rank:
            count, seed = expected[step][1:]
            require(r["source"] == "blendedmvs" and r["scene_idx"] == 11301, "计划场景不符")
        elif r["source"] in ("blendedmvs", "hypersim", "dl3dv") and r["source"] not in controls:
            controls.add(r["source"])
            count, seed = 1, r["sample_seed"]
        else:
            continue
        cases.append((step, r, count, seed))
    require(len(cases) == 7, "重放窗口缺失")

    class Slots(list):
        start_step, stop_steps = 15000, 40000

    slots = Slots([[(r["scene_idx"], 0, r["sample_seed"])] for _, r, _, _ in cases])
    loader = entry.training_loader(ds, batch_sampler=slots, num_workers=2)
    for (step, r, count, seed), slot, batch in zip(cases, slots, loader, strict=True):
        ids = batch["target_indices"].flatten().tolist()
        retries = json.loads(batch["retries"][0])
        path = ds.data_path[r["scene_idx"]]
        require(len(ids) == len(set(ids)) == 15 and batch["input_indices"].flatten().tolist() == ids[:10]
                and batch["scene_path"] == batch["planned_path"] == [path]
                and int(batch["sample_seed"].item()) == seed, "相机或路径不符")
        require(retries == [dict(attempt=i, path=path, reason="ValueError: "+entry.MISSING)
                            for i in range(1, count)], "重试记录不符")
        support = batch["target_depth_valid"].reshape(15, -1).sum(dim=1)
        require(bool((support == 0).all() if r["source"] == "dl3dv" else (support > 0).all()),
                "深度检查失败")
        original = ds[(slot[0][0], 0, seed)] if count > 2 else ds[slot[0]]
        for k, v in original.items():
            if torch.is_tensor(v):
                require(torch.equal(batch[k][0], v), "原始样本不匹配 "+k)
        print("PASS", step, r["rank"], r["source"], count, seed, int(support.min()), ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path)
    args = p.parse_args()
    if not unittest.main(argv=["167b"], exit=False).result.wasSuccessful():
        p.error("CPU 回归失败")
    if args.snapshot:
        replay(args.snapshot.resolve())
