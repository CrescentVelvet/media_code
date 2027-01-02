#!/usr/bin/env python3
"""A7 SH0 15K→40K 的独立入口，沿用冻结的 163 和同场抽窗种子序列。"""
import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from torch.utils.data import DataLoader, Dataset

from a6_data import fetch
from a6_step_sampler import stable_seed
from a7_model import require, sha

MISSING = "missing usable depth in selected 10+5"
MANIFEST = "2b9d051bba8746866dbb06d547d03360d126a672936a28ddc05dd4cba81e1c89"
LIMIT = 6


class SameScene(Dataset):
    """只包裹正式联合训练的取数。原版标定、固定窗和评测都不经过此处。"""

    def __init__(self, dataset):
        require(dataset.a6_mode and dataset.config.a7, "需要 A7 加载器")
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        ds = self.dataset
        idx, bucket, seed = item
        path = ds.data_path[idx]
        if ds.a6_scene_meta[os.path.abspath(str(path))]["source"] != "blendedmvs":
            return ds[item]

        misses = []
        # 记录取窗的原始异常，不从 fetch 的汇总字符串反推错误类型。
        def draw(key):
            ds._a6_sample_seed = proxy._a6_sample_seed
            try:
                return ds._getitem_fn(key)
            except ValueError as exc:
                if type(exc) is ValueError and exc.args == (MISSING,):
                    misses.append(dict(attempt=len(misses)+1, path=path,
                                       reason="ValueError: "+MISSING))
                raise

        proxy = SimpleNamespace(config=ds.config, data_path=ds.data_path,
                                a6_scene_meta=ds.a6_scene_meta, _getitem_fn=draw)
        try:
            # fetch 保留原来两次机会、异常处理、随机状态恢复及日志。
            return fetch(proxy, item, attempts=2)
        except RuntimeError:
            if len(misses) != 2:
                raise
        for attempt in range(2, LIMIT):
            derived = stable_seed(seed, attempt) % 2**32
            try:
                batch = fetch(proxy, (idx, bucket, derived), attempts=1)
            except RuntimeError as exc:
                if len(misses) != attempt+1:
                    raise
                if attempt+1 == LIMIT:
                    raise RuntimeError(f"A7 exhausted {path} seed={seed}: {misses}") from exc
                continue
            require(batch["planned_path"] == batch["scene_path"] == path and
                    int(batch["sample_seed"]) == derived, "A7 同场恢复失败")
            batch["retries"] = json.dumps(misses)
            print(f"A7 BlendedMVS depth retry {path} seed={seed} draw={attempt+1} actual={derived}",
                  flush=True)
            return batch
        raise AssertionError("invalid A7 retry limit")


def training_loader(dataset, *, batch_sampler, **kwargs):
    require(15000 <= batch_sampler.start_step < batch_sampler.stop_steps <= 40000,
            "仅允许 15K 至 40K SH0 续训")
    require(sha(dataset.config.data.a6_manifest) == MANIFEST, "需要正式 Wild46 清单")
    return DataLoader(SameScene(dataset), batch_sampler=batch_sampler, **kwargs)


def main():
    require(sys.argv[1:2] == ["sh0"], "163b 仅支持 sh0")
    train = importlib.import_module("163_train_a7")
    print(f"A7 SH0 BlendedMVS max_draws={LIMIT} entry_sha256={sha(Path(__file__))}", flush=True)
    # 只替换 163 创建正式训练 loader 的工厂，沿用原版 identity、恢复及标定校验。
    with patch.object(train, "DataLoader", training_loader):
        train.main()


if __name__ == "__main__":
    main()
