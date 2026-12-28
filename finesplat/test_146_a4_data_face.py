#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU 逻辑测试：146b 人脸掩码/子区、146 info.json 身份、23j 扁平/嵌套 WildRGB-D 布局。"""
from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m146 = load("_t_146", HERE / "146_prepare_a4_data.py")
m146b = load("_t_146b", HERE / "146b_annotate_a4_ue_face.py")
m23j = load("_t_23j", HERE / "23j_prepare_wildrgbd.py")


def _make_scene(root: Path):
    (root / "rgb").mkdir(parents=True, exist_ok=True)
    (root / "depth").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    (root / "rgb" / "00000.png").write_bytes(b"")
    (root / "depth" / "00000.png").write_bytes(b"")
    (root / "masks" / "00000.png").write_bytes(b"")
    (root / "cam_poses.txt").write_text("0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n", encoding="utf-8")
    (root / "metadata").write_text('{"w":4,"h":4,"K":[1,0,0,0,1,0,0,0,1]}', encoding="utf-8")


def test_identity_from_info() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "rawcase"
        (src / "images").mkdir(parents=True)
        (src / "info.json").write_text(
            json.dumps({"char_asset": "/Game/MetaHumans/Sook-ja/BP_Sook-ja MH"}), encoding="utf-8")
        ident, tag = m146.infer_identity(Path(td) / "scene" / "opencv_cameras.json",
                                         {"source": str(src)}, None)
        assert ident == "sook ja", ident
        assert tag == "info.json.char_asset", tag
        (src / "info.json").write_text(
            json.dumps({"character": {"char_path": "/Game/MetaHumans/Wallace/BP_Wallace MH"}}), encoding="utf-8")
        ident, tag = m146.infer_identity(Path(td) / "scene" / "opencv_cameras.json",
                                         {"source": str(src)}, None)
        assert ident == "wallace", ident
        assert tag == "info.json.character.char_path", tag


def test_146b_masks_and_mapping() -> None:
    assert m146b.selfcheck() == 0


def test_23j_flat_and_nested() -> None:
    with tempfile.TemporaryDirectory() as td:
        data = Path(td) / "data"
        # 新版扁平布局 <cat>/scenes + camera_eval_list.json
        for cat in ("apple", "cake"):
            _make_scene(data / cat / "scenes" / "scene_000")
            (data / cat / "camera_eval_list.json").write_text(
                json.dumps({"train": ["scenes/scene_000"], "val": []}), encoding="utf-8")
        assert m23j.discover_categories(str(data)) == ["apple", "cake"]
        assert m23j.cat_scenes_dir(str(data), "apple").endswith("apple/scenes")
        assert m23j.cat_split_file(str(data), "apple").endswith("camera_eval_list.json")
        # 旧版嵌套布局 <cat>/<cat>/scenes + nvs_list.json
        razor = data / "razor" / "razor"
        _make_scene(razor / "scenes" / "scene_000")
        (razor / "nvs_list.json").write_text(
            json.dumps({"train": ["scenes/scene_000"], "val": []}), encoding="utf-8")
        cats = m23j.discover_categories(str(data))
        assert cats == ["apple", "cake", "razor"], cats
        assert m23j.cat_scenes_dir(str(data), "razor").endswith("razor/razor/scenes")
        assert m23j.cat_split_file(str(data), "razor").endswith("razor/razor/nvs_list.json")


if __name__ == "__main__":
    test_identity_from_info()
    test_146b_masks_and_mapping()
    test_23j_flat_and_nested()
    print("✅ test_146_a4_data_face OK")
