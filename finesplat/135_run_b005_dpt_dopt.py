#!/usr/bin/env python3
"""Run Huawei DOPT Quant_INT8-8 on the B005 DPT segments.

The WSL DOPT install lives under /home/velvet/Ascend/harmony_tools/tools_dopt
and must run with the mvp conda Python plus the isolated onnx/onnxruntime
packages in /home/velvet/dopt_pydeps.  This wrapper keeps that environment
detail out of the shell and lets us test exclusion of a single quantized node.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", default="/home/velvet/b005_onnx")
    ap.add_argument("--stem", default="b005_k9050_v10_r768")
    ap.add_argument("--calib-dir", default="/home/velvet/b005_dpt_calib")
    ap.add_argument("--out-dir", default="/home/velvet/b005_dpt_calib")
    ap.add_argument("--part", choices=["p4", "p5", "both"], default="both")
    ap.add_argument("--p5-raw", action="store_true",
                    help="p5 用 136 号截断出的纯 DPT raw 图（p5_raw.onnx，输出 g_raw，无相机输入）")
    ap.add_argument("--exclude", action="append", default=[],
                    help="weight name to add to DOPT exclude_op")
    ap.add_argument("--device-index", default="0")
    args = ap.parse_args()

    sys.path.insert(0, "/home/velvet/dopt_pydeps")
    sys.path.insert(0, "/home/velvet/Ascend/harmony_tools/tools_dopt/dopt_onnx_py3")
    from dopt import dopt

    calib = Path(args.calib_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = ["p4", "p5"] if args.part == "both" else [args.part]

    for part in parts:
        cfg_stem = "p5_raw" if (part == "p5" and args.p5_raw) else part
        src_cfg = calib / f"{cfg_stem}_config.prototxt"
        cfg = out_dir / f"{part}_config.prototxt"
        text = src_cfg.read_text(encoding="utf-8")
        if args.exclude:
            lines = [f"exclude_op: '{name}'" for name in args.exclude]
            text = text.replace("strategy: 'Quant_INT8-8'",
                                "strategy: 'Quant_INT8-8'\n" + "\n".join(lines), 1)
        cfg.write_text(text, encoding="utf-8")

        if part == "p5" and args.p5_raw:
            model = calib / "p5_raw.onnx"
        else:
            model = Path(args.onnx_dir) / f"{args.stem}_{part}_dpt_{'a' if part == 'p4' else 'b'}_v1.onnx"
        if not model.is_file():
            raise SystemExit(f"missing ONNX: {model}")
        output = out_dir / f"{part}_int8.onnx"
        compress = out_dir / f"{part}_conf"
        import onnx
        graph = onnx.load(str(model), load_external_data=False).graph
        shapes = {x.name: [d.dim_value for d in x.type.tensor_type.shape.dim] for x in graph.input}
        if any(d <= 0 for dims in shapes.values() for d in dims):
            raise SystemExit(f"❌ expected static shapes: {shapes}")
        input_shape = ";".join(f"{k}:" + ",".join(map(str, v)) for k, v in shapes.items())
        del graph
        if part == "p4":
            out_nodes = "r2out"
        elif args.p5_raw:
            out_nodes = "g_raw"
        else:
            out_nodes = "xyz;feature;scale;rotation;opacity"

        argv = [
            "dopt", "--framework", "5", "-m", "0",
            "--model", str(model),
            "--cal_conf", str(cfg),
            "--output", str(output),
            "--input_shape", input_shape,
            "--out_nodes", out_nodes,
            "--compress_conf", str(compress),
            "--device_idx", args.device_index,
        ]
        print(f"🚀 [135] DOPT {part}: {model} -> {output}")
        dopt.main(argv)
        print(f"  ✅ {output} ({output.stat().st_size} B), conf={compress}")


if __name__ == "__main__":
    main()
