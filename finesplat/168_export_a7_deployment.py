#!/usr/bin/env python3
"""从已选 A7 正式档导出端侧 EMA。端侧解码测试只在部署前强制。"""
import argparse
import json
from pathlib import Path

import torch

from a7_audit import device_probe
from a7_model import ACTIVATION, KEY, require, sha
from a7_probe import write
from a7_state import check_integrity, fingerprint


def export(checkpoint, device_report, out):
    report_sha = device_probe(device_report)
    report = json.loads(device_report.read_text(encoding="utf8"))
    require(sha(device_report)==report_sha, "端侧报告在检查期间变化")
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    check_integrity(ck)
    require(not ck["preflight"] and not ck["pending_first"] and ck["calibration"]
            and ck["step"] >= 5000, "需要已选的正式 A7 档")
    require(ck["ema"][KEY].shape == (368,1024) and "gaussian_decoder.1.bias" not in ck["ema"],
            "部署头布局不符")
    meta = dict(format="E6-2-A7-device-v1", activation=ACTIVATION, phase=ck["phase"],
                step=ck["step"], switch=ck["switch"], checkpoint_sha256=sha(checkpoint),
                report_sha256=report_sha, device=report["device"], build=report["build"],
                precision=report["precision"], ema_sha256=fingerprint(ck["ema"]))
    out.mkdir(parents=True,exist_ok=False)
    tmp = out/"ema.part"
    torch.save(dict(**meta, ema=ck["ema"]),tmp)
    loaded = torch.load(tmp, weights_only=True, map_location="cpu", mmap=True)
    require(fingerprint(loaded.pop("ema"))==meta["ema_sha256"] and loaded==meta, "部署重载不一致")
    del loaded
    tmp.replace(out/"ema.pt")
    write(out/"deployment.json",dict(**meta, file_sha256=sha(out/"ema.pt")))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","device-report","out"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    export(args.checkpoint,args.device_report,args.out)
    print(f"✅ 已验证端侧限幅及 EMA 重载 {args.out}")
