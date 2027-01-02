#!/usr/bin/env python3
"""用户指定的 A7 40K 探索分支，只到 +2K。没有 §9 资格，不能用于正式 unlock。"""
import argparse
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, default_collate

import a7_probe as probe
import a7_switch as sw
from a7_model import require, sha
from a7_state import Run, fingerprint, rank_world, rates, restore_rng, rng_state

train = importlib.import_module("163_train_a7")
retry = importlib.import_module("163b_train_a7_blended")
K = 40000
PROTOCOL = "A7-user-selected-SH0-40000-exploratory-v1"
PARENTS = {
    "5000": "966ebfae33e27ac069901c248e94aa38835f01ba333a27661baa3c8fb8f96efc",
    "10000": "16a05622992d623a29eae9842f23f9f11605bf415ab70e454eb2f7858bfa68c1",
    "15000": "5b8c17250f91c49ab3289e60bd0cb7fc6d4d7c4218ac5b83e18d7740e76d339b",
    "20000": "418f3736d02752d8a4f8c920ea9b29e811c1d75d9cf8e1e71af927b56f4a463e",
    "25000": "cf1d234f74b25e09b23fbbe3fc850d0666cd4521f415cc986a9f79cb423f77cf",
    "30000": "bed1b2113a31c8a5044693a2f4de43162822a77b513ace3cc619593bd52f818d",
    "35000": "0d704c1fd7be65729cda8c05aebdd666369940ebed82192dcfe59c91f3d46536",
}
CALIBRATION = "59c416c9b0e09ee3f7f8990155cb53bd23c74b10e6ddbf8724d0c3e957a5b745"
# 演练的外层上限。ED 取全图极值，包括背景边界，另限有效掩码迁移比例。
PARAM = dict(dc=5e-5, direction=2.01e-8, shared=5e-6, geo=5e-6)
OUTPUT = dict(xyz=1., depth=1., image_offset=1., scale=.2, rotation=2., opacity=2.,
              point_alpha=.25, feature=.5, rgb=.5, alpha=.5, ed=256., ed_valid=.01,
              ray_alpha=.5, ray_ed=256., ray_ed_valid=.01)


def select(ck, digest):
    require(ck["step"] == K and ck["phase"] == "SH0" and ck["switch"] is None
            and not ck["preflight"] and ck["decision"] is None and len(ck["rng"]) == 8,
            "只接受正式 40K SH0")
    require(ck["parents"] == PARENTS, "SH0 父档不符")
    require(ck["config"]["manifest"] == retry.MANIFEST and ck["calibration"]["sha256"] == CALIBRATION,
            "清单或三系数不符")
    bad, _ = importlib.import_module("166_decide_a7").health(
        dict(health=ck["health"], step=K, joint_lr=ck["config"]["recipe"]["a7.joint_dc_lr"]))
    require(not bad, f"SH0 训练异常 {bad}")
    return dict(protocol=PROTOCOL, step=K, sha256=digest, eligible=False, prior="15K ROLLBACK",
                entry=sha(__file__), loader=sha(retry.__file__), parents=ck["parents"].copy(),
                reason="User selected 40K for a parallel SH1 trial while SH0 evaluation runs")


def preset(digest, trials):
    require(len(trials) == 2, "缺少两次独立演练")
    caps = dict(sha256=digest, basis="two independent same-batch rehearsals at K+1",
                parameters=PARAM.copy(), outputs=OUTPUT.copy())
    for name, cap in PARAM.items():
        delta = max(t["changes"][name] for t in trials)
        require(0 < delta <= cap, f"演练参数漂移 {name} {delta}")
        caps["parameters"][name] = min(cap, delta * 1.1 + 1e-10)
    for name, cap in OUTPUT.items():
        key = "mean" if name.endswith("_valid") else "max"
        delta = max(t[label][name][key] for t in trials for label in ("model", "ema"))
        require(0 <= delta <= cap, f"演练输出漂移 {name} {delta}")
        caps["outputs"][name] = min(cap, delta * 1.1 + (1e-6 if key == "mean" else 1e-5))
    sw.validate_limits(caps, digest)
    return caps


def reload_run(Model, run, device, path):
    # 每次独立 mmap，避免 AdamW.step 与待验档共享 CPU tensor。
    other = Run.resume(Model(run.cfg).to(device), run.cfg, run.identity, train.load(path))
    other.model._a6_weights.update(run.model._a6_weights)
    return other


def first_signature(inputs, row):
    return fingerprint((inputs, row["render"], row["loss"], row["lr"], row["stats"]["bg"], rng_state()))


def rehearse(run, Model, device, initial, pair, inputs, policy, out):
    initial_state = fingerprint(run.state())
    trials, signatures = [], []
    saved = rng_state()
    for index in range(2):
        clone = reload_run(Model, run, device, initial)
        require(fingerprint(clone.state()) == initial_state, "演练未继承同一档")
        clone.unlock(K, policy)
        net = sw.wrap(clone)
        restore_rng(saved)
        row = sw.advance(clone, net, inputs)
        signatures.append(first_signature(inputs, row))
        report = sw.first_step(clone, train.load(initial), pair, Model, train.diagnostic_model,
                               device, dict(parameters=PARAM, outputs=OUTPUT), row)
        probe.write(out/f"trial_{index}.json", report)
        trials.append(report)
        del clone, net
    require(signatures[0] == signatures[1] and initial_state == fingerprint(run.state()),
            "演练前向、背景、RNG 或原档不一致")
    limits = preset(policy["sha256"], trials)
    expected = [signatures[0]] * rank_world()[1]
    if len(expected) > 1:
        dist.all_gather_object(expected, signatures[0])
    decision = dict(policy, limits=limits, trials=fingerprint(trials), signatures=expected)
    probe.write(out/"exploration.json", decision)
    restore_rng(saved)
    return decision


def gradients(run):
    return {name: p.grad.detach() for name, p in run.model.named_parameters() if p.grad is not None}


def compare_gradients(online, replay, control):
    """按参数组记录同一输入重复反向噪声。CPU 路径和无噪声的组必须完全一致。"""
    a, b = gradients(online), gradients(replay)
    require(a.keys() == b.keys() == control.keys(), "梯度缺失")
    groups = {}
    for name, p in online.model.named_parameters():
        if name in a:
            key = ("direction" if p is online.head.direction else "dc" if p is online.head.dc
                   else "geo" if p is online.head.geo else "shared")
            groups.setdefault(key, []).append(name)
    require(set(groups) == set(PARAM), "缺少 SH1 梯度组")
    report = {}
    for key, names in groups.items():
        rows = []
        for n in names:
            x, y, z = a[n], b[n], control[n]
            norms = [v.norm().double().square() for v in (x, y, z)]
            for d in (x-y, x-z, y-z):
                norms.extend([d.abs().amax(), d.norm().double().square()])
            rows.append(torch.stack(norms))
        m = torch.stack(rows)
        scale = float(m[:, :3].sum(0).min().sqrt())
        require(scale > 0 and torch.isfinite(m).all(), "梯度异常 "+key)
        values = {}
        for j, tag in enumerate(("online_replay", "online_control", "control_replay")):
            values[tag] = dict(max=float(m[:, 3+2*j].max()),
                               rel_l2=float(m[:, 4+2*j].sum().sqrt())/scale)
        report[key] = values
    return report


def check_noise(report, cuda):
    for key, values in report.items():
        ctrl = values["control_replay"]
        for name, row in values.items():
            require(0 <= row["max"] <= (1e-4 if cuda else 0)
                    and 0 <= row["rel_l2"] <= (1e-3 if cuda else 0), f"{key} {name} 超限 {row}")
            for field in ("max", "rel_l2"):
                require(row[field] <= 5*ctrl[field], f"{key} {name} 无重复反向依据 {row} {ctrl}")


def exact_update(run, Model, device, path):
    clone = reload_run(Model, run, device, path)
    require(clone.step+1 == run.step and clone.switch == run.switch, "重放步号错误")
    grads = gradients(run)
    for name, p in clone.model.named_parameters():
        if name in grads:
            p.grad = grads[name].clone()
    lr = rates(run.cfg.a7, run.step, run.switch)
    for group in clone.opt.param_groups:
        group["lr"] = lr[group["name"]]
    clone.opt.step()
    clone.update_ema()
    clone.step += 1
    return fingerprint(clone.state())


def restart(run, Model, device, path, inputs, row, prior, report_path):
    saved = rng_state()
    report = dict(step=run.step, status="blocked", state=fingerprint(run.state()))
    try:
        clone = reload_run(Model, run, device, path)
        net = sw.wrap(clone)
        initial = train.load(path)["rng"][rank_world()[0]]
        restore_rng(initial)
        require(prior == fingerprint((clone.state(), rng_state(), inputs)), "恢复前状态/随机数/下一批不一致")
        # 独立重复一次同档反向，不推进时钟。
        clone.model.set_training_step(run.step)
        clone.opt.zero_grad(set_to_none=True)
        cuda = clone.head.dc.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            out = net(*inputs)
            loss = out.loss_metrics.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(clone.model.parameters(), clone.cfg.training.grad_clip_norm)
        control = {k:v.clone() for k,v in gradients(clone).items()}
        signature = first_signature(inputs, dict(render=fingerprint(out.render), loss=float(loss.detach()),
                                                lr=row["lr"], stats=clone.model._a6_last_stats))
        del out, loss
        restore_rng(initial)
        again = sw.advance(clone, net, inputs)
        require(signature == first_signature(inputs, again) == row["signature"], "前向/背景/LR/RNG 不一致")
        report.update(prior=prior, signature=signature, replay=fingerprint(clone.state()),
                      gradients=compare_gradients(run, clone, control))
        del control, net
        check_noise(report["gradients"], cuda)
        # 分别把两组实际裁剪梯度注入新恢复的模型，逐位验证参数、EMA、矩、时钟和调度。
        for name, obj in (("state", run), ("replay", clone)):
            report[name+"_expected"] = exact_update(obj, Model, device, path)
            require(report[name] == report[name+"_expected"], "AdamW/EMA 重放失败 "+name)
        if not cuda or all(g["online_replay"]["max"] == 0 for g in report["gradients"].values()):
            require(report["state"] == report["replay"], "同梯度下恢复不一致")
        report["status"] = "ok"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        restore_rng(saved)
        probe.write(report_path, report)

def verify_lock(run, sampler):
    lock = run.lock
    require(sha(lock["initial"]) == lock["checkpoint"] and sha(lock["report"]) == lock["sha256"] == CALIBRATION,
            "1K 完整档/标定报告已变")
    weights = train.calibration.verify(lock["report"], sampler,
                                       dict(identity=run.identity, checkpoint=lock["checkpoint"]),
                                       run.cfg.training.a6_input_distance_weight)
    require(weights == lock["weights"], "标定不一致")
    train.verify_lock(weights)
    run.model._a6_weights.update({k+"_weight":v for k,v in weights.items()})


def verify_resume(run, policy):
    dec = run.decision
    require(run.switch == K and K <= run.step <= K+2
            and run.parents == {**policy["parents"], str(K):policy["sha256"]}
            and all(dec.get(k) == v for k,v in policy.items())
            and len(dec["signatures"]) == rank_world()[1], "恢复档并非本次探索分支")
    sw.validate_limits(dec["limits"], policy["sha256"])
    for section, caps in (("parameters", PARAM), ("outputs", OUTPUT)):
        require(all(dec["limits"][section][k] <= v for k,v in caps.items()), "演练限值超过硬上限")


def execute(a, cfg, device):
    from src.commands.train import build_input_target_dicts as prepare
    from src.datasets.dynamic_dataset import DynamicInputDataset
    rank, world = rank_world()
    Original, Model = train.classes(a.repo)
    ds = DynamicInputDataset(cfg)
    sampler = train.A6StepSampler(ds, cfg, world, rank)
    importlib.import_module("164_prepare_a7_data").verify(sampler.manifest, a.list.read_text().splitlines())
    ident = train.identity(cfg, a.repo)
    _, item = train.fixed_windows(sampler)[0]
    sample = ds[item]
    pair = prepare(default_collate([sample]), device)
    ident["fixed"] = train.calibration.checked_window(sampler, sample, "hypersim", item, 0)
    original = train.load(a.source)
    require(sha(a.source) == a.sha256 and original["config"]["a2"] in train.A2_DIGESTS,
            "指定 40K 摘要或 A2 来源不符")
    policy = select(original, a.sha256)
    start = a.resume or a.source
    if a.resume:
        train.check_integrity(original)
    del original
    args = argparse.Namespace(mode="sh1" if a.resume else "unlock", resume=start)
    run, _, _ = train.initialize(args, cfg, Original, Model, pair, ident, device)
    probe.write(a.out/"identity.json", ident)
    verify_lock(run, sampler)
    end = train.plan(args.mode, run.step, run.switch, cfg.a7)
    require(end == K+2000, "本入口仅允许首段")
    train_ds = retry.SameScene(ds)
    sampler.set_start_step(run.step)
    sampler.stop_steps = end
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=cfg.training.num_workers,
                        generator=torch.Generator().manual_seed(777+rank), pin_memory=True)
    previous = start
    if a.resume:
        verify_resume(run, policy)
        net = sw.wrap(run)
    else:
        require(run.step == K and run.switch is None, "SH0 档错误")
        # 从同一计划单独取演练批次，不消费正式 loader；恢复进入本段时的各卡 RNG。
        seed = rng_state()
        trial = prepare(default_collate([train_ds[next(iter(sampler))[0]]]), device)
        restore_rng(seed)
        decision = rehearse(run, Model, device, start, pair, trial, policy, a.out)
        del trial
        run.parents[str(K)] = a.sha256
        run.health = {}
        net = sw.boundary(run, pair, Model, a.out/"switch.json", device, decision,
                          train.diagnostic_model, train.gradient_probe)
        previous = a.out.parent/"T2.pt"
        run.save(previous)
    restore_rng(train.load(previous)["rng"][rank])
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (a.out/"steps.jsonl").open("x", encoding="utf8") as log:
        for batch in loader:
            step = run.step + 1
            inputs = prepare(batch, device)
            if step <= K+2:
                prior = fingerprint((run.state(), rng_state(), inputs))
            row = sw.advance(run, net, inputs)
            row.update(rank=rank, run=str(a.out.parent), elapsed=time.monotonic()-t0,
                       peak_bytes=torch.cuda.max_memory_allocated(), scene=batch["scene_path"],
                       retries=batch["retries"], seed=batch["sample_seed"].tolist(),
                       indices=batch["target_indices"].flatten().tolist())
            train.audit.replay(row, rank)
            if step <= K+2:
                row["signature"] = first_signature(inputs, row)
                if step == K+1:
                    require(row["signature"] == run.decision["signatures"][rank], "正式首步与演练前向不符")
                    report = sw.first_step(run, train.load(previous), pair, Model, train.diagnostic_model,
                                           device, run.decision["limits"], row)
                    probe.write(a.out/"T3.json", report)
                saved = rng_state()
                rec = next(r for r in sampler.iter_records(step-1, step) if r["rank"] == rank)
                rebuilt = train_ds[(rec["scene_idx"], 0, rec["sample_seed"])]
                require(batch["scene_path"] == [rebuilt["scene_path"]], "重放场景错误")
                rebuilt = prepare(default_collate([rebuilt]), device)
                restore_rng(saved)
                restart(run, Model, device, previous, rebuilt, row, prior, a.out/f"restart_{step}.json")
                del rebuilt
                run.check_sync()
            run.observe(row)
            log.write(json.dumps(row, allow_nan=False)+"\n")
            log.flush()
            if step <= K+2 or step == end:
                previous = a.out.parent/train.ckpt_name(step)
                run.save(previous)
            if rank == 0 and (step <= K+2 or step % 20 == 0):
                print(f"✅ {step}/{end} loss={row['loss']:.6f}", flush=True)
    require(run.step == end, "未完成探索首段")
    probe.write(a.out/"done.json", dict(step=end, phase="SH1", rank=rank, protocol=PROTOCOL))


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--explore-40k", action="store_true", required=True)
    for field in ("repo", "manifest", "list", "out", "source", "resume"):
        p.add_argument("--"+field, type=lambda s:Path(s).resolve(), required=field!="resume")
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    require((a.repo/".a6-isolated").is_file(), "需要独立 158 副本")
    cfg = OmegaConf.load(train.CONFIG)
    train.validate(cfg)
    cfg.data.data_path, cfg.data.a6_manifest = str(a.list), str(a.manifest)
    sys.path.insert(0, str(a.repo))
    os.chdir(a.repo)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    rank, world = rank_world()
    require(world == 8, "必须使用八卡")
    a.out = a.out/f"rank{rank}"
    a.out.mkdir(parents=True, exist_ok=False)
    random.seed(777)
    np.random.seed(777)
    torch.manual_seed(777)
    torch.backends.cuda.matmul.allow_tf32 = cfg.training.use_tf32
    try:
        execute(a, cfg, device)
    except Exception as exc:
        probe.write(a.out/"failure.json", dict(error=str(exc), rank=rank, protocol=PROTOCOL))
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
