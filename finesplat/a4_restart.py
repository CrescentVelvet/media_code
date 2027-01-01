"""A4 200→201 restart checks, shared by verification and the H100 formal admission gate."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
import pickle
import random

import numpy as np
import torch

VERSION = "A4-layered-restart-v2"
# Only the archived 134300334 reference predates capture of probe RNG/render digests.
LEGACY = "dfa0991b040ac5d1bae183c7f42284778e6b740b9e575e1bd6834be4a741a880"
# A4 full-geometry post-clip gradients, not A7's 49,152 DC elements.
MAX_ABS, MAX_REL, MAX_OUTSIDE = 6e-4, 4e-3, 4e-4
GROUPS = {"s3_adapters", "stage3", "dpt", "decoder_ln", "geom_rows"}
COUNTS = dict(ue=400, hypersim=500, gobjaverse=300, blendedmvs=200, wildrgbd=200)


def require(ok, msg):
    if not ok:
        raise ValueError(f"A4 200→201: {msg}")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rng_digest(device):
    streams = [random.getstate(), np.random.get_state(), torch.get_rng_state().numpy()]
    if device.type == "cuda":
        streams.append(torch.cuda.get_rng_state(device).cpu().numpy())
    return hashlib.sha256(pickle.dumps(streams, protocol=4)).hexdigest()


def begin_probe(seed_probe, rank, device):
    # First gsplat render lazily imports rich.style, which draws getrandbits(24)
    # for its ID counter. Finish that one-time work before seeding either path.
    if device.type == "cuda":
        importlib.import_module("gsplat.cuda._backend")
    seed_probe(201, rank)
    return {"before": rng_digest(device)}


def gradient_stats(online, replay, control):
    require(online.keys() == replay.keys() == control.keys() and online, "gradient keys")
    seq = [online, replay, control]
    labels = ("online_replay", "online_control", "control_replay")
    pairs = ((0, 1), (0, 2), (2, 1))
    stats = {k: dict(max_abs=0., changed=0, squared=0.) for k in labels}
    norms = [0., 0., 0.]
    excess = 0.
    count = 0
    for name in online:
        a, b, c = values = [g[name] for g in seq]
        require(a.shape == b.shape == c.shape and all(t.dtype == torch.float32 for t in values),
                f"gradient shape/type {name}")
        count += a.numel()
        for i, t in enumerate(values):
            norms[i] += float(t.square().sum(dtype=torch.float64))
        for label, (i, j) in zip(labels, pairs):
            delta = values[i] - values[j]
            s = stats[label]
            peak = float(delta.abs().max())
            require(math.isfinite(peak), f"nonfinite gradient {name}")
            if peak > s["max_abs"]:
                s.update(max_abs=peak, worst=name)
            s["squared"] += float(delta.square().sum(dtype=torch.float64))
            s["changed"] += int(delta.count_nonzero())
        outside = torch.maximum(torch.minimum(b, c) - a, a - torch.maximum(b, c))
        excess = max(excess, float(outside.max()))
    require(all(math.isfinite(n) and n > 0 for n in norms), "invalid gradient norm")
    for label, (i, j) in zip(labels, pairs):
        s = stats[label]
        s["relative_l2"] = math.sqrt(s.pop("squared") / min(norms[i], norms[j]))
    return dict(pairs=stats, outside_control=excess, elements=count)


def check_noise(stats, cuda):
    pairs = stats["pairs"]
    require(set(pairs) == {"online_replay", "online_control", "control_replay"}, "missing control")
    for k, s in pairs.items():
        n = s["changed"]
        require(0 <= n <= stats["elements"] and (cuda or n == 0)
                and (n == 0) == (s["max_abs"] == 0) == (s["relative_l2"] == 0)
                and 0 <= s["max_abs"] <= MAX_ABS and 0 <= s["relative_l2"] <= MAX_REL,
                f"gradient drift {k} {s}")
    require(0 <= stats["outside_control"] <= MAX_OUTSIDE, "outside repeat interval")
    # Absolute caps alone cannot justify a drift that is absent in the control.
    ctrl = pairs["control_replay"]
    for k in ("online_replay", "online_control"):
        s = pairs[k]
        require(s["relative_l2"] <= 1.5 * ctrl["relative_l2"] and s["max_abs"] <= 2 * ctrl["max_abs"],
                f"gradient drift not supported by repeat {k}")


def check_step(opt, step, lr):
    params = [p for g in opt.param_groups for p in g["params"]]
    require(len(params) == len(set(params)) == len(opt.state) and set(params) == set(opt.state),
            "AdamW membership")
    require(all(g["lr"] == lr for g in opt.param_groups), "AdamW learning rate")
    for p, st in opt.state.items():
        require(set(st) == {"step", "exp_avg", "exp_avg_sq"} and st["step"].device.type == "cpu"
                and st["step"].item() == step and all(st[k].shape == p.shape and st[k].dtype == p.dtype
                and st[k].device == p.device for k in ("exp_avg", "exp_avg_sq")), "AdamW clock/moments")


def expected_update(train, src, spec, model, grads, step, lr):
    """Independently rebuild AdamW on fresh tensors. Do not mutate the actual replay or the archive."""
    core = train.a4
    raw = torch.load(src / "resume.pt", map_location="cpu", weights_only=False, mmap=True)
    require(raw["format"] == "E6-2-A4-resume-v1" and raw["spec"] == spec and raw["step"] == step - 1,
            "wrong resume")
    params = core.trainable_named_params(model)
    require(params.keys() == grads.keys() == raw["current"].keys() == raw["ema"].keys(), "parameter names")
    keys = {id(p): k for k, p in params.items()}
    tensors, ema = {}, {}
    for k, p in params.items():
        w, e = raw["current"][k], raw["ema"][k]
        require(w.shape == e.shape == p.shape == grads[k].shape and w.dtype == e.dtype == p.dtype == grads[k].dtype,
                f"state layout {k}")
        tensors[k] = torch.nn.Parameter(w.to(p.device, copy=True))
        ema[k] = e.to(p.device, copy=True)
    template = core.make_optimizer(model)
    old = raw["opt"]
    ref = template.state_dict()["param_groups"]
    require(len(old["param_groups"]) == len(ref), "AdamW groups")
    groups = []
    for group, a, b in zip(template.param_groups, old["param_groups"], ref):
        require({k: v for k, v in a.items() if k != "lr"} == {k: v for k, v in b.items() if k != "lr"},
                "AdamW group order/hyperparameters")
        groups.append({"params": [tensors[keys[id(p)]] for p in group["params"]]})
    opt = torch.optim.AdamW(groups)
    opt.load_state_dict(old)
    check_step(opt, step - 1, core.LR_PEAK_DEFAULT * core.lr_factor(step - 1, spec["schedule_steps"]))
    for g in opt.param_groups:
        g["lr"] = lr
    for k, p in tensors.items():
        p.grad = grads[k].to(p.device, copy=True)
    opt.step()
    check_step(opt, step, lr)
    with torch.no_grad():
        for k, p in tensors.items():
            ema[k].mul_(core.EMA_DECAY_DEFAULT).add_(p, alpha=1. - core.EMA_DECAY_DEFAULT)
    return dict(parameters=core.state_sha256(tensors), ema=core.state_sha256(ema), adam=train._opt_state_hash(opt))


def valid_update(update):
    return set(update) == GROUPS and all(0 < v[k] < math.inf for v in update.values() for k in ("l2", "max_abs"))


def validate_report(r, exp, legacy):
    require(r["version"] == VERSION and r["ok"] is True and r["from_step"] == 200 and r["to_step"] == 201
            and r["world"] == 8 and r["cuda"] is True and r["legacy"] is legacy, "invalid report")
    require(r["lr"] == exp["lr"] and r["starts"] == exp["starts"] and r["losses"] == exp["losses"]
            and len(r["starts"]) == len(r["losses"]) == len(r["traces"]) == len(exp["descriptors"]) == 8,
            "pre-state/loss")
    require(all(x["steps"] == [200] and x["step_count"] == 107 and x["step_devices"] == ["cpu"]
                for x in r["starts"]) and r["clocks_after"] == [[201]] * 8, "optimizer clocks")
    require(r["traces"] == r["control_traces"] and (legacy or r["traces"] == exp["traces"]),
            "RNG/forward mismatch")
    for desc, t in zip(exp["descriptors"], r["traces"]):
        require(all(len(t[k]) == 64 for k in ("before", "after", "gaussians")), "trace missing")
        if desc["source"] in ("ue", "hypersim"):
            require(len(t["render"]) == 64, "render trace missing")
    require(r["noise"]["elements"] == 224880128, "gradient count")
    check_noise(r["noise"], r["cuda"])
    online = dict(parameters=exp["param_hash"], ema=exp["ema_hash_ranks"][0], adam=exp["opt_state_hash"])
    require(exp["ema_hash_ranks"] == [online["ema"]] * 8 and exp["param_hashes_ranks"] == [online["parameters"]] * 8
            and r["online_expected"] == online and r["replay_expected"] == r["replay"]
            and r["after_ranks"] == [r["replay"]] * 8, "independent AdamW/EMA update mismatch")
    require(r["noise"]["pairs"]["online_replay"]["changed"] or online == r["replay"],
            "equal gradients, different updates")
    require(all(set(s["group_grad_norms"]) == GROUPS and all(0 < v < math.inf for v in s["group_grad_norms"].values())
                and valid_update(s["update"]) for s in (r, exp)) and r["frozen_ok"] == [True] * 8,
            "inactive group or frozen change")


def verify_201(train, src, dest, model, opt, ema, spec, dataset, cfg, cal, base, buffers, frozen_hash,
               device, rank, world):
    core = train.a4
    exp_file = src / "continuation_expectation.json"
    exp = read(exp_file)
    legacy = sha(exp_file) == LEGACY
    require(world == exp["world"] == len(exp["descriptors"]) == 8 and exp["from_step"] == 200
            and exp["to_step"] == 201 and spec["schedule_steps"] == 60000 and spec["stop_steps"] == 200,
            "wrong reference")
    require((legacy and exp["format"] == "E6-2-A4-continuation-v1")
            or (not legacy and exp["format"] == "E6-2-A4-continuation-v2"), "unrecognized reference")
    lr = core.LR_PEAK_DEFAULT * core.lr_factor(201, 60000)
    require(exp["lr"] == lr, "wrong step 201 learning rate")
    desc = exp["descriptors"][rank]
    sample = dataset.load_descriptor(desc, load_target_images=False, eval_mode=False)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in train.collate_a4(sample).items()}
    before = train._continuation_start(model, opt, ema, batch)
    starts = train._gather_obj(before)
    require(starts == exp["starts"] and before["steps"] == [200] and before["step_count"] == len(ema) == 107,
            "start state or batch mismatch")
    check_step(opt, 200, core.LR_PEAK_DEFAULT * core.lr_factor(200, 60000))

    def run(control):
        trace = begin_probe(train._seed_probe, rank, device)
        grads = {} if rank == 0 else None
        row = train.train_one_step(model, opt, ema, batch, 201, 60000, cal, cfg, world,
                                   capture_update=not control, probe_grads=grads,
                                   backward_only=control, probe_trace=trace)
        trace["after"] = rng_digest(device)
        require(row["lr"] == lr, "scheduled learning rate")
        losses = train._gather_obj({"loss": row["loss"], "raw": row["raw"]})
        require(losses == exp["losses"], "online vs restored losses")
        return row, train._gather_obj(trace), grads, losses

    _, control_traces, control, _ = run(True)
    require(train._continuation_start(model, opt, ema, batch) == before, "control mutated state")
    row, traces, actual, losses = run(False)
    check_step(opt, 201, lr)
    after = train._continuation_start(model, opt, ema, batch)
    require(after["batch"] == before["batch"], "batch mutated")
    post = {k: after[k] for k in ("parameters", "ema", "adam")}
    ranks = train._gather_obj(post)
    fr = core.verify_frozen_state(model, base, buffers)
    frozen_ok = train._gather_obj(fr["ok"] and fr["frozen_param_sha256"] == frozen_hash)
    r = dict(version=VERSION, ok=False, from_step=200, to_step=201, lr=lr, world=world, legacy=legacy,
             cuda=device.type == "cuda", starts=starts, traces=traces, control_traces=control_traces,
             input_hashes=dict(init_sha256=spec["init_sha256"], **{k: spec["hashes"][k]
                               for k in ("config", "manifest", "calibration")}),
             losses=losses, replay=post, after_ranks=ranks, frozen_ok=frozen_ok, update=row["update"],
             clocks_after=train._gather_obj(after["steps"]),
             group_grad_norms=row["synced_group_grad_norms"], frozen_param_sha256=frozen_hash)
    error = None
    if rank == 0:
        try:
            online = torch.load(src / "continuation_gradients.pt", weights_only=True, map_location="cpu")
            require(core.state_sha256(online) == exp["gradient_hash"], "online gradient digest")
            r["noise"] = gradient_stats(online, actual, control)
            del control
            r["online_expected"] = expected_update(train, src, spec, model, online, 201, lr)
            r["replay_expected"] = expected_update(train, src, spec, model, actual, 201, lr)
            validate_report(dict(r, ok=True), exp, legacy)
            r["ok"] = True
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            r["error"] = error
        core.write_json(dest / "restart_201.json", r)
    error = train._broadcast_obj(error, 0)
    require(error is None, error)
    return train._broadcast_obj(r, 0)


def entries(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_source(src):
    """Validate training evidence without reading or writing any old acceptance marker."""
    ref = src / "continuation_expectation.json"
    exp = read(ref)
    legacy = sha(ref) == LEGACY
    if legacy:
        require(sha(src / "preflight.json") == "9c558d35df46ef97d5564104fae2f78468ce25ad1e985dec182b4ff6e5356699"
                and sha(src / "snapshot/144_train_a4.py") == "37f43f183540515bf2a83d62ee44a1c253badac7703e4fb649142f527a379046",
                "legacy source identity")
    else:
        require(exp["format"] == "E6-2-A4-continuation-v2" and len(exp["traces"]) == 8,
                "reference lacks original RNG/render digests")
    for name in ("resume.pt", "ckpt_0000000000000200.pt", "continuation_gradients.pt", "reference_common.pt"):
        require((src / name).stat().st_size > 0, f"missing {name}")
    pre, cal = read(src / "preflight.json"), read(src / "calibration.json")
    require(pre["status"] == "ok" and pre["world"] == len(pre["results"]) == 8
            and pre["trainable"]["total"] == 224880128 and pre["calibration"] == cal,
            "preflight/calibration")
    require(set(cal["coefficients"]) == {"input_distance", "target_depth", "target_coverage", "face_front"}
            and all(0 < x < math.inf for x in cal["coefficients"].values()), "invalid coefficients")
    require({x["source"] for x in pre["results"]} == set(COUNTS), "preflight sources")
    for i, x in enumerate(pre["results"]):
        require(x["rank"] == i and x["frozen_initial"]["ok"] and x["preflight_step1"]["post_frozen_ok"]
                and all(v == 0 for v in x["step0_geometry_max_abs_vs_ref"].values())
                and all(v == 0 for v in x["token_max_abs_vs_ref"].values())
                and valid_update(x["preflight_step1"]["update"]), "preflight rank")
    require(all(pre["results"][0]["negative_controls"].values()), "negative controls")
    frozen = entries(src / "frozen_checks.jsonl")
    require([x["step"] for x in frozen] == [0, 1, 100, 200], "frozen check steps")
    for x in frozen:
        require(x["all_ranks_ok"] and x["sh_max_abs"] == x["token_max_abs"] == 0
                and len(x["ranks"]) == 8, "frozen checks")
        for i, y in enumerate(x["ranks"]):
            require(y["rank"] == i and y["step"] == x["step"] and y["frozen_ok"]
                    and y["sh_row_count"] == 192 and y["sh_max_abs"] == y["token_max_abs"] == 0,
                    "rank freeze")
    require(frozen[0]["ranks"][0]["render_sha256_equal"], "step 0 render")
    sync = entries(src / "sync_checks.jsonl")
    require([x["step"] for x in sync] == [1, 100, 200] and all(x["all_equal"] for x in sync)
            and all(valid_update(x["update"]) for x in sync[1:])
            and all(x["parameters"] == sync[-1]["param_hash"] for x in exp["starts"]), "weight sync")
    rows = entries(src / "train_log.jsonl")
    require([x["step"] for x in rows] == list(range(1, 201)), "training sequence")
    for x in rows:
        counts = x["source_counts"]
        require(set(counts) == set(COUNTS) and sum(counts.values()) == 8 and min(counts.values()) >= 0
                and sum(n > 0 for n in counts.values()) > 1, "source mix")
        require(math.isfinite(x["loss"]) and set(x["group_grad_norms"]) == GROUPS
                and all(math.isfinite(v) for v in [*x["raw"].values(), *x["group_grad_norms"].values()]),
                "nonfinite training")
    require({k: sum(x["source_counts"][k] for x in rows) for k in COUNTS} == COUNTS, "source counts")
    return exp, legacy


def admission(src, dest, code, init, cfg, manifest, *, seal=False):
    """Rebuild the signed-off facts at formal submission, including the actual training inputs."""
    exp, legacy = check_source(src)
    rel, r = read(dest / "reload_report.json"), read(dest / "restart_201.json")
    validate_report(r, exp, legacy)
    require(rel["continuation_200_to_201"] == r and rel["resume_loaded"] is True
            and rel["world"] == 8 and rel["step"] == 200 and rel["raw_vs_ema_geom_max_abs"] > 0,
            "missing independent restart")
    for label in ("raw", "ema"):
        load = rel["external_load"][label]
        require(not load["missing"] and all(k.startswith(("attention2.coeffs_", "attention3.coeffs_", "loss_computer."))
                                            for k in load["unexpected"]) and rel[f"{label}_export"]["ok"]
                and rel[f"{label}_tokens_max_abs"] == 0 and rel[f"{label}_a4_frozen"]["ok"]
                and rel[f"{label}_a4_frozen"]["frozen_param_sha256"] == r["frozen_param_sha256"],
                "raw or EMA mismatch")
    snap = dest / "snapshot"
    inputs = {"config.yaml": cfg, "a4_manifest.json": manifest}
    for k, path in inputs.items():
        require(sha(path) == sha(src / "snapshot" / k), f"training input changed: {k}")
    files = ("a4_restart.py", "143_a4_geometry_core.py", "144_train_a4.py", "a6_step_sampler.py",
             "11_known_camera_two_expert.py", "12_register_known_camera_model.py")
    hashes = {k: sha(snap / k) for k in files}
    require(hashes == {k: sha(code / k) for k in files}, "training code changed since verification")
    pre = read(src / "preflight.json")
    require(sha(init) == pre["init_sha256"] and r["input_hashes"] == dict(
        init_sha256=pre["init_sha256"], config=sha(cfg), manifest=sha(manifest),
        calibration=sha(src / "calibration.json")), "E8, calibration or data identity")
    marker = dict(status="ok", version=VERSION, stop_steps=200, schedule_steps=60000,
                  source=str(src.resolve()), code=hashes, init=pre["init_sha256"],
                  calibration_sha256=sha(src / "calibration.json"),
                  evidence={k: sha(src / k) for k in ("preflight.json", "train_log.jsonl",
                            "frozen_checks.jsonl", "sync_checks.jsonl", "continuation_expectation.json")},
                  report_sha256=sha(dest / "reload_report.json"), restart_sha256=sha(dest / "restart_201.json"))
    path = dest / "short_acceptance.json"
    if seal:
        require(not path.exists(), "will not overwrite acceptance")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(marker, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    else:
        require(read(path) == marker, "acceptance evidence changed")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1]
    require(mode in ("inspect", "seal", "formal"), "unknown mode")
    if mode == "inspect":
        check_source(Path(sys.argv[2]))
    else:
        dest, code, init, cfg, manifest = (Path(s).resolve(strict=True) for s in sys.argv[2:7])
        src = Path(sys.argv[7] if mode == "seal" else read(dest / "short_acceptance.json")["source"]).resolve(strict=True)
        admission(src, dest, code, init, cfg, manifest, seal=mode == "seal")
        print(src / "calibration.json")
