#!/usr/bin/env python3
"""A8 isolated worker. No scheduler submission. Independent attestations are required at each gate."""

import argparse
import copy
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

import a8_calibration as C
import a8_data as D
import a8_evidence as E
import a8_model as M
import a8_state as S
import a8_resources as R
from a7_state import fingerprint, restore_rng, rng_state, tensors_finite
from a8_data import require

HERE = Path(__file__).resolve().parent


def setup_local(a):
    import a6_runtime as rt

    repo = a.repo.resolve()
    require(D.read(repo / ".a6-isolated")["magic"] == "E6-2-A6-isolated-v1", "isolated copy required")
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    require(D.sha(a.init) == M.A5_SHA, "expected original A5 60K")
    random.seed(777)
    np.random.seed(777)
    torch.manual_seed(777)
    # Keep the fixed camera and plane tests in full FP32. AMP is confined to the model.
    torch.backends.cuda.matmul.allow_tf32 = False
    m = D.read(a.manifest)
    root = a.manifest.parent
    listing = root / "train.txt"
    require(
        len(m["overlays"]) == 60 and all(D.sha(root / "overlays" / k) == v for k, v in m["overlays"].items()),
        "HS overlay evidence missing",
    )
    require(
        m["status"] == "loader_ok"
        and m["signature"] == D.digest({k: v for k, v in m.items() if k != "signature"})
        and m["loader_sha"] == D.sha(root / "loader.jsonl")
        and m["cpu_sha"] == D.sha(root / "cpu1600.jsonl"),
        "invalid A8 audit",
    )
    cfg = OmegaConf.load(D.CONFIG)
    ds = D.Dataset(cfg, a.manifest, listing)
    sampler = D.Sampler(m, ds.data_path)
    require(m["plan"] == D.audit_plan(sampler), "A8 schedule drift")
    D.require_labels(m["windows32"])
    require(
        m["annotations"]
        and m["annotation_source"]["origin"]
        and m["annotation_source"]["sha"] == D.sha(root / "annotations" / "labels.json")
        and m["inventory"]
        == D.digest(D.read(root / "annotation_targets.json"))
        == D.digest(D.inventory(ds, sampler)),
        "training annotation inventory drift",
    )
    counts = D.Counter()
    areas = []
    noise = C.policy(D.read(a.policy))["edge_noise"]
    for w in m["windows32"]:
        sample = ds[tuple(w["planned"])]
        require(D.window(sample, w["source"], w["planned"]) == w, "annotation replay drift")
        counts.update(D.edge_support(sample, noise))
        areas.append(
            dict(window=D.digest(w), source=w["source"], scene=w["scene"], regions=D.overlay_stats(sample))
        )
    D.check_core(counts)
    if int(os.environ.get("RANK", "0")) == 0:
        D.write(
            a.out / "annotation_support.json",
            dict(
                inventory=m["inventory"],
                noise=noise,
                core=counts,
                areas=areas,
                summary=D.overlay_summary(areas),
            ),
        )
    require(
        len(m["windows32"]) == len(D.fixed_windows(sampler)) == 32
        and [r["planned"] for r in m["extended46"]] == [list(item) for _, item in sampler.probes()],
        "fixed sets",
    )
    code = {
        p.name: D.sha(p)
        for pattern in (
            "a[678]_*.py",
            "17[5-8]*a8*.py",
            "11_known*.py",
            "12_register*.py",
            "143*.py",
            "147*.py",
            "156*.py",
            "158*.py",
            "162*.py",
            "170*.py",
            "173_a6*.py",
        )
        for p in HERE.glob(pattern)
    }
    ident = dict(
        plan=m["signature"],
        code=D.digest(code),
        run=rt.run_repo_hash(repo),
        vgg=rt.vgg_sha256(repo),
        cfg=D.sha(D.CONFIG),
        order=D.sha(listing),
        init=M.A5_SHA,
        policy=D.sha(a.policy),
        legacy_cfg=importlib.import_module("173_a6_60k").PINS["a6_run.yaml"],
    )
    return cfg, m, ds, ident


def initialize(a, device):
    cfg, m, ds, ident = S.collective(lambda: setup_local(a), device, "data audit")
    require(len({D.digest(i) for i in S.gather(ident)}) == 1, "rank identity divergence")

    def build(cfg):
        doc = D.read(a.policy)
        p = C.policy(doc)
        R.limits(doc)
        if a.mode == "parity":
            require(
                a.legacy_config and D.sha(a.legacy_config) == ident["legacy_cfg"],
                "actual A6 run YAML required",
            )
            cfg = OmegaConf.load(a.legacy_config)
            torch.backends.cuda.matmul.allow_tf32 = bool(cfg.training.use_tf32)
            cfg.model.mvp_weights_path = ""
        net = instantiate(cfg, a.repo, get_ema(a.init, 60000), a.mode == "parity")
        return cfg, doc, p, net

    cfg, doc, p, net = S.collective(lambda: build(cfg), device, "model initialization")
    ident["trainable"] = S.collective(
        lambda: R.layout(dict(net.named_parameters())), device, "parameter layout"
    )
    require(len({D.digest(i) for i in S.gather(ident)}) == 1, "rank model layout divergence")
    return cfg, m, ds, ident, doc, p, net


def get_ema(path, step):
    c = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    require(c["fwdbwd_pass_step"] == c["param_update_step"] == step, "wrong baseline step")
    state = c["ema"]
    require(
        state["_image_offset_version"].item() == 1
        and state["gaussian_decoder.1.weight"].shape == (368, 1024),
        "decoder contract",
    )
    return state


def instantiate(cfg, repo, weights, parity=False):
    parent, A8 = M.make(repo)
    if parity:
        # A separate registration, with independent module globals and raster tracing.
        from a7_model import private_module

        legacy = private_module("156_register_a6_model")
        legacy.register(str(repo), verbose=False)
        parent = sys.modules[legacy.ENTRY_MODULE].A6TwoExpert
    reference = parent(cfg)
    net = A8(cfg)
    for model in (reference, net):
        M.base.A4.load_state_compatible(model, weights, "A5")
        model.cuda()
        model.train()
        model.loss_computer.requires_grad_(False)
        model._a6_parity = False
        model._a6_calibrate = parity
    require(reference.state_dict().keys() == net.state_dict().keys(), "architecture change")
    net.parity = parity
    if parity:
        reference.parity_api = legacy.A4
    net.reference = (reference if parity else reference.requires_grad_(False),)
    return net


def pair(batch):
    from src.commands.train import build_input_target_dicts

    inp, tgt = build_input_target_dicts(batch, torch.device("cuda"))
    for name in ("a8_regions", "a8_bg"):
        inp[name] = batch[name].cuda()
    return inp, tgt


def fixed(ds, w):
    sample = ds[tuple(w["planned"])]
    require(D.window(sample, w["source"], w["planned"]) == w, "fixed input/mask/seed mismatch")
    return pair(torch.utils.data.default_collate([sample]))


def forward(net, xy, k):
    net.set_training_step(k)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(*xy)
    require(torch.isfinite(out.loss_metrics.loss), "nonfinite forward")
    return out


def parity(net, xy, doc):
    """Observe actual RGB, decoder and loss calls, including the native ED and alpha."""

    def capture(model):
        api = getattr(model, "parity_api", M.base.A4)
        old = api.rasterize_depth_or_z
        rec = {}

        def trace(*args, **kw):
            ed, alpha, meta = old(*args, **kw)
            rec.update(ed=ed.detach(), alpha=alpha.detach())
            return ed, alpha, meta

        def head(module, args, result):
            rec["head"] = result.detach()

        with (
            patch.object(api, "rasterize_depth_or_z", trace),
            model.gaussian_decoder.register_forward_hook(head),
        ):
            out = forward(model, xy, 3000)
            rec.update(
                render=out.render.detach(),
                loss=out.loss_metrics.loss.detach(),
                ac=model._a6_alpha_c,
                an=model._a6_alpha_n,
            )
            rec.update({k: v.detach() for k, v in model._a6_last_raw.items()})
            if int(xy[0]["source_id"]) != M.base.DL3DV_ID:
                require("ed" in rec and rec["ed"].shape == (5, 768, 768), "missing native ED")
            params = [p for p in model.parameters() if p.requires_grad]
            grads = torch.autograd.grad(out.loss_metrics.loss, params, allow_unused=True)
            require(tensors_finite(grads) and any(g is not None and g.any() for g in grads), "empty parity")
            rec.update({f"grad{i}": g.cpu() for i, g in enumerate(grads) if g is not None})
        return rec

    seed = rng_state()
    left = capture(net.reference[0])
    restore_rng(seed)
    right = capture(net)
    require(left.keys() == right.keys(), "parity fields")
    diff = {}
    for k in left:
        tol = doc["grad_atol"] if k.startswith("grad") else doc["options"]["atol"]
        torch.testing.assert_close(left[k], right[k], rtol=0, atol=tol)
        diff[k] = float((left[k].float() - right[k].float()).abs().max())
    return diff


def review(path, ident, stage, proof, keys):
    doc = D.read(path)
    require(
        doc["identity"] == ident
        and doc["stage"] == stage
        and doc["evidence"] == proof
        and doc["reviewer"].strip()
        and doc["reason"].strip()
        and doc["accepted"] is True,
        "unreviewed or stale " + stage,
    )
    for k in keys:
        item = doc["checks"][k]
        require(
            item["pass"] is True
            and item["denominator"] > 0
            and item["sha"] == D.sha(path.parent / item["file"]),
            "missing or invalid evidence " + k,
        )
    return D.sha(path)


def survey(net, ds, windows, p, doc, path):
    ledger = {}
    net.options = dict(p, q25={g: dict(wall=0.0, floor=0.0, person=0.0) for g in ("C", "N")})
    for w in windows:
        if w["source"] in ("hypersim", "ue"):
            ledger[D.digest(w)] = net.collect = {}
            try:
                forward(net, fixed(ds, w), 3000)
            finally:
                net.collect = None
    net.options["q25"], counts = E.quartiles(ledger, windows, doc)
    with path.open("xb") as f:
        torch.save(ledger, f)
    return counts


def shadow(run, net, xy, k, vectors, probe=False):
    replica = S.collective(lambda: copy.copy(net), next(net.parameters()).device, "shadow module")

    def render(other):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=next(net.parameters()).is_cuda):
            torch.func.functional_call(replica, other, xy)
        return replica.log

    return S.shadow(run, net, render, vectors.get("full", {}), probe=probe)


def state(net, cfg, ident, preflight):
    from src.utils.training_utils import create_lr_scheduler, create_optimizer

    t = cfg.training
    opt = create_optimizer(net, t.weight_decay, t.lr, (t.beta1, t.beta2))[0]
    sched = create_lr_scheduler(opt, t.train_steps, t.warmup, t.scheduler_type)
    return S.State(net, opt, sched, ident, preflight, t.grad_clip_norm)


def search_mass(evaluate, drop, doc):
    lo, hi = 0.0, doc["search_max"]
    a, b = 0.0, evaluate(hi)
    if b < drop - doc["search_tol"]:
        return None, b, "unreachable"
    for _ in range(doc["search_steps"]):
        x = 0.5 * (lo + hi)
        value = evaluate(x)
        if not a - doc["search_tol"] <= value <= b + doc["search_tol"]:
            return None, value, "nonmonotone"
        if abs(value - drop) <= doc["search_tol"]:
            return x, value, "ok"
        if value < drop:
            lo, a = x, value
        else:
            hi, b = x, value
    return None, value, "unresolved"


def record_intervention(net, w, spec, kind):
    term, axis = E.response_axis(spec)
    delta = net.intervention.delta
    raw = delta.unflatten(-1, (16, 23))
    require(fingerprint(raw) == spec["delta"], "applied perturbation drift")
    indices = C.ROWS[axis]
    if spec["name"] in ("scale", "offset"):
        indices = [indices[spec["axis"]]]
    used = raw.reshape(-1, 23).ne(0).any(0)
    require(set(torch.where(used)[0].tolist()) <= set(indices), "wrong excitation row")
    row, vectors = C.gradients(net, excitation=(term, axis, delta))
    del vectors
    row.update(window=D.digest(w), kind=kind, model="A5", intervention=spec)
    row["binding"] = E.binding(row)
    return row


def experiments(net, xy, w, doc, run, means):
    seed = rng_state()
    net.intervention = None
    forward(net, xy, 3000)
    base, vectors = C.gradients(net, edge=True)
    means.add(w["source"], vectors)
    require(net.log["source"] == w["source"], "source drift")
    base.update(window=D.digest(w), kind="A", model="A5")
    base.update(shadow_step=run.step, shadow_lr=run.schedule.base_lrs[0])
    base["shadow"] = shadow(run, net, xy, 3000, vectors, probe=True)
    C.shadow_gate(base, doc, False)
    del vectors
    yield base
    raw = net.head.detach()
    if w["source"] in ("hypersim", "ue"):
        eligible = net.opacity_ok
        for key in ("surface_A", "surface_m"):
            initial = E.mass(base["log"], key)
            for drop in (0.01, 0.03, 0.05):

                def evaluate(x, initial=initial, key=key):
                    net.head = raw
                    _, net.intervention = C.intervention(net, "logit", -x, eligible=eligible)
                    restore_rng(seed)
                    forward(net, xy, 3000)
                    return initial - E.mass(net.log, key)

                if initial is None or not eligible.any():
                    x, value, status = None, None, "empty"
                else:
                    x, value, status = search_mass(evaluate, drop, doc)
                if x is None:
                    yield dict(
                        window=D.digest(w),
                        kind="unreachable",
                        model="A5",
                        mass=key,
                        status=status,
                        target=drop,
                        actual=value,
                    )
                    continue
                net.head = raw
                spec, net.intervention = C.intervention(net, "logit", -x, eligible=eligible)
                restore_rng(seed)
                forward(net, xy, 3000)
                actual = initial - E.mass(net.log, key)
                require(abs(actual - drop) <= doc["search_tol"], "invalid alpha or mass endpoint")
                spec.update(mass=key, drop=drop, achieved=actual)
                yield record_intervention(net, w, spec, "guard")
    for name, amounts in C.PROBES.items():
        if w["source"] == "dl3dv" and not name.startswith("sh"):
            continue
        for axis in range(dict(offset=2, scale=3).get(name, 1)):
            for amount in amounts:
                net.head = raw
                spec, net.intervention = C.intervention(
                    net, name, amount * doc["sh_delta"] if name.startswith("sh") else amount, axis
                )
                restore_rng(seed)
                if name == "scale":
                    with R.trace_bins(R.limits(doc)):
                        forward(net, xy, 3000)
                else:
                    forward(net, xy, 3000)
                row = record_intervention(net, w, spec, "direction" if name == "offset" else "B")
                require(
                    row["log"]["bg_rgb"] == base["log"]["bg_rgb"]
                    and row["log"]["selection"] == base["log"]["selection"],
                    "controlled background changed",
                )
                yield row
    net.intervention = None
    restore_rng(seed)


def summarize(rows, doc):
    a = [r for r in rows if r["kind"] == "A"]
    C.active(a, doc)
    C.check_limits(a, doc["limits"])
    for r in a:
        E.response(r)
        E.coverage(r)
    E.verify(rows, doc)
    C.edge_gate(a, doc)
    for r in a:
        C.shadow_gate(r, doc, False)
    trials = C.budget(a, doc)
    for k in ("guard", "direction"):
        b = [
            r
            for r in rows
            if r["kind"] == k and r["intervention"]["eligible"] > 0 and r["response"] > doc["min_norm"]
        ]
        require(
            b
            and all(
                r["intervention"]["layer"] == "raw_pre_activation"
                and r["intervention"]["rows"] == D.digest(C.ROWS)
                for r in b
            ),
            "untrusted perturbation",
        )
        trials[k] = {}

        def category(r, k=k):
            spec = r["intervention"]
            return (spec["mass"], spec["drop"]) if k == "guard" else (spec["axis"], spec["requested"])

        expected = (
            {(mass, v) for mass in ("surface_A", "surface_m") for v in (0.01, 0.03, 0.05)}
            if k == "guard"
            else {(axis, v) for axis in (0, 1) for v in C.PROBES["offset"]}
        )
        require({category(r) for r in b} == expected, "missing reachable " + k + " bin")
        for v in sorted(expected):
            trials[k][str(v)] = C.budget([r for r in b if category(r) == v], doc, k)[k]
    return trials


def calibrate(a, cfg, ds, m, net, ident, doc, p):
    require(a.parity and a.review, "reviewed parity and label evidence required")
    par = D.read(a.parity)
    require(
        par["identity"] == ident and par["status"] == "parity" and len(par["rows"]) == 32, "parity incomplete"
    )
    approved = review(
        a.review,
        ident,
        "data",
        D.sha(a.parity),
        [
            "T20",
            "T43",
            "HS_wall",
            "HS_floor",
            "B_physical",
            "tile_parity",
            "resources",
            "material_masks",
            "rgb_exclusions",
        ],
    )
    tile = D.read(a.review.parent / D.read(a.review)["checks"]["tile_parity"]["file"])
    import a8_parity

    a8_parity.verify_cutoffs(tile.get("cutoffs", []), p)
    hs = next(w for w in m["windows32"] if w["source"] == "hypersim")
    require(
        tile["identity"] == ident
        and tile["status"] == "tile"
        and tile["window"] == D.digest(hs)
        and tile["oracle"]["backend"] == "gsplat"
        and tile["oracle"]["used"] > 0
        and tile["oracle"]["conflicts"] > 0
        and tile["oracle"]["kept"] > 0
        and tile["oracle"]["blocks"] > 1
        and tile["oracle"]["cameras"] == 2
        and tile["oracle"]["contributions"] > 0
        and tile["oracle"]["caps"] == [2048, 32768]
        and tile["peak"] > 0
        and tile["elapsed"] > 0,
        "invalid tile parity",
    )
    resources = D.read(a.review.parent / D.read(a.review)["checks"]["resources"]["file"])
    require(resources["identity"] == ident and resources["status"] == "resources", "stale profile")
    R.verify(resources["ranks"], R.limits(doc), D.digest(hs), ident["trainable"])
    D.write(a.out / "resources.json", resources)
    physical_result = a.review.parent / D.read(a.review)["checks"]["B_physical"]["file"]
    physical_log = physical_result.parent / "physical.jsonl"
    require(
        D.read(physical_result) == dict(status="physical", identity=ident, log=D.sha(physical_log)),
        "wrong physical experiment",
    )
    E.physical(map(json.loads, physical_log.read_text().splitlines()), m["windows32"], doc)
    (a.out / "physical.jsonl").write_bytes(physical_log.read_bytes())
    s0 = a.out / "reference_s0.pt"
    counts = survey(net, ds, m["windows32"], p, doc, s0)
    net.diagnostics = True
    run = state(net, cfg, ident, True)
    audit = fingerprint(run.state())
    baselines = {}
    means = C.Means(m["windows32"])
    log = a.out / "calibration.jsonl"
    with log.open("x") as f:

        def save(row):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)

        for w in m["windows32"]:
            for row in experiments(net, fixed(ds, w), w, doc, run, means):
                save(row)
        D.write(a.out / "vectors.json", means.report())
        del means
        for w in m["extended46"]:
            forward(net, fixed(ds, w), 3000)
            r, v = C.gradients(net)
            del v
            require(r["groups"]["input"]["head"] > doc["min_norm"], "Wild probe missing gradient")
            save(dict(r, kind="wild", window=D.digest(w), model="A5"))
        require(fingerprint(run.state()) == audit, "changed calibration state")
        for step, path in [(2000, a.a6_2k), (5000, a.a6_5k)]:
            label = f"A6-{step}"
            require(path and D.sha(path) == doc["baselines"][label], "A6 mismatch")
            baselines[label] = D.sha(path)
            M.base.A4.load_state_compatible(net, get_ema(path, step), label)
            for w in m["windows32"]:
                forward(net, fixed(ds, w), 3000)
                r, v = C.gradients(net)
                del v
                save(dict(r, kind="diagnostic", window=D.digest(w), model=label))
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    natural = [r for r in rows if r["kind"] == "A"]
    verify_order(rows, ident)
    C.verify_means(D.read(a.out / "vectors.json"), natural)
    D.write(a.out / "distributions.json", C.describe(natural))
    result = summarize(rows, doc)
    verify_survey(s0, D.sha(s0), m, doc, natural, net.options, counts)
    D.write(
        a.out / "candidate.json",
        dict(
            status="candidate",
            identity=ident,
            options=net.options,
            q_counts=counts,
            survey=D.sha(s0),
            vectors=D.sha(a.out / "vectors.json"),
            distributions=D.sha(a.out / "distributions.json"),
            trials=result,
            log=D.sha(log),
            baselines=baselines,
            approval=approved,
            resources=D.sha(a.out / "resources.json"),
            physical=D.sha(physical_log),
            parity=D.sha(a.parity),
        ),
    )


def verify_order(rows, ident):
    require(
        all(v.get("order") == ident["trainable"]["order"] for v in rows if v["kind"] != "unreachable"),
        "gradient parameter layout mismatch",
    )


def verify_survey(path, checksum, m, doc, natural, options, counts):
    require(path.is_file() and D.sha(path) == checksum, "missing or changed S0 evidence")
    ledger = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    q25, sizes = E.quartiles(ledger, m["windows32"], doc, natural)
    require(
        sizes == counts and all(type(n) is int for n in counts.values()) and options["q25"] == q25,
        "S0 quartiles or counts differ",
    )


def consume(candidate, doc, ident, m):
    r = D.read(candidate)
    log = candidate.parent / "calibration.jsonl"
    require(
        r["status"] == "candidate"
        and r["identity"] == ident
        and r["log"] == D.sha(log)
        and r["vectors"] == D.sha(candidate.parent / "vectors.json")
        and r["distributions"] == D.sha(candidate.parent / "distributions.json")
        and r["baselines"] == doc["baselines"],
        "invalid candidate",
    )
    profile = candidate.parent / "resources.json"
    require(r.get("resources") == D.sha(profile), "resource evidence drift")
    resources = D.read(profile)
    require(resources["identity"] == ident and resources["status"] == "resources", "profile identity")
    R.verify(
        resources["ranks"],
        R.limits(doc),
        next(D.digest(w) for w in m["windows32"] if w["source"] == "hypersim"),
        ident["trainable"],
    )
    physical = candidate.parent / "physical.jsonl"
    require(r.get("physical") == D.sha(physical), "physical log drift")
    E.physical(map(json.loads, physical.read_text().splitlines()), m["windows32"], doc)
    opts = C.policy(doc)
    for group in ("C", "N"):
        for region in ("wall", "floor", "person"):
            require(
                r["q_counts"][group + "." + region] >= doc["q_min"]
                and 0 < r["options"]["q25"][group][region] <= 1,
                "missing S0",
            )
    require(r["options"] == dict(opts, q25=r["options"]["q25"]), "changed coefficients")
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    verify_order(rows, ident)
    targets = [D.digest(w) for w in m["windows32"]]
    bound = {D.digest(w): w["source"] for w in m["windows32"] + m["extended46"]}
    require(
        all(
            v["window"] in bound and ("log" not in v or v["log"]["source"] == bound[v["window"]])
            for v in rows
        ),
        "mislabelled calibration window",
    )
    supports = {
        D.digest(w): {g: {k: v["pixels"] for k, v in q.items()} for g, q in w["labels"].items()}
        for w in m["windows32"] + m["extended46"]
    }
    require(
        all(v["log"].get("thin") == supports[v["window"]] for v in rows if "log" in v), "annotation drift"
    )
    for label, kind, keys in (
        ("A5", "A", targets),
        ("A5", "wild", [D.digest(w) for w in m["extended46"]]),
        ("A6-2000", "diagnostic", targets),
        ("A6-5000", "diagnostic", targets),
    ):
        require(
            [v["window"] for v in rows if v["kind"] == kind and v["model"] == label] == keys,
            "missing " + label,
        )
    require(summarize(rows, doc) == r["trials"], "recomputed budget mismatch")
    natural = [v for v in rows if v["kind"] == "A"]
    verify_survey(
        candidate.parent / "reference_s0.pt", r.get("survey"), m, doc, natural, r["options"], r["q_counts"]
    )
    require(D.read(candidate.parent / "distributions.json") == C.describe(natural), "distribution mismatch")
    vectors = D.read(candidate.parent / "vectors.json")
    C.verify_means(vectors, natural)
    require(E.is_sha(r.get("approval")) and E.is_sha(r.get("parity")), "missing reviewed origins")
    for v in rows:
        if v["kind"] in ("wild", "diagnostic"):
            E.response(v)
            E.coverage(v)
            if v["kind"] == "wild":
                require(v["groups"]["input"]["head"] > doc["min_norm"], "missing Wild gradient")
    return r["options"]


def monitor(net, xy, k, run, doc):
    before = S.collective(rng_state, xy[0]["image"].device, "probe RNG")
    try:

        def measure():
            loss = forward(net, xy, k).loss_metrics.loss
            row, vectors = C.gradients(net, k)
            row.update(k=k, source=net.log["source"], weighted={})
            if row["source"] != "dl3dv":
                terms = [net.terms[n] for n in ("pg", "gp")]
                # Check the coefficients in the actual combined loss graph.
                weights = torch.autograd.grad(loss, terms, retain_graph=True)
                for key, w in zip(("pg", "gp"), weights):
                    require(
                        float(w) == float(w.new_tensor(C.weights(net.options, k)["ch"] / 2)),
                        "Chamfer schedule",
                    )
                    row["weighted"][key] = {g: n * float(w) for g, n in row["groups"][key].items()}
            return row, vectors

        row, vectors = S.collective(measure, xy[0]["image"].device, "probe")
        row.update(shadow_step=run.step, shadow_lr=run.opt.param_groups[0]["lr"])
        row["shadow"] = shadow(run, net, xy, k, vectors)
        if run.step:
            S.collective(lambda: C.shadow_gate(row, doc, True), xy[0]["image"].device, "actual displacement")
        del vectors
        return row
    finally:
        S.collective(lambda: restore_rng(before), xy[0]["image"].device, "probe RNG rollback")


def compare_restart(before, after, tolerance):
    require(len(before) == 200 and len(after) == 100, "partial restart")
    changes = {}
    for step, (x, y) in enumerate(zip(before[100:], after, strict=True), 100):
        require(
            x["k"] == y["k"] == step
            and x["lr"] == y["lr"]
            and x["window"] == y["window"]
            and all(x["log"][k] == y["log"][k] for k in ("source", "bg_rgb", "selection")),
            "restart cursor, data or background",
        )
        require(x["raw"].keys() == y["raw"].keys(), "restart terms")
        for key in (*x["raw"], "total", "grad"):
            src = x["raw"] if key in x["raw"] else x
            dst = y["raw"] if key in y["raw"] else y
            err = abs(src[key] - dst[key])
            require(err <= tolerance[key], "restart noise exceeded " + key)
            changes[key] = max(changes.get(key, 0.0), err)
    return changes


def emit(f, row):
    print(json.dumps(row, allow_nan=False), file=f, flush=True)


def prepare_run(a, cfg, m, net, ident, doc):
    require(a.candidate and a.review, "review and calibration required")
    net.options = consume(a.candidate, doc, ident, m)
    approval = review(
        a.review,
        ident,
        "calibration",
        D.sha(a.candidate),
        [f"T{i}" for i in range(1, 44)]
        + list(C.RISKS)
        + [
            "B_physical",
            "B_parameter",
            "A5_A6",
            "tile_parity",
            "resources",
            "anchor_coverage",
            "thin_edges",
            "SH_response",
            "shadow_regression",
        ],
    )
    pre = a.mode == "preflight"
    identity = dict(ident, calibration=D.sha(a.candidate), approval=approval)
    if not pre:
        require(a.preflight and a.release, "no preflight or launch signoff")
        pf = D.read(a.preflight)
        require(
            pf["status"] == "preflight"
            and pf["identity"] == identity
            and pf["steps"] == 200
            and pf["counts"] == {s: int(1600 * p) for s, p in D.RECIPE.items()},
            "preflight mismatch",
        )
        for i in range(8):
            require(D.sha(a.preflight.parent / f"rank{i}.jsonl") == pf["logs"][i], "preflight drift")
        identity["release"] = review(
            a.release,
            identity,
            "short",
            D.sha(a.preflight),
            ["Gloo", "NCCL", "restart", "finite", "1K", "3K", *C.RISKS],
        )
        proof = a.release.parent / D.read(a.release)["checks"]["restart"]["file"]
        replay = D.read(proof)
        for file, report in ((a.preflight, pf), (proof, replay)):
            require(
                D.sha(file.parent / f"ckpt_{200:016d}.pt") == report["checkpoints"]["200"],
                "200-step checkpoint drift",
            )
        require(
            replay["status"] == "restart"
            and replay["continuous"] == D.sha(a.preflight)
            and replay["identity"] == pf["identity"]
            and len(replay["comparison"]) == 8
            and replay["state_comparison"]
            == S.compare_states(
                S.load(a.preflight.parent / f"ckpt_{200:016d}.pt"),
                S.load(proof.parent / f"ckpt_{200:016d}.pt"),
                doc["state_atol"],
            ),
            "restart did not reproduce reviewed preflight",
        )
        for i in range(8):
            require(D.sha(proof.parent / f"rank{i}.jsonl") == replay["logs"][i], "restart log drift")
    require(a.mode != "resume" or a.checkpoint, "resume requires full A8 checkpoint")
    return state(net, cfg, identity, pre), identity, pre


def train(a, cfg, m, ds, net, ident, doc):
    device = next(net.parameters()).device
    run, identity, pre = S.collective(
        lambda: prepare_run(a, cfg, m, net, ident, doc), device, "run authorization"
    )
    # Local approval success does not imply identical calibrated objectives.
    # Agree before branching into any checkpoint or loader collective.
    route = S.collective(
        lambda: D.digest([identity, getattr(net, "options", None), a.mode, pre, bool(a.checkpoint)]),
        device,
        "rank authorization",
    )
    require(len(set(S.gather(route))) == 1, "rank authorization mismatch")

    def authorize(ck):
        if pre:
            require(
                a.preflight
                and a.preflight.parent != a.out
                and D.sha(a.checkpoint)
                == D.sha(a.preflight.parent / f"ckpt_{100:016d}.pt")
                == D.read(a.preflight)["checkpoints"]["100"],
                "need the original run for 100-step restart",
            )
        require(
            (pre and ck["step"] == 100)
            or (
                not pre and a.mode == "resume" and ck["step"] in (2000, 4000, 5000, *range(6000, 20000, 2000))
            ),
            "wrong restart milestone",
        )
        if ck["step"] >= 5000:
            require(a.extend, "5K review required")
            if ck["step"] == 5000:
                ck["extension"] = dict(origin=D.sha(a.checkpoint), approval=D.sha(a.extend))
            require(ck["extension"]["approval"] == D.sha(a.extend), "continuation approval drift")
            review(a.extend, identity, "continue", ck["extension"]["origin"], ["2K", "5K", "all_domains"])

    if a.checkpoint:
        run.restore(a.checkpoint, authorize)
    stop = 200 if pre else 20000 if run.step >= 5000 else 5000
    rank = dist.get_rank()

    def loader_plan():
        sampler = D.Sampler(m, ds.data_path, rank, run.step, stop)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=cfg.training.num_workers,
            prefetch_factor=2,
            pin_memory=True,
            generator=torch.Generator().manual_seed(777 + rank),
        )
        planned = [r for r in sampler.iter_records() if r["rank"] == rank]
        require(len(planned) == stop - run.step, "sampler length")
        known = [json.loads(r) for r in (a.manifest.parent / "cpu1600.jsonl").read_text().splitlines()]
        log = a.out / f"rank{rank}.jsonl"
        probe_steps = {0, 99, 100, 199}
        for source in D.RECIPE:
            probe_steps.add(next(i // 8 for i, w in enumerate(known) if w["source"] == source))
        require(len(known) == 1600, "incomplete CPU plan")
        return loader, planned, known, log, probe_steps

    loader, planned, known, log, probe_steps = S.collective(loader_plan, device, "loader plan")
    require(
        len(set(S.gather((run.step, stop, tuple(sorted(probe_steps)))))) == 1, "rank loader schedule mismatch"
    )
    iterator = S.collective(lambda: iter(loader), device, "loader start")

    def read_batch(record, step):
        batch = next(iterator)
        require(step == record["global_step"], "sampling cursor")
        item = (record["scene_idx"], 0, record["sample_seed"])
        sample = {k: val[0] for k, val in batch.items()}
        window = D.window(sample, record["source"], item)
        require(
            window["scene"] == ds.data_path[item[0]]
            and D.SOURCE_NAMES[int(sample["source_id"])] == record["source"],
            "sample substitution",
        )
        if step < 200:
            require(window == known[step * 8 + rank], "CPU/GPU loader mismatch")
        return window, pair(batch)

    def measured(xy, step):
        loss = forward(net, xy, step).loss_metrics.loss
        risks = C.risk(net.log)
        require(all(v is None or v <= doc["limits"][k] for k, v in risks.items()), "diagnostic exceeded")
        return loss, risks

    checkpoints = {}
    start = time.monotonic()
    with S.collective(lambda: log.open("x"), device, "open log") as f:
        for record in planned:
            step = run.step
            net.diagnostics = pre or step % 20 == 0
            window, xy = S.collective(
                lambda record=record, step=step: read_batch(record, step), device, "loader"
            )
            probes = {}
            if pre and step in probe_steps:
                for k in (1000, 3000):
                    probes[str(k)] = monitor(net, xy, k, run, doc)
                ok = all(
                    v is None or v <= doc["limits"][name]
                    for item in probes.values()
                    for name, v in item["risk"].items()
                )
                require(S.agree(ok, xy[0]["image"].device), "side probe exceeded policy")
            loss, risks = S.collective(lambda xy=xy, step=step: measured(xy, step), device, "forward")
            lr = run.opt.param_groups[0]["lr"]

            def record_step(norm, step=step, window=window, lr=lr, probes=probes, risks=risks, loss=loss):
                emit(
                    f,
                    dict(
                        k=step,
                        window=window,
                        lr=lr,
                        probes=probes,
                        grad=norm,
                        risk=risks,
                        log=net.log,
                        elapsed=time.monotonic() - start,
                        peak=torch.cuda.max_memory_allocated(),
                        raw={k: float(v.detach()) for k, v in net.terms.items()},
                        total=float(loss.detach()),
                    ),
                )

            cursor = S.collective(f.tell, device, "log cursor")
            try:
                run.update(loss, record_step)
            except Exception:
                f.seek(cursor)
                f.truncate()
                raise
            if (pre and run.step in (100, 200)) or (not pre and (run.step % 2000 == 0 or run.step == stop)):
                path = a.out / f"ckpt_{run.step:016d}.pt"
                run.save(path)
                checksum = S.collective(
                    lambda path=path: D.sha(path) if rank == 0 else None, device, "checkpoint digest"
                )
                if rank == 0:
                    checkpoints[str(run.step)] = checksum
        S.collective(lambda: require(next(iterator, None) is None, "extra batch"), device, "loader end")
    require(S.agree(run.step == stop, device), "incomplete schedule")
    hashes = S.gather(S.collective(lambda: D.sha(log), device, "log digest"))
    if rank == 0:
        rows = [json.loads(x) for i in range(8) for x in (a.out / f"rank{i}.jsonl").read_text().splitlines()]
        counts = D.Counter(r["log"]["source"] for r in rows)
        comparison = []
        state_comparison = None
        if pre and a.checkpoint:
            base = D.read(a.preflight)
            require(base["identity"] == identity and base["status"] == "preflight", "restart parent")
            for i in range(8):
                old = a.preflight.parent / f"rank{i}.jsonl"
                require(D.sha(old) == base["logs"][i], "edited parent log")
                first = [json.loads(line) for line in old.read_text().splitlines()]
                comparison.append(compare_restart(first, rows[100 * i : 100 * i + 100], doc["restart_atol"]))
            parent = a.preflight.parent / f"ckpt_{200:016d}.pt"
            require(D.sha(parent) == base["checkpoints"]["200"], "parent checkpoint drift")
            state_comparison = S.compare_states(
                S.load(parent), S.load(a.out / f"ckpt_{200:016d}.pt"), doc["state_atol"]
            )
        if pre and not a.checkpoint:
            require(counts == {s: int(1600 * p) for s, p in D.RECIPE.items()}, "source counts")
            C.check_limits(rows, doc["limits"], C.RISKS[:-1])
            probes = [probe for row in rows for probe in row["probes"].values()]
            C.check_limits(probes, doc["limits"])
            C.require_chamfer(probes, doc["min_norm"])
        D.write(
            a.out / "result.json",
            dict(
                status="restart" if pre and a.checkpoint else a.mode,
                steps=stop,
                identity=identity,
                counts=counts,
                logs=hashes,
                continuous=D.sha(a.preflight) if pre and a.checkpoint else None,
                comparison=comparison,
                state_comparison=state_comparison,
                checkpoints=checkpoints,
            ),
        )


@torch.no_grad()
def physical(net, xy, w):
    """Intervene on realized physical variables and re-render. Never used as parameter gradients."""
    from types import SimpleNamespace

    inp, tgt = xy
    cams = net._gt_cameras(inp, tgt)
    captured = []

    def trace(_, args, y):
        captured.append(y)

    with net.gaussian_decoder.register_forward_hook(trace), torch.autocast("cuda", dtype=torch.bfloat16):
        field = M.predict(net, inp, tgt)
    h, width = tgt["image"].shape[-2:]
    raw = M.unfold(captured[0], h, width)
    d, _, x = M.decode(raw, cams, h, width)
    src = w["source"]
    o = cams.pred_i_c2w[0, :, :3, 3][:, None]
    c2w, intr = cams.pred_t_c2w, cams.pred_t_fxfycxcy
    base = {
        k: getattr(field, k) for k in ("xyz", "scale", "rotation", "feature", "opacity", "opacity_precompute")
    }
    opacity = field.opacity_precompute[:, 0].sigmoid()

    require(torch.allclose(field.xyz.reshape_as(x), x, rtol=2e-5, atol=2e-5), "physical decode drift")
    xyz = field.xyz.reshape_as(x)
    world = xyz.double() - o.double()
    length = world.norm(dim=-1)
    rot = cams.pred_i_c2w[0, :, :3, :3].double()
    inv = rot.inverse().transpose(-1, -2)
    focal = cams.pred_i_fxfycxcy[0, :, None, :2].double()

    def project(v):
        local = v @ inv
        require((local[..., 2] > 0).all(), "invalid source projection")
        return local[..., :2] * focal / local[..., 2:]

    uv0 = project(world)

    def rounded_xyz(direction, radius, target_uv, mask):
        # A nearest float per world coordinate can be a poor nearest point in
        # camera pixels. Compare neighboring FP32 radial samples against the
        # ORIGINAL target, keeping both radial and pixel residuals in the score.
        center = o.double() + direction * radius[..., None]
        best = center.to(xyz)

        def score(point):
            v = point.double() - o.double()
            return torch.maximum((project(v) - target_uv).abs().amax(-1), (v.norm(dim=-1) - radius).abs())

        error = score(best)
        stride = direction * (radius * torch.finfo(xyz.dtype).eps)[..., None]
        for i in (-1, 1, -2, 2, -4, 4):
            point = (center + i * stride).to(xyz)
            residual = score(point)
            best = torch.where((residual < error)[..., None], point, best)
            error = error.minimum(residual)
        return torch.where(mask[..., None], best, xyz).reshape_as(field.xyz)

    def evidence(name, amount, g, ok):
        mask = ok.reshape_as(d)
        require(mask.any(), "empty physical selection")
        selected = {"xyz": g.xyz, "feature": g.feature, "opacity": g.opacity}
        hashes = {k: fingerprint(t) for k, t in selected.items()}
        logits = g.opacity.flatten() * 0.28209479177387814
        require(
            torch.allclose(
                g.opacity_precompute,
                logits.view(1, 1, -1, 1)
                .reshape_as(g.opacity_precompute[:, :1])
                .expand_as(g.opacity_precompute),
                atol=1e-5,
                rtol=0,
            ),
            "opacity branches differ",
        )
        effect = dict(
            hashes=hashes,
            changed=0,
            units=[0.0, 0.0],
            error=0.0,
            sh1=float(g.feature[:, :, 1:].norm()),
            residuals=dict(radial=0.0, pixel=0.0, opacity=0.0),
        )
        if name == "base":
            return effect
        if name == "sh0":
            require(torch.equal(g.feature[:, :, 0], field.feature[:, :, 0]), "SH0 drift")
            effect["changed"] = int(field.feature[:, :, 1:].ne(0).any((-1, -2)).sum())
            return effect
        unit = torch.ones_like(length)
        if name == "opacity":
            change = (g.opacity_precompute[:, 0].sigmoid() - opacity).reshape_as(d).double()
            require((change[~mask] == 0).all(), "opacity outside mask")
            effect["residuals"]["opacity"] = float((change[mask] - amount).abs().max())
        else:
            realized = g.xyz.reshape_as(x)
            require(torch.equal(realized[~mask], xyz[~mask]), "xyz outside mask")
            moved = realized.double() - o.double()
            radial = moved.norm(dim=-1) - length
            uv = project(moved) - uv0
            if name == "distance":
                unit = tol.double()
                change = radial
                radial = radial - amount * unit
            else:
                axis = int(name[-1])
                change = uv[..., axis]
                uv = uv.clone()
                uv[..., axis] -= amount
            effect["residuals"].update(
                radial=float(radial[mask].abs().max()), pixel=float(uv[mask].abs().max())
            )
        values = change[mask] / unit[mask]
        effect.update(
            changed=int(values.ne(0).sum()),
            units=[float(u) for u in torch.aminmax(values)],
            tau_min=float(unit[mask].min()),
            error=max(effect["residuals"].values()),
        )
        return effect

    def measure(name, amount, ok, **kw):
        g = SimpleNamespace(**dict(base, **kw))
        rgb, A = M.base.render_rgb_alpha(g, c2w, intr, width, h, net)
        ed, alpha, _ = M.base.A4.rasterize_depth_or_z(
            g, c2w[:, 10:], intr[:, 10:], h, width, net.near_plane, net.far_plane, 0, mode="ray"
        )
        require(tensors_finite((rgb, A, ed, alpha)), "nonfinite B-physical")
        error = (rgb - tgt["image"]).square().mean((2, 3, 4))
        valid = tgt["depth_valid"][0, 10:, 0].bool()
        hit = valid & (alpha > 0.05)
        gt = tgt["depth"][0, 10:, 0]
        return dict(
            kind="physical",
            effect=evidence(name, amount, g, ok),
            window=D.digest(w),
            name=name,
            requested=amount,
            n=int(ok.sum()),
            index=fingerprint(ok),
            unreachable=int((~ok).sum()),
            mse=error.flatten().tolist(),
            alpha=A.mean((2, 3)).flatten().tolist(),
            valid=int(valid.sum()),
            hit=int(hit.sum()),
            mae=float((ed - gt).abs()[hit].mean()) if hit.any() else None,
        )

    yield measure("base", 0, d > 0)
    color = field.feature.clone()
    color[:, :, 1:] = 0
    yield measure("sh0", 0, d > 0, feature=color)
    if src == "dl3dv":
        return
    gt = inp["depth"][0, :, 0, 1::2, 1::2].reshape_as(d)
    tol = (gt * net._a6_tau_rel[src]).clamp_min(
        float(inp["depth_scale_f"].flatten()[0]) * net._a6_tau_abs[src]
    )
    mask = inp["depth_valid"][0, :, 0, 1::2, 1::2].reshape_as(d).bool()
    for delta in C.PROBES["distance"]:
        q = d + delta * tol
        ok = mask & (q > 0) & (q < 500)
        yield measure(
            "distance",
            delta,
            ok,
            xyz=rounded_xyz(
                world / length[..., None], torch.where(ok, length + delta * tol.double(), length), uv0, ok
            ),
        )
    for axis in (0, 1):
        for delta in C.PROBES["offset"]:
            offset = raw[..., 1:3].tanh()
            ok = mask & ((offset[..., axis] + delta).abs() < 1)
            uv = uv0.clone()
            uv[..., axis] += delta
            local = torch.cat((uv / focal, torch.ones_like(uv[..., :1])), -1)
            direction = torch.nn.functional.normalize(local @ rot.transpose(-1, -2), dim=-1)
            yield measure(
                "offset" + str(axis),
                delta,
                ok,
                xyz=rounded_xyz(direction, length, uv, ok),
            )
    for delta in C.PROBES["opacity"]:
        ok = (opacity + delta > 0) & mask.reshape_as(opacity)
        logit = torch.where(ok, (opacity + delta).logit(), field.opacity_precompute[:, 0])
        yield measure(
            "opacity",
            delta,
            ok,
            opacity_precompute=logit[:, None].expand_as(field.opacity_precompute),
            opacity=(logit / 0.28209479177387814).reshape_as(field.opacity),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("parity", "tile", "physical", "resources", "calibrate", "preflight", "short", "resume"),
    )
    for name in (
        "repo",
        "out",
        "manifest",
        "init",
        "policy",
        "parity",
        "review",
        "a6-2k",
        "a6-5k",
        "candidate",
        "preflight",
        "release",
        "checkpoint",
        "extend",
        "legacy-config",
    ):
        parser.add_argument(
            "--" + name,
            type=lambda s: Path(s).resolve(),
            required=name in ("repo", "out", "manifest", "init", "policy"),
        )
    a = parser.parse_args()
    rank = int(os.environ.get("RANK", "0"))
    ident = {}
    try:
        require(torch.cuda.is_available(), "A8 actual GPU required")
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
        if a.mode in ("resources", "preflight", "short", "resume"):
            dist.init_process_group("nccl")
            require(S.world() == 8, "requires 8 ranks")
        device = torch.device("cuda", torch.cuda.current_device())
        S.collective(
            lambda: a.out.mkdir(parents=True, exist_ok=False) if rank == 0 else None,
            device,
            "output directory",
        )
        cfg, m, ds, ident, doc, p, net = initialize(a, device)
        if a.mode == "parity":
            rows = [dict(window=D.digest(w), diff=parity(net, fixed(ds, w), doc)) for w in m["windows32"]]
            D.write(a.out / "parity.json", dict(status="parity", identity=ident, rows=rows))
        elif a.mode == "tile":
            import a8_parity

            oracle = a8_parity.oracle("cuda", p, doc["grad_atol"])
            cutoffs = [a8_parity.cutoff_case(p, *case)[0] for case in a8_parity.CUTS]
            a8_parity.verify_cutoffs(cutoffs, p)
            hs = next(w for w in m["windows32"] if w["source"] == "hypersim")
            xy = fixed(ds, hs)
            # Profile a real window before Q25 exists. Never use these gradients as budgets.
            net.options = dict(p, q25={g: dict(wall=0.0, floor=0.0, person=0.0) for g in ("C", "N")})
            net.diagnostics = True
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.monotonic()
            forward(net, xy, 3000)
            row, _ = C.gradients(net)
            torch.cuda.synchronize()
            D.write(
                a.out / "result.json",
                dict(
                    status="tile",
                    identity=ident,
                    oracle=oracle,
                    cutoffs=cutoffs,
                    window=D.digest(hs),
                    peak=torch.cuda.max_memory_allocated(),
                    elapsed=time.monotonic() - start,
                    profile=row,
                ),
            )
        elif a.mode == "resources":
            hs = next(w for w in m["windows32"] if w["source"] == "hypersim")
            net.options = dict(p, q25={g: dict(wall=0.0, floor=0.0, person=0.0) for g in ("C", "N")})
            net.diagnostics = True
            device = next(net.parameters()).device
            run, xy = S.collective(
                lambda: (state(net, cfg, ident, True), fixed(ds, hs)), device, "resource window"
            )
            rows = R.probe(net, run, xy, hs, R.limits(doc), forward, shadow, rank)
            S.collective(
                lambda: (
                    D.write(a.out / "result.json", dict(status="resources", identity=ident, ranks=rows))
                    if rank == 0
                    else None
                ),
                device,
                "resource report",
            )
        elif a.mode == "physical":
            with (a.out / "physical.jsonl").open("x") as f:
                for w in m["windows32"]:
                    for row in physical(net, fixed(ds, w), w):
                        print(json.dumps(row, allow_nan=False), file=f, flush=True)
            E.physical(
                map(json.loads, (a.out / "physical.jsonl").read_text().splitlines()), m["windows32"], doc
            )
            D.write(
                a.out / "result.json",
                dict(status="physical", identity=ident, log=D.sha(a.out / "physical.jsonl")),
            )
        elif a.mode == "calibrate":
            calibrate(a, cfg, ds, m, net, ident, doc, p)
        else:
            train(a, cfg, m, ds, net, ident, doc)
    except BaseException as e:
        if a.out.exists():
            D.write(a.out / f"failure_{rank}.json", dict(status="failed", identity=ident, error=repr(e)))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
