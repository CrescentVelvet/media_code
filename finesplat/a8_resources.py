"""No-update resource probes and gsplat intersection limits, independent of calibration."""

import copy
import importlib
import math
import time
from contextlib import contextmanager
from unittest.mock import patch

import torch

import a8_calibration as C
import a8_state as S
from a8_data import require, digest


def estimate(points, tiles):
    # int64 sort key and int32 Gaussian ID. Sorting and replay require more.
    return points * tiles * 12


def limits(doc):
    values = doc["resource_limits"]
    for k in ("gpu_allocated", "gpu_reserved", "host_total", "intersections", "chain"):
        require(type(values.get(k)) is int and values[k] > 0, "missing resource limit " + k)
    require(values["intersections"] < 2**31, "32-bit tile offsets")
    return values


def precheck(means, radii, size, w, h, cap):
    require(
        means.ndim >= 2
        and means.shape[-1] == 2
        and min(size, w, h) > 0
        and radii.dtype in (torch.int32, torch.int64),
        "unexpected gsplat radii",
    )
    # gsplat 1.4 has one circular radius, 1.5 has separate pixel bounds.
    if radii.shape == means.shape[:-1]:
        radii = radii.unsqueeze(-1).expand_as(means)
    require(means.shape == radii.shape, "unexpected gsplat radii")
    active = (radii > 0).all(-1)
    require((~active | torch.isfinite(means).all(-1)).all(), "invalid projected center")
    center = means.detach() / size
    r = radii.float() / size
    maximum = center.new_tensor([w, h])
    lo = torch.minimum((center - r).floor().clamp_min(0), maximum)
    hi = torch.minimum((center + r).ceil().clamp_min(0), maximum)
    count = int((hi - lo).long().prod(-1).masked_fill((radii <= 0).any(-1), 0).sum())
    require(0 <= count <= cap and count < 2**31, f"unsafe native binning {count}")
    return count


@contextmanager
def trace_bins(policy):
    module = importlib.import_module("gsplat.rendering")
    fn = module.isect_tiles
    stats = dict(calls=0, intersections=0, chain=0)

    def traced(means2d, radii, depths, tile_size, tile_width, tile_height, *args, **kwargs):
        n = precheck(means2d, radii, tile_size, tile_width, tile_height, policy["intersections"])
        out = fn(means2d, radii, depths, tile_size, tile_width, tile_height, *args, **kwargs)
        require(n == out[2].numel(), "gsplat binning layout changed")
        if n:
            # gsplat packs the tile above the low 32 depth bits, sorted per camera.
            # Bounded batches avoid another full array for long intersection tables.
            bins = torch.zeros(tile_width * tile_height, dtype=torch.long, device=means2d.device)
            for block in out[1].split(1 << 20):
                index = (block.long() >> 32) % (1 << (tile_width * tile_height).bit_length())
                bins.index_add_(0, index, torch.ones_like(index))
            peak = int(bins.max())
            require(peak <= policy["chain"], "tile chain exceeded")
            stats["chain"] = max(stats["chain"], peak)
        stats["calls"] += 1
        stats["intersections"] = max(stats["intersections"], n)
        return out

    with patch.object(module, "isect_tiles", traced):
        yield stats


def snapshot_probe(run):
    params = list(run.params.values())
    original = run.state()
    require(all(p in run.opt.state for p in params), "need mature AdamW")
    before = run.snapshot()
    sizes = {}
    for name in ("model", "ema"):
        sizes[name] = sum(before[name][n].numel() * before[name][n].element_size() for n in run.params)
        require(
            all(original[name][n].data_ptr() != before[name][n].data_ptr() for n in run.params),
            "aliased rollback",
        )
    sizes["moments"] = sum(
        x.numel() * x.element_size() for rec in before["optimizer"]["state"].values() for x in rec.values()
    )
    # The unchanged student is the live rollback image. Use only its private
    # snapshot as the provisional state to avoid charging for a third copy.
    other = {k: torch.nn.Parameter(before["model"][k]) for k in run.params}
    memo = {id(p): other[k] for k, p in run.params.items()}
    for group, names in zip(before["optimizer"]["param_groups"], before["param_order"], strict=True):
        for pid, k in zip(group["params"], names, strict=True):
            memo[id(run.opt.state[run.params[k]])] = before["optimizer"]["state"][pid]
    opt, schedule = copy.deepcopy((run.opt, run.schedule), memo)
    require(schedule.optimizer is opt and set(other.values()) == set(opt.state), "provisional parameter map")
    for p in other.values():
        p.grad = torch.ones_like(p)
    torch.nn.utils.clip_grad_norm_(list(other.values()), run.clip, error_if_nonfinite=True)
    opt.step()
    schedule.step()
    with torch.no_grad():
        for k, p in other.items():
            before["ema"][k].mul_(0.999).add_(p, alpha=0.001)
    before.update(step=run.step + 1, optimizer=opt.state_dict(), scheduler=schedule.state_dict())
    run.validate(before)
    return dict(bytes=sum(sizes.values()), parts=sizes, tensors=len(params), commit=before["step"])


def synthetic_moments(run):
    require(not run.step and not run.opt.state, "use a disposable optimizer")
    for p in run.params.values():
        run.opt.state[p] = dict(
            step=torch.tensor(100.0), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.full_like(p, 1e-6)
        )
    run.step = run.schedule.last_epoch = 100
    run.schedule._step_count = 101
    for g, lr, f in zip(run.opt.param_groups, run.schedule.base_lrs, run.schedule.lr_lambdas, strict=True):
        g["lr"] = lr * f(100)
    run.schedule._last_lr = [g["lr"] for g in run.opt.param_groups]
    run.validate(run.state())


def stamp():
    import resource

    torch.cuda.synchronize()
    return dict(
        gpu_allocated=torch.cuda.max_memory_allocated(),
        gpu_reserved=torch.cuda.max_memory_reserved(),
        host=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )


def layout(params):
    shapes = [(name, list(p.shape), str(p.dtype)) for name, p in params.items() if p.requires_grad]
    size = sum(p.numel() * p.element_size() for p in params.values() if p.requires_grad)
    require(shapes and size > 0, "missing trainable parameters")
    return dict(order=digest(shapes), tensors=len(shapes), model=size)


def verify(rows, policy, window, expected):
    require(len(rows) == 8 and {r["rank"] for r in rows} == set(range(8)), "resource ranks")
    require(sum(r["host"] for r in rows) <= policy["host_total"], "host peak budget")
    baseline = None
    for r in rows:
        snap = r["snapshot"]
        parts = snap["parts"]
        require(
            set(parts) == {"model", "ema", "moments"}
            and all(type(x) is int and x > 0 for x in parts.values())
            and parts["model"] == parts["ema"]
            and type(snap.get("tensors")) is int
            and snap["tensors"] > 0
            and expected["tensors"] == snap["tensors"]
            and expected["model"] == parts["model"]
            and r["layout"] == expected
            and parts["moments"] == 2 * parts["model"] + 4 * snap["tensors"]
            and snap["bytes"] == sum(parts.values()) <= r["gpu_allocated"]
            and r.get("commit") == snap.get("commit") == 101,
            "invalid snapshot or provisional update",
        )
        require(baseline is None or baseline == snap, "different rank snapshots")
        baseline = snap
        sequence = [(axis, v) for axis in range(3) for v in C.PROBES["scale"]]
        require(
            [(b["axis"], b["request"]) for b in r["scales"]] == sequence[r["rank"] :: 8], "scale ownership"
        )
        for b in [r, *r["scales"]]:
            require(
                all(
                    type(b.get(k)) is int and 0 < b[k] <= r[k]
                    for k in ("gpu_allocated", "gpu_reserved", "host")
                )
                and 4 * expected["model"] <= b["gpu_allocated"] <= b["gpu_reserved"],
                "inconsistent peak",
            )
        require(
            r["window"] == window
            and r["unchanged"] is True
            and r["host"] > 0
            and r["snapshot"]["bytes"] > 0
            and r["snapshot"]["parts"]["moments"] > 0
            and r["shadow"] == ["joint", "surface", "without"]
            and r["clamp"]["nonzero"] == [True, True, False],
            "incomplete resource probe",
        )
        for key in ("gpu_allocated", "gpu_reserved"):
            require(0 < r[key] <= policy[key], "device peak budget " + key)
    probes = [b for r in rows for b in r["scales"]]
    require(
        sorted((b["axis"], b["request"]) for b in probes)
        == [(i, v) for i in range(3) for v in C.PROBES["scale"]],
        "scale matrix",
    )
    for b in probes:
        require(
            all(type(b[k]) is int for k in ("calls", "chain", "intersections", "eligible", "skipped", "axis"))
            # 15 RGB + 15 color-only + 30 reference/student depth renders.
            # Both RGB branches rerender 15 cameras on the joint backward.
            and b.get("forward_calls") == 60
            and b["calls"] == 90
            and b["skipped"] >= 0
            and b["chain"] <= b["intersections"]
            and 0 < b["intersections"] <= policy["intersections"]
            and 0 < b["chain"] <= policy["chain"]
            and b["eligible"] > 0
            and b["eligible"] + b["skipped"] == 1474560
            and math.isfinite(b["seconds"])
            and b["seconds"] > 0,
            "empty pressure measurement",
        )


def probe(net, run, xy, w, policy, forward, shadow, rank):
    # No call to State.update. AdamW counterfactuals operate only on cloned parameters.
    device = next(net.parameters()).device
    seed = S.collective(S.rng_state, device, "resource RNG")

    def prepare():
        torch.cuda.reset_peak_memory_stats()
        synthetic_moments(run)
        proof = S.fingerprint(run.state())
        with trace_bins(policy):
            forward(net, xy, 3000)
            raw = net.head.detach()
            _, vectors = C.gradients(net)
        return proof, raw, vectors

    proof, raw, vectors = S.collective(prepare, device, "resource forward")
    with trace_bins(policy):
        replicas = shadow(run, net, xy, 3000, vectors)
    del vectors

    def pressure():
        result = []
        for i, (axis, v) in enumerate((a, q) for a in range(3) for q in C.PROBES["scale"]):
            if i % 8 != rank:
                continue
            net.head = raw
            spec, net.intervention = C.intervention(net, "scale", v, axis)
            S.restore_rng(seed)
            torch.cuda.synchronize()
            start = time.monotonic()
            with trace_bins(policy) as bins:
                loss = forward(net, xy, 3000).loss_metrics.loss
                before_backward = bins["calls"]
                params = list(run.params.values())
                grads = torch.autograd.grad(loss, params, allow_unused=True)
                require(S.tensors_finite(grads), "scale gradient")
                del grads, loss
            peak = stamp()
            result.append(
                dict(
                    axis=axis,
                    request=v,
                    eligible=spec["eligible"],
                    skipped=spec["skipped"],
                    seconds=time.monotonic() - start,
                    forward_calls=before_backward,
                    **bins,
                    **peak,
                )
            )
        net.intervention = None
        return result

    scales = S.collective(pressure, device, "scale pressure")

    def finish():
        S.restore_rng(seed)
        snapshot = snapshot_probe(run)
        peak = stamp()
        return dict(
            rank=rank,
            window=digest(w),
            snapshot=snapshot,
            layout=layout(run.params),
            commit=snapshot["commit"],
            shadow=sorted(replicas),
            scales=scales,
            clamp=C.scale_boundary(device),
            unchanged=S.fingerprint(run.state()) == proof,
            **peak,
        )

    rows = S.gather(S.collective(finish, device, "resource snapshot"))
    verify(rows, policy, digest(w), layout(run.params))
    return rows
