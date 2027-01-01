"""No-update resource probes and gsplat intersection limits, independent of calibration."""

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
    require(means.shape == radii.shape and means.shape[-1] == 2 and size > 0, "unexpected gsplat radii")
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
    return dict(bytes=sum(sizes.values()), parts=sizes)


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


def verify(rows, policy, window):
    require(len(rows) == 8 and {r["rank"] for r in rows} == set(range(8)), "resource ranks")
    require(sum(r["host"] for r in rows) <= policy["host_total"], "host peak budget")
    for r in rows:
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
            b["calls"] > 0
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
    seed = S.rng_state()

    def prepare():
        torch.cuda.reset_peak_memory_stats()
        synthetic_moments(run)
        proof = S.fingerprint(run.state())
        forward(net, xy, 3000)
        raw = net.head.detach()
        _, vectors = C.gradients(net)
        return proof, raw, vectors

    proof, raw, vectors = S.collective(prepare, device, "resource forward")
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
                forward(net, xy, 3000)
                params = list(run.params.values())
                grads = torch.autograd.grad(net.terms["rgb"], params, allow_unused=True, retain_graph=True)
                require(S.tensors_finite(grads), "scale gradient")
                del grads
            peak = stamp()
            result.append(
                dict(
                    axis=axis,
                    request=v,
                    eligible=spec["eligible"],
                    skipped=spec["skipped"],
                    seconds=time.monotonic() - start,
                    **bins,
                    **peak,
                )
            )
        net.intervention = None
        return result

    scales = S.collective(pressure, device, "scale pressure")

    def finish():
        S.restore_rng(seed)
        # Reproduce the live-gradient lifetime at the transaction boundary.
        for p in run.params.values():
            p.grad = torch.zeros_like(p)
        try:
            snapshot = snapshot_probe(run)
            peak = stamp()
        finally:
            run.opt.zero_grad(set_to_none=True)
        return dict(
            rank=rank,
            window=digest(w),
            snapshot=snapshot,
            shadow=sorted(replicas),
            scales=scales,
            clamp=C.scale_boundary(device),
            unchanged=S.fingerprint(run.state()) == proof,
            **peak,
        )

    rows = S.gather(S.collective(finish, device, "resource snapshot"))
    verify(rows, policy, digest(w))
    return rows
