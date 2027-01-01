"""Step-atomic A8 updates. Only a successful all-rank decision advances the cursor."""

import copy
import math
from pathlib import Path

import torch
import torch.distributed as dist

import a8_calibration as C
from a7_state import fingerprint, restore_rng, rng_state, tensors_finite
from a8_data import require


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def gather(x):
    if world() == 1:
        return [x]
    rows = [None] * world()
    dist.all_gather_object(rows, x)
    return rows


def agree(ok, device):
    flag = torch.tensor(int(ok), device=device)
    if world() > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def collective(fn, device, stage):
    """Finish a local phase on every rank before starting the next collective."""
    error = None
    try:
        result = fn()
    except Exception as exc:
        error = exc
    if not agree(error is None, device):
        raise ValueError(f"{stage} failed on at least one rank: {error!r}") from error
    return result


def compare_states(x, y, tol):
    for key in ("identity", "world", "step", "preflight", "scheduler", "rng", "param_order"):
        require(fingerprint(x[key]) == fingerprint(y[key]), "restart " + key)
    a, b = x["optimizer"], y["optimizer"]
    require(
        a["param_groups"] == b["param_groups"] and a["state"].keys() == b["state"].keys(), "restart optimizer"
    )
    maxima = {}

    def compare(k, u, v):
        require(u.shape == v.shape and u.dtype == v.dtype, "restart schema " + k)
        err = (
            float((u - v).abs().max())
            if u.is_floating_point() and u.numel()
            else float(not torch.equal(u, v))
        )
        require(math.isfinite(err) and err <= tol[k], "restart divergence " + k)
        maxima[k] = max(maxima.get(k, 0.0), err)

    for k in ("model", "ema"):
        require(x[k].keys() == y[k].keys(), "restart keys")
        for n, u in x[k].items():
            compare(k, u, y[k][n])
    for i, rec in a["state"].items():
        other = b["state"][i]
        require(
            rec.keys() == other.keys() and rec["step"] == other["step"] == x["step"], "restart moment step"
        )
        for k in ("exp_avg", "exp_avg_sq"):
            compare(k, rec[k], other[k])
    return maxima


def reduce_grads(params, grads):
    device = params[0].device
    require(agree(tensors_finite(grads), device), "nonfinite local gradient")
    # The loss is already a per-window mean. Absent branches contribute zeros.
    out = []
    for p, g in zip(params, grads, strict=True):
        x = g.detach().clone() if g is not None else torch.zeros_like(p)
        if world() > 1:
            dist.all_reduce(x)
            x.div_(world())
        out.append(x)
    require(agree(tensors_finite(out), device), "nonfinite reduced gradient")
    return out


class State:
    def __init__(self, model, opt, schedule, identity, preflight, clip=1.0):
        self.model, self.opt, self.schedule = model, opt, schedule
        self.identity, self.preflight, self.clip = identity, preflight, clip
        self.params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.step = 0
        self.extension = None

    def update(self, loss):
        params = list(self.params.values())
        device = params[0].device
        require(agree(torch.isfinite(loss), device), "nonfinite loss")
        grads = collective(lambda: torch.autograd.grad(loss, params, allow_unused=True), device, "backward")
        gs = reduce_grads(params, grads)
        del grads
        for p, g in zip(params, gs):
            p.grad = g
        norm = collective(lambda: torch.nn.utils.clip_grad_norm_(params, self.clip), device, "clip")
        require(agree(torch.isfinite(norm) & (norm > 0), device), "invalid clip norm")
        # Snapshot mutable tensors before the first in-place operation. A rank
        # that succeeded locally must still roll back on another rank's failure.
        before = collective(lambda: copy.deepcopy(self.state()), device, "snapshot")

        def commit():
            self.opt.step()
            require(tensors_finite(params), "nonfinite updated weights")
            self.schedule.step()
            with torch.no_grad():
                for n, p in self.params.items():
                    self.ema[n].mul_(0.999).add_(p, alpha=0.001)
            self.validate(dict(self.state(), step=self.step + 1))

        try:
            collective(commit, device, "optimizer transaction")
        except Exception:
            self.install(before)
            raise
        finally:
            self.opt.zero_grad(set_to_none=True)
        self.step += 1
        return float(norm)

    def state(self):
        return dict(
            format="A8-v1",
            identity=self.identity,
            world=world(),
            preflight=self.preflight,
            step=self.step,
            model=self.model.state_dict(),
            ema=self.ema,
            optimizer=self.opt.state_dict(),
            param_order=self.order(),
            extension=self.extension,
            scheduler=self.schedule.state_dict(),
        )

    def save(self, path):
        payload = self.state()
        proof = gather(fingerprint(payload))
        rng = gather(rng_state())
        require(len(set(proof)) == 1, "rank state divergence")

        def publish():
            if dist.is_initialized() and dist.get_rank() != 0:
                return
            tmp = Path(path).with_suffix(".writing")
            payload.update(rng=rng)
            payload["checksum"] = fingerprint(payload)
            require(not path.exists() and not tmp.exists(), "checkpoint collision")
            torch.save(payload, tmp)
            tmp.rename(path)

        collective(publish, next(iter(self.params.values())).device, "checkpoint save")

    def order(self):
        mapping = {id(v): k for k, v in self.params.items()}
        return [[mapping[id(p)] for p in group["params"]] for group in self.opt.param_groups]

    def validate(self, ck):
        for key in ("ema", "model"):
            require(ck[key].keys() == self.ema.keys(), "missing EMA/model")
            for name, ref in self.ema.items():
                v = ck[key][name]
                require(v.shape == ref.shape and v.dtype == ref.dtype, "checkpoint schema " + name)
            require(tensors_finite(ck[key].values()), "nonfinite " + key)
        opt, sch = ck["optimizer"], ck["scheduler"]
        groups = opt["param_groups"]
        require(
            ck["step"] > 0 and sch["last_epoch"] == ck["step"] and ck["param_order"] == self.order(),
            "step or parameter mapping",
        )
        require(
            len(groups) == len(self.opt.param_groups) == len(sch["_last_lr"])
            and sch["base_lrs"] == self.schedule.base_lrs
            and sch["_step_count"] == ck["step"] + 1,
            "scheduler mismatch",
        )
        seen = set()
        moments = []
        steps = []
        for i, (group, current) in enumerate(zip(groups, self.opt.state_dict()["param_groups"])):
            require(
                {k: v for k, v in group.items() if k != "lr"}
                == {k: v for k, v in current.items() if k != "lr"},
                "optimizer hyperparameters",
            )
            expected = sch["base_lrs"][i] * self.schedule.lr_lambdas[i](ck["step"])
            require(
                math.isfinite(group["lr"]) and group["lr"] == sch["_last_lr"][i] == expected, "scheduler lr"
            )
            for pid, name in zip(group["params"], ck["param_order"][i], strict=True):
                p = self.params[name]
                rec = opt["state"].get(pid, {})
                require(pid not in seen and set(rec) == {"step", "exp_avg", "exp_avg_sq"}, "partial AdamW")
                seen.add(pid)
                steps.append(rec["step"])
                for k in ("exp_avg", "exp_avg_sq"):
                    v = rec[k]
                    require(v.shape == p.shape and v.dtype == p.dtype, "AdamW schema")
                    moments.append(v)
        require(seen == set(opt["state"]) and len(seen) == len(self.params), "optimizer mapping")
        require(
            tensors_finite(moments)
            and all(t.ndim == 0 for t in steps)
            and bool((torch.stack(steps) == ck["step"]).all()),
            "nonfinite or stale AdamW",
        )
        require(bool(torch.stack([v.amin() for v in moments[1::2]]).amin() >= 0), "negative second moment")

    def restore(self, path):
        ck = load(path)
        require(
            ck["world"] == world() and ck["identity"] == self.identity and self.preflight == ck["preflight"],
            "identity, stage or world mismatch",
        )
        require(
            ck["scheduler"]["last_epoch"] == ck["step"]
            and len(ck["rng"]) == world()
            and ck["step"] > 0
            and ck["optimizer"]["state"],
            "partial training state",
        )
        self.validate(ck)
        initial = rng_state()
        try:
            for r in ck["rng"]:
                require((initial["cuda"] is None) == (r["cuda"] is None), "RNG device mismatch")
                restore_rng(r)
        finally:
            restore_rng(initial)
        self.install(ck)
        restore_rng(ck["rng"][dist.get_rank() if dist.is_initialized() else 0])

    def install(self, ck):
        self.model.load_state_dict(ck["model"], strict=True)
        for k, v in self.ema.items():
            v.copy_(ck["ema"][k])
        self.opt.load_state_dict(ck["optimizer"])
        self.schedule.load_state_dict(ck["scheduler"])
        self.step = ck["step"]
        self.extension = ck["extension"]


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(ck["format"] == "A8-v1" and ck.pop("checksum") == fingerprint(ck), "corrupt A8 checkpoint")
    return ck


def shadow(run, net, render, full, *, probe=False):
    """Clone AdamW and its moments for each counterfactual. Never install full gradients."""
    params = list(run.params.values())
    signal = net.terms["surface"] * C.weights(net.options, net._a6_step)["surface"]
    total = net.terms
    w = C.weights(net.options, net._a6_step)
    joint = sum(total[t] * w[t] for t in w)
    initial = rng_state()
    output = {}

    def trial(gs):
        other, opt = copy.deepcopy((run.params, run.opt))
        history = bool(opt.state)
        if probe:
            require(not history and run.step == 0, "probe cannot overwrite actual moments")
            for group, lr in zip(opt.param_groups, run.schedule.base_lrs, strict=True):
                group["lr"] = lr
        for p, g in zip(other.values(), gs, strict=True):
            p.grad = g
        torch.nn.utils.clip_grad_norm_(list(other.values()), run.clip, error_if_nonfinite=True)
        opt.step()
        require(tensors_finite(other.values()), "nonfinite shadow")
        delta = C.groups(other, [(q - p).detach().cpu() for p, q in zip(params, other.values())])
        b = {g: float(u @ delta[g]) for g, u in full.items()}
        shift = sum(float(delta[g].norm()) for g in C.GROUPS)
        moved = render(other)
        return dict(
            B=b,
            log=moved,
            lr=opt.param_groups[0]["lr"],
            step=run.step,
            delta=shift,
            history=history,
            probe=probe,
        )

    try:
        for name, obj in (("surface", signal), ("joint", joint), ("without", joint - signal)):
            restore_rng(initial)
            grad = collective(
                lambda obj=obj: torch.autograd.grad(obj, params, allow_unused=True, retain_graph=True),
                params[0].device,
                "shadow backward",
            )
            gs = reduce_grads(params, grad)
            output[name] = collective(lambda gs=gs: trial(gs), params[0].device, "shadow render")
    finally:
        restore_rng(initial)
    return output
