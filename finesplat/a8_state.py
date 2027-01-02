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
        errors = gather(repr(error) if error is not None else None)
        raise ValueError(f"{stage} failed on at least one rank: {errors}") from error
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


def prepare_gradient(p, g):
    return g.detach().clone() if g is not None else torch.zeros_like(p)


def reduce_grads(params, grads):
    device = params[0].device

    def prepare():
        require(tensors_finite(grads), "nonfinite local gradient")
        return [prepare_gradient(p, g) for p, g in zip(params, grads, strict=True)]

    # No device allocation between per-parameter collectives.
    out = collective(prepare, device, "prepare gradients")
    if world() > 1:
        for x in out:
            dist.all_reduce(x)

    def finish():
        if world() > 1:
            torch._foreach_div_(out, world())
        require(tensors_finite(out), "nonfinite reduced gradient")

    collective(finish, device, "reduced gradients")
    return out


class State:
    def __init__(self, model, opt, schedule, identity, preflight, clip=1.0):
        self.model, self.opt, self.schedule = model, opt, schedule
        self.identity, self.preflight, self.clip = identity, preflight, clip
        self.params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.step = 0
        self.extension = None

    def snapshot(self):
        # AdamW, scheduler and EMA only write trainable tensors and metadata.
        # Full checkpoint installation uses a separate, complete backup.
        state = self.state()
        frozen = {id(v): v for key in ("model", "ema") for n, v in state[key].items() if n not in self.params}
        return copy.deepcopy(state, frozen)

    def update(self, loss, record=None):
        try:
            return self._update(loss, record)
        finally:
            self.opt.zero_grad(set_to_none=True)

    def _update(self, loss, record):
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
        before = collective(self.snapshot, device, "snapshot")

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
            if record is not None:
                collective(lambda: record(float(norm)), device, "step log")
        except Exception:
            self.install(before)
            raise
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
        payload = collective(self.state, next(iter(self.params.values())).device, "checkpoint capture")
        device = next(iter(self.params.values())).device
        proof = gather(collective(lambda: fingerprint(payload), device, "state digest"))
        rng = gather(collective(rng_state, device, "RNG capture"))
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
        require("extension" in ck, "missing extension")
        ext = ck["extension"]
        if ck["step"] <= 5000:
            require(ext is None, "premature continuation")
        else:
            from a8_evidence import is_sha

            require(
                isinstance(ext, dict) and all(is_sha(ext.get(k)) for k in ("origin", "approval")),
                "missing continuation",
            )
        opt, sch = ck["optimizer"], ck["scheduler"]
        current_schedule = self.schedule.state_dict()
        require(
            sch.keys() == current_schedule.keys() and sch["lr_lambdas"] == current_schedule["lr_lambdas"],
            "scheduler schema",
        )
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

    def restore(self, path, authorize=None):
        device = next(iter(self.params.values())).device
        ck = collective(lambda: self.checked(path), device, "checkpoint validation")
        # Include every rank's RNG vector before authorization can add a 5K extension.
        proof = collective(lambda: fingerprint(ck), device, "checkpoint digest")
        require(len(set(gather(proof))) == 1, "rank restore mismatch before install")
        if authorize is not None:
            collective(lambda: authorize(ck), device, "checkpoint milestone")
        # Optimizer load hooks may mutate tensors by alias. Freeze the expected
        # digest before installing, including any authorized 5K extension.
        expected_state = collective(
            lambda: fingerprint({k: v for k, v in ck.items() if k != "rng"}), device, "expected state"
        )
        require(len(set(gather(expected_state))) == 1, "authorization changed checkpoint across ranks")
        before, initial = collective(
            lambda: (copy.deepcopy(self.state()), rng_state()), device, "restore backup"
        )
        previous = collective(lambda: fingerprint(before), device, "backup digest")

        def install():
            self.install(ck)
            expected = ck["rng"][dist.get_rank() if dist.is_initialized() else 0]
            restore_rng(expected)
            require(fingerprint(rng_state()) == fingerprint(expected), "installed RNG mismatch")

        try:
            collective(install, device, "checkpoint installation")
            proof = collective(lambda: fingerprint(self.state()), device, "restored digest")
            require(len(set(gather(proof))) == 1, "rank restore mismatch")
            require(proof == expected_state, "installed state differs from checkpoint")
        except Exception:

            def rollback():
                self.install(before)
                restore_rng(initial)
                require(fingerprint(self.state()) == previous, "failed state rollback")
                require(fingerprint(rng_state()) == fingerprint(initial), "failed RNG rollback")

            collective(rollback, device, "restore rollback")
            raise

    def checked(self, path):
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
        return ck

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
    device = params[0].device

    def objectives():
        w = C.weights(net.options, net._a6_step)
        signal = net.terms["surface"] * w["surface"]
        joint = sum(net.terms[t] * w[t] for t in w)
        return (("surface", signal), ("joint", joint), ("without", joint - signal)), rng_state()

    tasks, initial = collective(objectives, device, "shadow terms")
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
        for name, obj in tasks:
            collective(lambda: restore_rng(initial), device, "shadow RNG")
            grad = collective(
                lambda obj=obj: torch.autograd.grad(obj, params, allow_unused=True, retain_graph=True),
                params[0].device,
                "shadow backward",
            )
            gs = reduce_grads(params, grad)
            output[name] = collective(lambda gs=gs: trial(gs), params[0].device, "shadow render")
    finally:
        collective(lambda: restore_rng(initial), device, "shadow RNG rollback")
    return output
