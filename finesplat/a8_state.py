"""Step-atomic A8 updates. Only a successful all-rank decision advances the cursor."""

import copy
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

    def update(self, loss):
        params = list(self.params.values())
        device = params[0].device
        require(agree(torch.isfinite(loss), device), "nonfinite loss")
        gs = reduce_grads(params, torch.autograd.grad(loss, params, allow_unused=True))
        for p, g in zip(params, gs):
            p.grad = g
        norm = torch.nn.utils.clip_grad_norm_(params, self.clip)
        require(agree(torch.isfinite(norm) & (norm > 0), device), "invalid clip norm")
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.schedule.step()
        with torch.no_grad():
            for n, p in self.params.items():
                self.ema[n].mul_(0.999).add_(p, alpha=0.001)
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
            scheduler=self.schedule.state_dict(),
        )

    def save(self, path):
        payload = self.state()
        proof = gather(fingerprint(payload))
        rng = gather(rng_state())
        require(len(set(proof)) == 1, "rank state divergence")
        if not dist.is_initialized() or dist.get_rank() == 0:
            tmp = Path(path).with_suffix(".writing")
            payload.update(rng=rng)
            payload["checksum"] = fingerprint(payload)
            require(not path.exists() and not tmp.exists(), "checkpoint collision")
            torch.save(payload, tmp)
            tmp.rename(path)
        if world() > 1:
            dist.barrier()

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
        self.model.load_state_dict(ck["model"], strict=True)
        require(ck["ema"].keys() == self.ema.keys(), "missing EMA")
        for k, v in self.ema.items():
            v.copy_(ck["ema"][k])
        self.opt.load_state_dict(ck["optimizer"])
        self.schedule.load_state_dict(ck["scheduler"])
        self.step = ck["step"]
        restore_rng(ck["rng"][dist.get_rank() if dist.is_initialized() else 0])


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(ck["format"] == "A8-v1" and ck.pop("checksum") == fingerprint(ck), "corrupt A8 checkpoint")
    return ck


def shadow(run, net, render, full):
    """Clone AdamW and its moments for each counterfactual. Never install full gradients."""
    params = list(run.params.values())
    signal = net.terms["surface"] * C.weights(net.options, net._a6_step)["surface"]
    total = net.terms
    w = C.weights(net.options, net._a6_step)
    joint = sum(total[t] * w[t] for t in w)
    initial = rng_state()
    output = {}
    try:
        for name, obj in (("surface", signal), ("joint", joint), ("without", joint - signal)):
            restore_rng(initial)
            gs = reduce_grads(params, torch.autograd.grad(obj, params, allow_unused=True, retain_graph=True))
            # deepcopy in one operation preserves optimizer references to the replica.
            other, opt = copy.deepcopy((run.params, run.opt))
            for p, g in zip(other.values(), gs, strict=True):
                p.grad = g
            torch.nn.utils.clip_grad_norm_(list(other.values()), run.clip, error_if_nonfinite=True)
            opt.step()
            delta = C.groups(other, [(q - p).detach().cpu() for p, q in zip(params, other.values())])
            b = {g: float(u @ delta[g]) for g, u in full.items()}
            moved = render(other)
            output[name] = dict(B=b, log=moved, lr=opt.param_groups[0]["lr"], step=run.step)
    finally:
        restore_rng(initial)
    return output
