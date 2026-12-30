"""A7 按完成步数恢复，按即将执行的步数调度。"""
import math
import random

import numpy as np
import torch
import torch.distributed as dist

from a7_model import KEY, ACTIVATION, DIRECTION, DC, GEO, require, packed, activate, split_head

FORMAT = "E6-2-A7-v1"


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def rates(p, step, switch):
    if switch is not None and step > switch:
        age = step - switch
        require(1 <= age <= p.refine_steps, "SH1 超出预算")
        decay = .5 + .5 * math.cos(math.pi * age / p.refine_steps)
        return dict(dc=p.refine_dc_lr * decay, shared=p.refine_lr * decay,
                    direction=p.direction_lr * min(1., age / p.transition) * decay)
    if step <= p.protect:
        return dict(dc=p.protect_dc_lr * min(1., step / p.protect_warmup))
    frac = min(1., (step - p.protect) / p.transition)
    return dict(dc=p.protect_dc_lr*(1-frac) + p.joint_dc_lr*frac, shared=p.joint_lr*frac)


def rng_state():
    n = np.random.get_state()
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                python=random.getstate(), numpy=(n[0], n[1].tolist(), *n[2:]))


def restore_rng(state):
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def check_meta(ck):
    require(ck["format"] == FORMAT and ck["activation"] == ACTIVATION and ck["reset_color"] is True,
            "不是 A7 完整断点或激活不符")
    s, k = ck["step"], ck["switch"]
    require(s == ck["param_update_step"] == ck["fwdbwd_pass_step"] and 0 < s <= 60000, "step")
    require(ck["phase"] == ("SH0" if k is None else "SH1"), "phase")
    if k is not None:
        require(15000 <= k <= 40000 and k % 5000 == 0 and k < s <= k + 20000, "switch")
    for key in ("model", "ema"):
        w = ck[key][KEY].view(16, 23, 1024)
        require(torch.isfinite(w).all() and w[:, DC].any(), "无有效 DC")
        if k is None:
            require(s <= 40000 and not w[:, DIRECTION].any(), f"{key} SH0 方向项异常")


class Run:
    def __init__(self, model, cfg, identity, preflight=False):
        # 调用者已完成清色、安装激活和分组，EMA 从此刻复制。
        self.model, self.cfg, self.identity = model, cfg, identity
        self.head = model.gaussian_decoder[1]
        self.ema = {k: v.clone() for k, v in packed(model).items()}
        self.step, self.switch, self.preflight = 0, None, preflight
        self.lock = None
        self.ledger = []
        model.requires_grad_(False)
        self.head.dc.requires_grad_(True)
        t = cfg.training
        self.opt = torch.optim.AdamW([dict(params=[self.head.dc], name="dc")],
                                     lr=0., weight_decay=t.weight_decay, betas=(t.beta1, t.beta2))

    def joint(self, lock):
        require(self.step >= self.cfg.a7.protect and self.model.protected, "保护期未通过或重复解冻")
        self.lock = lock
        groups = [[], []]
        for name, p in self.model.named_parameters():
            if name.startswith("loss_computer.") or p is self.head.dc or p is self.head.direction:
                continue
            p.requires_grad_(True)
            groups[int(p.ndim == 1 or getattr(p, "_no_weight_decay", False))].append(p)
        for ps, wd in zip(groups, (self.cfg.training.weight_decay, 0.)):
            if ps:
                self.opt.add_param_group(dict(params=ps, name="shared", weight_decay=wd))
        self.model.protected = False

    def unlock(self, step):
        require(self.switch is None and not self.model.protected and step <= self.step, "错误 SH1 入口")
        require(not self.head.direction.any() and not self.ema[KEY].view(16,23,-1)[:, DIRECTION].any(),
                "SH1 初值非零")
        self.switch = step
        self.head.direction_enabled = True
        self.head.direction.requires_grad_(True)
        self.opt.add_param_group(dict(params=[self.head.direction], name="direction"))
        require(self.head.direction not in self.opt.state, "方向项已有 AdamW 状态")

    @torch.no_grad()
    def update_ema(self):
        rate = 1. - self.cfg.a7.ema_decay
        target = self.ema[KEY].view(16, 23, -1)
        for ids, p in ((GEO, self.head.geo), (DC, self.head.dc), (DIRECTION, self.head.direction)):
            if p.requires_grad:
                target[:, ids] = torch.lerp(target[:, ids], p, rate)
        if not self.model.protected:
            for name, p in self.model.named_parameters():
                if name in self.ema and p.requires_grad:
                    self.ema[name].lerp_(p, rate)

    def update(self, loss):
        nxt = self.step + 1
        require(self.model.protected == (nxt <= self.cfg.a7.protect), "必须在 1K 停下验收和标定")
        lr = rates(self.cfg.a7, nxt, self.switch)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        dc = self.head.dc
        dc_grad = dc.grad.norm() if dc.grad is not None else loss.new_zeros(())
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.training.grad_clip_norm)
        bad = (~torch.isfinite(loss.detach()) | ~torch.isfinite(norm) |
               ~torch.isfinite(dc_grad) | (dc_grad <= 0)).int()
        if dist.is_initialized():
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        require(not bad, f"step {nxt} 非有限 loss/grad 或 DC 无梯度")
        old = dc.detach().clone()
        for g in self.opt.param_groups:
            g["lr"] = lr[g["name"]]
        self.opt.step()
        self.update_ema()
        delta = float((dc.detach()-old).abs().max())
        if self.switch is None:
            require(not self.head.direction.any(), f"step {nxt} 方向项在 SH0 漂移")
        elif nxt == self.switch + 1:
            require(self.head.direction.any() and self.opt.state[self.head.direction]["step"] == 1,
                    "SH1 首步未从零开始更新方向项")
        if self.model.protected:
            require(delta > 0 and len(self.opt.state) == 1,
                    f"step {nxt} 保护异常，DC delta={delta}")
        self.step = nxt
        return dict(step=nxt, grad=float(norm), dc_grad=float(dc_grad), dc_delta=delta, lr=lr)

    def save(self, path):
        rank, world = rank_world()
        states = [None]*world
        if world > 1:
            self.check_sync()
            dist.all_gather_object(states, rng_state())
        else:
            states[0] = rng_state()
        if rank == 0:
            require(not path.exists(), f"禁止覆盖 {path}")
            obj = dict(format=FORMAT, activation=ACTIVATION, reset_color=True,
                       model=packed(self.model), ema=self.ema, optimizer=self.opt.state_dict(),
                       scheduler=rates(self.cfg.a7, self.step, self.switch), config=self.identity,
                       step=self.step, fwdbwd_pass_step=self.step, param_update_step=self.step,
                       phase="SH0" if self.switch is None else "SH1", switch=self.switch,
                       calibration=self.lock, rng=states, preflight=self.preflight, ledger=self.ledger)
            check_meta(obj)
            tmp = path.with_suffix(".part")
            torch.save(obj, tmp)
            tmp.replace(path)
        if world > 1:
            dist.barrier()

    @torch.no_grad()
    def check_sync(self):
        # 先用小对象核对阶段和状态键，再逐张量比较，避免不同阶段发出不同的通信序列。
        meta = (self.step, self.switch, self.head.direction_enabled,
                [(g["name"], g["lr"], len(g["params"])) for g in self.opt.param_groups])
        heads = (self.head.geo, self.head.dc, self.head.direction)
        keys = [sorted(self.opt.state.get(p, {})) for p in heads]
        gathered = [None]*dist.get_world_size()
        dist.all_gather_object(gathered, (meta, keys))
        require(all(r == gathered[0] for r in gathered), "DDP 阶段或优化器组不同步")
        tensors = {"head": self.head.assemble(True), "ema": self.ema[KEY]}
        for name, p, group in zip(("geo","dc","direction"), heads, keys):
            for key in group:
                tensors[f"{name}.{key}"] = self.opt.state[p][key].to(p.device)
        for name, value in tensors.items():
            ref = value.contiguous().clone()
            dist.broadcast(ref, 0)
            require(torch.equal(value, ref), f"step {self.step} DDP {name} 不一致")

    @classmethod
    def resume(cls, model, cfg, identity, ck, preflight=False):
        check_meta(ck)
        rank, world = rank_world()
        require(ck["preflight"] == preflight and ck["config"] == identity and len(ck["rng"]) == world,
                "预检/正式、配置、清单、代码或 world_size 不符")
        model.load_state_dict(ck["ema"], strict=True)
        activate(model)
        # 从 EMA 复制后再写入模型，保证二者不共享存储。
        split_head(model)
        run = cls(model, cfg, identity, preflight)
        with torch.no_grad():
            w = ck["model"][KEY].view(16, 23, -1)
            for ids, param in ((DC, run.head.dc), (GEO, run.head.geo), (DIRECTION, run.head.direction)):
                param.copy_(w[:, ids])
            current = packed(model)
            require(current.keys() == ck["model"].keys(), "model keys mismatch")
            for name, param in current.items():
                if name != KEY:
                    param.copy_(ck["model"][name])
        run.step, run.ledger = ck["step"], ck["ledger"]
        if run.step > cfg.a7.protect:
            require(ck["calibration"], "缺少三系数")
            run.joint(ck["calibration"])
        if ck["switch"] is not None:
            # 恢复已训练方向项，不能走要求全零的首次解锁入口。
            run.switch = ck["switch"]
            run.head.direction_enabled = True
            run.head.direction.requires_grad_(True)
            run.opt.add_param_group(dict(params=[run.head.direction], name="direction"))
        lr = rates(cfg.a7, run.step, run.switch)
        require(ck["scheduler"] == lr, "scheduler mismatch")
        expected = [g["name"] for g in run.opt.param_groups]
        run.opt.load_state_dict(ck["optimizer"])
        for name, g in zip(expected, run.opt.param_groups):
            require(g["name"] == name and g["lr"] == lr[name], "AdamW group mismatch")
            age = run.step - {"dc": 0, "shared": cfg.a7.protect, "direction": run.switch}[name]
            for p in g["params"]:
                state = run.opt.state.get(p)
                if state or name != "shared" or p is run.head.geo:
                    require(state and state["step"].item() == age and
                            state["exp_avg"].shape == state["exp_avg_sq"].shape == p.shape,
                            f"AdamW {name} 恢复失败")
        restore_rng(ck["rng"][rank])
        return run
