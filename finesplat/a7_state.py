"""A7 按完成步数恢复，按即将执行的步数调度。"""
import math
import hashlib
from a7_audit import accumulate, digest, merge
import random

import numpy as np
import torch
import torch.distributed as dist

from a7_model import KEY, ACTIVATION, DIRECTION, DC, GEO, require, packed, activate, split_head

FORMAT = "E6-2-A7-v2"

# Only the explicitly extended SH0 run can cross 40K. Its calibration remains
# bound to the original 1K identity, including the two pre-extension sources.
BASE_ID = "129a931e5b8bf55304b0b70db61a56f1d2537381c870175bce5aa057a79ac885"
BASE_5K = "966ebfae33e27ac069901c248e94aa38835f01ba333a27661baa3c8fb8f96efc"
BASE_CODE = {
    "163_train_a7.py": "64931d1aeae5fe6186e31a2bed072f5a4c8be3b6bd87fc8008fdd377d7a1aca3",
    "a7_state.py": "970fea5b28e1117fa784d2eb8285ee6d77932a16bf6ef1d5f084b9380a0341ae",
}


def original_identity(identity):
    base = dict(identity)
    require(base.pop("sh0_long", None) == BASE_ID, "缺 SH0 长周期身份")
    base["code"] = {**base["code"], **BASE_CODE}
    require(digest(base) == BASE_ID, "SH0 长周期配方、依赖、数据或模型身份漂移")
    return base


def check_long_chain(ck):
    s = ck["step"]
    parents = ck["parents"]
    require(40000 <= s <= 60000 and not ck["preflight"] and ck["switch"] is None
            and ck["decision"] is None and parents.get("5000") == BASE_5K
            and set(parents) == {str(i) for i in range(5000, s, 5000)}
            and all(isinstance(v, str) and len(v) == 64 for v in parents.values()),
            "SH0 长周期仅接受正式 5K 链的 40K 及后续完整档")
    require(ck["calibration"]["sha256"] == "59c416c9b0e09ee3f7f8990155cb53bd23c74b10e6ddbf8724d0c3e957a5b745"
            and ck["calibration"]["checkpoint"] == "823953ae1634940955b6b8cc28b95a715b1da61c41ffb899604dea9aba446ffe",
            "1K 或三系数标定不符")


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def rates(p, step, switch):
    if switch is not None and step >= switch:
        age = step - switch
        require(0 <= age <= p.refine_steps, "SH1 超出预算")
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


def fingerprint(value):
    h = hashlib.sha256()

    def visit(x):
        if torch.is_tensor(x):
            t = x.detach().cpu().contiguous()
            h.update(str((t.dtype, t.shape)).encode())
            h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
        elif isinstance(x, dict):
            for k in sorted(x):
                visit(k)
                visit(x[k])
        elif isinstance(x, (tuple,list)):
            h.update(str(len(x)).encode())
            for v in x:
                visit(v)
        else:
            h.update(repr(x).encode()+b"\0")
    visit(value)
    return h.hexdigest()


def tensors_finite(tensors):
    # Reduce on each device before crossing the PCIe boundary.
    groups = {}
    for x in tensors:
        if torch.is_tensor(x) and x.is_floating_point():
            groups.setdefault((x.device,x.dtype), []).append(x.detach())
    return all(torch.stack(torch._foreach_norm(xs, float("inf"))).isfinite().all().item()
               for xs in groups.values())


def check_integrity(ck):
    require(ck["integrity"] == fingerprint({k:v for k,v in ck.items() if k!="integrity"}),
            "checkpoint integrity mismatch")
    check_meta(ck)


def check_meta(ck):
    require(ck["format"] == FORMAT and ck["activation"] == ACTIVATION and ck["reset_color"] is True,
            "不是 A7 完整断点或激活不符")
    s, k = ck["step"], ck["switch"]
    require(s == ck["param_update_step"] == ck["fwdbwd_pass_step"] and 0 < s <= 60000, "step")
    require(bool(ck["calibration"]) == (s>1000), "calibration stage mismatch")
    require(ck["phase"] == ("SH0" if k is None else "SH1"), "phase")
    if "sh0_long" in ck["config"] or (k is None and s > 40000):
        original_identity(ck["config"])
        check_long_chain(ck)
    if k is not None:
        require(15000 <= k <= 40000 and k % 5000 == 0 and k <= s <= k + 20000, "switch")
    require(ck["pending_first"] == (k == s) and ck["direction_age"] == (s-k if k else None)
            and (k is None or ck["decision"]), "missing switch evidence")
    for key in ("model", "ema"):
        require(tensors_finite(ck[key].values()), f"nonfinite {key}")
        w = ck[key][KEY].view(16, 23, 1024)
        require(torch.isfinite(w).all() and w[:, DC].any(), "无有效 DC")
        if k is None or k == s:
            require(not w[:, DIRECTION].any(), f"{key} SH0 方向项异常")


class Run:
    def __init__(self, model, cfg, identity, preflight=False):
        # 调用者已完成清色、安装激活和分组，EMA 从此刻复制。
        self.model, self.cfg, self.identity = model, cfg, identity
        self.head = model.gaussian_decoder[1]
        self.ema = {k: v.clone() for k, v in packed(model).items()}
        self.step, self.switch, self.preflight = 0, None, preflight
        self.lock = None
        self.ledger = []
        self.decision = None
        self.parents = {}
        self.health = {}
        self.local_health = {}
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

    def unlock(self, step, decision):
        require(self.switch is None and not self.model.protected and step == self.step and decision, "错误 SH1 入口")
        require(not self.head.direction.any() and not self.ema[KEY].view(16,23,-1)[:, DIRECTION].any(),
                "SH1 初值非零")
        self.switch, self.decision = step, decision
        self.head.direction_enabled = True
        self.head.direction.requires_grad_(True)
        self.opt.add_param_group(dict(params=[self.head.direction], name="direction"))
        for g in self.opt.param_groups:
            g["lr"] = rates(self.cfg.a7,step,step)[g["name"]]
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
        first = self.switch is not None and nxt == self.switch+1
        audit = {}
        if first:
            for g in self.opt.param_groups:
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    key = "geo" if p is self.head.geo else g["name"]
                    record = audit.setdefault(key, [0.,0.])
                    record[0] += float(p.grad.norm())**2
        self.opt.step()
        self.update_ema()
        healthy = tensors_finite(list(self.model.state_dict().values()) + list(self.ema.values())
                                 + [v for st in self.opt.state.values() for v in st.values()])
        delta = float((dc.detach()-old).abs().max())
        frozen_ok = self.switch is not None or not self.head.direction.any()
        protect_ok = not self.model.protected or (delta>0 and len(self.opt.state)==1)
        first_ok = not first or (self.head.direction.any() and
                                  self.opt.state.get(self.head.direction,{}).get("step",0)==1)
        failure = loss.new_tensor(int(not (healthy and frozen_ok and protect_ok and first_ok)), dtype=torch.int32)
        if dist.is_initialized():
            dist.all_reduce(failure, op=dist.ReduceOp.MAX)
        require(not failure, f"step {nxt} 跨卡更新失败，local finite={healthy} SH0={frozen_ok} "
                             f"保护={protect_ok} SH1首步={first_ok} DC delta={delta}")
        self.step = nxt
        return dict(step=nxt, first_grad_sq={k:v[0] for k,v in audit.items()}, grad=float(norm), dc_grad=float(dc_grad), dc_delta=delta, lr=lr)

    def state(self):
        names = {id(p): k for k,p in self.model.named_parameters()}
        return dict(model=packed(self.model), ema=self.ema, optimizer=self.opt.state_dict(),
                    members=[[names[id(p)] for p in g["params"]] for g in self.opt.param_groups],
                    step=self.step, switch=self.switch, calibration=self.lock,
                    decision=self.decision, parents=self.parents)

    def observe(self, row):
        accumulate(self.local_health,row)
        summary = self.local_health[row["stats"]["source"]]
        expected = rates(self.cfg.a7,self.step,self.switch)
        summary["lr_errors"] = summary.get("lr_errors",0)+int(row["lr"]!=expected)

    def save(self, path):
        rank, world = rank_world()
        states = [None]*world
        if world > 1:
            self.check_sync()
            dist.all_gather_object(states, rng_state())
        else:
            states[0] = rng_state()
        parts = [self.local_health]*world
        if world > 1:
            dist.all_gather_object(parts,self.local_health)
        self.health = merge([self.health,*parts])
        self.local_health = {}
        if rank == 0:
            require(not path.exists(), f"禁止覆盖 {path}")
            obj = dict(format=FORMAT, activation=ACTIVATION, reset_color=True,
                       **self.state(), pending_first=self.step == self.switch,
                       direction_age=self.step-self.switch if self.switch else None, health=self.health,
                       scheduler=rates(self.cfg.a7, self.step, self.switch), config=self.identity,
                       fwdbwd_pass_step=self.step, param_update_step=self.step,
                       phase="SH0" if self.switch is None else "SH1",
                       rng=states, preflight=self.preflight, ledger=self.ledger)
            obj["integrity"] = fingerprint(obj)
            check_meta(obj)
            tmp = path.with_suffix(".part")
            torch.save(obj, tmp)
            tmp.replace(path)
        if world > 1:
            dist.barrier()

    @torch.no_grad()
    def check_sync(self):
        value = fingerprint((self.state(),self.model.protected,self.head.direction_enabled,self.identity))
        gathered = [None]*dist.get_world_size()
        dist.all_gather_object(gathered, value)
        require(len(set(gathered)) == 1, f"DDP 模型、EMA、优化器或阶段不一致 {gathered}")

    @classmethod
    def resume(cls, model, cfg, identity, ck, preflight=False):
        check_integrity(ck)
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
        run.parents, run.health, run.decision = ck["parents"].copy(), ck["health"], ck["decision"]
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
        proposed = ck["optimizer"]
        require(run.state()["members"] == ck["members"] and len(expected)==len(proposed["param_groups"]),
                "optimizer membership")
        for actual, saved in zip(run.opt.state_dict()["param_groups"], proposed["param_groups"]):
            require(dict(actual,lr=lr[actual["name"]]) == saved, "AdamW options/order mismatch")
        require(tensors_finite(v for st in proposed["state"].values() for v in st.values()), "坏动量")
        expected_ids = {i for g in proposed["param_groups"] for i in g["params"]
                        if not (g["name"]=="direction" and ck["pending_first"])}
        require(set(proposed["state"])==expected_ids, "missing/extra AdamW state")
        # AdamW casts moments on load. Reject invalid state before an implicit
        # cast can hide corruption or a negative second moment reaches sqrt.
        for saved, group in zip(proposed["param_groups"], run.opt.param_groups):
            for i,p in zip(saved["params"],group["params"],strict=True):
                if i not in expected_ids:
                    continue
                state = proposed["state"][i]
                require(set(state)=={"step","exp_avg","exp_avg_sq"}
                        and all(torch.is_tensor(x) for x in state.values())
                        and state["step"].ndim==0 and state["step"].dtype==torch.float32
                        and all(state[k].dtype==p.dtype and state[k].shape==p.shape
                                for k in ("exp_avg","exp_avg_sq"))
                        and state["exp_avg_sq"].amin()>=0, f"损坏的 AdamW 状态 {group['name']}/{i}")
        # AdamW may reuse CPU step storage (and CPU moments). Keep the small
        # preflight checkpoint immutable for the independent transition check.
        if preflight:
            import copy
            proposed = copy.deepcopy(proposed)
        run.opt.load_state_dict(proposed)
        for name, g in zip(expected, run.opt.param_groups):
            require(g["name"] == name and g["lr"] == lr[name], "AdamW group mismatch")
            age = run.step - {"dc": 0, "shared": cfg.a7.protect, "direction": run.switch}[name]
            for p in g["params"]:
                state = run.opt.state.get(p)
                if age == 0:
                    require(not state and name=="direction", "T2 方向状态非空")
                else:
                    require(state and state["step"].item() == age and
                            state["exp_avg"].shape == state["exp_avg_sq"].shape == p.shape,
                            f"AdamW {name} 恢复失败")
        restore_rng(ck["rng"][rank])
        return run
