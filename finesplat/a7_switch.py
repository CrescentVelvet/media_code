"""SH1 checkpoint boundaries and same-batch restart verification."""
import math
import torch
from a7_model import KEY, DC, GEO, DIRECTION, packed, require, activate
from a7_state import Run, rank_world, fingerprint, rates, rng_state, restore_rng
import a7_probe as probe


def validate_limits(limits, sha256):
    require(limits["sha256"]==sha256 and limits["basis"].strip(), "缺 T3 预登记")
    for section,names in (
        ("parameters", ("geo","dc","shared","direction")),
        ("outputs", ("xyz","depth","image_offset","scale","rotation","opacity","point_alpha",
                     "feature","rgb","alpha","ed","ed_valid","ray_alpha","ray_ed","ray_ed_valid")),
    ):
        fields = limits[section]
        require(set(fields)==set(names), "T3 limits "+section)
        for name,value in fields.items():
            require(type(value) in (int,float) and math.isfinite(value) and value>=0 and
                    (section!="parameters" or value>0) and (not name.endswith("_valid") or value<=1),
                    "invalid T3 bound "+name)


def wrap(run):
    model = run.model
    model.train()
    if rank_world()[1] == 1:
        return model
    run.check_sync()
    return torch.nn.parallel.DistributedDataParallel(model, device_ids=[torch.cuda.current_device()] if run.head.dc.is_cuda else None,
                                                     broadcast_buffers=False, find_unused_parameters=True)


def boundary(run, pair, Model, out, device, decision, diagnostic, gradient):
    saved = rng_state()
    before = run.state()
    inherited = fingerprint(before)
    ema = diagnostic(Model,run.cfg,run.ema,device)
    targets = {"model":run.model,"ema":ema}
    initial, report = {}, {}
    for label, obj in targets.items():
        a = probe.capture(obj,pair,native_dc=True)
        b = probe.capture(obj,pair)
        report[label] = {"T0_T1":probe.compare(a,b)}
        initial[label] = (a,b)
    run.unlock(run.step,decision)
    ema.gaussian_decoder[1].direction_enabled = True
    report["grad"] = gradient(run.model,pair,run.step+1,("dc","direction","geo","dpt","shared"))
    net = wrap(run)
    if rank_world()[1]>1:
        run.check_sync()
    for label,obj in targets.items():
        a,b = initial[label]
        current = probe.capture(obj,pair)
        report[label].update(T0_T2=probe.compare(a,current),T1_T2=probe.compare(b,current))
        plain = Model(run.cfg).to(device)
        plain.load_state_dict(packed(obj),strict=True)
        activate(plain)
        report[label]["linear"] = probe.compare(current,probe.capture(plain,pair))
        del plain
    # Compare the old group options and moments even after DDP's initial broadcast.
    after = run.state()
    after["optimizer"]["param_groups"].pop()
    after["members"].pop()
    after.update(switch=None, decision=None)
    for g,old in zip(after["optimizer"]["param_groups"], before["optimizer"]["param_groups"]):
        g["lr"] = old["lr"]
    require(fingerprint(after) == inherited and not run.opt.state.get(run.head.direction), "T2 inheritance")
    report.update(inherited=inherited,T2=fingerprint(run.state()),step=run.step)
    probe.write(out,report)
    restore_rng(saved)
    return net


@torch.no_grad()
def first_step(run, initial, pair, Model, diagnostic, device, limits, row):
    require(run.step==run.switch+1 and row["lr"]==rates(run.cfg.a7,run.step,run.switch)
            and set(row["first_grad_sq"])=={"shared","dc","geo","direction"}
            and all(0 < v < float("inf") for v in row["first_grad_sq"].values()), "T3 gradient/LR")
    # Read T2 from its mmap, so comparisons never alias live optimizer tensors.
    saved = rng_state()
    current = packed(run.model)
    groups = {name:g["name"] for names,g in zip(run.state()["members"],run.opt.param_groups)
              for name in names}
    changes = {}
    for name,p in current.items():
        prior = initial["model"][name].to(device)
        old = initial["ema"][name].to(device)
        if name == KEY:
            for label,ids in (("dc",DC),("direction",DIRECTION),("geo",GEO)):
                delta = (p-prior).view(16,23,-1)[:,ids]
                changes[label] = float(delta.abs().max())
        elif name in groups:
            changes["shared"] = max(changes.get("shared",0.),float((p-prior).abs().max()))
        active = name in groups or name == KEY
        expected = torch.lerp(old,p,1-run.cfg.a7.ema_decay) if active else old
        require(torch.equal(run.ema[name],expected), "T3 EMA mismatch "+name)
    require(all(v>0 and v<=limits["parameters"][k] for k,v in changes.items()), f"T3 delta {changes}")
    for group in run.opt.param_groups:
        age = run.step-{"dc":0,"direction":run.switch,"shared":run.cfg.a7.protect}[group["name"]]
        for p in group["params"]:
            require(run.opt.state[p]["step"] == age, "T3 optimizer clock")
    report = dict(changes=changes,grad=row["first_grad_sq"],lr=row["lr"])
    for key,state in (("model",current),("ema",run.ema)):
        model = diagnostic(Model,run.cfg,initial[key],device)
        before = probe.capture(model,pair)
        del model
        model = diagnostic(Model,run.cfg,state,device)
        model.gaussian_decoder[1].direction_enabled = True
        report[key] = probe.transition(before,probe.capture(model,pair),limits["outputs"])
        del model,before
    restore_rng(saved)
    return report


def advance(run, net, inputs):
    if run.preflight and run.step == 100:
        before = dict(state=fingerprint(run.state()), rng=rng_hashes(), batch=fingerprint(inputs))
    run.model.set_training_step(run.step+1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=run.head.dc.is_cuda):
        out = net(*inputs)
        loss = out.loss_metrics.loss
    row = run.update(loss)
    if run.preflight and run.step == 101:
        row["_before101"] = before
    if (run.preflight and run.step==101) or (run.switch and run.step-run.switch in (1,2)):
        row["render"] = fingerprint(out.render)
    row.update(loss=float(loss.detach()), stats=run.model._a6_last_stats)
    return row


# Only the protected DC-only 100 -> 101 diagnostic has a measured H100
# round-off baseline. SH1 and CPU replays still require identical state.
# The 8-way H100 mean differed by 9.54e-7. Clipped BF16-path UE
# gradients on 3090 differed by 4.70e-5 in the repeated-backward control.
DC_OUTSIDE_CONTROL = 1e-5
DC_MAX_ABS = 1e-4
DC_MAX_REL_L2 = 1e-4


def rng_hashes():
    return {k: fingerprint(v) for k, v in rng_state().items()}


def gradient_difference(a, b):
    require(a.shape == b.shape == (16, 3, 1024) and a.dtype == b.dtype == torch.float32,
            "DC gradient layout")
    d = (a - b).abs()
    scale = min(float(a.norm()), float(b.norm()))
    require(scale > 0 and math.isfinite(scale) and d.isfinite().all(), "invalid DC gradient")
    return dict(changed=int(d.count_nonzero()), max=float(d.max()), rel_l2=float(d.norm()) / scale)


def outside_control(a, b, control):
    # Large differences require evidence at the same coordinate.
    return float(torch.maximum(torch.minimum(b,control)-a,
                               a-torch.maximum(b,control)).clamp_min(0).max())


def check_noise(diffs, cuda, excess):
    require(set(diffs) == {"online_replay", "control_replay", "online_control"}, "missing DC controls")
    for name, d in diffs.items():
        require(0 <= d["changed"] <= 49152 and 0 <= d["max"] <= DC_MAX_ABS
                and 0 <= d["rel_l2"] <= DC_MAX_REL_L2 and (d["changed"] == 0) == (d["max"] == 0)
                and (cuda or d["changed"] == 0), f"DC gradient divergence {name} {d}")
    require(not diffs["online_replay"]["changed"] or diffs["control_replay"]["changed"],
            "DC difference not reproduced by repeated backward")
    require(0 <= excess <= DC_OUTSIDE_CONTROL, "DC outside repeated-backward range")


def check_restart_report(report):
    require(report["version"] == 2 and report["step"] == 101 and report["status"] == "ok"
            and set(report["exact"]) == {"pre_state", "pre_rng", "batch", "render", "loss", "background",
                                         "lr", "post_rng", "online_update", "replay_update"}
            and all(v is True for v in report["exact"].values()), "incomplete restart verification")
    check_noise(report["gradients"], report["cuda"], report["outside_control"])
    require(report["state"] == report["online_expected"] and report["replay_state"] == report["replay_expected"]
            and (report["gradients"]["online_replay"]["changed"] or report["state"] == report["replay_state"]),
            "restart update fingerprint")


def dc_snapshot(run):
    state = run.opt.state[run.head.dc]
    return dict(dc=run.head.dc.detach(), ema=run.ema[KEY].view(16,23,-1)[:,DC],
                m=state["exp_avg"], v=state["exp_avg_sq"], clock=state["step"])


def expected_update(ck, grad, cfg, lr):
    """Recompute just the small DC update. Everything else must equal the original checkpoint."""
    import copy
    require(ck["step"] == 100 and ck["preflight"] and ck["members"] == [["gaussian_decoder.1.dc"]],
            "wrong DC checkpoint")
    old = ck["model"][KEY].view(16,23,-1)[:,DC].to(grad.device)
    dc = torch.nn.Parameter(old.contiguous().clone())
    opt = torch.optim.AdamW([dc])
    opt.load_state_dict(copy.deepcopy(ck["optimizer"]))
    opt.param_groups[0]["lr"] = lr["dc"]
    dc.grad = grad.detach().clone()
    opt.step()
    expected = {k:ck[k] for k in ("members","switch","calibration","decision","parents")}
    expected.update(step=101, optimizer=opt.state_dict())
    for k in ("model","ema"):
        w = ck[k][KEY].clone()
        view = w.view(16,23,-1)
        new = dc.detach()
        if k == "ema":
            new = torch.lerp(view[:,DC].to(grad.device),new,1. - cfg.a7.ema_decay)
        view[:,DC] = new.cpu()
        expected[k] = {**ck[k], KEY:w}
    return fingerprint(expected)


def dc_replay(run, clone, net, ck, inputs, row, saved, report):
    rank = rank_world()[0]
    before = row.pop("_before101")
    initial = ck["rng"][rank]
    report.update(version=2, cuda=run.head.dc.is_cuda, status="blocked", exact={})
    exact = report["exact"]
    exact["pre_state"] = before["state"] == fingerprint(clone.state())
    exact["batch"] = before["batch"] == report["batch"]
    report["rng_before"] = dict(online=before["rng"], checkpoint={k:fingerprint(v) for k,v in initial.items()})
    exact["pre_rng"] = before["rng"] == report["rng_before"]["checkpoint"] == rng_hashes()

    # Same restored model, same batch and RNG. No optimizer step in the control.
    clone.model.set_training_step(101)
    clone.opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=report["cuda"]):
        out = net(*inputs)
        loss = out.loss_metrics.loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(clone.model.parameters(), clone.cfg.training.grad_clip_norm)
    control = clone.head.dc.grad.detach().clone()
    control_render, control_loss = fingerprint(out.render), float(loss.detach())
    control_bg, control_rng = clone.model._a6_last_stats["bg"], rng_hashes()
    del out, loss
    restore_rng(initial)
    replay = advance(clone,net,inputs)
    report["rng_after"] = dict(online={k:fingerprint(v) for k,v in saved.items()},
                               replay=rng_hashes(), control=control_rng)
    exact.update(render=row["render"] == replay["render"] == control_render,
                 loss=row["loss"] == replay["loss"] == control_loss,
                 background=row["stats"]["bg"] == replay["stats"]["bg"] == control_bg,
                 lr=row["lr"] == replay["lr"] == rates(run.cfg.a7,101,None),
                 post_rng=report["rng_after"]["online"] == control_rng == report["rng_after"]["replay"])
    a, b = run.head.dc.grad, clone.head.dc.grad
    report["outside_control"] = outside_control(a,b,control)
    report["gradients"] = dict(online_replay=gradient_difference(a,b),
                               control_replay=gradient_difference(control,b),
                               online_control=gradient_difference(a,control))
    cloned = dc_snapshot(clone)
    report["update_max_abs"] = {k:float((v-cloned[k]).abs().max())
                                for k,v in dc_snapshot(run).items()}
    report["online_expected"] = expected_update(ck,a,run.cfg,row["lr"])
    report["replay_expected"] = expected_update(ck,b,run.cfg,replay["lr"])
    report["replay_state"] = fingerprint(clone.state())
    exact["online_update"] = report["state"] == report["online_expected"]
    exact["replay_update"] = report["replay_state"] == report["replay_expected"]
    error = None
    try:
        check_restart_report(dict(report,status="ok"))
    except ValueError as exc:
        error = str(exc)
    if rank_world()[1] > 1:
        errors = [None] * rank_world()[1]
        torch.distributed.all_gather_object(errors,error)
        require(not any(errors), f"restart 101 rank errors {errors}")
    require(error is None, f"restart 101 {error}")
    report["status"] = "ok"


def restart_check(run, Model, device, ck, inputs, row, path=None):
    saved = rng_state()
    report = dict(step=run.step,state=fingerprint(run.state()),batch=fingerprint(inputs),lr=row["lr"],
                  background=row["stats"]["bg"],loss=row["loss"],render=row["render"])
    try:
        clone = Run.resume(Model(run.cfg).to(device),run.cfg,run.identity,ck,run.preflight)
        clone.model._a6_weights.update(run.model._a6_weights)
        net = wrap(clone)
        restore_rng(ck["rng"][rank_world()[0]])
        if run.preflight and run.step == 101:
            dc_replay(run,clone,net,ck,inputs,row,saved,report)
        else:
            replay = advance(clone,net,inputs)
            require(fingerprint(clone.state()) == report["state"] and row["lr"]==replay["lr"]
                    and row["stats"]["bg"]==replay["stats"]["bg"] and row["loss"]==replay["loss"]
                    and row["render"]==replay["render"] and fingerprint(saved)==fingerprint(rng_state()),
                    f"restart divergence {run.step}")
        return report
    except Exception as exc:
        report.update(status="blocked",error=str(exc))
        raise
    finally:
        restore_rng(saved)
        if path is not None:
            probe.write(path,report)
