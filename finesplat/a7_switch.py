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
    run.model.set_training_step(run.step+1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=run.head.dc.is_cuda):
        out = net(*inputs)
        loss = out.loss_metrics.loss
    row = run.update(loss)
    if (run.preflight and run.step==101) or (run.switch and run.step-run.switch in (1,2)):
        row["render"] = fingerprint(out.render)
    row.update(loss=float(loss.detach()), stats=run.model._a6_last_stats)
    return row


def restart_check(run, Model, device, ck, inputs, row):
    saved = rng_state()
    clone = Run.resume(Model(run.cfg).to(device),run.cfg,run.identity,ck,run.preflight)
    clone.model._a6_weights.update(run.model._a6_weights)
    net = wrap(clone)
    restore_rng(ck["rng"][rank_world()[0]])
    replay = advance(clone,net,inputs)
    expected = fingerprint(run.state())
    require(fingerprint(clone.state()) == expected and row["lr"]==replay["lr"]
            and row["stats"]["bg"]==replay["stats"]["bg"] and row["loss"]==replay["loss"] and row["render"]==replay["render"]
            and fingerprint(saved)==fingerprint(rng_state()), f"restart divergence {run.step}")
    restore_rng(saved)
    return dict(step=run.step,state=expected,batch=fingerprint(inputs),lr=row["lr"],
                background=row["stats"]["bg"],loss=row["loss"],render=row["render"])
