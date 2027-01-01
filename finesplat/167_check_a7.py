#!/usr/bin/env python3
"""本地 CPU/Gloo 回归及可选 CUDA 真模型探针。不启动训练。"""
import argparse
import copy
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.distributed as dist
from torch import nn
from omegaconf import OmegaConf

import a7_model as m
import a7_probe as probe
import a7_calibration as cal
from a7_state import Run, rates

train = importlib.import_module("163_train_a7")
decision = importlib.import_module("166_decide_a7")


class Fixture(nn.Module):
    protected = True

    def __init__(self):
        super().__init__()
        self.gaussian_decoder = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024,368,bias=False))

    def forward(self,x):
        return self.gaussian_decoder(x)


class FullFixture(Fixture):
    def __init__(self,cfg):
        super().__init__()
        self.transformer = nn.Linear(8,8)
        self.dpt_head = nn.Linear(8,1024)
        self.step = 0
        self._a6_weights = {}

    def set_training_step(self,step):
        self.step = step

    def forward(self,x):
        from collections import namedtuple
        out = super().forward(self.dpt_head(self.transformer(x)))
        self._a6_last_stats = dict(bg={"step":self.step})
        return namedtuple("Output","render loss_metrics")(out,namedtuple("Metrics","loss")(out.square().mean()+out.mean()))


def fixture():
    model = Fixture()
    m.clear_color(model)
    m.activate(model)
    m.split_head(model)
    return Run(model, OmegaConf.load(m.CONFIG), {"toy":True})


def preflight_fixture(root, device="cpu"):
    cfg = OmegaConf.load(m.CONFIG)
    model = FullFixture(cfg).to(device)
    m.clear_color(model)
    m.activate(model)
    m.split_head(model)
    run = Run(model,cfg,dict(preflight_id="trial"),True)
    net = train.switch.wrap(run)
    x = (torch.randn(2,8,device=device),)
    train.switch.advance(run,net,x)
    run.step = 100
    run.opt.state[run.head.dc]["step"].fill_(100)
    run.opt.param_groups[0]["lr"] = rates(cfg.a7,100,None)["dc"]
    run.save(root/"100")
    row = train.switch.advance(run,net,x)
    return run, row, x


def ddp_worker(rank, path):
    torch.set_num_threads(1)
    torch.manual_seed(777)
    dist.init_process_group("gloo", init_method=(path/"init").as_uri(), rank=rank, world_size=2)
    try:
        cfg = OmegaConf.load(m.CONFIG)
        model = FullFixture(cfg)
        m.clear_color(model)
        m.activate(model)
        m.split_head(model)
        run = Run(model,cfg,{"toy":True})
        net = train.switch.wrap(run)
        torch.manual_seed(400+rank)
        x = torch.randn(2,8)
        run.update(net(x).loss_metrics.loss)
        run.save(path/"ddp.pt")
        ck = train.load(path/"ddp.pt")
        probe.weights(ck["model"], m.packed(run.model))
        run = Run.resume(FullFixture(cfg),run.cfg,run.identity,ck)
        run.cfg.a7.protect = 1
        run.joint({"fixture":True})
        net = train.switch.wrap(run)
        run.update(net(x).loss_metrics.loss)
        run.unlock(2,{"test":True})
        run.check_sync()
        net = train.switch.wrap(run)
        run.update(net(x).loss_metrics.loss)
        run.check_sync()
        for t in (run.model.transformer.weight.data,run.ema["dpt_head.bias"],
                  run.opt.state[run.model.gaussian_decoder[0].weight]["exp_avg"]):
            if rank:
                t.add_(1.)
            with unittest.TestCase().assertRaises(ValueError):
                run.check_sync()
            dist.broadcast(t,0)
        expected = m.packed(run.model)[m.KEY].clone()
        dist.broadcast(expected, 0)
        assert torch.equal(m.packed(run.model)[m.KEY],expected)
        with unittest.TestCase().assertRaises(ValueError):
            run.update(net(x).loss_metrics.loss * (float("nan") if rank else 1.))
        assert run.step == 3 and torch.equal(m.packed(run.model)[m.KEY],expected)
        torch.manual_seed(777)
        run, row, x = preflight_fixture(path)
        replay = train.switch.restart_check
        ck = train.load(path/"100")
        replay(run,FullFixture,"cpu",ck,x,copy.deepcopy(row))
        if rank:
            run.ema[m.KEY][0,0].add_(.001)
        with unittest.TestCase().assertRaisesRegex(ValueError,"rank errors"):
            replay(run,FullFixture,"cpu",ck,x,copy.deepcopy(row))
    finally:
        dist.destroy_process_group()


def fake_report(step):
    import a7_audit as audit
    domains, units = {}, {}
    ids = list(range(10))
    for d,n in decision.COUNTS.items():
        values = {m:(22. if m.endswith("psnr") else .2 if m.endswith("lpips")
                    else .9 if "coverage" in m else .1) for domain,m in decision.METRICS if domain==d}
        labels = {k:values.copy() for k in ("A5","A7")}
        units[d] = {str(i):dict(window=dict(input_indices=ids.copy(),target_indices=list(range(10,20)),
                     identity=str(i%3),camera=str(i),context=ids[:8],novel=ids[8:],roi="roi"),
                     scores=copy.deepcopy(labels)) for i in range(n)}
        if d=="hisilicon":
            units[d] = {str(i):u for i,u in enumerate(units[d].values(),1)}
            for u in units[d].values():
                u["window"]["target_indices"]=ids.copy()
                for r in u["scores"].values():
                    r.update(n_inputs=10,target_view_count=10,n_midpoints=9)
        domains[d] = dict(status="ok",scope="full",validation_issues=[],missing_required_metrics={},plan={},
                          accounting=dict(planned=n,n_common_paired=n),labels=labels)
    health = {}
    for src,w in decision.DEFAULT_WEIGHTS.items():
        n = round(40000*w)
        health[src] = dict.fromkeys(audit.HEALTH,.1*n)
        health[src].update(samples=n,dc_delta=.01*n,dc_grad=n,min_dc_grad=1,min_dc_delta=.001,
                           min_lr=1e-5,max_lr=1e-5,lr=n*1e-5,lr_errors=0,sh1_saturated=0)
    return dict(format="E6-2-A7-eval-v1",status="ok",issues=[],strict=True,reference_label="A5",
                ckpts=dict(A5=dict(sha256=decision.A5),A7=dict(sha256=str(step))),
                metrics_weighted=False,background="white",split="dev",domains=domains,
                data_policy=decision.prep.POLICY,scan_diagnostic=[],
                manifest_sha256="x",hs_mask_index_sha256="y",ue_windows_sha256="z",cfg_sha256="q",
                lpips=dict(state_sha256="lp"),quantization="uint8_round",
                versions=dict(A7=dict(step=step,phase="SH0",activation=m.ACTIVATION,run="x",
                    parents={str(k):str(k) for k in range(5000,step,5000)},manifest="x",
                    calibrated="c",joint_lr=1e-5,health=health)),
                protocol=decision.VERSION,units=units,roi="roi",blind={"blind_key.json":"abc"},
                regions=dict(version=decision.VERSION,approval="yes",index="y",counts=dict(wall=75,floor=75,both=75),
                    rows={str(i):dict(targets=list(range(10,20)),wall=dict(pixels=1),floor=dict(pixels=1))
                          for i in range(75)}),
                heldout82_768=dict(labels=copy.deepcopy(domains["hisilicon"]["labels"]),
                    paired={"A7-A5":dict(heldout_psnr=dict(n=34),heldout_lpips=dict(n=34))}))


def vary(doc, domain, metric, value, label="A7"):
    obj = doc["heldout82_768"] if (domain,metric) in decision.REAL else doc["domains"][domain]
    obj["labels"][label][metric] = value
    for item in doc["units"][domain].values():
        item["scores"][label][metric] = value


def reviews(docs):
    # Independently choose the comparator for these fixtures (the first safe
    # point, except when self quality increases).
    result, safe = {}, None
    for d in docs:
        ident = d["ckpts"]["A7"]["sha256"]
        result[ident] = dict(sha256=ident,reviewer="test",note="fixture",frame="better",hand="same",
                    face="same",watch="same",case11="same",case16="same",no_flicker=True,
                    no_new_floaters=True,blind=decision.digest(d["blind"]),
                    reference=safe[1] if safe else decision.A5)
        v = d["domains"]["hisilicon"]["labels"]["A7"]
        key = (v["self_psnr"],-v["self_lpips"])
        if (v["self_psnr"]>=22 and v["self_lpips"]<=.21 and
            d["heldout82_768"]["labels"]["A7"]["heldout_psnr"]>=21.9 and
            (not safe or key>safe[0])):
            safe = key,ident
    return dict(reviews=result)


class Local(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)
        torch.set_num_threads(1)

    def test_layout(self):
        model = Fixture()
        before = copy.deepcopy(model.state_dict())
        m.clear_color(model)
        m.activate(model)
        with self.assertRaises(ValueError):
            m.activate(model)
        h = m.split_head(model)
        self.assertEqual([p.shape[1]*16 for p in (h.geo,h.dc,h.direction)], [176,48,144])
        probe.weights(before,m.packed(model),tuple(range(3,15)))
        self.assertFalse(h.weight.reshape(16,23,-1)[:,3:15].any())
        h.direction.data.normal_()
        h.dc.data.normal_()
        x = torch.randn(2,1024)
        self.assertFalse(model(x).reshape(-1,23)[:,m.DIRECTION].any())
        self.assertTrue(m.packed(model)[m.KEY].view(16,23,-1)[:,m.DIRECTION].any())
        h.direction_enabled = True
        y = model(x).reshape(-1,23)
        raw = h(model.gaussian_decoder[0](x)).reshape(-1,23)
        self.assertTrue(torch.equal(y[:,3:15],2*raw[:,3:15].tanh()))
        self.assertTrue(torch.equal(y[:,m.GEO],raw[:,m.GEO]))
        other = Fixture()
        other.load_state_dict(m.packed(model))
        m.activate(other)
        self.assertTrue(torch.equal(other(x),model(x)))
        with self.assertRaises(ValueError):
            probe.weights(before,m.packed(model))

    def test_adamw_ema_and_resume(self):
        run = fixture()
        x = torch.randn(1,1024)
        initial = copy.deepcopy(run.ema)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"c.pt"
            for step in range(1,1001):
                if step != 201:
                    x = torch.randn(1,1024)
                run.update(run.model(x).sum())
                if step in probe.CHECKS:
                    for state in (m.packed(run.model),run.ema):
                        probe.weights(initial,state,m.DC)
                        self.assertTrue(state[m.KEY].view(16,23,-1)[:,m.DC].any())
                if step == 200:
                    run.save(p)
                    ck = train.load(p)
                    with self.assertRaises(ValueError):
                        Run.resume(Fixture(),run.cfg,{},ck)
                    with self.assertRaises(ValueError):
                        Run.resume(Fixture(),run.cfg,run.identity,ck,True)
                    clone = Run.resume(Fixture(),run.cfg,run.identity,ck)
                    clone.update(clone.model(x).sum())
                if step == 201:
                    probe.weights(clone.ema,run.ema)
                    probe.weights(m.packed(clone.model),m.packed(run.model))
            self.assertEqual(len(run.opt.state),1)
            run.joint({"fixture":True})
            run.update(run.model(x).sum())
            self.assertNotIn(run.head.direction,run.opt.state)
            self.assertFalse(run.head.direction.any())
            # 仅模拟时钟推进。DC 和几何的动量必须原样保留。
            run.step = 15000
            for param,state in run.opt.state.items():
                state["step"].fill_(15000 if param is run.head.dc else 14000)
            before = run.model(x).detach()
            ema = copy.deepcopy(run.ema)
            run.unlock(15000,{"test":True})
            self.assertTrue(torch.equal(before,run.model(x)))
            probe.weights(ema,run.ema)
            self.assertNotIn(run.head.direction,run.opt.state)
            t2 = Path(d)/"T2.pt"
            run.save(t2)
            reload = Run.resume(Fixture(),run.cfg,run.identity,train.load(t2))
            self.assertNotIn(reload.head.direction,reload.opt.state)
            reload.update(reload.model(x).sum())
            run.update(run.model(x).sum())
            probe.weights(run.ema,reload.ema)
            self.assertEqual(run.opt.state[run.head.direction]["step"],1)
            self.assertEqual(run.opt.state[run.head.dc]["step"],15001)
            self.assertTrue(run.head.direction.any())
            p = Path(d)/"refine.pt"
            run.save(p)
            clone = Run.resume(Fixture(),run.cfg,run.identity,train.load(p))
            for r in (run,clone,reload):
                r.update(r.model(x).sum())
            from a7_state import fingerprint
            self.assertEqual(fingerprint(run.state()),fingerprint(reload.state()))
            self.assertEqual(fingerprint(run.state()),fingerprint(clone.state()))
            probe.weights(run.ema,clone.ema)
            probe.weights(m.packed(run.model),m.packed(clone.model))

    def test_eval_activation(self):
        ev = importlib.import_module("165_eval_a7")
        run = fixture()
        run.identity["manifest"] = "x"
        run.identity["recipe"] = {"test":True}
        x = torch.randn(1,1024)
        run.update(run.model(x).sum())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"mock.pt"
            run.save(p)
            versions = {}
            model, _ = ev.load_model("A7",p,run.cfg,lambda cfg:Fixture(),"cpu",versions,run.identity["recipe"])
            raw = Fixture()
            raw.load_state_dict(run.ema)
            self.assertEqual(versions["A7"]["phase"], "SH0")
            self.assertTrue(torch.equal(model(x),m._activate(None,None,raw(x))))
            with self.assertRaises(ValueError):
                ev.load_model("A7",p,run.cfg,lambda cfg:Fixture(),"cpu",versions,{})

    def test_first_update_and_restart(self):
        import a7_switch as sw
        from unittest.mock import patch
        cfg = OmegaConf.load(m.CONFIG)
        model = FullFixture(cfg)
        m.clear_color(model)
        m.activate(model)
        m.split_head(model)
        run = Run(model,cfg,{})
        pair = (torch.randn(2,8),)
        sw.advance(run,model,pair)
        run.step = 1000
        run.joint({"fixture":True})
        sw.advance(run,model,pair)
        run.step = 15000
        for p,st in run.opt.state.items():
            st["step"].fill_(15000 if p is run.head.dc else 14000)
        for g in run.opt.param_groups:
            g["lr"]=rates(cfg.a7,15000,None)[g["name"]]

        def capture(obj,pair,**kwargs):
            with torch.no_grad():
                y = obj(*pair).loss_metrics.loss.view(1)
            data = {k:y for k in ("depth","xyz","image_offset","scale","rotation","opacity",
                                   "point_alpha","feature","rgb","alpha","ed","ray_alpha","ray_ed")}
            data.update(ed_valid=y.isfinite(),ray_ed_valid=y.isfinite())
            return data

        def grad(obj,pair,*args):
            value = torch.autograd.grad(obj(*pair).loss_metrics.loss,run.head.direction)[0].norm()
            self.assertGreater(value,0)
            return float(value)

        with tempfile.TemporaryDirectory() as d, patch.object(probe,"capture",capture):
            root = Path(d)
            net = sw.boundary(run,pair,FullFixture,root/"switch.json","cpu",{"test":1},train.diagnostic_model,grad)
            run.save(root/"T2")
            limits = dict(sha256="fixture",basis="fixture",parameters=dict.fromkeys(["geo","direction","shared","dc"],.01),
                          outputs=dict.fromkeys(capture(model,pair),.01))
            sw.validate_limits(limits,"fixture")
            with self.assertRaises(ValueError):
                sw.validate_limits(dict(limits,outputs=dict(limits["outputs"],ed=float("inf"))),"fixture")
            row = sw.advance(run,net,pair)
            ck = train.load(root/"T2")
            sw.first_step(run,ck,pair,FullFixture,train.diagnostic_model,"cpu",limits,row)
            state = sw.rng_state()
            limits["outputs"]["rgb"]=0
            with self.assertRaises(ValueError):
                sw.first_step(run,ck,pair,FullFixture,train.diagnostic_model,"cpu",limits,row)
            sw.restore_rng(state)
            sw.restart_check(run,FullFixture,"cpu",ck,pair,row)
            run.save(root/"T3")
            row = sw.advance(run,net,pair)
            sw.restart_check(run,FullFixture,"cpu",train.load(root/"T3"),pair,row)

    def test_available_data(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        suite = importlib.import_module("159_check_a6")
        prep = decision.prep
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fx = suite._make_157_fixture(root)
            repo = suite._fresh_repo(root)
            suite._run_patch(repo).check_returncode()
            a = SimpleNamespace(**{k:fx[k] for k in ("a4_manifest","a2_list","wild_raw_root","scan_root")},
                                loader_repo=repo,out_dir=root/"audit",available_data=True)
            counts = dict(fx["counts"],blendedmvs=(2,),wildrgbd=(4,3),scannetpp=(2,1,1),gobjaverse=(2,),
                          ue=(2,3,5),dl3dv=(3,1,1))
            cats = dict(fx["wild_counts"],cake=2)
            wild = fx["paths"]["wild_train"][0].parent.parent
            bad = suite._write_scene(root/"jump/scene.json","jump",30,True,
                                     rgb_wh=(1024,768),depth_shape=(192,256))
            hs = suite._write_scene(fx["paths"]["hs_train"],"hs_t",48,True)
            dl = suite._write_scene(root/"scenes/dl3dv/dl_train_0/scene.json","dl_train_0",98,False)
            large = suite._write_scene(root/"scenes/blendedmvs/large/scene.json","large",16,True)
            removed = {
                root/"lists/bm.txt":large,
                root/"lists/w_train.txt":suite._write_scene(wild/"unlisted/scene.json","unlisted",16,True),
                root/"lists/go.txt":suite._write_scene(root/"go/scene.json","short",12,True),
                fx["lists"]["ue_train"]:suite._write_scene(root/"ue/scene.json","few",12,True,identity="trainee"),
                a.a2_list:suite._write_scene(root/"dl3dv/short/scene.json","dl_short",10,False),
                a.scan_root/"lists/train.txt":bad,
            }
            for lst,path in removed.items():
                with lst.open("a") as f:
                    print(path,file=f)
            val = Path((a.scan_root/"lists/val.txt").read_text().strip())
            for path in [bad,*(root/"scenes").rglob("*.json")]:
                obj=decision.read(path)
                for i,frame in enumerate(obj["frames"]):
                    frame["w2c"][0][3]=.05*i
                if path==hs:
                    obj["frames"][0]["w2c"][0][0]=2
                if path==dl:
                    obj["frames"][11]["w2c"][0][3]=-1001
                if path==large:
                    for f in obj["frames"][:3]:
                        f["w2c"][0][3]=-1500
                if path in (bad,val):
                    obj["frames"][12]["w2c"][0][3]=100
                if path==val:
                    obj["scene_name"]="d755b3d9d8"
                probe.write(path,obj)
            with patch.object(prep,"A4_SHA",m.sha(a.a4_manifest)), patch.object(sys,"path",sys.path.copy()):
                prep.prepare(a,counts,cats,1)
                man = decision.read(a.out_dir/"a7_manifest.json")
                listing = (a.out_dir/"lists/train_a7.txt").read_text().splitlines()
                self.assertEqual(len(listing),10)
                self.assertEqual(set(man["pose_actions"]),{str(hs),str(dl),str(large)})
                self.assertEqual(man["pose_actions"][str(large)]["usable"],13)
                for path,start in ((hs,1),(dl,12)):
                    rec=man["pose_actions"][str(path)]
                    self.assertEqual(rec["start"],start)
                    self.assertIn(rec["derived"],listing)
                    original=decision.read(path)["frames"]
                    derived=decision.read(rec["derived"])
                    self.assertEqual(derived["a7_original_indices"],list(range(start,len(original))))
                    self.assertEqual([f["w2c"] for f in derived["frames"]],[f["w2c"] for f in original[start:]])
                    self.assertNotIn(str(path),listing)
                from src.utils import dataset_utils
                with self.assertRaises(ValueError):
                    prep.pose_action("ue",str(dl),dict(frames=[dict(f,depth_path="depth") for f in
                                     decision.read(dl)["frames"]]),{},dataset_utils)
                prior=decision.read(a.out_dir/"candidate.json")
                cond=decision.read(a.out_dir/"pose_candidate.json")
                records=[json.loads(line) for line in (a.out_dir/"loader.jsonl").read_text().splitlines()]
                derived={v["derived"] for v in cond["pose_actions"].values() if "derived" in v}
                changed=[json.dumps(r) for r in records if r["path"] in derived]
                originals=[json.dumps(r) for r in records if r["path"] not in derived]
                for p,r in cond["pose_actions"].items():
                    reason="Det of target poses" if r["source"]=="hypersim" else "Large translation in target poses"
                    originals.append(json.dumps(dict(path=p,source=r["source"],error=("ValueError: "+reason)*2)))
                self.assertEqual(prep.combine_loader(prior,cond,originals,changed),records)
                raw,filtered=root/"prepare/data",root/"verified"
                prep.write(raw/"candidate.json",prior)
                prep.write(filtered/"pose_candidate.json",cond)
                (raw/"loader.jsonl").write_text("\n".join(originals))
                (filtered/"pose_loader.jsonl").write_text("\n".join(changed))
                combined=dict(man,loader_inputs={k:m.sha(root/k) for k in
                              ("prepare/data/loader.jsonl","verified/pose_loader.jsonl")})
                evidence=prep.audited_rows(combined,copy.deepcopy(records))
                prep.verify_combined(root,combined,evidence)
                evidence[listing[0]]["seed"]+=1
                with self.assertRaises(ValueError):
                    prep.verify_combined(root,combined,evidence)
                for prev,cur in ((originals[:-1],changed),(originals,changed[:1]),
                                 (originals,changed+changed),(originals+[originals[-1]],changed),
                                 (originals[:-1]+[originals[-1].replace("Large translation","corrupt")],changed)):
                    with self.assertRaises(ValueError):
                        prep.combine_loader(prior,cond,prev,cur)
                self.assertEqual(man["target_weights"],decision.DEFAULT_WEIGHTS)
                self.assertEqual(man["scan_diagnostic"],[str(val)])
                self.assertEqual({e["path"] for e in man["quarantine"]},set(map(str,removed.values())))
                self.assertEqual(len((a.out_dir/"loader.jsonl").read_text().splitlines()),10)
                self.assertTrue(prep.available_policy(man))
                prep.verify(man,listing,counts,cats)
                from collections import Counter
                cfg = OmegaConf.load(m.CONFIG)
                cfg.data.a6_manifest = str(a.out_dir/"a7_manifest.json")
                sampler = train.A6StepSampler(SimpleNamespace(data_path=listing),cfg,8,0)
                draws = list(sampler.iter_records(0,200))
                self.assertEqual(Counter(r["source"] for r in draws),
                                 {k:round(1600*w) for k,w in decision.DEFAULT_WEIGHTS.items()})
                wild_draws = Counter(Path(listing[r["scene_idx"]]).parent.parent.name
                                     for r in draws if r["source"]=="wildrgbd")
                self.assertEqual(sorted(wild_draws.values()),[26,27,27])
                man["quarantine"].pop()
                man["integrity_sha256"]=prep.data.digest(man)
                with self.assertRaises(ValueError):
                    prep.verify(man,listing,counts,cats)

    def test_wild(self):
        data = importlib.import_module("164_prepare_a7_data")
        for cat,n in (("cake",252),("cellphone",68),("razor",533)):
            rows = [Path(cat,str(i),"scene.json") for i in range(data.data.WILD[cat])]
            official = set(map(str,range(n)))
            _, extra = data.historical(rows,cat,official,{"val"})
            self.assertEqual(len(extra),len(rows)-n)
            with self.assertRaises(ValueError):
                data.historical(rows,cat,official,{"0"})

    def test_wild46_sampler(self):
        from collections import Counter
        from types import SimpleNamespace
        cats = ["cake","cellphone","razor","keyboard","stuffed_toy"]+[f"c{i}" for i in range(41)]
        groups = {c:[f"/wild/{c}/{i}/camera" for i in range(2)] for c in cats}
        pools = {s:[f"/{s}/{i}" for i in range(8)] for s in cal.SOURCE_NAMES}
        pools["wildrgbd"] = sum(groups.values(),[])
        paths = sum(pools.values(),[])
        info = dict(format="E6-2-A6-manifest-v2",status="ok",experiment="E6-2-A7",windows32=[],
                    wild46=dict(version=1,categories=cats),target_weights=decision.DEFAULT_WEIGHTS,
                    source_scene_lists=pools,wildrgbd_categories=groups,excluded_frames={})
        with tempfile.TemporaryDirectory() as d:
            cfg = OmegaConf.load(m.CONFIG)
            cfg.data.a6_manifest = str(Path(d)/"manifest")
            def sampler(**kw):
                probe.write(cfg.data.a6_manifest,dict(info,**kw))
                return train.A6StepSampler(SimpleNamespace(data_path=paths),cfg,8,0)
            obj = sampler()
            draws = list(obj.iter_records(0,200))
            self.assertEqual(list(obj.iter_records(100,200)),draws[800:])
            self.assertEqual(Counter(r["source"] for r in draws),
                             {k:round(1600*w) for k,w in decision.DEFAULT_WEIGHTS.items()})
            selected = [paths[r["scene_idx"]] for r in draws if r["source"]=="wildrgbd"]
            self.assertEqual(len(set(selected)),80)
            self.assertEqual(sorted(Counter(Path(p).parts[-3] for p in selected).values()),[1]*12+[2]*34)
            windows = info["windows32"]
            for src,item in cal.fixed_windows(obj):
                windows.append(dict(source=src,scene=paths[item[0]],planned=list(item),retries=[],
                                    sample_seed=item[2],context=list(range(10)),targets=list(range(15))))
            cal.verify_windows(info,paths)
            self.assertEqual(len(cal.fixed_windows(sampler())),32)
            with self.assertRaises(ValueError):
                sampler(experiment="E6-2-A6")
            with self.assertRaises(ValueError):
                sampler(wildrgbd_categories={**groups,"keyboard":[]})
            windows[3]["targets"][-1]=0
            with self.assertRaises(ValueError):
                cal.verify_windows(info,paths)
            windows[3]["planned"][2]+=1
            with self.assertRaises(ValueError):
                cal.fixed_windows(sampler())

    def test_wild46_audit(self):
        extension = importlib.import_module("170_expand_a7_wild")
        p = "/wild/TV/scene_1/opencv_cameras.json"
        row = dict(index=2,path=p,scene="wildrgbd__TV__scene_1",source="wildrgbd",split="train",
                   stats=dict(sampled=3,depth_checked_frames=18,frames=18),excluded={},
                   seed=779,depth_views=15,indices=list(range(15)),camera="0"*64,retries=[])
        extension.check_row(row,2,"train",p)
        rejected = dict(row,error=f"UnusableScene: no 10+5 {p}: valid=12",
                        stats=dict(depth_checked_frames=18,empty_depth_frames=6))
        extension.check_row(rejected,2,"train",p)
        with self.assertRaises(ValueError):
            extension.check_row(dict(rejected,split="val"),2,"val",p)
        for bad in (dict(seed=778),dict(depth_views=14),dict(split="val"),dict(indices=[0]*15),
                    dict(error="unknown"),dict(excluded={"2":"empty_depth"})):
            with self.assertRaises(ValueError):
                extension.check_row(dict(row,**bad),2,"train",p)

    def test_wild46_build(self):
        from unittest.mock import patch
        from PIL import Image
        mod = importlib.import_module("170_expand_a7_wild")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cats = sorted(list(mod.OLD)+["keyboard","stuffed_toy"]+[f"c{i}" for i in range(41)])
            def path(c,i):
                return str(root/c/str(i)/"camera")
            tasks = [(s,path(c,i)) for s,indices in (("val",range(10)),("train",range(10,12)))
                     for c in cats if c not in mod.OLD for i in indices]
            old = {c:[path(c,i) for i in range(10,12)] for c in sorted(mod.OLD)}
            pools = {s:[path(s,i) for i in range(8)] for s in cal.SOURCE_NAMES}
            pools["wildrgbd"] = sum(old.values(),[])
            parent = dict(status="ok",format="E6-2-A6-manifest-v2",experiment="E6-2-A7",
                          a4_sha256=mod.prep.A4_SHA,integrity_policy=mod.prep.AVAILABLE,
                          source_scene_lists=pools,loader_counts={s:len(v) for s,v in pools.items()},
                          loader_report=str(root/"parent.log"),target_weights=decision.DEFAULT_WEIGHTS,
                          validations=dict(wildrgbd_original=[path(c,i) for c in old for i in range(10)]),
                          quarantine=[],excluded_frames={},audit={},wildrgbd_categories=old)
            probe.write(root/"base",parent)
            with (root/"parent.log").open("w") as f:
                for src,paths in pools.items():
                    for p in paths:
                        print(json.dumps(dict(path=p,source=src,indices=list(range(15)),seed=1,retries=[])),file=f)
            image = root/"test.png"
            Image.new("RGB",(2,2)).save(image)
            with (root/"audit").open("w") as f,(root/"rgb").open("w") as g:
                for i,(split,p) in enumerate(tasks):
                    probe.write(p,dict(frames=[dict(w=2,h=2,file_path=str(image))]*15))
                    rgb = mod.decode_rgb(p) if i==0 else dict(path=p,camera=m.sha(p),decoded=15)
                    print(json.dumps(rgb),file=g)
                    row = dict(index=i,path=p,scene="wildrgbd__"+mod.category(p)+"__"+Path(p).parent.name,
                               source="wildrgbd",split=split,camera=rgb["camera"],seed=777+i,depth_views=15,
                               stats=dict(sampled=3,depth_checked_frames=15,frames=15),excluded={},
                               indices=list(range(15)),retries=[])
                    print(json.dumps(row),file=f)
            class Dataset:
                def __getitem__(self,item):
                    p = self.data_path[item[0]]
                    return dict(scene_path=p,input_indices=torch.arange(10),target_indices=torch.arange(15),
                                sample_seed=item[2],retries="[]",target_depth_valid=torch.tensor("dl3dv" not in p))
            def dataset(repo,listing,manifest):
                ds = Dataset()
                ds.data_path = listing.read_text().splitlines()
                cfg = OmegaConf.load(m.CONFIG)
                cfg.data.a6_manifest = str(manifest)
                return ds,cfg
            out = root/"data"
            with patch.object(mod,"parent_manifest",mod.read),patch.object(mod,"dataset",dataset), \
                    patch.object(mod,"inventory",return_value=(tasks,cats,{})),patch.object(mod,"check_eval"):
                mod.build(root/"base",root,root/"audit",root/"rgb",root,out)
                man = mod.read(out/"a7_manifest.json")
                train_paths = (out/"lists/train_a7.txt").read_text().splitlines()
                self.assertTrue(mod.prep.available_policy(man))
                mod.verify(man,train_paths)
                self.assertEqual(len(mod.read(out/"plan200.json")),1600)
                self.assertEqual(man["source_scene_lists"]["scannetpp"],pools["scannetpp"])
                with self.assertRaises(ValueError):
                    mod.verify(man,train_paths[::-1])
                with (root/"rgb").open("a") as f:
                    print(json.dumps(rgb),file=f)
                with self.assertRaises(ValueError):
                    mod.verify(man,train_paths)

    def test_wild46_eval(self):
        from unittest.mock import patch
        mod = m.private_module("165_eval_a7")
        ev = mod.ev
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = root/"manifest"
            cats = list(mod.prep.data.WILD)+["TV"]+[f"c{i}" for i in range(42)]
            scenes = [str(root/c/str(i)/"camera") for c in cats for i in range(10)]
            for path in scenes:
                probe.write(path,{})
            fixed = {p:dict(camera=m.sha(p),indices=list(range(1,11))) for p in scenes[30:]}
            info = dict(status="ok",experiment="E6-2-A7",a4_sha256=mod.prep.A4_SHA,
                        integrity_policy=mod.prep.AVAILABLE,source_scene_lists=dict(wildrgbd=["other"]),
                        wild46=dict(categories=cats,windows=fixed),wildrgbd_categories=dict.fromkeys(cats),
                        validations=dict(wildrgbd_original=scenes[:30],wildrgbd_expanded=scenes[30:]))
            probe.write(manifest,dict(info,integrity_sha256=mod.prep.data.digest(info)))
            def scene(model,lab,path,cfg,device,seed,category,index_override=None):
                r = dict.fromkeys(ev.WILD_METRICS,.1)
                return dict(r,scene_path=str(path),scene=str(path),label=lab,category=category,
                            input_hash="x",input_indices=(index_override or (list(range(10)),))[0],
                            n_valid_cells=12)
            ev.M145.evaluate_wildrgbd_scene=scene
            mod.load_model=lambda *a:(object(),{})
            args = ["165","--manifest",str(manifest),"--out",str(root/"out"),"--domains","wildrgbd_original",
                    "--repo",str(root),"--strict","--ckpt","A5="+scenes[0],"--ckpt","A7="+str(manifest)]
            with patch.object(sys,"argv",args),patch.object(ev.M144,"_ensure_imports"),patch.object(ev.M144,"_model_class"):
                self.assertEqual(mod.main(),0)
            path = root/"out/summary.json"
            report = decision.read(path)
            decision.bind_files(path)
            decision.check_wild46(report,info)
            self.assertEqual(len(report["domains"]["wildrgbd_expanded"]["by_category"]),43)
            report["units"]["wildrgbd_expanded"].popitem()
            with self.assertRaises(ValueError):
                decision.check_wild46(report,info)
            info["validations"]["wildrgbd_expanded"][0]=scenes[0]
            with self.assertRaises(ValueError):
                mod.wild_extension(info)

    def test_schedule(self):
        c = OmegaConf.load(m.CONFIG)
        m.validate(c)
        self.assertEqual(rates(c.a7,200,None),dict(dc=5e-5))
        self.assertEqual(rates(c.a7,1500,None),dict(dc=1e-5,shared=1.5e-6))
        self.assertEqual(rates(c.a7,35000,15000)["direction"],0.)
        self.assertEqual(train.plan("sh0",15000,None,c.a7),20000)
        self.assertEqual(train.plan("unlock",15000,None,c.a7),17000)
        self.assertEqual(train.plan("sh1",17000,15000,c.a7),20000)
        with self.assertRaises(ValueError):
            train.plan("unlock",10000,None,c.a7)
        c.training.a6_coverage_weight = 1e-16
        with self.assertRaises(ValueError):
            m.validate(c)

    def test_protection_gate(self):
        ledger = [dict(name=name, step=s, mse=1./(1+s)) for name in ("model","ema") for s in probe.CHECKS]
        train.protection_gate(ledger)
        with self.assertRaises(ValueError):
            train.protection_gate(ledger[1:])
        with self.assertRaises(ValueError):
            train.protection_gate([dict(r,mse=.5) for r in ledger])

    def test_long_sh0_resume(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import a7_state as state
        cfg = OmegaConf.load(m.CONFIG)
        for mode, step, switch in [("sh0",40000,None), ("sh0-long",39999,None),
                                   ("sh0-long",60000,None), ("sh0-long",41000,15000),
                                   ("unlock",45000,None)]:
            with self.assertRaises(ValueError):
                train.plan(mode,step,switch,cfg.a7)
        old = dict(code=state.BASE_CODE.copy(), a2=next(iter(m.A2_DIGESTS)), manifest="original")
        base_id = train.audit.digest(old)
        live = dict(old,code={k:m.sha(m.HERE/k) for k in state.BASE_CODE})
        model = FullFixture(cfg)
        m.clear_color(model)
        m.activate(model)
        m.split_head(model)
        run = Run(model,cfg,old)
        run.ledger = [dict(name=name,step=i,mse=1/(i+1)) for name in ("model","ema") for i in probe.CHECKS]
        run.step = 1000
        run.joint(dict(sha256="59c416c9b0e09ee3f7f8990155cb53bd23c74b10e6ddbf8724d0c3e957a5b745",
                       checkpoint="823953ae1634940955b6b8cc28b95a715b1da61c41ffb899604dea9aba446ffe"))
        run.parents = {str(i):str(i).zfill(64) for i in range(5000,40000,5000)}
        run.parents["5000"] = state.BASE_5K
        x = torch.randn(2,8)
        run.update(run.model(x).loss_metrics.loss)
        with tempfile.TemporaryDirectory() as d, patch.object(state,"BASE_ID",base_id), \
                patch.object(train,"BASE_ID",base_id):
            # Only fast-forward the counters. Exercise real AdamW, packed EMA,
            # checkpoint migration, a mid-interval resume and the 60K boundary.
            for step in (40000,42000,45000,50000,55000,59999):
                run.step = step
                for param,entry in run.opt.state.items():
                    entry["step"].fill_(step if param is run.head.dc else step-1000)
                for g in run.opt.param_groups:
                    g["lr"] = rates(cfg.a7,step,None)[g["name"]]
                args = SimpleNamespace(mode="sh0-long",resume=Path(d)/str(step))
                run.save(args.resume)
                before = state.fingerprint(run.state())
                run,_,_ = train.initialize(args,cfg,None,FullFixture,None,live.copy(),"cpu")
                self.assertEqual(before,state.fingerprint(run.state()))
                self.assertEqual(state.original_identity(run.identity),old)
                self.assertEqual(train.plan(args.mode,step,None,cfg.a7),(step//5000+1)*5000)
                if step%5000==0:
                    run.parents[str(step)] = m.sha(args.resume)
                run.update(run.model(x).loss_metrics.loss)
                self.assertFalse(run.head.direction.any())
                self.assertNotIn(run.head.direction,run.opt.state)
            path = Path(d)/"last"
            run.save(path)
            ck = train.load(path)
            train.check_integrity(ck)
            self.assertEqual(ck["step"],60000)
            self.assertEqual(ck["scheduler"],dict(dc=1e-5,shared=1.5e-6))
            for damage in ("manifest","parent","extended","calibration","direction","step"):
                c = copy.deepcopy(ck)
                if damage=="manifest": c["config"]["manifest"]="bad"
                if damage=="parent": c["parents"].pop("40000")
                if damage=="extended": c["config"].pop("sh0_long")
                if damage=="calibration": c["calibration"]["sha256"]="bad"
                if damage=="direction": c["ema"][m.KEY][4,0]=1.
                if damage=="step": c["step"]=c["param_update_step"]=c["fwdbwd_pass_step"]=60001
                with self.assertRaises(ValueError):
                    state.check_meta(c)

    def test_ddp(self):
        with tempfile.TemporaryDirectory() as d:
            torch.multiprocessing.spawn(ddp_worker,args=(Path(d),),nprocs=2)

    def test_background(self):
        rgb = torch.rand(1,10,3,4,4,requires_grad=True)
        alpha = torch.rand(1,10,4,4,requires_grad=True)
        mask = torch.ones_like(alpha,dtype=torch.bool)
        mask[...,0] = False
        def replay():
            return m.base.apply_random_background_mse(rgb,alpha,mask,torch.zeros_like(rgb),.25,777,1)
        err, info = replay()
        self.assertTrue(torch.equal(err,replay()[0]))
        self.assertTrue(info["enabled_views"])
        err.mean().backward()
        self.assertTrue(alpha.grad.any())
        self.assertFalse(alpha.grad[...,0].any())
        self.assertFalse(m.base.dl3dv_soft_weight(alpha).requires_grad)
        self.assertIsNot(m.base.coverage_loss,importlib.import_module("156_register_a6_model").coverage_loss)

    def test_preflight_corruption(self):
        sw = train.switch
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, row, x = preflight_fixture(root)
            ck = train.load(root/"100")
            path = root/"report.json"

            def reject(field, bad=row, batch=x):
                with self.assertRaises(ValueError):
                    sw.restart_check(run,FullFixture,"cpu",ck,batch,copy.deepcopy(bad),path)
                report = json.loads(path.read_text())
                self.assertEqual(report["status"],"blocked")
                self.assertFalse(report["exact"][field])

            reject("batch",batch=(x[0]+1,))
            reject("render",dict(row,render="bad"))
            reject("loss",dict(row,loss=row["loss"]+.001))
            reject("lr",dict(row,lr={"dc":.01}))
            reject("background",dict(row,stats={"bg":{}}))
            for field in ("rng","state"):
                bad = copy.deepcopy(row)
                bad["_before101"][field] = "bad"
                reject("pre_"+field,bad)
            state = sw.rng_state()
            torch.rand(1)
            reject("post_rng")
            sw.restore_rng(state)
            for param in (run.head.geo.data, run.ema[m.KEY],run.head.dc.data,
                          *run.opt.state[run.head.dc].values()):
                old = param.clone()
                param.add_(.001)
                reject("online_update")
                param.copy_(old)
            sw.restart_check(run,FullFixture,"cpu",ck,x,row,path)
            self.assertEqual(json.loads(path.read_text())["status"],"ok")
            train.check_integrity(ck)

    def test_preflight_noise(self):
        sw = train.switch
        a = torch.ones(16,3,1024) / 250
        b, c = a.clone(), a.clone()
        b[0,0,0] += 1e-6
        c[0,0,1] -= 1e-6
        diff = dict(online_replay=sw.gradient_difference(a,b),
                    control_replay=sw.gradient_difference(c,b),online_control=sw.gradient_difference(a,c))
        sw.check_noise(diff,True,sw.outside_control(a,b,c))
        with self.assertRaises(ValueError):
            sw.check_noise(diff,False,0)
        for u in (b, b+1e-6, c*2):
            with self.assertRaises(ValueError):
                sw.check_noise(dict(diff,control_replay=sw.gradient_difference(u,b)),True,0)
        b[0,0,0] += 4.7e-5
        diff.update(online_replay=sw.gradient_difference(a,b),control_replay=sw.gradient_difference(c,b))
        sw.check_noise(diff,True,sw.outside_control(a,b,c))
        a[0,0,2] += 4.7e-5
        with self.assertRaisesRegex(ValueError,"outside"):
            sw.check_noise(diff,True,sw.outside_control(a,b,c))

    def test_preflight_gate(self):
        import a7_audit as audit
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, row, x = preflight_fixture(root)
            cfg = run.cfg
            proof = train.switch.restart_check(run,FullFixture,"cpu",train.load(root/"100"),x,row)
            train.switch.check_restart_report(proof)
            run.step=200
            run.opt.state[run.head.dc]["step"].fill_(200)
            run.opt.param_groups[0]["lr"]=rates(cfg.a7,200,None)["dc"]
            path = root/train.ckpt_name(200)
            run.save(path)
            job = m.sha(path)
            sources = [s for s,w in decision.DEFAULT_WEIGHTS.items() for _ in range(round(w*200))]
            rgb = torch.zeros(1,10,3,1,1)
            for rank in range(8):
                target = root/f"rank{rank}"
                target.mkdir()
                lines = []
                for i,src in enumerate(sources,1):
                    mask = torch.full((1,10,1,1),src=="ue")
                    err,b = m.base.apply_random_background_mse(rgb,mask.float(),mask,rgb,.25,777,i,rank,i)
                    bg = dict(audit.background(b,mask,err,rgb,rgb),
                              eligible_views=b["eligible_views"],enabled_views=b["enabled_views"])
                    r = dict(step=i,rank=rank,run="trial",dc_delta=.01,seed=[i],stats=dict(source=src,bg=bg))
                    if i==101:
                        r.update(render="render",loss=1,lr=row["lr"])
                        probe.write(target/"restart_101.json",dict(proof,render="render",loss=1,lr=r["lr"],
                                    step=i,batch="sample",background=bg))
                    lines.append(json.dumps(r))

                def save(entries):
                    (target/"steps.jsonl").write_text("\n".join(entries))
                    probe.write(target/"done.json",dict(step=200,rank=rank,checkpoint=job,run="trial",
                                log=m.sha(target/"steps.jsonl"),restart=m.sha(target/"restart_101.json")))
                save(lines)
            train.preflight_gate(root,{})
            for entries in (lines[100:],lines[:-1]+lines[:1],
                            lines[:-1]+[lines[-1].replace("trial","another")]):
                save(entries)
                with self.assertRaises(ValueError):
                    train.preflight_gate(root,{})

    def test_background_replay(self):
        import a7_audit as audit
        rgb = torch.rand(1,10,3,5,5)
        gt = torch.zeros_like(rgb)
        mask = torch.rand(1,10,5,5)>.5
        err, b = m.base.apply_random_background_mse(rgb,mask.float()*.5,mask,gt,.25,777,4,rank=3,window_seed=45)
        report = audit.background(b,mask,err,rgb,gt)
        for key in ("enabled_views","eligible_views"):
            report[key] = b[key]
        row = dict(step=4,seed=[45],stats=dict(source="ue",bg=report))
        audit.replay(row,3)
        report["colors"][0][0] += .2
        with self.assertRaises(ValueError):
            audit.replay(row,3)
        with self.assertRaises(ValueError):
            audit.check_rate(16000,1)

    def test_training_cli_without_device(self):
        from unittest.mock import patch
        from contextlib import chdir
        with tempfile.TemporaryDirectory() as d, chdir(d), patch.object(sys,"path",list(sys.path)), \
                patch.object(torch.cuda,"set_device"), patch.dict(os.environ,WORLD_SIZE="1"), \
                patch.object(train,"execute") as execute:
            Path(".a6-isolated").touch()
            for mode in train.MODES:
                world=1 if mode in ("parity","calib") else 8
                argv=["163",mode,"--repo",d,"--manifest","m","--list","l","--out",mode,
                      "--init","a2","--preflight-dir","preflight","--decision","d","--limits","limits"]
                if mode not in ("preflight","parity","protect"):
                    argv.extend(["--resume","ckpt"])
                with patch.object(train,"rank_world",return_value=(0,world)), patch.object(sys,"argv",argv):
                    train.main()
                    self.assertEqual(execute.call_args.args[0].mode,mode)
            self.assertEqual(execute.call_count,len(train.MODES))

    def test_device_ply(self):
        import a7_audit as audit
        import numpy as np
        from types import SimpleNamespace
        ev = importlib.import_module("165_eval_a7")
        raw = torch.linspace(.1,1.3,12).reshape(4,3)
        expected = 2*raw.tanh()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"device.json"
            for index,decoded in enumerate((expected,raw,2*expected.tanh(),expected)):
                probe.write(p,dict(activation=m.ACTIVATION if index<3 else "old",device="test",build="mock",
                                   raw=raw.tolist(),decoded=decoded.tolist(),precision="fp32"))
                if index:
                    with self.assertRaises(ValueError):
                        audit.device_probe(p)
                else:
                    audit.device_probe(p)
            probe.write(p,dict(activation=m.ACTIVATION,device="test",build="mock",
                               raw=raw.half().tolist(),decoded=expected.half().tolist(),precision="fp16"))
            audit.device_probe(p)
            run = fixture()
            x = torch.randn(1,1024)
            token = run.model.gaussian_decoder[0](x).detach()
            matrix = raw.T.reshape(12,1)*token/token.square().sum()
            run.head.direction_enabled = True
            run.head.dc.data.copy_(matrix[[0,4,8]].expand_as(run.head.dc))
            run.head.direction.data.copy_(matrix[[1,2,3,5,6,7,9,10,11]].expand_as(run.head.direction))
            ema = Fixture()
            ema.load_state_dict(m.packed(run.model))
            m.activate(ema)
            for model in (run.model,ema):
                decoded = model(x).view(16,23)[0,3:15].reshape(3,4).T.detach()
                torch.testing.assert_close(decoded,expected)
            g = SimpleNamespace(feature=decoded.view(1,1,4,3),opacity=torch.zeros(1,1,1,1),
                                xyz=torch.zeros(1,1,3),scale=torch.zeros(1,1,3),rotation=torch.ones(1,1,4))
            ev.export(g,p.with_suffix(".ply"))
            data = np.frombuffer(p.with_suffix(".ply").read_bytes().split(b"end_header\n")[1],dtype="<f4")
            np.testing.assert_allclose(np.vstack([data[6:9],data[9:18].reshape(3,3).T]),expected.numpy(),atol=1e-6)

    def test_hs_denominators(self):
        from a7_evidence import hs_contract,install_hs
        from types import SimpleNamespace
        ev = importlib.import_module("165_eval_a7").ev
        rows = []
        for i in range(75):
            row = dict(scene=str(i),frames=10,target_indices=list(range(10)))
            for reg in ("wall","floor"):
                ok = i>=3+(reg=="floor")
                row[reg] = dict(missing=0,invalid=0,present=10,complete=ok,target_valid_pixels=int(ok),
                                target_pixels=[dict(frame=j) for j in range(10)],
                                reason="empty_sequence" if i<3 else "no_fixed_label")
            rows.append(row)
        policy = hs_contract(dict(scenes=rows),"sha")
        self.assertEqual(policy["counts"],dict(wall=72,floor=71,both=71))
        mod = SimpleNamespace(**vars(ev))
        install_hs(mod,policy)
        metrics = mod.REQUIRED_METRICS["hypersim"]
        row = dict.fromkeys(metrics,1.)
        row.update(unit_key="3",target_indices=list(range(10)),floor_pixels=0,wall_pixels=1,
                   floor_status="no_valid_pixels",wall_status="ok",floor_mae_m=None)
        self.assertFalse(mod._missing_required(row,metrics))
        with self.assertRaises(ValueError):
            mod._missing_required(dict(row,unit_key="5"),metrics)
        flat = []
        for i,r in enumerate(rows):
            flat.append({m:1. for m in metrics if not m.startswith(("wall_","floor_"))
                         or r[m.split("_")[0]]["complete"]})
        coverage = mod._metric_coverage(flat,metrics,75,"A7",None)
        self.assertTrue(all(c["complete"] for c in coverage.values()))
        self.assertEqual([coverage[k]["n_planned"] for k in ("heldout_psnr","wall_mae_m","floor_mae_m")],
                         [75,72,71])
        rows[0]["wall"]["invalid"]=1
        with self.assertRaises(ValueError):
            hs_contract(dict(scenes=rows),"sha")

    def test_registered_hs_cli(self):
        self._hs_cli(False)

    def test_available_hs_cli(self):
        self._hs_cli(True)

    def _hs_cli(self,available):
        # Run 165 -> 160 main, real flattening, pairing, JSONL, coverage and summary.
        # Only raw GT audit and network inference are substituted.
        from unittest.mock import patch
        mod = m.private_module("165_eval_a7")
        ev = mod.ev
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest,index,policy = (root/k for k in ("manifest","index","policy"))
            keys = ["ai_003_010__cam_00","ai_003_010__cam_01","ai_016_001__cam_01","ai_038_009__cam_01"]
            scenes = [str(root/f"{k}.json") for k in keys+list(range(4,75))]
            ids = list(range(10,20))
            audit = []
            for i,p in enumerate(scenes):
                probe.write(p,{})
                row = dict(scene=p,target_indices=ids,frames=20)
                for reg in ("wall","floor"):
                    ok = i>=3+(reg=="floor")
                    row[reg] = dict(complete=ok,missing=0,invalid=0,present=20,target_valid_pixels=int(ok),
                                    reason="empty_sequence" if i<3 else "no_fixed_label",
                                    target_pixels=[dict(frame=j) for j in ids])
                audit.append(row)
            info = dict(status="ok",experiment="E6-2-A7",a4_sha256=mod.prep.A4_SHA,
                        integrity_policy=mod.prep.AVAILABLE if available else mod.prep.POLICY,validations=dict(hypersim_val=scenes),
                        source_scene_lists=dict(hypersim=["other"]))
            probe.write(manifest,dict(info,integrity_sha256=mod.prep.data.digest(info)))
            probe.write(index,dict(scenes=dict.fromkeys(scenes)))
            args = ["165","--manifest",str(manifest),"--hs-mask-index",str(index)]
            def masks(manifest,out=None,**kwargs):
                rep = dict(scenes=audit,available_eligible=ev.available_hs(audit),
                           planned_by_metric=ev.hs_denominators(audit))
                if out:
                    probe.write(out,rep)
                return rep
            ev.audit_region_masks=masks
            if not available:
                with patch.object(sys,"argv",args+["--register-hs","--out",str(policy)]):
                    self.assertEqual(mod.main(),0)
                probe.write(policy,dict(decision.read(policy),reviewer="test",basis="fixture"))
                args+=["--hs-policy",str(policy)]

            def scene(model,label,path,*args,**kw):
                r = dict.fromkeys(ev.HYPER_METRICS,.1)
                r.update(scene_path=str(path),scene=path.stem,source="hypersim",label=label,
                         input_indices=list(range(10)),target_indices=ids,depth_region_masks={})
                r["visible_contribution"] = {k[4:]:.1 for k in r if k.startswith("vis_")}
                r["visible_contribution"]["regions"]={}
                r["gaussian_expansion"] = {k[2:]:.1 for k in r if k.startswith("g_")}
                for reg in ("wall","floor"):
                    ok = audit[scenes.index(str(path))][reg]["complete"]
                    r["visible_contribution"]["regions"][reg]=dict.fromkeys(
                        ("frac_of_total","front_frac","large_radius_frac","off_plane_frac","in_tol_frac"),.1)
                    r["depth_region_masks"][reg]=dict(status="ok" if ok else "no_valid_pixels",
                        pixels=int(ok),mae_m=.1,p95_m=.1,**{"coverage_0.5":.1,"coverage_0.9":.1})
                return r
            ev.evaluate_hypersim_a6=scene
            mod.load_model=lambda *a:(object(),{})
            args+=["--out",str(root/"out"),"--domains","hypersim",
                   "--repo",str(root),"--strict","--ckpt","A5="+str(index),"--ckpt","A2="+str(manifest)]
            with patch.object(sys,"argv",args),patch.object(ev.M144,"_ensure_imports"),patch.object(ev.M144,"_model_class"):
                self.assertEqual(mod.main(),0)
            report = decision.read(root/"out/summary.json")
            decision.bind_files(root/"out/summary.json")
            forged = copy.deepcopy(report)
            for item in forged["units"]["hypersim"].values():
                item["scores"]["A2"]["heldout_psnr"]=33.
            forged["domains"]["hypersim"]["labels"]["A2"]["heldout_psnr"]=33.
            probe.write(root/"out/forged.json",forged)
            with self.assertRaisesRegex(ValueError,"raw units"):
                decision.bind_files(root/"out/forged.json")
            self.assertEqual(report["regions"]["counts"],dict(wall=72,floor=71,both=71))
            self.assertEqual(len(report["units"]["hypersim"]),75)
            if available:
                self.assertEqual(report["regions"]["approval"],mod.prep.AVAILABLE)
                self.assertEqual(report["domains"]["hypersim"]["gt_denominators"]["wall_mae_m"],72)
                self.assertEqual(report["domains"]["hypersim"]["gt_denominators"]["floor_mae_m"],71)
            self.assertNotIn("floor_mae_m",report["units"]["hypersim"][scenes[3]]["scores"]["A2"])
            raw=root/"out/per_scene/hypersim/A2.jsonl"
            lines=raw.read_text().splitlines()
            lines[0]=json.dumps(dict(json.loads(lines[0]),label="A5"))
            raw.write_text("\n".join(lines)+"\n")
            report["raw_files"]["per_scene/hypersim/A2.jsonl"]=m.sha(raw)
            probe.write(root/"out/summary.json",report)
            with self.assertRaisesRegex(ValueError,"模型标签错误"):
                decision.bind_files(root/"out/summary.json")

    def test_calibration(self):
        rows = []
        for src,n in cal.cal.WINDOW_COUNTS.items():
            d = int(src != "dl3dv")
            terms = cal.cal.ALL_TERMS if d else cal.cal.RGB_TERMS
            for _ in range(n):
                rows.append(dict(source=src,grad_norm={g:dict.fromkeys(terms,1.) for g in cal.cal.GROUPS},
                    stats=dict(source=src,coverage_total=0,dl_soft_requires_grad=False,dl_soft_mean=.9,
                        n_input_valid=d,n_target_valid=d,n_ed_supported=d,chamfer_views=d,chamfer_gt_points=d,
                        chamfer_pred_points=d,chamfer_ramp=1,input_distance_raw=d,target_depth_raw=d,
                        chamfer_p_to_gt_raw=d,chamfer_gt_to_p_raw=d,bg=dict(eligible_views=d,enabled_views=d))))
        _, lock = cal.summarize(rows,1000.)
        self.assertEqual(lock,dict(input_distance=1000.,target_depth=500.,chamfer=200.))
        with self.assertRaises(ValueError):
            train.verify_lock(dict(lock,target_coverage=1e-20))
        for row in rows:
            if row["source"] == "ue":
                row["grad_norm"]["gaussian_head"]["chamfer_gt_to_p"] = 0.
        with self.assertRaises(ValueError):
            cal.summarize(rows,1000.)

    def test_decision(self):
        def grade(docs,expected):
            result = decision.decide(docs,reviews(docs))
            self.assertEqual(result["status"],expected,result["reasons"])
            return result
        orig = [fake_report(s) for s in (5000,10000,15000)]
        grade(orig,"READY_FOR_SH1")
        grade(orig[:2],"INSUFFICIENT_EVIDENCE")
        for metric, values, expected in [
            ("lpips",[.26,.21,.16],"CONTINUE_SH0"),("psnr",[22.18,22.09,22],"ROLLBACK"),
            ("psnr",[20,21,22],"CONTINUE_SH0"),("psnr",[16]*3,"STALLED_LOW_QUALITY"),
            ("psnr",[16,17,18],"CONTINUE_SH0"),("psnr",[22,22,22.10],"CONTINUE_SH0"),
            ("lpips",[.2,.2,.195],"CONTINUE_SH0")]:
            docs = copy.deepcopy(orig)
            for d,v in zip(docs,values):
                for dom,group in decision.SCORES.items():
                    vary(d,dom,group+"_"+metric,v)
            grade(docs,expected)
        docs = copy.deepcopy(orig)
        for d,mae,cov in zip(docs,[.07,.08,.10],[.99,.96,.91]):
            vary(d,"hypersim","wall_mae_m",mae)
            vary(d,"hypersim","wall_coverage_0.9",cov)
            vary(d,"hypersim","wall_coverage_0.9",.91,"A5")
        grade(docs,"ROLLBACK")
        for start in (0,2):
            docs = copy.deepcopy(orig)
            for d in docs[start:]:
                vary(d,"hisilicon","heldout_psnr",16.)
                vary(d,"hisilicon","heldout_lpips",.32)
            grade(docs,"ROLLBACK" if start else "STALLED_LOW_QUALITY")
        docs = copy.deepcopy(orig)
        vary(docs[-1],"dl3dv","heldout_psnr",23.)
        vary(docs[-1],"dl3dv","heldout_lpips",.25)
        grade(docs,"ROLLBACK")
        docs = [fake_report(s) for s in range(5000,40001,5000)]
        vary(docs[-1],"dl3dv","heldout_psnr",23.)
        self.assertIn("40K",grade(docs,"CONTINUE_SH0")["action"])

    def test_scan_diagnostic(self):
        docs = [fake_report(s) for s in (5000,10000,15000)]
        path = "scan/0"
        for d in docs:
            d.update(data_policy=decision.prep.AVAILABLE,scan_diagnostic=[path])
            scan=d["domains"]["scannetpp"]
            scan["plan"].update(diagnostic_only=path,pose_review={path:dict(review_required=True)})
            scan["clean_49"]=dict(paired={"A7-A5":dict(n_common=98,n_ref=98,n_cur=98,floater=dict(n=98))})
            rows=d["units"]["scannetpp"]
            for i in range(100):
                wk=("short","long")[i%2]
                unit=rows.pop(str(i))
                unit["window"]["window_kind"]=wk
                rows[f"scan/{i//2}:{wk}"]=unit
        self.assertEqual(decision.decide(docs,reviews(docs))["status"],"READY_FOR_SH1")
        for mutate in [lambda d:d.update(scan_diagnostic=[]),
                       lambda d:d["domains"]["scannetpp"]["plan"]["pose_review"].update(other={}),
                       lambda d:d["domains"]["scannetpp"]["clean_49"]["paired"]["A7-A5"].update(n_common=97)]:
            bad=copy.deepcopy(docs)
            mutate(bad[-1])
            self.assertEqual(decision.decide(bad,reviews(docs))["status"],"INSUFFICIENT_EVIDENCE")

    def test_consistently_invalid_history(self):
        for corrupt in (lambda d:d["regions"]["counts"].update(wall=1),
                        lambda d:d["units"]["hisilicon"]["1"]["window"].update(novel=[8,15]),
                        lambda d:d["units"]["hisilicon"]["1"]["scores"]["A7"].update(n_midpoints=8),
                        lambda d:d["units"]["hisilicon"].update(extra=d["units"]["hisilicon"].pop("2"))):
            docs = [fake_report(s) for s in (5000,10000,15000)]
            for doc in docs:
                corrupt(doc)
            self.assertEqual(decision.decide(docs,reviews(docs))["status"],"INSUFFICIENT_EVIDENCE")

    def test_reject_bad_evidence(self):
        docs = [fake_report(s) for s in (5000,10000,15000)]
        review = reviews(docs)
        for modify in [lambda d:d["units"]["ue"].pop("1"),
                       lambda d:d["units"]["ue"]["1"]["window"].update(camera="other"),
                       lambda d:d["units"]["hisilicon"]["1"]["window"].update(roi="other"),
                       lambda d:d["versions"]["A7"]["health"].pop("ue"),
                       lambda d:d["ckpts"]["A7"].update(sha256="5000"),
                       lambda d:d["domains"]["scannetpp"]["plan"].update(pose_review={"bad":1}),
                       lambda d:d["domains"]["hypersim"]["labels"]["A7"].update(heldout_psnr=float("nan"))]:
            bad = copy.deepcopy(docs)
            modify(bad[-1])
            self.assertEqual(decision.decide(bad,review)["status"],"INSUFFICIENT_EVIDENCE")
        for key,v in (("dc_saturated",8000),("min_dc_delta",0),("min_lr",.2)):
            bad = copy.deepcopy(docs)
            bad[-1]["versions"]["A7"]["health"]["ue"][key]=v
            self.assertEqual(decision.decide(bad,review)["status"],"STALLED_LOW_QUALITY")
        from unittest.mock import patch
        # Path/hash binding only. Both HS CLI tests above exercise the real raw replay.
        with tempfile.TemporaryDirectory() as d, patch.object(decision,"bind_archive"), patch.object(decision,"rebuild"):
            root = Path(d)
            points = ["a","b","c"]
            local = [k+"_local" for k in points]
            (root/"visuals").mkdir()
            for f in ("visuals/blind_key.json","visuals/face.png","units.jsonl"):
                (root/f).write_bytes(b"mock evidence")
            for doc in docs:
                doc["raw_files"] = {"units.jsonl":m.sha(root/"units.jsonl")}
                doc["blind"] = {f:m.sha(root/"visuals"/f) for f in ("blind_key.json","face.png")}
            review=reviews(docs)
            for k,h,doc in zip(points,local,docs):
                dev = copy.deepcopy(doc)
                hisi = dev["domains"].pop("hisilicon")
                dev["units"].pop("hisilicon")
                probe.write(root/k,dev)
                probe.write(root/h,dict(doc,domains={"hisilicon":hisi},units={"hisilicon":doc["units"]["hisilicon"]}))
            probe.write(root/"review",review)
            probe.write(root/"decision",decision.evaluate(points,"review",local,root))
            self.assertEqual(decision.recheck(root/"decision")["step"],15000)
            for f in ("units.jsonl","visuals/face.png"):
                (root/f).write_bytes(b"swap")
                with self.assertRaises(ValueError):
                    decision.recheck(root/"decision")
                (root/f).write_bytes(b"mock evidence")
            review["reviews"]["15000"]["blind"]="changed"
            probe.write(root/"review",review)
            with self.assertRaises(ValueError):
                decision.recheck(root/"decision")

    def test_archive_binding(self):
        from unittest.mock import patch
        mod = importlib.import_module("165_eval_a7")
        run = fixture()
        run.identity.update(recipe={"a7.joint_dc_lr":run.cfg.a7.joint_dc_lr},manifest="x")
        x = torch.randn(1,1024)
        run.update(run.model(x).sum())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a5,start,report,path = (root/k for k in ("a5","1k","report","5k"))
            a5.write_bytes(b"reference fixture")
            run.step=1000
            run.opt.state[run.head.dc]["step"].fill_(1000)
            run.opt.param_groups[0]["lr"]=rates(run.cfg.a7,1000,None)["dc"]
            run.save(start)
            weights=dict(chamfer=200.,input_distance=1000.,target_depth=500.)
            probe.write(report,dict(locked=weights))
            run.joint(dict(weights=weights,sha256=m.sha(report),report=str(report),
                           initial=str(start),checkpoint=m.sha(start)))
            run.update(run.model(x).sum())
            run.step=5000
            for g in run.opt.param_groups:
                g["lr"]=rates(run.cfg.a7,5000,None)[g["name"]]
                for p in g["params"]:
                    run.opt.state[p]["step"].fill_(5000 if p is run.head.dc else 4000)
            run.save(path)
            deploy=importlib.import_module("168_export_a7_deployment")
            device,out=root/"device.json",root/"deployment"
            with self.assertRaises(FileNotFoundError):
                deploy.export(path,device,out)
            raw=torch.linspace(.1,1.3,12).reshape(4,3)
            for decoded in (raw,2*(2*raw.tanh()).tanh(),2*raw.tanh()):
                probe.write(device,dict(activation=m.ACTIVATION,device="fixture",build="mock",
                                       precision="fp32",raw=raw.tolist(),decoded=decoded.tolist()))
                if torch.equal(decoded,2*raw.tanh()):
                    deploy.export(path,device,out)
                else:
                    with self.assertRaises(ValueError):
                        deploy.export(path,device,out)
                    self.assertFalse(out.exists())
            meta=decision.read(out/"deployment.json")
            self.assertEqual(meta["report_sha256"],m.sha(device))
            self.assertEqual(meta["file_sha256"],m.sha(out/"ema.pt"))
            self.assertEqual(meta["activation"],m.ACTIVATION)
            self.assertTrue(torch.equal(train.load(out/"ema.pt")["ema"][m.KEY],run.ema[m.KEY]))
            versions={}
            mod.load_model("A7",path,run.cfg,lambda cfg:Fixture(),"cpu",versions,run.identity["recipe"])
            doc=dict(versions=versions,manifest_sha256="x",data_policy=decision.prep.POLICY,
                     ckpts={k:dict(path=str(p),sha256=m.sha(p)) for k,p in (("A5",a5),("A7",path))})
            with patch.object(decision,"A5",m.sha(a5)):
                decision.bind_archive(doc)
                report.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    decision.bind_archive(doc)

    def test_corruption(self):
        run = fixture()
        run.update(run.model(torch.randn(1,1024)).sum())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"one.pt"
            run.save(p)
            for target in range(6):
                ck = train.load(p)
                if target==0:
                    ck["optimizer"]["param_groups"][0]["weight_decay"]=9
                elif target==1:
                    ck["calibration"]={"chamfer":999000}
                elif target==2:
                    ck["optimizer"]["state"][0]["exp_avg"].fill_(float("nan"))
                elif target==3:
                    ck["ema"]["gaussian_decoder.0.weight"].fill_(float("nan"))
                elif target==4:
                    ck["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1)
                else:
                    state=ck["optimizer"]["state"][0]
                    state["exp_avg"]=state["exp_avg"].half()
                with self.assertRaises(ValueError):
                    Run.resume(Fixture(),run.cfg,run.identity,ck)
                ck.pop("integrity")
                ck["integrity"]=train.switch.fingerprint(ck)
                with self.assertRaises(ValueError):
                    Run.resume(Fixture(),run.cfg,run.identity,ck)

    def test_masks(self):
        import a6_data
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            masks = root/"face_masks"
            masks.mkdir()
            scene = root/"scene.json"
            frames = [dict(file_path=x+".jpg") for x in ("00001","00040")]
            def get(i):
                return a6_data.annotations(scene,dict(frames=frames),"ue",i)
            (masks/"00001.png").touch()
            self.assertTrue(get(0))
            self.assertFalse(get(1))
            frames.reverse()
            self.assertTrue(get(1))
            (masks/"00001.npy").touch()
            with self.assertRaises(a6_data.MaskError):
                get(1)
            frames[0]["opaque_mask_path"]="missing"
            with self.assertRaises(a6_data.MaskError):
                get(0)


def gpu(a):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.manual_seed(777)
    from torch.utils.data import default_collate
    require = m.require
    require((a.repo/".a6-isolated").is_file(),"须用 158 独立运行仓")
    sys.path.insert(0,str(a.repo))
    os.chdir(a.repo)
    Original, Model = m.classes(a.repo)
    from src.datasets.dynamic_dataset import DynamicInputDataset
    from src.commands.train import build_input_target_dicts
    cfg = OmegaConf.load(m.CONFIG)
    cfg.data.data_path = str(a.out/"one.txt")
    cfg.data.a6_manifest = str(a.out/"probe.json")
    a.out.mkdir(parents=True,exist_ok=False)
    probe.write(a.out/"background.json",probe.background_probe("cuda"))
    Path(cfg.data.data_path).write_text(str(a.scene)+"\n",encoding="utf8")
    probe.write(cfg.data.a6_manifest,dict(source_scene_lists={"ue":[str(a.scene)]},wildrgbd_categories={}))
    ds = DynamicInputDataset(cfg)
    pair = build_input_target_dicts(default_collate([ds[(0,0,777)]]),"cuda")
    state,digest = m.a2_ema(a.init)
    model = Model(cfg).cuda()
    baseline = probe.zero(Original(cfg).cuda(),model,state,pair,a.out/"zero.json")
    del state
    run = Run(model,cfg,{"a2":digest})
    probe.drift(model,run.ema,baseline,pair,0,a.out/"drift_0.json")
    grad = train.gradient_probe(model,pair,1,("dc",))
    # 用相同真实图像移除 GT，仅测试 DL3DV 分支的损失路由，不能算作 DL 数据验收。
    dl = [{k:v for k,v in part.items() if k not in ("depth","depth_valid")} for part in pair]
    dl[0]["source_id"] = torch.full_like(dl[0]["source_id"],m.base.DL3DV_ID)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(*dl)
    st = model._a6_last_stats
    require(st["source"] == "dl3dv" and not st["dl_soft_requires_grad"] and .2 <= st["dl_soft_mean"] <= 1
            and not any(st[k] for k in ("n_input_valid","n_target_valid","chamfer_views",
                                        "coverage_total","bg_enabled_views")), "DL 路由异常")
    probe.write(a.out/"simulated_dl.json",st)
    # 不运行优化器。人工非零 DC 仅检验阶段边界和部署重载。
    with torch.no_grad():
        run.head.dc.copy_(torch.linspace(-.001,.001,1024,device="cuda").expand_as(run.head.dc))
        run.ema[m.KEY].view(16,23,-1)[:,m.DC] = run.head.dc
    run.step = 15000
    run.joint({"fixture":True})
    del baseline
    joint = {}
    if a.joint:
        with torch.autograd.graph.save_on_cpu():
            joint["sh0"] = train.gradient_probe(model,pair,4000,("dc","geo","dpt","shared"))
            grad_terms = cal.measure_one(model,pair,"ue")
            probe.write(a.out/"ue_diagnostic.json",dict(grad=grad_terms,stats=model._a6_last_stats))
            require(all(0 < v < float("inf") for group in grad_terms.values() for v in group.values()),
                    "UE 窗逐项诊断存在零或非有限梯度")
    before = probe.capture(model,pair)
    native = probe.compare(before,probe.capture(model,pair,native_dc=True))
    run.unlock(15000,{"test":True})
    after = probe.capture(model,pair)
    switch = probe.compare(before,after)
    del before
    if a.joint:
        with torch.autograd.graph.save_on_cpu():
            joint["sh1"] = train.gradient_probe(model,pair,15001,("dc","direction","geo","dpt","shared"))
    other = Model(cfg).cuda()
    other.load_state_dict(m.packed(model),strict=True)
    m.activate(other)
    deploy = probe.compare(after,probe.capture(other,pair))
    probe.write(a.out/"gpu.json",dict(status="ok",sha256=digest,dc_grad=grad,synthetic_dc_grad=joint,
                                     native_sh0=native,synthetic_dc_switch=switch,deployment=deploy))


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        p = argparse.ArgumentParser()
        p.add_argument("--gpu",action="store_true")
        p.add_argument("--joint",action="store_true",help="增加合成 DC 的两阶段反向，仅诊断，激活暂存 CPU")
        for key in ("init","repo","scene","out"):
            p.add_argument("--"+key,type=lambda x:Path(x).resolve(),required=True)
        gpu(p.parse_args())
    else:
        unittest.main(verbosity=2)
