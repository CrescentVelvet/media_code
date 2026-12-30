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


def fixture():
    model = Fixture()
    m.clear_color(model)
    m.activate(model)
    m.split_head(model)
    return Run(model, OmegaConf.load(m.CONFIG), {"toy":True})


def ddp_worker(rank, path):
    torch.set_num_threads(1)
    torch.manual_seed(777)
    dist.init_process_group("gloo", init_method=(path/"init").as_uri(), rank=rank, world_size=2)
    try:
        run = fixture()
        net = nn.parallel.DistributedDataParallel(run.model)
        x = torch.randn(1,1024) * (1+rank)
        run.update(net(x).sum())
        run.save(path/"ddp.pt")
        ck = train.load(path/"ddp.pt")
        probe.weights(ck["model"], m.packed(run.model))
        run = Run.resume(Fixture(),run.cfg,run.identity,ck)
        run.cfg.a7.protect = 1
        run.joint({"fixture":True})
        net = nn.parallel.DistributedDataParallel(run.model)
        run.update(net(x).sum())
        run.unlock(2)
        run.check_sync()
        net = nn.parallel.DistributedDataParallel(run.model)
        run.update(net(x).sum())
        run.check_sync()
        expected = m.packed(run.model)[m.KEY].clone()
        dist.broadcast(expected, 0)
        assert torch.equal(m.packed(run.model)[m.KEY],expected)
        with unittest.TestCase().assertRaises(ValueError):
            run.update(net(x).sum() * (float("nan") if rank else 1.))
        assert run.step == 3 and torch.equal(m.packed(run.model)[m.KEY],expected)
    finally:
        dist.destroy_process_group()


def fake_report(step):
    domains = {}
    for d,n in decision.COUNTS.items():
        labels = {}
        for label in ("A5","A7"):
            v = dict(self_psnr=22., heldout_psnr=22., self_lpips=.2, heldout_lpips=.2,
                     F_mean=.1, gap_rate=.1)
            v["coverage_0.9"] = .9
            for region in ("wall","floor"):
                for key in ("mae_m","large_frac","off_plane_frac","coverage_0.9"):
                    v[region+"_"+key] = .1
            for group in ("input","midpoint"):
                for k in ("0.90","0.99"):
                    v[group+"_alpha_alpha_lt_"+k] = .1
            labels[label] = v
        domains[d] = dict(status="ok",scope="full",validation_issues=[],missing_required_metrics={},
                          accounting=dict(planned=n,n_common_paired=n),labels=labels)
    return dict(format="E6-2-A7-eval-v1",status="ok",issues=[],strict=True,reference_label="A5",
                ckpts=dict(A5=dict(sha256=decision.A5),A7=dict(sha256=str(step))),
                metrics_weighted=False,background="white",split="dev",domains=domains,
                manifest_sha256="x",hs_mask_index_sha256="y",ue_windows_sha256="z",cfg_sha256="q",
                lpips=dict(state_sha256="lp"),quantization="uint8_round",
                versions=dict(A7=dict(step=step,phase="SH0",activation=m.ACTIVATION,run="x")),
                heldout82_768=dict(paired={"A7-A5":dict(heldout_psnr=dict(n=34),heldout_lpips=dict(n=34))}))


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
            run.unlock(15000)
            self.assertTrue(torch.equal(before,run.model(x)))
            probe.weights(ema,run.ema)
            self.assertNotIn(run.head.direction,run.opt.state)
            run.update(run.model(x).sum())
            self.assertEqual(run.opt.state[run.head.direction]["step"],1)
            self.assertEqual(run.opt.state[run.head.dc]["step"],15001)
            self.assertTrue(run.head.direction.any())
            p = Path(d)/"refine.pt"
            run.save(p)
            clone = Run.resume(Fixture(),run.cfg,run.identity,train.load(p))
            for r in (run,clone):
                r.update(r.model(x).sum())
            probe.weights(run.ema,clone.ema)
            probe.weights(m.packed(run.model),m.packed(clone.model))

    def test_eval_activation(self):
        ev = importlib.import_module("165_eval_a7")
        run = fixture()
        run.identity["recipe"] = {"test":True}
        x = torch.randn(1,1024)
        run.update(run.model(x).sum())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"mock.pt"
            run.save(p)
            versions = {}
            model, _ = ev.load_model("A7",p,None,lambda cfg:Fixture(),"cpu",versions,run.identity["recipe"])
            raw = Fixture()
            raw.load_state_dict(run.ema)
            self.assertEqual(versions["A7"]["phase"], "SH0")
            self.assertTrue(torch.equal(model(x),m._activate(None,None,raw(x))))
            with self.assertRaises(ValueError):
                ev.load_model("A7",p,None,lambda cfg:Fixture(),"cpu",versions,{})

    def test_wild(self):
        data = importlib.import_module("164_prepare_a7_data")
        for cat,n in (("cake",252),("cellphone",68),("razor",533)):
            rows = [Path(cat,str(i),"scene.json") for i in range(data.data.WILD[cat])]
            official = set(map(str,range(n)))
            _, extra = data.historical(rows,cat,official,{"val"})
            self.assertEqual(len(extra),len(rows)-n)
            with self.assertRaises(ValueError):
                data.historical(rows,cat,official,{"0"})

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
        docs = [fake_report(s) for s in (5000,10000,15000)]
        review = dict(sha256="15000",reviewer="test",note="fixture",frame="better",hand="same",
                      case11="same",case16="same",no_flicker=True,no_new_floaters=True)
        self.assertEqual(decision.decide(docs, review)["status"],"eligible")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            points = ["a","b","c"]
            local = [k+"_local" for k in points]
            for k, h, doc in zip(points, local, docs):
                dev = copy.deepcopy(doc)
                hisi = dev["domains"].pop("hisilicon")
                probe.write(root/k,dev)
                probe.write(root/h,dict(doc,domains={"hisilicon":hisi}))
            probe.write(root/"review",review)
            probe.write(root/"decision",decision.evaluate(points,"review",local,root))
            self.assertEqual(decision.recheck(root/"decision")["step"],15000)
            probe.write(root/"review",dict(review,note="changed"))
            with self.assertRaises(ValueError):
                decision.recheck(root/"decision")
        for domain,metric,v in (("hypersim","heldout_psnr",22.10),("dl3dv","heldout_lpips",.23),
                                ("hypersim","wall_mae_m",.11),("ue","gap_rate",.11)):
            bad = copy.deepcopy(docs)
            bad[-1]["domains"][domain]["labels"]["A7"][metric] = v
            with self.assertRaises(ValueError):
                decision.decide(bad,review)
        with self.assertRaises(ValueError):
            decision.decide(docs,dict(review,hand="worse"))
        for doc in docs:
            doc["domains"]["hisilicon"]["labels"]["A7"]["self_psnr"] = 15
        with self.assertRaises(ValueError):
            decision.decide(docs,review)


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
    run.unlock(15000)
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
                                     synthetic_dc_switch=switch,deployment=deploy))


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
