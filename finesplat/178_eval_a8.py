#!/usr/bin/env python3
"""A8 development evaluation. Preserve 160/165 scene gates and original raw metrics."""

import argparse
import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import torch

import a8_data as D
import a8_loss as L
import a8_state as state
from a8_data import require
from a8_stream import tiles


@torch.no_grad()
def tv(a, b):
    # Point columns must have the complete, canonical source/subcell identity.
    require(
        a.shape == b.shape
        and a.ndim == 2
        and a.shape[1] > 0
        and torch.isfinite(a).all()
        and torch.isfinite(b).all()
        and (a >= 0).all()
        and (b >= 0).all(),
        "incomplete TV",
    )
    x, y = [t.sum(1) for t in (a, b)]
    common = (x > 0.9) & (y > 0.9)
    diff = 0.5 * (a[common] / x[common, None] - b[common] / y[common, None]).abs().sum(1)
    return tv_stats(x, y, diff)


def tv_stats(x, y, diff):
    return dict(
        n=len(x),
        common=len(diff),
        frac=len(diff) / len(x) if len(x) else None,
        out=int(((x > 0.9) & (y <= 0.9)).sum()),
        into=int(((x <= 0.9) & (y > 0.9)).sum()),
        low5=int((x <= 0.9).sum()),
        low=int((y <= 0.9).sum()),
        mean=float(diff.mean()) if len(diff) else None,
        median=float(torch.quantile(diff, 0.5)) if len(diff) else None,
    )


@torch.no_grad()
def roi(meta, n, h, w, rect):
    x, y, r, b = rect
    require(n == 10 * 384**2 and 0 <= x < r <= w and 0 <= y < b <= h, "unexpected ROI layout")
    ids = []
    for tile in tiles(meta, h, w, 1 << 20):
        u, v = tile.pixel % w, tile.pixel // w
        ok = (u >= x) & (u < r) & (v >= y) & (v < b)
        if ok.any():
            ids.append((((v[ok] - y) * (r - x) + (u[ok] - x)) * n + tile.id[ok], tile.weight[ok]))
    if not ids:
        return torch.zeros((b - y) * (r - x)), torch.empty(0, dtype=torch.long), torch.empty(0)
    key, weight = [torch.cat(items).cpu() for items in zip(*ids)]
    alpha = weight.new_zeros((b - y) * (r - x)).index_add_(0, key // n, weight)
    return alpha, key, weight / alpha[key // n]


def sparse_tv(before, after, n):
    x, i, a = before
    y, j, b = after
    require(
        len(x) == len(y) and i.unique().numel() == len(i) and j.unique().numel() == len(j),
        "duplicate TV index",
    )
    keys, inv = torch.unique(torch.cat((i, j)), return_inverse=True)
    change = a.new_zeros(len(keys)).index_add_(0, inv, torch.cat((a, -b))).abs()
    diff = a.new_zeros(len(x)).index_add_(0, keys // n, change) / 2
    return tv_stats(x, y, diff[(x > 0.9) & (y > 0.9)])


def moments(a, front, back):
    d = float((front + back).sum())
    mass = float(a.sum())
    return dict(
        abs_m=d / mass if mass else None,
        mass=mass,
        cancellation=float(2 * torch.minimum(front, back).sum() / d) if d else None,
        status="empty" if not mass else "perfect" if not d else "measured",
    )


def tail(x, w):
    if not len(w) or not w.sum():
        return dict(weight=0.0, mean=None, p95=None)
    order = x.argsort()
    weight = w[order].double()
    idx = torch.searchsorted(weight.cumsum(0), 0.95 * weight.sum())
    return dict(
        weight=float(weight.sum()), mean=float((w * x).sum() / weight.sum()), p95=float(x[order[idx]])
    )


@torch.no_grad()
def regional(ev, g, cams, depth, valid, sf, h, w, metas, region, large):
    d = depth.reshape(-1, h, w)
    dev = g.xyz.device
    ok = region.to(dev).reshape(-1, h, w) & valid.reshape_as(d).to(dev).bool()
    total = torch.zeros((3, ok.numel()), device=dev)
    bins = torch.zeros(4, device=dev)
    observations = []
    for j, meta in enumerate(metas):
        mask = ok[j].flatten()
        if not mask.any():
            continue
        dist = (g.xyz[0] - cams.reshape(-1, 4, 4)[j, :3, 3].to(dev)).norm(dim=-1)
        gt = d[j].flatten().to(dev)
        tau = ev.A4.tau_from_depth(gt, sf)
        for t in tiles(meta, h, w, 1 << 20):
            eligible = mask[t.pixel]
            if not eligible.any():
                continue
            p, i, a = [u[eligible] for u in (t.pixel, t.id, t.weight)]
            z = dist[i] - gt[p]
            front, back = z < -tau[p], z > tau[p]
            rad = meta["radii"].reshape(len(dist), -1)[i].amax(-1)
            bins += torch.stack([a[b].sum() for b in (front, ~(front | back), back, rad > large)])
            total.index_add_(1, p + j * h * w, torch.stack([a, a * (-z).relu() / sf, a * z.relu() / sf]))
            observations.append(torch.stack([z.abs() / sf, a, (front | back).float()]).cpu())
    x, a, b = torch.cat(observations, 1) if observations else torch.empty(3, 0)
    n = int(ok.sum())
    return dict(
        **moments(*total),
        n=n,
        absolute=(bins / n).tolist() if n else None,
        all=tail(x, a),
        off=tail(x[b.bool()], a[b.bool()]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    for k in ("a8-manifest", "manifest", "out", "roi-json", "hs-mask-index", "ue-windows"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("--ckpt", action="append", required=True)
    a, rest = parser.parse_known_args()
    require(
        not any(
            s.split("=")[0] in ("--limit", "--domains", "--split", "--cfg", "--register-hs") for s in rest
        ),
        "only complete dev evaluation",
    )
    m = D.read(a.a8_manifest)
    D.validate(m, (a.a8_manifest.parent / "train.txt").read_text().splitlines())
    parent = D.read(a.manifest)
    require(
        m["parent_sha"] == D.sha(a.manifest)
        and m["validations"] == parent["validations"]
        and m["signature"] == D.digest({k: v for k, v in m.items() if k != "signature"}),
        "eval split drift",
    )
    require(
        len(a.ckpt) == 2 and a.ckpt[0].startswith("A5=") and a.ckpt[1].split("=")[0] in ("A6", "A8"),
        "use separate A5 vs A8 and A5 vs A6 pairs",
    )
    from a8_model import A5_SHA

    require(D.sha(a.ckpt[0].partition("=")[2]) == A5_SHA, "wrong A5")
    label, _, path = a.ckpt[1].partition("=")
    if label == "A8":
        ck = state.load(path)
        require(
            not ck["preflight"] and ck["step"] in (2000, 5000) and ck["identity"]["plan"] == m["signature"],
            "wrong A8 milestone",
        )
    bridge = importlib.import_module("165_eval_a7")
    ev = bridge.ev
    orig = ev._visible_contribution_stats

    def contributions(
        g, ed, al, cams, intr, d, v, sf, h, w, metas, region_masks=None, large_px=ev.LARGE_RADIUS_PX
    ):
        out = orig(g, ed, al, cams, intr, d, v, sf, h, w, metas, region_masks, large_px)
        if region_masks:
            out["a8"] = {
                key: regional(ev, g, cams, d, v, sf, h, w, metas, value, large_px)
                for key, value in region_masks.items()
                if key in ("wall", "floor")
            }
        return out

    crop = ev._crop_metrics

    def detail(pred, gt, rect, alpha=None):
        out = crop(pred, gt, rect, alpha)
        if out.get("status") == "ok":
            x, y, r, b = rect
            q, t = [ev._to_u8(u[:, y:b, x:r]) for u in (pred, gt)]
            mask = torch.ones_like(q[0], dtype=torch.bool)
            _, stats = L.edge(q, t, mask, mask.float(), False, -1.0, 1.0, 1.0)
            out["edge"] = {
                str(k): dict(n=int(v["n"]), raw=float(v["raw"]) if v["n"] else None) for k, v in stats.items()
            }
            for name in ("core", "ring", "all"):
                samples = [v["raw"] for (s, key), v in stats.items() if key == name and v["n"]]
                out["edge"][name] = float(torch.stack(samples).mean()) if len(samples) == 3 else None
        return out

    saved = {}
    reports = {}
    original = bridge.hisi

    def hisi(model, lab, root, cases, cfg, device, rois, *args):
        m140 = bridge.private_module("140_eval_dual_forward")
        opts = bridge.SimpleNamespace(
            hisi_root=root,
            hisi_cases=cases,
            hisi_limit=0,
            hisi_skip_self704=False,
            hisi_skip_heldout82=True,
            in_res=768,
            hisi_tgt_res=704,
        )
        scenes = list(m140.iter_tasks("hisilicon", opts, {}))
        clock = 0
        alpha = ev._alpha_map_for_cams

        def observe(model, g, cams, intr, h, w):
            nonlocal clock
            cid = ev.parse_case_id(scenes[clock // 3]["scene"])
            target = clock % 3 == 0
            clock += 1
            ed, a, metas = alpha(model, g, cams, intr, h, w)
            if target and cid in (11, 16, 25):
                boxes = (
                    {k: dict(view=0, rect=v) for k, v in ev.CASE25_RECTS.items()}
                    if cid == 25
                    else rois[f"case{cid}"]
                )
                for name, spec in boxes.items():
                    key = f"{cid}/{name}"
                    n = g.xyz.shape[1]
                    rec = roi(metas[spec["view"]], n, h, w, spec["rect"])
                    if lab == "A5":
                        saved[key] = rec
                    else:
                        reports[key] = sparse_tv(saved.pop(key), rec, n)
            return ed, a, metas

        with patch.object(ev, "_alpha_map_for_cams", observe):
            return original(model, lab, root, cases, cfg, device, rois, *args)

    flags = [
        "--strict",
        "--save-visuals",
        "--domains",
        "ue,hypersim,dl3dv,scannetpp,wildrgbd_original,wildrgbd_expanded,hisilicon",
    ]
    argv = [
        sys.argv[0],
        *rest,
        *flags,
        "--manifest",
        str(a.manifest),
        "--out",
        str(a.out),
        "--cfg",
        str(D.CONFIG),
    ]
    for k in ("roi_json", "hs_mask_index", "ue_windows"):
        argv += ["--" + k.replace("_", "-"), str(getattr(a, k))]
    for ckpt in a.ckpt:
        argv += ["--ckpt", ckpt]

    def validate(cfg):
        require(cfg.a8.identity == "E6-2-A8" and cfg.model.gaussians.sh_degree == 1, "wrong layout")

    with (
        patch.object(bridge, "validate", validate),
        patch.object(bridge, "hisi", hisi),
        patch.object(ev, "_crop_metrics", detail),
        patch.object(ev, "_visible_contribution_stats", contributions),
        patch.object(sys, "argv", argv),
    ):
        rc = bridge.main()
    require(rc == 0 and not saved and len(reports) >= 6, "incomplete A8 evaluation")
    for name in ("summary.json", "run_config.json"):
        path = a.out / name
        report = D.read(path)
        report.update(
            format="E6-2-A8-" + name, manifest_a8=m["signature"], tv=reports, decision="review_required"
        )
        bridge.write(path, report)
    md = a.out / "summary.md"
    md.write_text(
        md.read_text(encoding="utf8").replace("E6-2-A7 evaluation", "E6-2-A8 evaluation"), encoding="utf8"
    )


if __name__ == "__main__":
    main()
