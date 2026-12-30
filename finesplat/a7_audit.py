"""Reproducible background, health and deployment evidence for A7."""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from a6_step_sampler import SOURCE_NAMES
from a7_model import ACTIVATION, base, require, sha


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def background(info, mask, err, rgb, gt):
    area = mask.flatten(2).sum(-1)[0].tolist()
    enabled = info["enabled"][0].tolist()
    pixels = sum(n for n, hit in zip(area, enabled) if hit)
    return dict(area=area, hit_pixels=pixels, eligible_pixels=sum(area),
                hit_fraction=pixels/max(1,sum(area)), colors=info["background"][0].tolist(),
                enabled=enabled, candidates=len(area),
                mse_delta=float(err.detach().mean()-(rgb.detach()-gt).square().mean()))


def replay(row, rank, seed=777):
    st = row["stats"]
    b = st["bg"]
    require(st["source"] in SOURCE_NAMES and b["candidates"] == len(b["area"]) == 10
            and all(0 <= n <= 768**2 for n in b["area"]), "invalid C area/source")
    eligible = sum(n>0 for n in b["area"])
    require(st["source"] != "dl3dv" or eligible == 0, "DL background")
    flags, colors = [], []
    for i,n in enumerate(b["area"]):
        u = np.random.default_rng(base._stable_seed("a6-bg-v1", seed, row["seed"][0],
                                                     row["step"], rank, 0, i)).random(4)
        hit = bool(n and u[0] < .25)
        flags.append(hit)
        colors.append(u[1:].astype(np.float32).tolist() if hit else [0.]*3)
    pixels = sum(n for n,f in zip(b["area"], flags) if f)
    require(flags == b["enabled"] and colors == b["colors"] and eligible == b["eligible_views"]
            and sum(flags) == b["enabled_views"] and pixels == b["hit_pixels"]
            and sum(b["area"]) == b["eligible_pixels"] and math.isfinite(b["mse_delta"])
            and b["hit_fraction"] == pixels/max(1,sum(b["area"]))
            and (pixels or abs(b["mse_delta"]) < 1e-6), "background replay mismatch")
    return eligible, sum(flags)


def check_rate(n, k):
    require(0 <= k <= n and abs(k-.25*n) <= 5*math.sqrt(.1875*n), f"background outlier {k}/{n}")


HEALTH = ("dc_saturated","sh1_saturated","opacity_mean","rgb_over","rgb_under","alpha_lt_090",
          "alpha_lt_099","n_ed_supported","n_target_valid","n_input_valid")


def accumulate(summary, row):
    stats = row["stats"]
    entry = summary.setdefault(stats["source"], {})
    fields = {k:stats[k] for k in HEALTH}
    fields.update(dc_grad=row["dc_grad"], dc_delta=row["dc_delta"], lr=row["lr"]["dc"])
    fields.update({k:stats["bg"][k] for k in ("candidates","eligible_views","enabled_views",
                                              "eligible_pixels","hit_pixels","mse_delta")})
    fields["samples"] = 1
    for k,v in fields.items():
        require(math.isfinite(v), f"nonfinite {k}")
        entry[k] = entry.get(k,0)+v
    for k in ("dc_grad","dc_delta","lr"):
        entry["min_"+k] = min(entry.get("min_"+k,fields[k]),fields[k])
    entry["max_lr"] = max(entry.get("max_lr",0),fields["lr"])


def merge(summaries):
    result = defaultdict(dict)
    for summary in summaries:
        for src, fields in summary.items():
            for k,v in fields.items():
                op = min if k.startswith("min_") else max if k.startswith("max_") else lambda a,b:a+b
                result[src][k] = op(result[src][k],v) if k in result[src] else v
    return dict(result)


def device_probe(path):
    """A device report contains raw coefficients and measured decoded values, never PLY logits."""
    obj = json.loads(Path(path).read_text())
    require(obj["activation"] == ACTIVATION and obj["device"].strip() and obj["build"].strip()
            and obj["precision"] in ("fp16","fp32"), "device metadata")
    raw, decoded = (np.asarray(obj[k], dtype=np.float64) for k in ("raw","decoded"))
    tol = .003 if obj["precision"] == "fp16" else 1e-5
    vector = np.linspace(.1,1.3,12).reshape(4,3)
    require(raw.shape == decoded.shape == (4,3)
            and (np.allclose(raw,vector,atol=1e-6,rtol=0) or
                 (obj["precision"]=="fp16" and np.allclose(raw,vector.astype(np.float16),atol=1e-6,rtol=0)))
            and np.max(abs(decoded-2*np.tanh(raw))) <= tol,
            "missing/double/incorrect SH activation")
    return sha(path)
