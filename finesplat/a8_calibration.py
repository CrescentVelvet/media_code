"""A8 fixed-window calibration. Reports are evidence, not launch permits."""

import copy
import math
from statistics import mean, median

import torch

import a8_loss as L
from a7_state import fingerprint, tensors_finite
from a8_data import RECIPE, digest, require

ROWS = dict(
    depth=[0],
    offset=[1, 2],
    sh0=[3, 7, 11],
    sh1=[4, 5, 6, 8, 9, 10, 12, 13, 14],
    scale=[15, 16, 17],
    rotation=[18, 19, 20, 21],
    opacity=[22],
)
GROUPS = ("shared", "dpt", "head")
TERMS = ("input", "ed", "ch", "surface", "source", "ray", "edge")
STEPS = (0, 500, 1000, 2000, 2500, 3000, 5000)
RISKS = ("mixed_bias", "bg_leak", "grid_ratio", "grid_reverse", "grid_shift", "negative_D")
PROBES = {
    "distance": [-0.5, 0.5, -1.0, 1.0, -2.0, 2.0],
    "offset": [-0.5, -0.25, 0.25, 0.5],
    "opacity": [-0.01, -0.03, -0.05],
    "scale": [5.4, 5.7, 5.8],
    "sh0": [-1, 1],
    "sh1": [-1, 1],
}


def policy(doc):
    p = doc["options"]
    for k in (
        *TERMS,
        "total",
        "grad",
        "rgb",
        "rgb_c",
        "rgb_n",
        "pg",
        "gp",
        "guard",
        "coverage",
        "direction",
        "radial",
    ):
        tol = doc["restart_atol"][k]
        require(type(tol) in (float, int) and math.isfinite(tol) and tol >= 0, "restart tolerance " + k)
    for k in (
        *TERMS,
        "da",
        "dm",
        "eps",
        "floor",
        "gamma_a",
        "gamma_v",
        "gb",
        "gf",
        "atol",
        "noise",
        "margin",
        "grid_shift",
        "large_px",
        "tile_entries",
        "edge_noise",
    ):
        require(type(p[k]) in (float, int) and math.isfinite(p[k]) and p[k] > 0, "unset " + k)
    require(
        p["floor"] < 1
        and p["eps"] < 1
        and p["gf"] < min(p["gb"], 1)
        and p["da"] in (0.005, 0.01, 0.02)
        and p["dm"] in (0.005, 0.01, 0.02)
        and isinstance(p["grid_shift"], int)
        and 0 < p["grid_shift"] < 32
        and isinstance(p["tile_entries"], int)
        and p["leak_tol"] >= 0,
        "invalid intervention policy",
    )
    require(
        "q25" not in p and doc["reviewer"].strip() and doc["version"] == "A8-R4",
        "policy must precede data-derived q25",
    )
    require(
        0 < doc["search_tol"] < 0.005 and doc["search_max"] > 0 and doc["search_steps"] >= 8, "alpha search"
    )
    for k in RISKS:
        require(math.isfinite(doc["limits"][k]) and doc["limits"][k] >= 0, "risk " + k)
    for k in (*TERMS, "guard", "direction"):
        for g in GROUPS:
            b = doc["budget"][k][g]
            require(math.isfinite(b) and b > 0, "budget " + k)
    require(
        doc["q_min"] > 0
        and 0 < doc["min_active"] <= 1
        and doc["min_norm"] > 0
        and doc["sh_delta"] > 0
        and doc["grad_atol"] > 0,
        "unregistered calibration limits",
    )
    return copy.deepcopy(p)


def row_groups(t, axis):
    return {k: t.index_select(axis, torch.tensor(v, device=t.device)).reshape(-1) for k, v in ROWS.items()}


def groups(names, values):
    out = {g: [] for g in GROUPS}
    for name, value in zip(names, values, strict=True):
        k = "head" if "gaussian_decoder." in name else "dpt" if "dpt_head." in name else "shared"
        out[k].append(value.reshape(-1))
        if name.endswith("gaussian_decoder.1.weight"):
            for r, t in row_groups(value.reshape(16, 23, -1), 1).items():
                out["row_" + r] = [t]
    require(all(out.values()) and "row_depth" in out, "incomplete A8 parameter groups")
    return {k: torch.cat(v) for k, v in out.items()}


def vector(loss, params, raw):
    require(loss.requires_grad, "disconnected graph")
    grad = torch.autograd.grad(loss, (*params.values(), raw), allow_unused=True, retain_graph=True)
    require(tensors_finite(grad), "nonfinite gradient")
    cpu = [
        (u.detach().float().cpu() if u is not None else torch.zeros_like(v, device="cpu"))
        for u, v in zip(grad[:-1], params.values(), strict=True)
    ]
    direct = row_groups(grad[-1].float().reshape(-1, 23), 1) if grad[-1] is not None else {}
    return groups(params, cpu), {k: float(u.norm()) for k, u in direct.items()}


def compare(a, b):
    na, nb = map(lambda x: float(x.norm()), (a, b))
    dot = float(a @ b)
    return dict(dot=dot, cos=dot / (na * nb) if na * nb else None)


def edge_report(net, gradients):
    reports = {}
    for group, idx in (("C", range(10)), ("N", range(10, 15))):
        for s in (1, 2, 4):
            for region in ("core", "ring", "all"):
                rows = [net.edge_info[j][s, region] for j in idx if (s, region) in net.edge_info[j]]
                if not rows:
                    continue
                q = {k: float(sum(r[k].detach() for r in rows)) for k in ("n", "mass", "clear", "suppressed")}
                q["r"] = q["suppressed"] / q["clear"] if q["clear"] else None
                q["mean"] = q["mass"] / q["n"] if q["n"] else None
                if gradients and q["n"]:

                    def norm(name, rows=rows):
                        loss = sum(r[name] for r in rows) / len(rows)
                        f = torch.autograd.grad(loss, net.features, retain_graph=True)[0]
                        return [float(f[:, :, i].norm()) for i in (0, slice(1, None))]

                    v, unit = norm("term"), norm("raw")
                    q.update(
                        unit=unit,
                        weighted=v,
                        average=norm("old"),
                        R=[a / b if b else None for a, b in zip(v, unit)],
                    )
                reports[f"{group}.{s}.{region}"] = q
    return reports


def risk(log, direction=None):
    """No pooling away a single bad view. Empty strata remain unobserved."""
    samples = {k: [] for k in RISKS}
    for view in log.get("views", []):
        for key in ("all", "wall", "floor", "person"):
            if key not in view:
                continue
            row = view[key]
            if row["mg"]:
                samples["bg_leak"].append(row["alarm"] / row["mg"])
            for b in ("0", "0.5", "0.8", "0.95"):
                if row[b]["n"] and row["mixed"]:
                    samples["mixed_bias"].append(row[b]["oracle"])
        if "grid" in view:
            first, other = view["grid"].values()
            for group in ("plane", "other"):
                for g in (first[group], other[group]):
                    if g["n"]:
                        samples["grid_reverse"].append(g["reverse"] / g["n"])
                    if g["dense"]:
                        samples["grid_ratio"].append(g["sparse"] / g["dense"])
                a, b = first[group]["sparse"], other[group]["sparse"]
                if a + b:
                    samples["grid_shift"].append(abs(a - b) / (a + b))
    if direction:
        val = [c["dot"] < 0 for c in direction.values() if c["cos"] is not None]
        if val:
            samples["negative_D"].append(mean(val))
    return {k: max(v) if v else None for k, v in samples.items()}


def check_limits(rows, limits, required=RISKS):
    for k in required:
        values = [r["risk"][k] for r in rows if r["risk"][k] is not None]
        require(
            values and all(math.isfinite(v) and 0 <= v <= limits[k] for v in values), "missing/excess " + k
        )


def weights(p, k):
    return dict(
        rgb=1.0,
        input=p["input"],
        ed=p["ed"],
        ch=p["ch"] * L.ramp(k, 2000, 3000),
        source=p["source"] * L.ramp(k, 0, 500),
        surface=p["surface"] * L.ramp(k, 0, 500),
        ray=p["ray"],
        edge=p["edge"] * L.ramp(k, 500, 1000),
    )


def gradients(net, k=3000, edge=False):
    params = {n: t for n, t in net.named_parameters() if t.requires_grad}
    p = net.options
    vectors, direct = {}, {}
    for key, term in dict(net.terms, **net.opacity_paths).items():
        vectors[key], direct[key] = vector(term, params, net.head)
    for k0, allowed in dict(
        edge={"sh0", "sh1"},
        surface={"depth", "offset", "opacity"},
        ray={"depth", "offset"},
        radial={"depth"},
        input={"depth"},
        direction={"offset"},
        guard={"opacity"},
    ).items():
        require(all(v == 0 for n, v in direct[k0].items() if n not in allowed), "gradient leak " + k0)
    dirs = {}
    if net.opacity_paths:
        dirs = {g: compare(v, vectors["used"][g]) for g, v in vectors["full"].items()}
    norms = {t: {g: float(u.norm()) for g, u in v.items()} for t, v in vectors.items()}
    w = weights(p, k)
    total = {g: sum(vectors[t][g] * a for t, a in w.items()) for g in vectors["rgb"]}
    conflict = {}
    for g, v in total.items():
        den = sum(norms[t][g] * a for t, a in w.items())
        conflict[g] = dict(
            ratio=float(v.norm()) / den if den else None,
            total={t: compare(v, vectors[t][g]) for t in w},
            pairs={
                a + "/" + b: compare(vectors[a][g], vectors[b][g])
                for i, a in enumerate(w)
                for b in list(w)[i + 1 :]
            },
        )
    raw = {t: float(v.detach()) for t, v in net.terms.items()}
    stats = dict(
        log=net.log,
        terms=raw,
        weights={s: {t: v * raw[t] for t, v in weights(p, s).items()} for s in STEPS},
        groups=norms,
        direct=direct,
        conflict=conflict,
        D=dirs,
        risk=risk(net.log, dirs),
        edge=edge_report(net, edge),
        order=digest([(n, list(v.shape)) for n, v in params.items()]),
    )
    return stats, vectors


def budget(rows, policy, kind="A"):
    """Zero windows count. Restrict B to common reachable support only."""
    natural = kind == "A"
    require(all(r["kind"] == kind and r["model"] == "A5" for r in rows), "mixed tables")
    if natural:
        require(len(rows) == 32 and len({r["window"] for r in rows}) == 32, "32 unique windows")
    by = {s: [r for r in rows if r["log"]["source"] == s] for s in RECIPE}
    if natural:
        require(all(by.values()), "missing source")

    def norm(records, t, g):
        return sum(RECIPE[s] * mean(r["groups"][t][g] for r in v) for s, v in records.items() if v)

    summary = {}
    floor = policy["min_norm"]
    for t in TERMS if natural else (kind,):
        ref = "rgb" if t in ("input", "edge") else "input"
        parent = {"guard": "surface", "direction": "source"}.get(t)
        candidates = {}
        for g in GROUPS:
            subset = (
                by
                if natural
                else {
                    s: [r for r in v if min(r["groups"][t][g], r["groups"][ref][g]) > floor]
                    for s, v in by.items()
                }
            )
            a, b = norm(subset, t, g), norm(subset, ref, g)
            if min(a, b) > floor:
                base = 1 if ref == "rgb" else policy["options"]["input"]
                parent_weight = policy["options"][parent] if parent else 1
                candidates[g] = policy["budget"][t][g] * b * base / (a * parent_weight)
        require(candidates, "no common gradient support " + t)
        summary[t] = dict(groups=candidates, trial=median(candidates.values()))
    return summary


def active(rows, doc):
    for s in RECIPE:
        v = [r for r in rows if r["log"]["source"] == s]
        required = ["rgb", "edge"]
        if s != "dl3dv":
            required += ["input", "ed", "pg", "gp", "ray", "radial"]
        if s in ("hypersim", "ue"):
            required += ["surface"]
        for t in required:
            for g in GROUPS:
                require(
                    v and mean(r["groups"][t][g] > doc["min_norm"] for r in v) >= doc["min_active"],
                    f"inactive {s} {t} {g}",
                )


def intervention(net, name, amount, axis=0, eligible=None):
    """Map an intervention on unfolded cells back to the original decoder order."""
    src = net.head.detach().float()
    raw = src.unflatten(-1, (16, 23))
    delta = torch.zeros_like(raw)
    valid = net.anchor_ok if net.log["source"] != "dl3dv" else None

    def pack(v):
        h = int(math.sqrt(v.shape[-1]))
        return v.view(10, h // 4, 4, h // 4, 4).transpose(2, 3).reshape(raw.shape[:-1])

    ok = pack(valid) if valid is not None else torch.ones_like(raw[..., 0], dtype=torch.bool)
    if name == "logit":
        ok = pack(eligible)
        delta[..., 22][ok] = amount / 0.28209479177387814
        x = raw[..., 22]
        change = ((x - 2) * 0.28209479177387814 + amount).sigmoid() - (
            (x - 2) * 0.28209479177387814
        ).sigmoid()
    elif name in ("sh0", "sh1"):
        rows = ROWS[name]
        delta[..., rows] = (
            amount * torch.where(torch.arange(16, device=src.device) % 2 == 0, 1.0, -1.0)[:, None]
        )
        change = delta[..., rows[0]]
    else:
        idx = {"distance": 0, "offset": 1 + axis, "scale": 15 + axis, "opacity": 22}[name]
        x = raw[..., idx]
        if name == "scale":
            delta[..., idx][ok] = amount - x[ok]
            change = (x + delta[..., idx] - 6.9).clamp_max(-1.2).exp() - (x - 6.9).clamp_max(-1.2).exp()
        else:
            y = {
                "distance": lambda: x.sigmoid() * 500,
                "offset": x.tanh,
                "opacity": lambda: ((x - 2) * 0.28209479177387814).sigmoid(),
            }[name]()
            target = y + (amount * pack(net.anchor_tol) if name == "distance" else amount)
            low, high = {"distance": (0, 500), "offset": (-1, 1), "opacity": (0, 1)}[name]
            ok = ok & (target > low) & (target < high)
            delta[..., idx][ok] = L.shifts(x[ok], target[ok], name)
            change = target - y
    desc = dict(
        layer="raw_pre_activation",
        name=name,
        axis=axis,
        requested=amount,
        eligible=int(ok.sum()),
        skipped=int((~ok).sum()),
        actual=float(change[ok].mean()) if ok.any() else None,
        indices=fingerprint(ok),
        delta=fingerprint(delta),
        rows=digest(ROWS),
    )

    def hook(head):
        require(torch.equal(src, head), "decoder RNG or reference drift")
        return head + delta.flatten(-2)

    return desc, hook


class Means:
    """Across windows only the *parameter* coordinates have a common meaning."""

    def __init__(self, windows):
        self.count = {s: sum(w["source"] == s for w in windows) for s in RECIPE}
        require(all(self.count.values()), "missing source")
        self.acc = {}
        self.domain = {}

    def add(self, source, vectors):
        for t in ("rgb", *TERMS):
            for g in GROUPS:
                u = vectors[t][g]
                key = t + "." + g
                if key not in self.acc:
                    self.acc[key] = torch.zeros_like(u)
                self.acc[key].add_(u, alpha=RECIPE[source] / self.count[source])
                if (source == "dl3dv" and t == "rgb") or (
                    source == "hypersim" and t in ("ed", "ray", "surface", "source", "ch")
                ):
                    if key not in self.domain:
                        self.domain[key] = torch.zeros_like(u)
                    self.domain[key].add_(u, alpha=1 / self.count[source])

    def report(self):
        return dict(
            norm_mean={k: float(u.norm()) for k, u in self.acc.items()},
            dl_hs={
                t + "." + g: compare(self.domain["rgb." + g], self.domain[t + "." + g])
                for t in ("ed", "ray", "surface", "source", "ch")
                for g in GROUPS
            },
        )


def describe(rows):
    import numpy as np

    table = {}
    for s in RECIPE:
        subset = [r for r in rows if r["log"]["source"] == s]
        require(subset, "missing source")
        out = {}
        for t in ("rgb", "rgb_c", "rgb_n", *TERMS, "pg", "gp", "guard", "radial", "direction"):
            for g in subset[0]["groups"][t]:
                x = np.array([r["groups"][t][g] for r in subset])
                out[t + "." + g] = dict(
                    n=len(x),
                    active=int((x > 0).sum()),
                    p50=float(np.median(x)),
                    p95=float(np.percentile(x, 95)),
                    mean=float(x.mean()),
                )
        table[s] = out
    for name in ("global", "applicable"):
        out = table[name] = {}
        for key in table["ue"]:
            term = key.partition(".")[0]
            supported = set(RECIPE)
            if name == "applicable":
                if term in ("surface", "guard"):
                    supported = {"hypersim", "ue"}
                elif term not in ("rgb", "rgb_c", "rgb_n", "edge"):
                    supported.discard("dl3dv")
            den = sum(p for s, p in RECIPE.items() if s in supported)
            out[key] = dict(
                weight=den,
                mean=sum(p * table[s][key]["mean"] for s, p in RECIPE.items() if s in supported) / den,
            )
    return table
