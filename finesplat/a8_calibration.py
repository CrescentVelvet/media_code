"""A8 fixed-window calibration. Reports are evidence, not launch permits."""

import copy
import math
from statistics import mean, median

import torch

import a8_loss as L
from a7_state import fingerprint, tensors_finite
from a8_data import RECIPE, digest, require, hand

ROWS = dict(
    depth=[0],
    offset=[1, 2],
    sh0=[3, 7, 11],
    sh1=[4, 5, 6, 8, 9, 10, 12, 13, 14],
    scale=[15, 16, 17],
    rotation=[18, 19, 20, 21],
    opacity=[22],
)
DIRECT = dict(
    edge={"sh0", "sh1"},
    surface={"depth", "offset", "opacity"},
    ray={"depth", "offset"},
    radial={"depth"},
    input={"depth"},
    direction={"offset"},
    guard={"opacity"},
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
    for tol in (
        doc["endpoint_atol"],
        doc["sh_novel_gap"],
        *(doc["shadow_limits"][k] for k in ("B", "gap", "A", "m", "S", "raw_error", "leak")),
        *(doc["state_atol"][k] for k in ("model", "ema", "exp_avg", "exp_avg_sq")),
    ):
        require(
            type(tol) in (float, int) and math.isfinite(tol) and tol >= 0, "missing verification tolerance"
        )
    require(0 < doc["edge_min"] <= 1 and 0 <= doc["edge_suppressed_max"] < 1, "edge limits")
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
        and math.isfinite(p["leak_tol"])
        and p["leak_tol"] >= 0
        and p["margin"] < 1,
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
    return groups(params, cpu), {k: float(u.norm()) for k, u in direct.items()}, grad[-1]


def decoder_activity(net, active):
    """Direct raw-output response, after all views, vetoes and branch cancellation.
    Each input pixel inherits the measured response of its 2x2 decoder cell.
    """
    bits = net._a6_region_bits[0, :10]
    ext = net.extra[:10]
    inactive = ~(active["surface"] | active["ray"] | active["source"])
    masks = dict(none=inactive & ~active["edge"], edge_only=inactive & active["edge"], **active)
    regions = dict(
        all=torch.ones_like(bits, dtype=torch.bool),
        wall=(ext & 1) != 0,
        floor=(ext & 2) != 0,
        hand=hand(bits, ext),
        frame=(ext & 16) != 0,
        gap=(ext & 32) != 0,
        reflection=(ext & 64) != 0,
        excluded=((bits & 128) != 0) | ((ext & (4 | 8 | 64)) != 0),
    )
    return {
        key: dict(
            area=int(region.sum()), **{name: int((region & mask).sum()) for name, mask in masks.items()}
        )
        for key, region in regions.items()
    }


def compare(a, b):
    na, nb = map(lambda x: float(x.norm()), (a, b))
    dot = float(a @ b)
    return dict(dot=dot, cos=dot / (na * nb) if na * nb else None)


def edge_report(net, gradients):
    reports = {}
    for group, idx in (("C", range(10)), ("N", range(10, 15))):
        for s in (1, 2, 4):
            for region in ("core", "ring", "all", "thin_hand", "thin_frame", "thin_gap", "thin_reflect"):
                rows = [net.edge_info[j][s, region] for j in idx if (s, region) in net.edge_info[j]]
                if not rows:
                    if region.startswith("thin_"):
                        reports[f"{group}.{s}.{region}"] = dict(
                            n=0, clear=0, suppressed=0, mass=0.0, r=None, mean=None
                        )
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
            if row["mixed"]:
                samples["mixed_bias"].append(row["mixed_error"]["maximum"])
        if "grid" in view:
            first, other = view["grid"].values()
            for group in ("plane", "other"):
                for g in (first[group], other[group]):
                    if g["n"]:
                        samples["grid_reverse"].append(g["reverse"] / g["n"])
                    if g["dense"]:
                        samples["grid_ratio"].append(g["sparse"] / g["dense"])
                    elif g["sparse"]:
                        raise ValueError("unbounded sparse/dense gradient ratio")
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


def gradients(net, k=3000, edge=False, excitation=None):
    from a8_model import unfold

    params = {n: t for n, t in net.named_parameters() if t.requires_grad}
    p = net.options
    vectors, direct = {}, {}
    response = {}
    active = {}
    for key, term in dict(net.terms, **net.opacity_paths).items():
        vectors[key], direct[key], raw_grad = vector(term, params, net.head)
        if excitation is not None and key == excitation[0]:
            # Use the same backward as the direct row and group norms.
            _, axis, delta = excitation
            require(raw_grad is not None and raw_grad.shape == delta.shape, "missing excitation derivative")
            derivative = raw_grad.float()
            response = dict(
                response=float((derivative * delta).sum()),
                excitation=dict(
                    term=key,
                    row=axis,
                    delta_norm=float(delta.norm(dtype=torch.float64)),
                    grad_norm=float(derivative.masked_fill(delta == 0, 0).norm()),
                ),
            )
            del derivative
        if key in ("surface", "ray", "source", "edge"):
            h, w = net.extra.shape[-2:]
            cells = unfold(raw_grad if raw_grad is not None else torch.zeros_like(net.head), h, w)
            mask = cells.ne(0).any(-1).reshape(10, h // 2, w // 2)
            active[key] = mask.repeat_interleave(2, 1).repeat_interleave(2, 2)
        del raw_grad
    net.log["decoder_activity"] = decoder_activity(net, active)
    bits = net._a6_region_bits[0]
    net.log["thin"] = {
        g: {
            name: int(hand(bits[idx], net.extra[idx]).sum())
            if name == "hand"
            else int(((a[idx] & flag) != 0).sum())
            for name, a, flag in (
                ("hand", bits, 4),
                ("frame", net.extra, 16),
                ("gap", net.extra, 32),
                ("reflect", net.extra, 64),
            )
        }
        for g, idx in (("C", slice(0, 10)), ("N", slice(10, 15)))
    }
    for k0, allowed in DIRECT.items():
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
        order=digest([(n, list(v.shape), str(v.dtype)) for n, v in params.items()]),
    )
    require(excitation is None or response, "missing excitation loss")
    stats.update(response)
    return stats, vectors


def shadow_gate(row, doc, history):
    limits = doc["shadow_limits"]
    base = row["log"]
    trials = row["shadow"]
    require(set(trials) == {"joint", "surface", "without"}, "missing shadow branch")
    for name, r in trials.items():
        require(
            r["history"] == history
            and r["lr"] > 0
            and math.isfinite(r["lr"])
            and math.isfinite(r["delta"])
            and (name != "joint" or r["delta"] > 0),
            "no actual displacement",
        )
        expected = set() if base["source"] == "dl3dv" else set(GROUPS) | {"row_" + k for k in ROWS}
        require(
            set(r.get("B", {})) == expected
            and "B" in r
            and all(math.isfinite(b) and b <= limits["B"] for b in r["B"].values()),
            "adverse B",
        )
        require(
            r.get("probe") is (not history)
            and r.get("step") == row.get("shadow_step")
            and (r["step"] > 0) == history
            and r["lr"] == row["shadow_lr"],
            "shadow step/lr mismatch",
        )
        moved = r["log"]
        require(all(base[k] == moved[k] for k in ("source", "bg_rgb", "selection")), "shadow window")
        for ref in [base, trials["without"]["log"]] if name == "joint" else [base]:
            for a, b in zip(ref.get("views", []), moved.get("views", []), strict=True):
                require(
                    b["surface"] + b["protection"] - a["surface"] - a["protection"] <= limits["gap"],
                    "surface gap worsened",
                )
                for region in ("all", "wall", "floor", "person"):
                    if region not in a:
                        continue
                    u, v = a[region], b[region]
                    require(u["mg"] == v["mg"], "shadow mask drift")
                    for key in ("S", "A", "m", "raw_error", "leak"):
                        sign = -1 if key in ("S", "A", "m") else 1
                        require(sign * (v[key] - u[key]) <= limits[key], "shadow regression " + key)


def edge_gate(rows, doc):
    for group in ("C", "N"):
        for scale in (1, 2, 4):
            for label in ("hand", "frame", "gap", "reflect"):
                k = f"{group}.{scale}.thin_{label}"
                require(all(k in r["edge"] for r in rows), "missing thin evidence " + k)
                require(sum(r["edge"][k]["n"] for r in rows) > 0, "no thin support " + k)
                for r in rows:
                    v = r["edge"][k]
                    require(
                        0 <= v["suppressed"] <= v["clear"] <= v["n"]
                        and v["n"] <= r["log"]["thin"][group][label],
                        "thin denominator " + k,
                    )
    for src in RECIPE:
        cases = [r["edge"] for r in rows if r["log"]["source"] == src]
        for group in ("C", "N"):
            for scale in (1, 2, 4):
                prefix = f"{group}.{scale}."
                key = prefix + "core"
                require(any(key in r and r[key]["n"] for r in cases), "missing core " + src + " " + key)
                for label, r in [
                    (k, v)
                    for case in cases
                    for k, v in case.items()
                    if (k == key or k.startswith(prefix + "thin_")) and v["n"]
                ]:
                    require(
                        all(x > 0 for x in r["unit"])
                        and all(
                            v is not None
                            and math.isfinite(v)
                            and v >= doc["edge_min"]
                            and math.isclose(v, w / u, rel_tol=1e-6)
                            for v, w, u in zip(r["R"], r["weighted"], r["unit"], strict=True)
                        )
                        and len(r["R"]) == 2,
                        "no SH response " + label,
                    )
                    if r["clear"]:
                        require(
                            r["suppressed"] / r["clear"] <= doc["edge_suppressed_max"],
                            "suppressed core " + key,
                        )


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


def require_chamfer(probes, floor):
    for s in set(RECIPE) - {"dl3dv"}:
        require(
            any(
                r["k"] == 3000
                and r["source"] == s
                and all(
                    math.isfinite(r["weighted"][k][g]) and r["weighted"][k][g] > floor
                    for k in ("pg", "gp")
                    for g in GROUPS
                )
                for r in probes
            ),
            "missing weighted bidirectional 3K Chamfer " + s,
        )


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


def scale_boundary(device):
    c = torch.tensor(-1.2, dtype=torch.float32, device=device)
    x = torch.stack([torch.nextafter(c, c - 1), c, torch.nextafter(c, c + 1)]).requires_grad_()
    with torch.enable_grad():
        y = x.clamp_max(-1.2).exp()
        jac = torch.autograd.grad(y.sum(), x)[0]
    require(torch.equal(jac, torch.where(x <= c, y, 0.0)), "clamp subgradient")
    return dict(raw=x.detach().tolist(), scale=y.detach().tolist(), nonzero=(jac > 0).tolist())


def clamp_report(before, after):
    def sides(a):
        return [int((a < -1.2).sum()), int((a == -1.2).sum()), int((a > -1.2).sum())]

    u, v = before - 6.9, after - 6.9
    with torch.enable_grad():
        end = v.detach().requires_grad_()
        jac = torch.autograd.grad(end.clamp_max(-1.2).exp().sum(), end)[0]
    return dict(
        before=sides(u),
        after=sides(v),
        nonzero=int((jac != 0).sum()),
        returned=int(((u > -1.2) & (v < -1.2)).sum()),
        saturated=int((v > -1.2).sum()),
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
        observed = ((x + delta[..., 22] - 2) * 0.28209479177387814).sigmoid() - (
            (x - 2) * 0.28209479177387814
        ).sigmoid()
    elif name in ("sh0", "sh1"):
        ok = torch.ones_like(ok)
        rows = ROWS[name]
        delta[..., rows] = (
            amount * torch.where(torch.arange(16, device=src.device) % 2 == 0, 1.0, -1.0)[:, None]
        )
        change = delta[..., rows[0]]
        observed = (raw[..., rows[0]] + change) - raw[..., rows[0]]
    else:
        idx = {"distance": 0, "offset": 1 + axis, "scale": 15 + axis, "opacity": 22}[name]
        x = raw[..., idx]
        if name == "scale":
            delta[..., idx][ok] = amount - x[ok]
            change = (x + delta[..., idx] - 6.9).clamp_max(-1.2).exp() - (x - 6.9).clamp_max(-1.2).exp()
            observed = change
            change = (x.new_tensor(amount) - 6.9).clamp_max(-1.2).exp() - (x - 6.9).clamp_max(-1.2).exp()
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
            y1 = x + delta[..., idx]
            observed = {
                "distance": lambda: y1.sigmoid() * 500,
                "offset": y1.tanh,
                "opacity": lambda: ((y1 - 2) * 0.28209479177387814).sigmoid(),
            }[name]() - y
    if name in ("sh0", "sh1"):
        units = observed * torch.where(torch.arange(16, device=src.device) % 2 == 0, 1.0, -1.0)
    elif name == "distance":
        units = observed / pack(net.anchor_tol).clamp_min(1e-12)
    elif name == "scale":
        units = x + delta[..., idx]
    elif name == "logit":
        units = delta[..., 22] * 0.28209479177387814
    else:
        units = observed
    desc = dict(
        tau_min=float(pack(net.anchor_tol)[ok].min()) if name == "distance" and ok.any() else None,
        target_mean=float(change[ok].mean()) if ok.any() else None,
        absolute=float(observed[ok].abs().mean()) if ok.any() else None,
        units=[float(u) for u in torch.aminmax(units[ok])] if ok.any() else None,
        clamp=clamp_report(x[ok], (x + delta[..., idx])[ok]) if name == "scale" else None,
        layer="raw_pre_activation",
        name=name,
        axis=axis,
        requested=amount,
        eligible=int(ok.sum()),
        skipped=int((~ok).sum()),
        actual=float(observed[ok].mean()) if ok.any() else None,
        endpoint_error=float((observed - change)[ok].abs().max()) if ok.any() else None,
        indices=fingerprint(ok),
        delta=fingerprint(delta),
        rows=digest(ROWS),
    )

    if name in ("distance", "offset", "opacity", "scale") and desc["eligible"]:
        positions = torch.where(ok.flatten())[0]
        # Spread the witnesses across source views instead of logging the first patch only.
        take = torch.linspace(0, len(positions) - 1, min(8, len(positions)), device=x.device).long()
        selected = positions[take]
        moves = delta[..., idx].flatten()[positions]
        sample = moves[take]
        moves[take] = 0
        desc["sample"] = dict(
            index=selected.tolist(),
            before=x.flatten()[selected].tolist(),
            delta=sample.tolist(),
            unit=pack(net.anchor_tol).flatten()[selected].tolist()
            if name == "distance"
            else [1.0] * len(take),
            other_squared=float(moves.double().square().sum()),
        )

    def hook(head):
        require(torch.equal(src, head), "decoder RNG or reference drift")
        return head + delta.flatten(-2)

    hook.delta = delta.flatten(-2)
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
            domain_norm={k: float(u.norm()) for k, u in self.domain.items()},
            dl_hs={
                t + "." + g: compare(self.domain["rgb." + g], self.domain[t + "." + g])
                for t in ("ed", "ray", "surface", "source", "ch")
                for g in GROUPS
            },
        )


def verify_means(vectors, natural):
    norms = vectors.get("norm_mean", {})
    domain = vectors.get("domain_norm", {})
    pairs = vectors.get("dl_hs", {})
    comparisons = {t + "." + g for t in ("ed", "ray", "surface", "source", "ch") for g in GROUPS}
    require(
        set(norms) == {t + "." + g for t in ("rgb", *TERMS) for g in GROUPS}
        and set(pairs) == comparisons
        and set(domain) == comparisons | {"rgb." + g for g in GROUPS},
        "vector evidence",
    )
    by = {s: [r for r in natural if r["log"]["source"] == s] for s in RECIPE}
    for k, value in norms.items():
        term, group = k.split(".")
        # A norm of a vector mean cannot exceed the mean of the per-window norms.
        upper = {s: mean(r["groups"][term][group] for r in rows) for s, rows in by.items()}
        require(
            math.isfinite(value) and 0 <= value <= sum(RECIPE[s] * v for s, v in upper.items()) * (1 + 1e-5),
            "inconsistent mean gradient norm",
        )
        if k in domain:
            src = "dl3dv" if term == "rgb" else "hypersim"
            require(math.isfinite(domain[k]) and 0 <= domain[k] <= upper[src] * (1 + 1e-5), "domain norm")
    for k, pair in pairs.items():
        den = domain["rgb." + k.split(".")[1]] * domain[k]
        dot, cos = pair["dot"], pair["cos"]
        require(
            math.isfinite(dot)
            and abs(dot) <= den * (1 + 1e-5)
            and (
                cos is not None and abs(cos) <= 1.00001 and math.isclose(cos, dot / den, abs_tol=1e-6)
                if den
                else cos is None and dot == 0
            ),
            "invalid domain dot or cosine",
        )


def region_support(rows):
    """Keep actual GT eligibility separate from the pre-render crop audit."""
    out = {}
    for row in rows:
        log = row["log"]
        src = log["source"]
        for g, sl in (("C", slice(10)), ("N", slice(10, 15))):
            for label, key in (
                ("frame", "thin_frame"),
                ("gap", "finger_gap"),
                ("hand", "hand"),
                ("reflect", "reflection"),
            ):
                total = log["thin"][g][label]
                bucket = out.setdefault(f"{src}.{g}.{label}", dict(windows=0, pixels=0, mg=0, ms=0))
                bucket["pixels"] += total
                bucket["windows"] += int(total > 0)
                if src == "dl3dv":
                    continue
                region = [v["reach"].get(key, {}) for v in log["views"][sl]]
                require(
                    all(
                        0 <= r.get("ms", -1) <= r.get("mg", -1) <= r.get("area", -1) <= 768**2 for r in region
                    )
                    and sum(r["area"] for r in region) == total,
                    "thin GT support mismatch",
                )
                for field in ("mg", "ms"):
                    bucket[field] += sum(r[field] for r in region)
    for b in out.values():
        for field in ("mg", "ms"):
            b[field + "_fraction"] = b[field] / b["pixels"] if b["pixels"] else None
    return out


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
    table["thin_support"] = region_support(rows)
    return table
