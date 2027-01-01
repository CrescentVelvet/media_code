"""A8 §4. Fixed denominators and first-order derivatives shared by CPU and GPU."""

import math

import torch
import torch.nn.functional as F


def ramp(k, a, b):
    return min(1.0, max(0.0, (k - a) / (b - a)))


def smooth(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), beta=0.001, reduction="none")


def mean(x, mask):
    return x.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def weights(a, *, return_prefix=False):
    t = (1 - a).cumprod(-1)
    result = a * torch.cat([torch.ones_like(t[..., :1]), t[..., :-1]], -1) * (t > 1e-4)
    return (result, t) if return_prefix else result


def protect(A, m, A0, m0, da, dm):
    A0, m0 = (torch.as_tensor(x, device=A.device, dtype=A.dtype).detach() for x in (A0, m0))
    h = torch.maximum(A0 - da, A0.clamp_max(0.99))
    return torch.maximum((h - A).relu(), (m0 - dm - m).relu())


def surface(S, A, m, S0, A0, m0, q25, da, dm, gamma):
    q = (0.95 * S0.detach()).clamp_min(q25)
    return (q - S).relu(), gamma * protect(A, m, A0, m0, da, dm)


def veto(allowed, full, noise):
    return (allowed * full > 0) & (allowed.abs() > noise) & (full.abs() > noise)


def kernel(r):
    u = (2 * r.abs() - 1).clamp(0, 1)
    return (1 - u).square() * (1 + 2 * u)


def plane_distance(x, y, n, ray, valid, d, gt):
    # No division on ineligible supports. The sign of n dot ray is essential.
    den = (n * ray).sum(-1)
    corrected = gt + ((x - y) * n).sum(-1) / den.masked_fill(~valid, 1)
    return torch.where(valid, corrected, d)


def grid_ratio(valid, hits_gt, ed, ch):
    return ch * valid / (hits_gt * ed) if ed > 0 and hits_gt else None


def leak_alarm(a0, a, m0, m, b0, b, tol):
    return (a > a0 + tol) & (m <= m0 + tol) & (b > b0 + tol)


def depth_loss(ed, gt, valid, hit):
    return mean(torch.where(hit, smooth((ed - gt) / 500).clamp_max(0.9995), 0.9995), valid)


def grid_indices(h, w, device, side=24, shift=0):
    def axis(k):
        return (torch.linspace(0, k - 1, min(k, side), device=device).round().long() + shift).remainder(k)

    yy, xx = torch.meshgrid(axis(h), axis(w), indexing="ij")
    return yy * w + xx


def grid_graph(valid, plane, side=24, labels=None, shift=0):
    """Build both directions in the *uncompacted* grid. No bridging GT holes."""
    h, w = valid.shape
    idx = grid_indices(h, w, valid.device, side, shift)
    ids = idx.flatten()
    x, y = ids % w, ids // w
    step = math.ceil(max(h, w) / max(min(side, h, w) - 1, 1))
    ok = valid.flatten()[ids]
    graph = torch.diag(ok)
    if labels is None:
        # Without a certified connected layer the only legal edge is self.
        return graph
    i, j = torch.where((x[:, None] - x).abs().le(step) & (y[:, None] - y).abs().le(step))
    t = torch.linspace(0, 1, step + 1, device=ids.device)

    def line(z):
        return torch.lerp(z[i, None].float(), z[j, None].float(), t).round().long()

    path = line(y) * w + line(x)
    lab = labels.flatten()[path]
    safe = (valid & ~plane).flatten()[path].all(1) & (lab == lab[:, :1]).all(1) & (lab[:, 0] > 0)
    graph[i, j] |= safe
    return graph & graph.T


def chamfer(ed, gt, v, valid, hit, graph):
    n = valid.sum()
    if int(n) < 8:
        return None
    h = (valid & hit).flatten()
    p, q = (z.flatten()[:, None] * v.reshape(-1, 3) for z in (ed, gt))
    # Avoid cdist's matrix identity near coincident points and nondeterministic ties.
    costs = (p[:, None] - q).norm(dim=-1).masked_fill(~(graph & h[:, None]), float("inf"))

    def direction(axis):
        d = costs.min(axis).values
        return (smooth((d / 500).clamp_max(0.20)) * valid.flatten()).sum() / n

    return direction(1), direction(0)


def position(x, target, R, o, intr, zref, margin=0.0, zmin=0.01):
    cam = (x - o) @ R
    z = cam[..., 2]
    error = (cam[..., :2] * intr[:2] + (intr[2:] - target) * z[..., None]) / zref[..., None]
    return F.huber_loss(
        (error.norm(dim=-1) - margin).relu(), torch.zeros_like(z), reduction="none"
    ) + F.huber_loss((1 - z / zmin).relu(), torch.zeros_like(z), reduction="none")


def reliability(weight, mask, scale, continuous):
    # Pool the entire native footprint for discrete occlusion and invalid pixels.
    w = weight.detach()
    if continuous:
        w = F.avg_pool2d(w, scale, scale)
    else:
        w = -F.max_pool2d(-w, scale, scale)
    ok = F.max_pool2d((~mask).float(), 3 * scale, scale) == 0
    return -F.max_pool2d(-w, 3, 1), ok


def edge(rgb, gt, mask, weight, continuous, noise, gb, gf, unit=False, clear_mask=None, regions=None):
    """One view [3,H,W], mask and weight [H,W]. Caller replays detached geometry."""
    x, y = rgb, gt.detach()
    k = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    filt = torch.stack((k, k.T))[:, None]

    def sobel(a):
        return F.conv2d(a[:, None], filt)

    vals, info = [], {}
    for s in (1, 2, 4):
        if s != 1:
            x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
        v, ok = reliability(weight[None], mask[None], s, continuous)
        v, ok = v[0], ok[0]
        if not ok.any():
            continue
        dy = sobel(y)
        score = dy.norm(dim=1).mean(0)
        core = ok & (score > noise) & (score >= torch.quantile(score[ok], 0.8))
        ring = ok & ~core & (F.max_pool2d(core.float()[None], 5, 1, 2)[0] > 0)
        err = (sobel(x) - dy).abs().mean((0, 1))
        # A6 assigns unit weight to unknown correspondences too. Only code 0
        # proves that all pixels in the center cell have multiple witnesses.
        clear = (
            torch.zeros_like(ok)
            if clear_mask is None
            else (F.max_pool2d((~clear_mask)[None].float(), s, s)[0, 1:-1, 1:-1] == 0)
        )
        old = reliability(weight[None], mask[None], s, True)[0][0]
        parts = []
        bands = [("core", core, 1), ("ring", ring, gb), ("all", ok, gf)]
        for label, region in (regions or {}).items():
            inside = F.max_pool2d(region[None].float(), s, s)[0, 1:-1, 1:-1] > 0
            bands.append(("thin_" + label, core & inside, None))
        for label, u, factor in bands:
            part = mean(err * (1 if unit else v), u)
            if factor is not None:
                parts.append(part * factor)
            info[s, label] = dict(
                n=u.sum(),
                clear=(u & clear).sum(),
                suppressed=(u & clear & (v <= 0.2)).sum(),
                mass=(u * v).sum(),
                raw=mean(err, u),
                old=mean(err * old, u),
                term=part,
            )
        vals.append(sum(parts))
    return (sum(vals) / len(vals) if vals else rgb.sum() * 0), info


def shifts(x, target, kind):
    # x is the *raw* decoder row, before bias and activation.
    if not torch.isfinite(target).all():
        raise ValueError("nonfinite intervention")
    if kind == "scale":
        if not ((target > 0) & (target < target.new_tensor(-1.2).exp())).all():
            raise ValueError("scale outside invertible range")
        y = target.log() + 6.9
    elif kind == "offset":
        y = torch.atanh(target)
    elif kind == "distance":
        y = torch.logit(target / 500.0)
    elif kind == "opacity":
        y = torch.logit(target) / 0.28209479177387814 + 2
    else:
        raise ValueError(kind)
    if not torch.isfinite(y).all():
        raise ValueError("intervention unreachable")
    return (y - x).detach()
