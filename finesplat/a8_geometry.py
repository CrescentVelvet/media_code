"""GT-only A8 geometry. All lengths are normalized ray distances, not camera Z."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from a8_loss import mean, position


def xyzray(uv, k, R):
    xy = (uv - k[2:]) / k[:2]
    return F.normalize(torch.cat((xy, torch.ones_like(xy[..., :1])), -1) @ R.T, dim=-1)


def project(x, R, o, k):
    local = (x - o) @ R
    z = local[..., 2]
    return local[..., :2] * k[:2] / z.clamp_min(1e-8)[..., None] + k[2:], z


def coordinates(h, w, d, stride=1):
    y, x = torch.meshgrid(
        torch.arange(0, h, stride, device=d.device),
        torch.arange(0, w, stride, device=d.device),
        indexing="ij",
    )
    return torch.stack((x, y), -1).to(d) + stride * 0.5


def fit(points, valid, tau):
    """Chunked 5x5 orthogonal fit. Reject a mixed neighborhood before pairing."""
    h, w = valid.shape
    P = F.pad(points.permute(2, 0, 1), (2, 2, 2, 2)).unfold(1, 5, 1).unfold(2, 5, 1)
    V = F.pad(valid, (2, 2, 2, 2)).unfold(0, 5, 1).unfold(1, 5, 1)
    results = []
    for i in range(0, h, 32):
        p = P[:, i : i + 32].movedim(0, -1).reshape(-1, 25, 3)
        v = V[i : i + 32].reshape(-1, 25)
        diff = (p - p[:, 12:13]) * v[..., None]
        mid = diff.sum(1) / v.sum(1).clamp_min(1)[:, None]
        a = (diff - mid[:, None]) * v[..., None]
        try:
            val, vec = torch.linalg.eigh(a.transpose(1, 2) @ a)
        except torch.linalg.LinAlgError:
            # Repeated tangential eigenvalues can defeat FP32 Jacobi on a valid plane.
            # Recenter from samples, do not regularize eigenvalues or waive any test.
            if p.dtype != torch.float32 or not torch.isfinite(p).all():
                raise
            diff = (p.double() - p[:, 12:13].double()) * v[..., None]
            mid = diff.sum(1) / v.sum(1).clamp_min(1)[:, None]
            a = (diff - mid[:, None]) * v[..., None]
            val, vec = torch.linalg.eigh(a.transpose(1, 2) @ a)
        if not (torch.isfinite(val).all() and torch.isfinite(vec).all()):
            raise ValueError("nonfinite plane fit")
        n = vec[:, :, 0]
        errors = (a * n[:, None]).sum(-1).abs()
        ok = (v.sum(1) >= 9) & (val[:, 1] > val[:, 2].clamp_min(1e-12) * 1e-4)
        ok &= (val[:, 0] < 0.1 * val[:, 1]) & (errors.max(1).values <= tau[i : i + 32].flatten())
        results.append((n.to(p), (p[:, 12] + mid).to(p), ok))
    return tuple(torch.cat(t).reshape(h, w, *t[0].shape[1:]) for t in zip(*results))


def dilate(b, r):
    return F.max_pool2d(b[None].float(), 2 * r + 1, 1, r)[0].bool()


def view(depth, valid, k, c2w, ta, tr, exclusion, opaque, eps=0.15, margin=2):
    if not torch.isfinite(k).all() or not (k[:2] > 0).all() or not torch.isfinite(c2w).all():
        raise ValueError("invalid calibration")
    R, o = c2w[:3, :3], c2w[:3, 3]
    valid = valid.bool() & torch.isfinite(depth) & (depth > 0) & (depth < 475)
    d = depth.masked_fill(~valid, 0)
    uv = coordinates(*d.shape, d)
    v = xyzray(uv, k, R)
    tau = (d * tr).clamp_min(ta).clamp_min(1e-8)
    x = o + v * d[..., None]
    n, y, stable = fit(x, valid, tau)
    # A reliable sloped plane is not a discontinuity. Require an alternative
    # smooth-depth witness for non-planar patches, never bridge missing data.
    spread = (F.max_pool2d(d[None], 3, 1, 1) + F.max_pool2d(-d[None], 3, 1, 1))[0]
    bad = ~valid | exclusion | (~stable & (spread > tau))
    reliable = ~dilate(bad, margin)
    reliable[:margin, :] = False
    reliable[-margin:, :] = False
    reliable[:, :margin] = False
    reliable[:, -margin:] = False
    plane = stable & reliable & ((n * v).sum(-1).abs() >= eps) & (intersection(n, y, o, v) > 0)
    return SimpleNamespace(
        d=d,
        v=v,
        x=x,
        k=k,
        R=R,
        o=o,
        valid=valid,
        excluded=exclusion,
        n=n,
        y=y,
        tau=tau,
        eps=eps,
        ok=reliable,
        plane=plane,
        opaque=opaque.bool(),
        uv=uv,
    )


def sample(t, uv):
    # Bilinear support must be valid at all four corners, including half-pixels.
    h, w = t.d.shape
    x, y = (uv - 0.5).floor().long().unbind(-1)
    ok = (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1) & torch.isfinite(uv).all(-1)
    a, b = (uv - 0.5 - torch.stack([x, y], -1)).unbind(-1)
    x = x.clamp(0, w - 2)
    y = y.clamp(0, h - 2)
    d = 0
    for i, j, weight in [(0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)]:
        ok &= t.ok[y + j, x + i]
        d = d + t.d[y + j, x + i] * weight
    return d, ok


def compare(t, x):
    uv, z = project(x, t.R, t.o, t.k)
    D, ok = sample(t, uv)
    h, w = t.d.shape
    idx = uv[..., 1].long().clamp(0, h - 1) * w + uv[..., 0].long().clamp(0, w - 1)
    delta = (x - t.o).norm(dim=-1) - D
    tol = t.tau.flatten()[idx]
    ok &= z > 0.01
    return uv, z, idx, ok & (delta.abs() <= tol), ok & (delta > tol), D


def witness(src, uv, x, t):
    q, z, idx, ok, occ, D = compare(t, x)
    back = t.o + xyzray(q, t.k, t.R) * D[..., None]
    r, _, _, agree, _, _ = compare(src, back)
    return q, z, idx, ok & agree & ((r - uv).norm(dim=-1) <= 1), occ


@torch.no_grad()
def verify_views(views, c):
    for j, t in enumerate(views):
        seen = torch.zeros_like(t.valid)
        for i, s in enumerate(views[:c]):
            if i != j:
                seen |= witness(t, t.uv, t.x, s)[3]
        t.mg = t.ok & seen
        t.ms = t.mg & t.opaque
        # Exact connected components on the certified binary support.
        from scipy.ndimage import label

        t.labels = torch.from_numpy(label(t.mg.cpu().numpy())[0]).to(t.d.device)


def intersection(n, y, o, v):
    den = (n * v).sum(-1)
    return ((y - o) * n).sum(-1) / den.masked_fill(den.abs() < 1e-8, 1)


@torch.no_grad()
def anchors(views, ref, c):
    """Freeze continuous source GT, not reference predictions of distance."""
    result = []
    for i, t in enumerate(views[:c]):
        centers = coordinates(*t.d.shape, t.d, 2).reshape(-1, 2)
        uv, z = project(ref[i], t.R, t.o, t.k)
        if not ((uv - centers).abs() <= 1.002).all() or not (z > 0).all():
            raise ValueError("decoder subcell order or camera mismatch")
        index = (slice(1, None, 2), slice(1, None, 2))
        n = t.n[index].reshape(-1, 3)
        y = t.y[index].reshape(-1, 3)
        valid = t.valid[index].flatten()
        plane = t.plane[index].flatten().clone()
        d, good = sample(t, uv)
        v = xyzray(uv, t.k, t.R)
        good &= valid
        meet = intersection(n, y, t.o, v)
        plane &= good & ((n * v).sum(-1).abs() > t.eps) & (meet > 0)
        d = torch.where(plane, meet, d)
        grid = t.d[index].flatten()
        d = torch.where(good, d, grid)
        x = t.o + v * d[:, None]
        corners = []
        for delta in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            u = centers + v.new_tensor(delta)
            ray = xyzray(u, t.k, t.R)
            depth = intersection(n, y, t.o, ray)
            gt, ok = sample(t, u)
            plane &= ok & (depth > 0) & ((depth - gt).abs() <= t.tau[index].flatten())
            plane &= (ray * n).sum(-1).abs() > t.eps
            corners.append((u, t.o + ray * depth[:, None]))
        result.append(
            SimpleNamespace(
                uv=uv,
                x=x,
                v=v,
                d=d,
                good=good,
                valid=valid,
                n=n,
                y=y,
                plane=plane,
                corners=corners,
                centers=centers,
            )
        )
    return result


@torch.no_grad()
def pair(s, t, a):
    q, z, idx, ok, occ = witness(s, a.uv, a.x, t)
    ok &= a.good & t.mg.flatten()[idx]
    return q, z, idx, ok, occ & a.good


def source_terms(views, aa, distance, rays, margin, gamma, audit=None):
    c = len(aa)
    inp, groups = [], [[], []]
    count = 0
    for i, (s, a) in enumerate(zip(views, aa)):
        dynamic = a.plane.clone()
        paired = torch.zeros_like(dynamic)
        details = []
        with torch.no_grad():
            for j, t in enumerate(views):
                if i == j:
                    continue
                q, z, idx, ok, _ = pair(s, t, a)
                paired |= ok
                for uv, x in a.corners:
                    _, _, k, match, _ = witness(s, uv, x, t)
                    labels = t.labels.flatten()
                    dynamic &= ~ok | (match & (labels[k] == labels[idx]))
            bar = torch.where(dynamic[:, None], rays[i].detach(), a.v)
            D = torch.where(dynamic, intersection(a.n, a.y, s.o, bar), a.d)
            if ((D <= 0) | ~torch.isfinite(D) | ((a.n * bar).sum(-1).abs() <= s.eps))[dynamic].any():
                raise ValueError("dynamic source intersection invalid")
        d = distance[i]
        if a.valid.any():
            inp.append(mean((d - D).abs() / 500, a.valid))
        local = [[], []]
        for j, t in enumerate(views):
            if i == j:
                continue
            with torch.no_grad():
                q, z, idx, ok, _ = pair(s, t, a)
                if not ok.any():
                    continue
                if audit is not None:
                    pred = s.o + d[ok, None] * rays[i, ok]
                    uv, zp = project(pred, t.R, t.o, t.k)
                    positive = zp > 0.01
                    drift = (uv - q[ok]).norm(dim=-1)[positive]
                    outside = ((uv < 0) | (uv >= uv.new_tensor([t.d.shape[1], t.d.shape[0]]))).any(-1)
                    details.append(
                        dict(
                            target=j,
                            n=int(ok.sum()),
                            behind=int((~positive).sum()),
                            outside=int((positive & outside).sum()),
                            baseline=float((s.o - t.o).norm()),
                            pixel_mae=float(drift.mean()) if drift.numel() else None,
                            pixel_p95=float(drift.quantile(0.95)) if drift.numel() else None,
                        )
                    )
                target = s.o + D[:, None] * bar
                td, zt = project(target[ok], t.R, t.o, t.k)
                if not (zt > 0.01).all() or not compare(t, target[ok])[3].all():
                    raise ValueError("source left fixed target layer")
                count += int(ok.sum())
            args = (t.R, t.o, t.k, z[ok])
            radial = position(s.o + d[ok, None] * bar[ok], td, *args)
            angular = position(s.o + a.d[ok, None] * rays[i, ok], q[ok], *args, margin)
            local[int(j >= c)].append(torch.stack([radial.mean(), angular.mean()]))
        if audit is not None:
            s.paired = paired.reshape(s.d.shape[0] // 2, -1).repeat_interleave(2, 0).repeat_interleave(2, 1)
            grid = s.d[1::2, 1::2].flatten()
            audit.append(
                dict(
                    valid=int(a.valid.sum()),
                    grid=int((a.valid & ~a.good).sum()),
                    fixed=int((a.good & ~dynamic).sum()),
                    dynamic=int(dynamic.sum()),
                    paired=int(paired.sum()),
                    local_only=int((a.good & ~paired).sum()),
                    pairs=details,
                    old_grid_mae=float(mean((d.detach() - grid).abs(), a.valid)),
                    anchor_mae=float(mean((d.detach() - D).abs(), a.valid)),
                    intersection_shift=float(mean((D - a.d).abs(), dynamic)),
                    offset=float(mean((a.uv - a.centers).norm(dim=-1), a.good)),
                )
            )
        for g, bucket in zip(groups, local):
            if bucket:
                g.append(torch.stack(bucket).mean(0))
    zero = distance.sum() * 0
    terms = [(torch.stack(g).mean(0), w) for g, w in zip(groups, (0.6, 0.4)) if g]
    rv = sum(v * w for v, w in terms) / sum(w for _, w in terms) if terms else torch.stack([zero, zero])
    return (torch.stack(inp).mean() if inp else zero), rv[0] + gamma * rv[1], rv, count
