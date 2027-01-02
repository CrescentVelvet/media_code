"""Small independent dense oracle for A8. Never allocate a full-resolution pixel x Gaussian array."""

import torch
from types import SimpleNamespace
import torch.nn.functional as F

import a8_geometry as G
import a8_stream as S
from a8_data import require


def compare_chain(meta, h, w, ids, pixels, tol):
    # Native identities come from gsplat's index kernel, not the replay.
    order = pixels.argsort(stable=True)
    ids, pixels = ids[order].long(), pixels[order].long()
    require(len(ids) > 0, "empty native trace")
    pos = meta["means2d"].reshape(-1, 2)[ids]
    dx, dy = (pos - torch.stack([pixels % w, pixels // w], -1) - 0.5).unbind(-1)
    a, b, c = meta["conics"].reshape(-1, 3)[ids].unbind(-1)
    opacity = meta["opacities"].flatten()[ids]
    alpha = (opacity * (-(a * dx * dx + 2 * b * dx * dy + c * dy * dy) / 2).exp()).clamp_max(0.999)
    counts = pixels.bincount(minlength=h * w)
    lane = torch.arange(len(ids), device=ids.device) - (counts.cumsum(0) - counts)[pixels]
    dense = alpha.new_zeros(h * w, int(counts.max()))
    dense[pixels, lane] = alpha
    prefix = F.pad((1 - dense).cumprod(1)[:, :-1], (1, 0), value=1)[pixels, lane]
    for cap in (2048, 32768):
        tiles = list(S.tiles(meta, h, w, cap))
        require(tiles, "empty replay")
        p, i, u, v = [torch.cat([getattr(t, k) for t in tiles]) for k in ("pixel", "id", "a", "weight")]
        perm = p.argsort(stable=True)
        require(
            torch.equal(p[perm], pixels) and torch.equal(i[perm], ids), "Gaussian identity/order mismatch"
        )
        for actual, ref in [(u, alpha), (v / u, prefix), (v, prefix * alpha)]:
            torch.testing.assert_close(actual[perm], ref, rtol=0, atol=tol)
    return len(ids)


def oracle(device, opts, grad_tol, native=True):
    """Three foreground points, one unanchored background, two target images.
    The analytic plane through z=3 has known membership and Jacobian.
    """
    import a8_model as M

    h = w = 16
    k = torch.tensor([60.0, 60.0, 8.0, 8.0], device=device)
    R = torch.eye(3, device=device)
    pose = torch.eye(4, device=device)
    v = G.xyzray(G.coordinates(h, w, k), k, R)
    d = 3 / v[..., 2]
    ok = torch.ones_like(d, dtype=torch.bool)
    t = G.view(d, ok, k, pose, 0.01, 0.005, ~ok, ok)
    G.verify_views([t, t], 2)
    x = k.new_tensor([[0, 0, 3.0], [0, 0, 3.011], [0, 0, 3.03], [0, 0, 4.0]]).requires_grad_()
    z = k.new_tensor([0.3, -0.4, 0.15, -0.2]).requires_grad_()
    anchor = x.detach().clone()
    anchor[:3, 2] = 3
    a = SimpleNamespace(x=anchor, uv=G.project(anchor, R, t.o, k)[0], good=ok[0, :4].clone())
    a.good[-1] = False
    assignment = S.layer(t, [t], [a], anchor[None])
    if native:
        from gsplat.cuda._wrapper import rasterize_to_indices_in_range

        f = SimpleNamespace(
            xyz=x[None],
            rotation=k.new_tensor([1.0, 0, 0, 0]).expand(1, 4, 4).contiguous(),
            scale=torch.full_like(x[None], -6.9),
            opacity=(z / 0.28209479177387814).view(1, 4, 1, 1),
        )
        ed, A, metas = M.base.A4.rasterize_depth_or_z(
            f, pose[None], k[None], h, w, 0.01, 1e6, 0, mode="ray", return_meta=True
        )
        meta = {key: v.detach() if torch.is_tensor(v) else v for key, v in metas[0].items()}
        ids, pixels, _ = rasterize_to_indices_in_range(
            0,
            1,
            torch.ones_like(A),
            meta["means2d"],
            meta["conics"],
            meta["opacities"],
            w,
            h,
            meta["tile_size"],
            meta["isect_offsets"],
            meta["flatten_ids"],
        )
    else:
        meta = dict(
            means2d=k[2:].repeat(4, 1),
            conics=k.new_tensor([3.0, 0.0, 3.0]).repeat(4, 1),
            opacities=z.detach().sigmoid(),
            radii=torch.ones(4, 2),
            flatten_ids=torch.arange(4),
            isect_offsets=torch.tensor([0]),
        )
    delta = meta["means2d"].reshape(-1, 2) - t.uv[:, :, None, :]
    u, vv = delta.unbind(-1)
    a0, b0, c0 = meta["conics"].reshape(-1, 3).unbind(-1)
    raw = z.sigmoid() * (-(a0 * u * u + 2 * b0 * u * vv + c0 * vv * vv) / 2).exp()
    alpha = raw.masked_fill(raw < 1 / 255, 0)
    if not native:
        pixels, ids = torch.where(alpha.reshape(-1, 4) > 0)
    count = compare_chain(meta, h, w, ids, pixels, opts["atol"])
    # Full dense graph, independent of S.tiles, S.sensitive and S.vjp.
    wgt = alpha * F.pad((1 - alpha).cumprod(-1)[..., :-1], (1, 0), value=1)
    expected = alpha.new_tensor([1.0, 1.0, 1.0, 0.0])
    mass = (wgt * expected).sum(-1)
    total = wgt.sum(-1)
    r = (x[:, 2] - 3).abs() / t.tau[..., None]
    u = (2 * r - 1).clamp(0, 1)
    score = (1 - u).square() * (1 + 2 * u) * expected
    s = (wgt * score).sum(-1)
    depth = d[..., None] + (x[:, 2] - 3) / t.v[..., 2, None]
    ed_gt = (wgt.detach() * expected * depth).sum(-1) / mass.detach().clamp_min(1e-8)
    ray = (wgt.detach() * expected * F.huber_loss((r - 1).relu(), torch.zeros_like(r), reduction="none")).sum(
        -1
    )
    ray = ray / total.detach().clamp_min(opts["floor"])

    def grad(y, x):
        return torch.autograd.grad(y.sum(), x, retain_graph=True)[0]

    m, bad = S.reduce_view(t, assignment, x.detach(), meta, opts)
    if native:
        S.check_replay(m, ed[0], A[0], opts)
    for name, value in dict(S=s, A=total, m=mass, ED=ed_gt, ray=ray, plane=mass).items():
        torch.testing.assert_close(m[name], value.detach(), atol=opts["atol"], rtol=0)
    for tile in S.tiles(meta, h, w, opts["tile_entries"]):
        c = S.contributions(t, assignment, tile, x)
        require(torch.equal(c.G, tile.id < 3) and torch.equal(c.G, c.K), "G/K identity")
    # Independent reference with positive hinges, including the protection branch.
    ref = {name: torch.ones_like(d) for name in ("A", "m", "S")}
    q = torch.ones_like(d)
    denom = t.ms.sum()
    cover = (1 - s).relu() * t.ms / denom
    protect = (
        opts["gamma_a"]
        * torch.maximum(
            (torch.maximum(1 - q * opts["da"], q * 0.99) - total).relu(), (1 - opts["dm"] - mass).relu()
        )
        * t.ms
        / denom
    )
    full = grad(cover + protect, z)
    eligible = (r < 1) & expected.bool()
    cov = grad(cover, alpha) * eligible
    da, dm = [grad(protect, key)[..., None] for key in (total, mass)]
    slope = grad(s, alpha)
    Dm = grad(mass, alpha)
    partial = cov + eligible * (slope >= 0) * (da * grad(total, alpha) + dm * (Dm >= 0) * Dm)
    allow = grad(alpha * partial.detach(), z)
    require(bool(full.abs().sum() > 0 and allow.abs().sum() > 0), "vacuous parity")
    paths = dict(
        full=full,
        allow=allow,
        surface=grad(cover, x),
        ray=grad(ray * t.mg / t.mg.sum(), x),
        ed=grad(ed_gt * (mass.detach() > 0.05), x),
    )
    keep = (allow * full > 0) & (allow.abs() > opts["noise"]) & (full.abs() > opts["noise"])
    for cap in (2048, 32768):
        coeff = {
            n: torch.zeros_like(x if n in ("ed", "surface", "ray") else z)
            for n in (*paths, "guard", "eligible")
        }
        scales = dict(surface=1.0, ray=t.mg / t.mg.sum(), ed=(mass.detach() > 0.05).float())
        with torch.no_grad():
            S.vjp(
                t,
                assignment,
                x.detach(),
                z.detach(),
                meta,
                bad,
                m,
                ref,
                dict(opts, tile_entries=cap),
                q,
                scales,
                coeff,
            )
        for key, value in paths.items():
            torch.testing.assert_close(coeff[key], value, atol=grad_tol, rtol=0)
        kept = S.L.veto(coeff["allow"], coeff["full"], opts["noise"])
        torch.testing.assert_close(coeff["allow"] * kept, allow * keep, atol=grad_tol, rtol=0)
        require(
            all(not coeff[key][-1].any() for key in ("surface", "ray", "ed", "allow")),
            "background derivative",
        )
    return dict(
        **conflict_oracle(device, opts, grad_tol, native),
        contributions=count,
        backend="gsplat" if native else "CPU",
        caps=[2048, 32768],
        norms={k: float(v.norm()) for k, v in paths.items()},
        used=float((allow * keep).norm()),
    )


def conflict_oracle(device, opts, grad_tol, native):
    """Two distinct cameras. The front point helps one view and obscures the other."""
    from a8_model import base

    h = w = 16
    x = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, 3.012]], device=device)
    z = x.new_tensor([0.3, -0.4]).requires_grad_()
    k = x.new_tensor([60.0, 60.0, 8.0, 8.0])
    R = torch.eye(3, device=device)
    uv = G.coordinates(h, w, k)
    v = G.xyzray(uv, k, R)
    records = []
    for offset, depth, weight in [(0.0, 2.9865, 0.6), (0.013, 3.0154, 0.4)]:
        pose = torch.eye(4, device=device)
        pose[0, 3] = offset
        gt = depth / v[..., 2]
        ok = torch.ones_like(gt, dtype=torch.bool)
        t = G.view(gt, ok, k, pose, 0.01, 0.005, ~ok, ok)
        # Each analytic plane has an independent GT witness at its own depth.
        G.verify_views([t, t], 2)
        anchor = x.clone()
        anchor[:, 2] = depth
        a = SimpleNamespace(x=anchor, uv=G.project(anchor, R, t.o, k)[0], good=ok[0, :2])
        ass = S.layer(t, [t], [a], anchor[None])
        rel = x - pose[:3, 3]
        center = k[:2] * rel[:, :2] / rel[:, 2:] + k[2:]
        # Analytic pinhole projection of isotropic Gaussians (classic, eps2d=0.3).
        var = ((k[0] * torch.exp(k.new_tensor(-6.9))) / rel[:, 2]).square()
        conics = torch.stack(
            [1 / (0.3 + var * (1 + (offset / rel[:, 2]).square())), var * 0, 1 / (0.3 + var)], 1
        )
        if native:
            from gsplat.cuda._wrapper import rasterize_to_indices_in_range

            f = SimpleNamespace(
                xyz=x[None],
                rotation=k.new_tensor([1.0, 0, 0, 0]).expand(1, 2, 4).contiguous(),
                scale=torch.full_like(x[None], -6.9),
                opacity=(z.detach() / 0.28209479177387814).view(1, 2, 1, 1),
            )
            ed, A, metas = base.A4.rasterize_depth_or_z(
                f, pose[None], k[None], h, w, 0.01, 1e6, 0, mode="ray", return_meta=True
            )
            meta = metas[0]
            ids, pixels, _ = rasterize_to_indices_in_range(
                0,
                1,
                torch.ones_like(A),
                meta["means2d"],
                meta["conics"],
                meta["opacities"],
                w,
                h,
                meta["tile_size"],
                meta["isect_offsets"],
                meta["flatten_ids"],
            )
            for name, expected in [("means2d", center), ("conics", conics), ("opacities", z.sigmoid())]:
                torch.testing.assert_close(
                    meta[name].reshape_as(expected), expected, rtol=0, atol=opts["atol"]
                )
        else:
            meta = dict(
                means2d=center,
                conics=conics,
                opacities=z.detach().sigmoid(),
                radii=torch.ones(2, 2, device=device),
                flatten_ids=torch.arange(2, device=device),
                isect_offsets=torch.zeros(1, device=device, dtype=torch.long),
            )
        dxy = uv[:, :, None] - center
        alpha = z.sigmoid() * torch.exp(-0.5 * (dxy.square() * conics[:, ::2]).sum(-1))
        alpha = alpha.masked_fill(alpha < 1 / 255, 0)
        pix, idx = torch.where(alpha.reshape(-1, 2) > 0)
        if native:
            order = pixels.argsort(stable=True)
            require(torch.equal(pixels[order], pix) and torch.equal(ids[order], idx), "analytic order")
        compare_chain(meta, h, w, idx, pix, opts["atol"])
        r = (x[:, 2] - depth).abs() / t.tau[..., None]
        u = (2 * r - 1).clamp(0, 1)
        score = (1 - u).square() * (1 + 2 * u)
        s = alpha[..., 0] * score[..., 0] + (1 - alpha[..., 0]) * alpha[..., 1] * score[..., 1]
        loss = ((1 - s) * t.ms).sum() * weight / t.ms.sum()
        full, partial = torch.autograd.grad(loss, (z, alpha), retain_graph=True)
        allow = torch.autograd.grad(alpha, z, partial * (r < 1))[0]
        records.append((t, ass, meta, weight, full, allow))
    full = sum(r[4] for r in records)
    allow = sum(r[5] for r in records)
    keep = (allow * full > 0) & (allow.abs() > opts["noise"]) & (full.abs() > opts["noise"])
    conflict = (full * allow < 0) & (allow.abs() > opts["noise"]) & (full.abs() > opts["noise"])
    require(
        conflict.any() and keep.any() and records[0][4][0] * records[1][4][0] < 0, "vacuous cross-view probe"
    )
    blocks = 0
    for cap in (16, 2048, 32768):
        for order in (records, records[::-1]):
            coeff = {
                n: torch.zeros_like(x if n in ("surface", "ray") else z)
                for n in ("surface", "ray", "allow", "full", "guard", "eligible")
            }
            for t, ass, meta, weight, _, _ in order:
                local = dict(opts, tile_entries=cap)
                n = sum(1 for _ in S.tiles(meta, h, w, cap))
                require(n > 1 if cap == 16 else n == 1, "did not exercise chunk boundary")
                blocks = max(n, blocks)
                m, bad = S.reduce_view(t, ass, x, meta, local)
                ref = dict(S=torch.ones_like(t.d), A=torch.zeros_like(t.d), m=torch.zeros_like(t.d))
                with torch.no_grad():
                    S.vjp(
                        t,
                        ass,
                        x,
                        z.detach(),
                        meta,
                        bad,
                        m,
                        ref,
                        local,
                        ref["S"],
                        dict(surface=weight, ray=t.d * 0),
                        coeff,
                    )
            actual, used = S.finalize(coeff, opts["noise"])
            require(torch.equal(actual, keep), "cross-view veto mismatch")
            for a, b in [(coeff["full"], full), (coeff["allow"], allow), (used, allow * keep)]:
                torch.testing.assert_close(a, b, atol=grad_tol, rtol=0)
    return dict(blocks=blocks, conflicts=int(conflict.sum()), kept=int(keep.sum()), cameras=2, split_cap=16)


CUTS = [
    (15, -4.5, False, 64, 2048),
    (341, -1.2, True, 128, 3500),
    (1, -4.5, True, 64, 2048),
    (2, -1.2, True, 64, 2048),
    (4, -2.0, True, 64, 2048),
]


@torch.no_grad()
def cutoff_case(opts, seed, scale, rotate, h, n):
    """Use the installed native index and pixel kernels as independent witnesses."""
    from gsplat.cuda._wrapper import rasterize_to_indices_in_range, rasterize_to_pixels

    import a8_model as M

    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(1, n, 3, device="cuda", generator=generator)
    x[..., 2] = x[..., 2].abs() + 1.3
    k = x.new_tensor([60.0 * h / 64] * 2 + [h / 2] * 2)
    q = x.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(1, n, 4).contiguous()
    pose = torch.eye(4, device="cuda")[None]
    z = torch.rand(1, n, 1, 1, device="cuda", generator=generator) * 4 - 2
    if rotate:
        q = torch.nn.functional.normalize(torch.randn(q.shape, device=q.device, generator=generator), dim=-1)
    f = SimpleNamespace(xyz=x, rotation=q, scale=torch.full_like(x, -4.5), opacity=z / 0.28209479177)
    f.scale[..., 0] = scale
    ed, A, metas = M.base.A4.rasterize_depth_or_z(
        f, pose, k[None], h, h, 0.01, 1e6, 0, mode="ray", return_meta=True
    )
    meta = metas[0]
    opts = dict(opts, atol=min(opts["atol"], 2e-6), tile_entries=32768)
    rays = G.xyzray(G.coordinates(h, h, k), k, pose[0, :3, :3])
    d = 3.0 / rays[..., 2]
    ok = torch.ones_like(d, dtype=torch.bool)
    t = G.view(d, ok, k, pose[0], 0.01, 0.005, ~ok, ok)
    G.verify_views([t, t], 2)
    a = SimpleNamespace(x=x[0], uv=meta["means2d"][0], good=x[0, :, 2] > 0)
    ass = S.layer(t, [t], [a], x)
    S.certify_extent(t, ass, meta, opts)
    m, _ = S.reduce_view(t, ass, x[0], meta, opts)
    args = (h, h, meta["tile_size"], meta["isect_offsets"], meta["flatten_ids"])
    xy, c, opacity = (meta[key] for key in ("means2d", "conics", "opacities"))
    ids, pix, _ = rasterize_to_indices_in_range(
        0, (n + 255) // 256, torch.ones_like(A), xy, c, opacity, *args
    )
    order = pix.argsort(stable=True)
    pix, ids = pix[order].long(), ids[order].long()
    require(len(ids) > 0, "empty CUDA stress trace")
    checks = []
    for cap in (32768, 262144):
        blocks = list(S.tiles(meta, h, h, cap))
        p, i, w = (torch.cat([getattr(b, key) for b in blocks]) for key in ("pixel", "id", "weight"))
        ix = p.argsort(stable=True)
        require(torch.equal(p[ix], pix) and torch.equal(i[ix], ids), "identity/order")
        for g in [int(ids[0]), int(ids[len(ids) // 2])] + ([2832, 390] if h == 128 else []):
            signal = torch.zeros_like(xy[:, :, :1])
            signal[:, g] = 1
            native, _ = rasterize_to_pixels(xy, c, signal, opacity, *args)
            picked = torch.zeros_like(native).flatten()
            picked[p[i == g]] = w[i == g]
            torch.testing.assert_close(picked, native.flatten(), rtol=0, atol=opts["atol"])
            if (h, g) in ((128, 2832), (128, 390)):
                pixel = {2832: 16370, 390: 16329}[g]
                require(picked[pixel] == native.flatten()[pixel], "boundary contribution changed")
                checks.append(float(picked[pixel]))
    S.check_replay(m, ed[0], A[0], opts)
    require(torch.equal(m["trans_alpha"], A[0]), "native transmittance drift")
    return (
        dict(
            case=[seed, scale, rotate, h, n],
            count=len(ids),
            boundary=checks,
            alpha=float((m["A"] - A[0]).abs().max()),
            trans=float((m["trans_alpha"] - A[0]).abs().max()),
            ed=float((m["raw"] - ed[0]).abs().max()),
        ),
        m,
        ed,
        A,
    )


def verify_cutoffs(rows, opts):
    require([r["case"] for r in rows] == [list(case) for case in CUTS], "missing cutoff stress cases")
    for row in rows:
        require(
            row["count"] > 0
            and row["trans"] == 0
            and 0 <= row["alpha"] <= min(opts["atol"], 2e-6)
            and 0 <= row["ed"] < float("inf")
            and len(row["boundary"]) == (4 if row["case"][3] == 128 else 0)
            and all(0 <= v <= 1 for v in row["boundary"]),
            "invalid cutoff parity",
        )
