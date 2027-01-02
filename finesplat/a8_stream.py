"""Bounded tile replay. Compute first-order VJPs before releasing each tile.

Native gsplat supplies order and coefficients. A GT map is reduced once per view.
A second pass pulls its adjoints back to centers and shared opacity logits.
No sort, support, or student weights enter a positional derivative.
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

import a8_geometry as geo
import a8_loss as L


def tiles(meta, h, w, cap):
    size = int(meta.get("tile_size", 16))
    width = (w + size - 1) // size
    n = meta["means2d"].numel() // 2
    means = meta["means2d"].reshape(n, 2)
    conics = meta["conics"].reshape(n, 3)
    opacity = meta["opacities"].reshape(n)
    if means.is_cuda:
        import a8_native

        means, conics, opacity = (v.contiguous() for v in (means, conics, opacity))
    ids = meta["flatten_ids"].long().flatten() % n
    offs = meta["isect_offsets"].flatten().long()
    lens = torch.diff(torch.cat([offs, offs.new_tensor([len(ids)])]))
    # Bucket by length, never truncate a ray to meet the memory budget.
    for tids in torch.nonzero(lens > 0).flatten().split(256):
        if not len(tids):
            continue
        tids = tids[lens[tids].argsort()]
        for tt in tids.split(max(1, cap // (size * size * int(lens[tids].max())))):
            length = lens[tt]
            ar = torch.arange(int(length.max()), device=ids.device)
            gid = ids[(offs[tt, None] + ar).clamp_max(len(ids) - 1)]
            for idx in torch.arange(size * size, device=ids.device).split(max(1, cap // gid.numel())):
                x = tt[:, None] % width * size + idx % size
                y = tt[:, None] // width * size + idx // size
                if means.is_cuda:
                    raw, a, ww, prefix = a8_native.replay(means, conics, opacity, gid, length, x, y, w, h)
                else:
                    dx = means[gid, 0][:, None, :] - (x[..., None] + 0.5)
                    dy = means[gid, 1][:, None, :] - (y[..., None] + 0.5)
                    c = conics[gid][:, None]
                    sigma = 0.5 * (c[..., 0] * dx * dx + c[..., 2] * dy * dy) + c[..., 1] * dx * dy
                    raw = opacity[gid][:, None, :] * (-sigma).exp()
                    active = (ar < length[:, None])[:, None] & (sigma >= 0) & (raw >= 1 / 255)
                    active &= ((x < w) & (y < h))[..., None]
                    a = raw.clamp_max(0.999).masked_fill(~active, 0.0)
                    ww, prefix = L.weights(a, return_prefix=True)
                block, p, k = torch.where(ww > 0)
                if len(k):
                    loc = (block, p, k)
                    yield SimpleNamespace(
                        pixel=(y * w + x)[block, p],
                        id=gid[block, k],
                        weight=ww[loc],
                        trans_alpha=1 - prefix[loc],
                        a=a[loc],
                        raw=raw[loc],
                        shape=a.shape,
                        loc=loc,
                    )


def sensitive(tile, b):
    # d(sum w*b)/da at each included point, with suffix in the original order.
    z = b.new_zeros(tile.shape)
    z[tile.loc] = tile.weight * b
    suffix = z.flip(-1).cumsum(-1).flip(-1)[tile.loc] - tile.weight * b
    return tile.weight / tile.a * b - suffix / (1 - tile.a)


def finite_distance(x, n, y, ray, k, R, o, uv, anchor=None, extent=2.0):
    """Convex hull of the four extreme rays of the certified 5x5 patch."""
    corners = uv[:, None] + uv.new_tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * extent
    v = geo.xyzray(corners, k, R)
    den = (v * n[:, None]).sum(-1)
    safe = (den.abs() > 0.01).all(-1) & ((den > 0).all(-1) | (den < 0).all(-1))
    r = geo.intersection(n[:, None], y[:, None], o, v)
    safe &= (r > 0).all(-1)
    q = o + v * r[..., None]
    edge = q.roll(-1, 1) - q
    delta = x[:, None] - q
    sign = (torch.linalg.cross(edge, delta) * n[:, None]).sum(-1)
    inside = (sign >= 0).all(-1) | (sign <= 0).all(-1)
    along = ((edge * delta).sum(-1) / edge.square().sum(-1).clamp_min(1e-20)).clamp(0, 1)
    gap = (delta - edge * along[..., None]).norm(dim=-1).min(-1).values
    if anchor is not None:
        sign = (torch.linalg.cross(edge, anchor[:, None] - q) * n[:, None]).sum(-1)
        safe &= (sign >= 0).all(-1) | (sign <= 0).all(-1)
    return torch.where(inside, ((x - y) * n).sum(-1).abs(), gap), safe


def layer(t, views, aa, ref):
    rows = []
    for src, a, x0 in zip(views, aa, ref):
        uv, _, id0, ok0, _, _ = geo.compare(t, x0)
        q, z, idx, ok, occ = geo.pair(src, t, a)
        depth, valid = geo.sample(t, q)
        front = a.good & valid & (z > 0.01) & ((a.x - t.o).norm(dim=-1) < depth - t.tau.flatten()[idx])
        rows.append(
            (
                torch.stack([idx, id0, ok.long(), occ.long(), ok0.long(), a.good.long(), front.long()], -1),
                uv,
                a.x,
            )
        )
    return tuple(torch.cat(r) for r in zip(*rows))


def support(t, source, p):
    # Check every pixel along the segment on the original (not 24x24) image.
    w = t.d.shape[1]
    labels = t.labels.flatten()
    same = (labels[p] > 0) & (labels[p] == labels[source])
    a, b = t.uv.view(-1, 2)[source], t.uv.view(-1, 2)[p]
    steps = (a - b).abs().amax(-1).long()
    for start in range(1, int(steps.max()), 8):
        which = torch.where(same & (steps > start))[0]
        if not len(which):
            continue
        fractions = (torch.arange(start, start + 8, device=p.device)[None] / steps[which, None]).clamp_max(1)
        xy = torch.lerp(a[which, None], b[which, None], fractions[..., None]).long()
        same[which] &= (labels[xy[..., 1] * w + xy[..., 0]] == labels[p[which, None]]).all(1)
    return same


def cross_layer(t, source, p, eligible):
    """Only call a spill confirmed if a valid GT path crosses a depth break."""
    lab = t.labels.flatten()
    ids = torch.where(eligible & (lab[source] > 0) & (lab[p] > 0))[0]
    cross = torch.zeros_like(eligible)
    if not len(ids):
        return cross
    a, b = [t.uv.view(-1, 2)[u[ids]] for u in (source, p)]
    steps = (a - b).abs().amax(-1).long()
    valid = (t.valid & ~t.excluded).flatten()
    depth, tol = t.d.flatten(), t.tau.flatten()
    ok = torch.ones_like(ids, dtype=torch.bool)
    jump = ~ok
    for k in range(0, int(steps.max()), 8):
        frac = (torch.arange(k, k + 9, device=p.device)[None] / steps[:, None]).clamp_max(1)
        path = torch.lerp(a[:, None], b[:, None], frac[..., None]).long()
        pix = path[..., 1] * t.d.shape[1] + path[..., 0]
        ok &= valid[pix].all(1)
        # A hole, an exclusion, or a gap in witness coverage alone proves nothing.
        u, v = pix[:, :-1], pix[:, 1:]
        breaks = depth[u] - depth[v] > torch.maximum(tol[u], tol[v])
        # A steep, continuous surface can exceed tau every pixel. Only
        # discount a break when BOTH local GT planes predict the opposite ray.
        pairs = torch.where(breaks & t.plane.flatten()[u] & t.plane.flatten()[v])
        if len(pairs[0]):
            left, right = u[pairs], v[pairs]

            def predicts(i, j):
                normal = t.n.reshape(-1, 3)[i]
                ray = t.v.reshape(-1, 3)[j]
                pred = geo.intersection(normal, t.y.reshape(-1, 3)[i], t.o, ray)
                return (
                    ((normal * ray).sum(-1).abs() >= t.eps) & (pred > 0) & ((pred - depth[j]).abs() <= tol[j])
                )

            breaks[pairs] &= ~(predicts(left, right) & predicts(right, left))
        jump |= breaks.any(1)
    cross[ids] = ok & jump
    return cross


def in_extent(radius, extent):
    # A Python scalar is device-independent. A reshaped CPU scalar tensor is not.
    return radius <= (extent.reshape(-1) if torch.is_tensor(extent) else extent)


def contributions(t, assignment, tile, x, *, differentiate=False):
    p, i = tile.pixel, tile.id
    ids, uv0, x0 = assignment
    orig, ref, cert, occ, seen, anchor_ok, front = ids[i].unbind(-1)
    G = cert.bool() & support(t, orig, p)
    plane = t.plane.flatten()[p] & G & seen.bool() & support(t, ref, p)

    def take(z):
        return z.flatten(0, 1)[p]

    n, y, v = take(t.n), take(t.y), take(t.v)
    D, tau = take(t.d), take(t.tau)
    pt = x[i].detach().requires_grad_(differentiate)
    dist = (pt - t.o).norm(dim=-1)
    anchor = x0[i]
    # Occlusion at the projected centre is local to that foreground layer.
    # A visible centre on the far side of a step can also spill onto foreground.
    behind = ((anchor - t.o) @ t.R[:, 2]) > ((D + tau) * (v @ t.R[:, 2]))
    direct = occ.bool() & behind & support(t, orig, p)
    spill = cross_layer(t, orig, p, cert.bool() & ~G & behind) if not differentiate else torch.zeros_like(G)
    uv = take(t.uv)
    extent = take(t.extent)[:, None, None] if hasattr(t, "extent") else 2.0
    plane &= in_extent((uv0[i] - uv).abs().amax(-1), extent)
    finite, safe = finite_distance(pt, n, y, v, t.k, t.R, t.o, uv, anchor, extent)
    K = plane & safe
    if (G & ~K & (dist <= 0)).any():
        raise ValueError("nonpositive same-layer ray distance")
    residual = torch.where(K, finite, dist - D) / tau
    depth = L.plane_distance(pt, y, n, v, K, dist, D)
    oracle = L.plane_distance(anchor, y, n, v, K, (anchor - t.o).norm(dim=-1), D)
    return SimpleNamespace(
        G=G,
        K=K,
        r=residual,
        s=L.kernel(residual) * G,
        d=depth,
        oracle=oracle,
        alternate=torch.where(K, depth, D + dist - oracle),
        occ=direct | spill,
        direct=direct,
        spill=spill,
        no_anchor=~anchor_ok.bool(),
        contradiction=front.bool(),
        unknown=anchor_ok.bool() & ~(front.bool() | G | direct | spill),
        pt=pt,
        center=dist,
    )


MAPS = (
    "S",
    "m",
    "A",
    "ED",
    "raw",
    "ctr",
    "plane",
    "leak",
    "ray",
    "tail",
    "abs",
    "front",
    "back",
    "large",
    "oracle",
    "alternate",
    "mg_points",
    "gt_points",
    "direct",
    "spill",
    "unknown",
    "no_anchor",
    "contradiction",
)


@torch.no_grad()
def reduce_view(t, assignment, x, meta, opts):
    m = {k: torch.zeros_like(t.d).flatten() for k in MAPS}
    trans_alpha = torch.zeros_like(m["A"])
    crossing = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for tile in tiles(meta, *t.d.shape, opts["tile_entries"]):
        p, i, w = tile.pixel, tile.id, tile.weight
        # Last accepted prefix per pixel, excluding the native early-stop sample.
        # Each pixel's complete chain belongs to a single tile block.
        trans_alpha.scatter_reduce_(0, p, tile.trans_alpha, reduce="amax")
        c = contributions(t, assignment, tile, x)
        delta = c.center - t.d.flatten()[p]
        # Include every rendered point, even when it fails source certification.
        crossing[i[~c.G]] = True
        rad = meta["radii"].reshape(len(x), -1)[i].amax(-1)
        values = (
            c.s,
            c.G,
            1,
            c.d * c.G,
            c.center,
            c.center * c.G,
            c.K,
            c.occ,
            F.huber_loss((c.r.abs() - 1).relu(), torch.zeros_like(c.r), reduction="none") * c.G,
            (c.r.abs() >= 1) & c.G,
            delta.abs(),
            (-delta).relu(),
            delta.relu(),
            rad > opts["large_px"],
            c.oracle * c.G,
            c.alternate * c.G,
            c.G / w,
            1 / w,
            c.direct,
            c.spill,
            c.unknown,
            c.no_anchor,
            c.contradiction,
        )
        for dst, src in zip(m.values(), values):
            dst.index_add_(0, p, w * src)
    for name in ("ED", "ctr", "oracle", "alternate"):
        m[name] /= m["m"].clamp_min(1e-8)
    # Native ED divides by 1 - T. Keep sum(w) independent for training and audit.
    m["trans_alpha"] = trans_alpha
    m["numerator"] = m["raw"]
    m["raw"] = m["numerator"] / trans_alpha.clamp_min(1e-6)
    m["ray"] /= m["A"].clamp_min(opts["floor"])
    return {k: v.view_as(t.d) for k, v in m.items()}, crossing


def depth_terms(t, m, native, shift=0, *, diagnostic_ed=None):
    if (
        not torch.isfinite(native).all()
        or not torch.isfinite(m["ED"]).all()
        or ((native <= 0) & (m["A"] > 0.05)).any()
    ):
        raise ValueError("invalid rendered depth")
    hit = torch.where(t.mg, m["m"], m["A"]) > 0.05
    ed = torch.where(t.mg, m["ED"], native) if diagnostic_ed is None else diagnostic_ed
    terms = {"ed": L.depth_loss(ed, t.d, t.valid, hit)}
    ids = L.grid_indices(*t.d.shape, t.d.device, shift=shift)
    graph = L.grid_graph(t.valid, t.plane, labels=t.labels, shift=shift)
    ch = L.chamfer(
        ed.flatten()[ids],
        t.d.flatten()[ids],
        t.v.view(-1, 3)[ids],
        t.valid.flatten()[ids],
        hit.flatten()[ids],
        graph,
    )
    if ch is not None:
        terms.update(pg=ch[0], gp=ch[1])
    return terms


def vjp(t, assignment, x, z, meta, crossing, m, m0, opts, q25, scales, coeff):
    """Accumulate global, already normalized adjoints. Nothing here updates a model."""
    with torch.enable_grad():
        leaves = {k: m[k].detach().requires_grad_() for k in ("S", "A", "m")}
        s, h = L.surface(
            **leaves,
            S0=m0["S"],
            A0=m0["A"],
            m0=m0["m"],
            q25=q25,
            da=opts["da"],
            dm=opts["dm"],
            gamma=opts["gamma_a"],
        )
        loss = mean_region(s + h, t.ms, scales["surface"])
        ds, da, dm = [u.flatten() for u in torch.autograd.grad(loss, tuple(leaves.values()))]
    for tile in tiles(meta, *t.d.shape, opts["tile_entries"]):
        p, i, w = tile.pixel, tile.id, tile.weight
        with torch.enable_grad():
            c = contributions(t, assignment, tile, x, differentiate=True)
            j = c.G & (c.r.abs() < 1) & ~crossing[i]
            # Position derivatives use the actual forward weights as constants.
            tail = F.huber_loss((c.r.abs() - 1).relu(), torch.zeros_like(c.r), reduction="none")
            ray = w * c.G / m["A"].flatten()[p].clamp_min(opts["floor"]) * scales["ray"].flatten()[p]
            obj = {"surface": w * ds[p] * j * c.s, "ray": ray * tail}
            for k in ("ed", "pg", "gp"):
                if k in scales:
                    obj[k] = w * c.G / m["m"].flatten()[p].clamp_min(1e-8) * scales[k].flatten()[p] * c.d
            for key, val in obj.items():
                gx = torch.autograd.grad(val.sum(), c.pt, retain_graph=True)[0]
                coeff[key].index_add_(0, i, gx)
                if "activity" in scales and key in ("ray", "surface"):
                    scales["activity"][key][p[gx.abs().sum(-1) > 0]] = True
        with torch.no_grad():
            D = sensitive(tile, c.s)
            M = sensitive(tile, c.G.to(w))
            A = sensitive(tile, torch.ones_like(w))
            # The input z is already the degree-zero effective logit.
            jac = tile.a * (1 - z[i].sigmoid()) * (tile.raw < 0.999)
            coeff["full"].index_add_(0, i, jac * (ds[p] * D + da[p] * A + dm[p] * M))
            protect = jac * j * (D >= 0) * (da[p] * A + (M >= 0) * dm[p] * M)
            if "activity" in scales:
                scales["activity"]["opacity_local"][p[(jac * j * ds[p] * D + protect) != 0]] = True
                scales["activity"]["cross_veto"][p[crossing[i]]] = True
            coeff["allow"].index_add_(0, i, jac * j * ds[p] * D + protect)
            coeff["guard"].index_add_(0, i, protect)
            coeff["eligible"][i[j & t.ms.flatten()[p]]] = 1


def mean_region(value, mask, weight):
    return L.mean(value, mask) * weight


def linear(value, v, g):
    """Zero-forward linear surrogate with the explicitly accumulated VJP."""
    return value + ((v - v.detach()) * g.detach()).sum()


def view_scales(views, c):
    def group(attr):
        counts = [sum(bool(getattr(t, attr).any()) for t in group) for group in (views[:c], views[c:])]
        return [(1 if 0 in counts else 0.5) / max(1, n) for n in counts]

    s, r = group("ms"), group("mg")
    ed = sum(bool(t.valid.any()) for t in views[c:])
    ch = sum(int(t.valid.flatten()[L.grid_indices(*t.d.shape, t.d.device)].sum()) >= 8 for t in views[c:])
    return [
        dict(
            surface=s[int(j >= c)],
            ray=r[int(j >= c)],
            ed=1 / max(ed, 1),
            pg=1 / max(ch, 1),
            gp=1 / max(ch, 1),
        )
        for j in range(len(views))
    ]


def finalize(coeff, noise):
    keep = L.veto(coeff["allow"], coeff["full"], noise)
    return keep, coeff["allow"] * keep


def replay(views, aa, x, z, ref, render, opts, diagnose=False):
    c = len(aa)
    coeff = {k: torch.zeros_like(x) for k in ("surface", "ray", "ed", "pg", "gp")}
    coeff.update(
        allow=torch.zeros_like(z),
        full=torch.zeros_like(z),
        guard=torch.zeros_like(z),
        eligible=torch.zeros_like(z),
    )
    values = {k: x.new_zeros(()) for k in coeff}
    logs = []
    for j, (t, scales) in enumerate(zip(views, view_scales(views, c))):
        with torch.no_grad():
            assignment = layer(t, views, aa, ref)
            ed0, a0, meta0 = render(j, True)
            certify_extent(t, assignment, meta0, opts)
            m0, block = reduce_view(t, assignment, ref.flatten(0, 1), meta0, opts)
            check_replay(m0, ed0, a0, opts)
            del meta0
        native, alpha, meta = render(j, False)
        m, bad = reduce_view(t, assignment, x.detach(), meta, opts)
        check_replay(m, native, alpha, opts)
        group = "C" if j < c else "N"
        q25 = torch.zeros_like(t.d)
        stats = {}
        if diagnose:
            stats["all"] = diagnostics(t, m, m0, t.valid, opts)
            if j >= c:
                stats["grid"] = grid_report(t, m, native, opts, scales)
                stats["history"] = historical(t, m, native)
        for name, region in t.regions.items():
            mask = region & t.ms
            if opts.get("collect") is not None:
                # Preserve empty views and their exact C/N position for re-audit.
                opts["collect"][j, name] = m0["S"][mask].detach().cpu()
            if mask.any():
                q25[mask] = opts["q25"][group][name]
            if diagnose:
                stats[name] = diagnostics(t, m, m0, region, opts)
                stats[name]["S0_ms"] = float(L.mean(m0["S"], mask))
        cov, h = L.surface(
            m["S"], m["A"], m["m"], m0["S"], m0["A"], m0["m"], q25, opts["da"], opts["dm"], opts["gamma_a"]
        )
        values["surface"] += L.mean(cov + h, t.ms) * scales["surface"]
        values["guard"] += L.mean(h, t.ms) * scales["surface"]
        values["ray"] += L.mean(m["ray"], t.mg) * scales["ray"]
        adj = dict(surface=scales["surface"], ray=t.mg * scales["ray"] / t.mg.sum().clamp_min(1))
        if diagnose:
            adj["activity"] = {
                k: torch.zeros_like(t.mg).flatten() for k in ("ray", "surface", "opacity_local", "cross_veto")
            }
        m["ED"].requires_grad_()
        if j >= c:
            terms = depth_terms(t, m, native)
            for k, v in terms.items():
                val = v * scales[k]
                values[k] = values[k] + val
                adj[k] = torch.autograd.grad(val, m["ED"], retain_graph=True)[0].detach()
            if diagnose:
                shifted = depth_terms(t, m, native, opts["grid_shift"])
                stats["shifted_ch"] = (
                    sum(float(shifted[k].detach()) for k in ("pg", "gp") if k in shifted) / 2
                )
                n = int(t.valid.flatten()[L.grid_indices(*t.d.shape, x.device)].sum())
                stats["grid_ratio"] = L.grid_ratio(int(t.valid.sum()), n, opts["ed"], opts["ch"])
        with torch.no_grad():
            vjp(t, assignment, x.detach(), z.detach(), meta, block | bad, m, m0, opts, q25, adj, coeff)
            if diagnose and hasattr(t, "audit_regions"):
                activity = {k: v.view_as(t.mg) for k, v in adj["activity"].items()}
                paired = getattr(t, "paired", torch.zeros_like(t.mg))
                no_geo = ~(paired | activity["ray"] | activity["surface"] | activity["opacity_local"])
                activity.update(
                    paired_cell=paired,
                    edge=t.edge_active,
                    no_local=no_geo & ~t.edge_active,
                    edge_only=no_geo & t.edge_active,
                    valid=t.valid,
                    mg=t.mg,
                    ms=t.ms,
                )
                stats["reach"] = {
                    name: dict(
                        area=int(region.sum()), **{k: int((region & v).sum()) for k, v in activity.items()}
                    )
                    for name, region in dict(all=torch.ones_like(t.valid), **t.audit_regions).items()
                }
            stats.update(
                mg=int(t.mg.sum()),
                ms=int(t.ms.sum()),
                A=float(m["A"].mean()),
                surface_A=float(L.mean(m["A"], t.ms)),
                surface_m=float(L.mean(m["m"], t.ms)),
                surface=float(L.mean(cov, t.ms)),
                protection=float(L.mean(h, t.ms)),
            )
        logs.append(stats)
    keep, used = finalize(coeff, opts["noise"])
    out = {k: linear(values[k], x, coeff[k]) for k in ("surface", "ray", "ed", "pg", "gp")}
    out["surface"] = linear(out["surface"], z, used)
    out["guard"] = linear(values["guard"], z, coeff["guard"] * keep) / opts["gamma_a"]
    return out, logs, dict(used=used, allow=coeff["allow"], full=coeff["full"], eligible=coeff["eligible"])


@torch.no_grad()
def diagnostics(t, m, m0, region, opts):
    mask = region & t.mg
    hit = mask & (m["m"] > 0.05)
    ratio = m["plane"] / m["m"].clamp_min(1e-8)
    alarm = L.leak_alarm(m0["A"], m["A"], m0["m"], m["m"], m0["leak"], m["leak"], opts["leak_tol"])
    stats = dict(
        pixels=int(region.sum()),
        valid=int((t.valid & region).sum()),
        mg=int(mask.sum()),
        ms=int((t.ms & region).sum()),
        alarm=int((mask & alarm).sum()),
        miss=int((mask & ~hit).sum()),
    )
    stats["critical"] = int((mask & (m0["A"] >= 0.99) & (m0["A"] < 0.995)).sum())
    mixed = hit & (ratio > 0.00001) & (ratio < 0.99999)
    stats["mixed"] = int(mixed.sum())
    errors = (m["oracle"] - t.d).abs()[mixed]
    stats["mixed_error"] = dict(
        area=stats["mixed"] / max(1, int(hit.sum())),
        mean=float(errors.mean()) if errors.numel() else None,
        p95=float(errors.quantile(0.95)) if errors.numel() else None,
        maximum=float(errors.max()) if errors.numel() else None,
    )
    stats["nonpositive"] = int((hit & (m["ED"] <= 0)).sum())
    stats["raw_error"] = float(L.mean((m["raw"] - t.d).abs(), mask))
    for level in (0.9, 0.99):
        stats[f"down{level}"] = int((region & (m0["A"] >= level) & (m["A"] < level)).sum())
        stats[f"up{level}"] = int((region & (m0["A"] < level) & (m["A"] >= level)).sum())
    for name in (
        "m",
        "leak",
        "direct",
        "spill",
        "unknown",
        "no_anchor",
        "contradiction",
        "A",
        "S",
        "tail",
        "large",
        "abs",
        "front",
        "back",
        "mg_points",
        "gt_points",
    ):
        stats[name] = float(L.mean(m[name], mask))
        stats[name + "0"] = float(L.mean(m0[name], mask))
    for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.001)):
        ok = hit & (ratio >= lo) & (ratio < hi)
        stats[str(lo)] = dict(
            n=int(ok.sum()),
            bias=float(L.mean(m["oracle"] - t.d, ok)),
            reverse=int((ok & ((m["ED"] - t.d) * (m["alternate"] - t.d) < 0)).sum()),
            **{k: float(L.mean((m[k] - t.d).abs(), ok)) for k in ("ED", "ctr", "raw", "oracle", "alternate")},
        )
    return stats


def check_replay(m, ed, A, opts):
    a, e = A.detach(), ed.detach()
    tol = opts["atol"]
    t = m["trans_alpha"]
    num = m["numerator"]
    # Preserve ED tolerance at every pixel. Scale the numerator's absolute
    # allowance by its own denominator, so low-alpha errors cannot hide.
    den = a.clamp_min(1e-6)
    # Native CUDA must reproduce the serial prefix exactly. Keep the CPU
    # analytical oracle's original one-ULP bound for its separate cumprod.
    if a.is_cuda and not torch.equal(t, a):
        raise ValueError("CUDA replay changed native transmittance")
    diff = (t - a).abs()
    low = (torch.maximum(t, a) <= 0.05) & (diff <= torch.finfo(torch.float32).eps / 2)
    rounding = torch.where(low, e.abs() * diff / t.clamp_min(1e-6), 0.0)
    if not (
        torch.allclose(m["A"], a, rtol=0, atol=tol)
        and torch.allclose(t, a, rtol=0, atol=tol)
        and torch.allclose(m["raw"], num / t.clamp_min(1e-6), rtol=tol, atol=tol)
        and torch.allclose(num / den, e, rtol=tol, atol=tol)
        and ((m["raw"] - e).abs() <= tol * (1 + e.abs()) + rounding).all()
    ):
        raise ValueError("tile replay differs from native alpha or ED")


@torch.no_grad()
def certify_extent(t, assignment, meta, opts):
    # Grow a centered square only when its entire GT support passes the original
    # fit again. Fall back to the certified 5x5, never fit on student kernels.
    desired = torch.zeros_like(t.d).flatten()
    for tile in tiles(meta, *t.d.shape, opts["tile_entries"]):
        p, i = tile.pixel, tile.id
        r = (assignment[1][i] - t.uv.view(-1, 2)[p]).abs().amax(-1)
        desired.scatter_reduce_(0, p, r.masked_fill(~assignment[0][i, 4].bool(), 0), reduce="amax")
    h, w = t.d.shape
    extent = torch.full_like(desired, 2.0)
    for radius in torch.unique(desired.ceil().long()).tolist():
        if radius <= 2 or radius >= min(h, w) // 2:
            continue
        idx = torch.where((desired.ceil() == radius) & t.plane.flatten())[0]
        if not len(idx):
            continue
        xy = torch.arange(-radius, radius + 1, device=idx.device)
        offsets = (xy[:, None] * w + xy).flatten()
        for ids in idx.split(max(1, opts["tile_entries"] // len(offsets))):
            y, x = ids // w, ids % w
            interior = (x >= radius) & (y >= radius) & (x < w - radius) & (y < h - radius)
            rows = ids[interior]
            if not len(rows):
                continue
            grid = rows[:, None] + offsets
            same = t.labels.flatten()[grid] == t.labels.flatten()[rows, None]
            diff = t.x.view(-1, 3)[grid] - t.y.view(-1, 3)[rows, None, :]
            error = (diff * t.n.view(-1, 3)[rows, None, :]).sum(-1).abs()
            ok = (same & (error <= t.tau.flatten()[rows, None])).all(1)
            extent[rows[ok]] = radius
    t.extent = extent.view_as(t.d)


def grid_report(t, m, native, opts, scales):
    """Measure scalar ED gradients on the same hit map. No extra training terms."""
    out = {}
    ed = torch.where(t.mg, m["ED"], native).detach().requires_grad_()
    for shift in (0, opts["grid_shift"]):
        costs = depth_terms(t, m, native, shift, diagnostic_ed=ed)
        gs = {
            k: torch.autograd.grad(v, ed, retain_graph=True)[0].detach() * scales[k] for k, v in costs.items()
        }
        mask = torch.zeros_like(t.valid)
        mask.view(-1)[L.grid_indices(*t.d.shape, ed.device, shift=shift)] = True
        groups = {}
        for name, region in [("plane", mask & t.plane), ("other", mask & ~t.plane), ("off", ~mask)]:
            region = region & t.valid
            dense = gs["ed"][region] * opts["ed"]
            sparse = (gs.get("pg", 0) + gs.get("gp", 0))[region] * opts["ch"] / 2 if "pg" in gs else dense * 0
            norm = dense.norm() * sparse.norm()
            groups[name] = dict(
                n=int(region.sum()),
                hit=int((region & (torch.where(t.mg, m["m"], m["A"]) > 0.05)).sum()),
                dense=float(dense.norm()),
                sparse=float(sparse.norm()),
                cos=float(dense @ sparse / norm) if norm > 0 else None,
                reverse=int((dense * sparse < 0).sum()),
                pg=float(gs["pg"][region].norm()) if "pg" in gs else None,
                gp=float(gs["gp"][region].norm()) if "gp" in gs else None,
                schedule={
                    str(k): float((dense + sparse * L.ramp(k, 2000, 3000)).norm()) for k in (2000, 2500, 3000)
                },
            )
        out[str(shift)] = groups
    return out


def historical(t, m, native):
    """Unweighted side-by-side measurements. No path to the training loss."""
    ids = L.grid_indices(*t.d.shape, t.d.device)
    ok = t.valid.flatten()[ids]
    h = torch.where(t.mg, m["m"], m["A"]) > 0.05
    old = m["A"] > 0.05
    rows = {}
    z = t.d.flatten()[ids]
    v = t.v.reshape(-1, 3)[ids]
    graphs = {
        "global": ok.flatten()[:, None] & ok.flatten()[None],
        "local": L.grid_graph(t.valid, torch.zeros_like(t.valid), labels=t.labels),
        "locked": L.grid_graph(t.valid, t.plane, labels=t.labels),
    }
    for key in ("raw", "ctr", "ED"):
        ed = (native if key == "raw" else torch.where(t.mg, m[key], native)).detach().requires_grad_()
        hit = old if key == "raw" else h
        mask = hit.flatten()[ids]
        predicted = ed.flatten()[ids]
        for variant, graph in graphs.items():
            values = L.chamfer(predicted, z, v, ok, mask, graph)
            if values is None:
                continue
            row = dict(visible=int((mask & ok).sum()), n=int(ok.sum()))
            for name, val in zip(("pg", "gp"), values):
                g = torch.autograd.grad(val, predicted, retain_graph=True)[0].detach()
                row[name] = dict(
                    norm=float(g.norm()),
                    loss=float(val.detach()),
                    wrong=int((g * (predicted.detach() - z) < 0).sum()),
                )
            rows[key + "/" + variant] = row
        if key == "ED" and ok.sum() >= 8:
            pts = t.o + predicted[..., None] * v

            def at(x):
                return x.reshape(-1, x.shape[-1])[ids].reshape(-1, x.shape[-1])

            r, safe = finite_distance(
                pts.reshape(-1, 3),
                at(t.n),
                at(t.y),
                v.reshape(-1, 3),
                t.k,
                t.R,
                t.o,
                at(t.uv),
                extent=at(t.extent[..., None])[:, None],
            )
            chosen = ok & mask & t.plane.flatten()[ids] & safe.reshape_as(ok)
            cost = (pts.reshape(-1, 1, 3) - (z[..., None] * v).reshape(1, -1, 3)).norm(dim=-1)
            regular = cost.masked_fill(~graphs["locked"], float("inf")).min(1).values.reshape_as(ok)
            dist = torch.where(chosen, r.view_as(ok), regular)
            continuous = L.mean(torch.where(mask, L.smooth((dist / 500).clamp_max(0.2)), 0.1995), ok)
            rows["patch"] = dict(
                n=int(ok.sum()),
                plane=int(chosen.sum()),
                loss=float(continuous.detach()),
                gp=rows["ED/locked"]["gp"],
                grad=float(torch.autograd.grad(continuous, predicted)[0].norm()),
            )
    return rows
