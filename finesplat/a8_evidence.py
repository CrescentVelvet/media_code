"""Cross-check the intervention ledger against the fixed natural windows at both boundaries."""

import math
from collections import Counter, defaultdict

import torch

import a8_calibration as C
from a8_data import digest, require

MASSES = ("surface_A", "surface_m")
DROPS = (0.01, 0.03, 0.05)


def quartiles(ledger, windows, doc, natural=None):
    """Pool reference pixels, never per-view quartiles. Bind the exact 10+5 order."""
    expected = {digest(w): w["source"] for w in windows if w["source"] in ("hypersim", "ue")}
    require(list(ledger) == list(expected), "S0 window order")
    if natural is not None:
        logs = {r["window"]: r["log"] for r in natural}
    pools = defaultdict(list)
    for key, source in expected.items():
        names = ("wall", "floor") if source == "hypersim" else ("person",)
        views = ledger[key]
        require(set(views) == {(j, n) for j in range(15) for n in names}, "S0 view partition")
        for (j, name), values in views.items():
            require(
                torch.is_tensor(values)
                and values.device.type == "cpu"
                and values.dtype == torch.float32
                and values.ndim == 1
                and len(values) <= 768**2
                and torch.isfinite(values).all()
                and (values >= 0).all()
                and (values <= 1 + doc["options"]["atol"]).all(),
                "invalid S0 pixels",
            )
            if natural is not None:
                stats = logs[key]["views"][j].get(name, {})
                mean = float(values.double().mean()) if len(values) else 0.0
                require(
                    stats.get("ms") == len(values)
                    and abs(stats.get("S0_ms", float("inf")) - mean) <= doc["options"]["atol"],
                    "S0 natural view mismatch",
                )
            pools["C" if j < 10 else "N", name].append(values)
    q25 = {"C": {}, "N": {}}
    counts = {}
    for group in q25:
        for name in ("wall", "floor", "person"):
            chunks = pools[group, name]
            count = sum(map(len, chunks))
            require(count >= max(1, doc["q_min"]), "S0 quartile support " + group + name)
            # torch.quantile has a 2**24 element limit.
            y = torch.cat(chunks).sort().values
            i = (count - 1) * 0.25
            q = float(torch.lerp(y[int(i)], y[min(int(i) + 1, count - 1)], i - int(i)))
            require(0 < q <= 1, "S0 quartile value")
            q25[group][name] = q
            counts[group + "." + name] = count
            del y
    return q25, counts


def plan(source, doc):
    if source in ("hypersim", "ue"):
        for mass in MASSES:
            for drop in DROPS:
                yield "guard", mass, drop
    for name, amounts in C.PROBES.items():
        if source == "dl3dv" and not name.startswith("sh"):
            continue
        for axis in range({"offset": 2, "scale": 3}.get(name, 1)):
            for amount in amounts:
                yield name, axis, amount * doc["sh_delta"] if name.startswith("sh") else amount


def check_change(row, origin, doc):
    name = row["name"]
    effect = row.get("effect", {})
    variable = {"sh0": "feature", "opacity": "opacity", "base": None}.get(name, "xyz")
    fields = ("feature", "opacity", "xyz")
    current = effect.get("hashes", {})
    require(
        set(current) == set(fields) and all(is_sha(h) for h in current.values()), "missing physical variables"
    )
    require(all((current[k] != origin[k]) == (k == variable) for k in fields), "wrong physical edit")
    n = effect["changed"]
    require(type(n) is int and (n == 0 if name == "base" else 0 < n <= row["n"]), "empty physical edit")
    residuals = effect.get("residuals", {})
    require(
        set(residuals) == {"radial", "pixel", "opacity"}
        and all(math.isfinite(x) and x >= 0 for x in residuals.values())
        and effect["error"] == max(residuals.values()),
        "physical error components",
    )
    require(
        math.isfinite(effect["error"]) and 0 <= effect["error"] <= doc.get("endpoint_atol", 0.0),
        "physical endpoint",
    )
    lo, hi = effect["units"]
    require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, "physical units")
    if name in ("base", "sh0"):
        require(lo == hi == 0 and (effect["sh1"] == 0 if name == "sh0" else effect["sh1"] > 0), "SH removal")
    else:
        target = row["requested"]
        divisor = effect["tau_min"] if name == "distance" else 1.0
        require(
            n == row["n"]
            and math.isfinite(divisor)
            and divisor > 0
            and lo * target > 0
            and hi * target > 0
            and max(abs(lo - target), abs(hi - target)) * divisor <= doc.get("endpoint_atol", 0.0),
            "physical units or sign",
        )


def physical(rows, windows, doc):
    expected = Counter()
    for w in windows:
        key = digest(w)
        expected[key, "base", 0] += 1
        expected[key, "sh0", 0] += 1
        if w["source"] != "dl3dv":
            for name in ("distance", "offset0", "offset1", "opacity"):
                for v in C.PROBES[name[:6] if name.startswith("offset") else name]:
                    expected[key, name, v] += 1
    sources = {digest(w): w["source"] for w in windows}
    valid = {}
    actual = Counter()
    errors = {}
    references = {}
    origins = {}
    edits = defaultdict(set)
    selections = {}
    for r in rows:
        require(
            r["kind"] == "physical"
            and is_sha(r["index"])
            and type(r.get("valid")) is int
            and type(r.get("hit")) is int
            and type(r["n"]) is int
            and r["n"] > 0
            and type(r["unreachable"]) is int
            and all(k in r for k in ("valid", "hit", "mae"))
            and 0 <= r["hit"] <= r["valid"] <= 5 * 768**2
            and (math.isfinite(r["mae"]) and r["mae"] >= 0 if r["hit"] else r["mae"] is None)
            and all(0 <= x <= 1 for x in r["alpha"])
            and sum(r["alpha"][10:]) * 768**2 >= 0.05 * r["hit"]
            and sum(r["alpha"]) > 0
            and all(x >= 0 for x in r["mse"])
            and r["unreachable"] >= 0
            and r["n"] + r["unreachable"] == 10 * 384 * 384
            and len(r["mse"]) == len(r["alpha"]) == 15
            and all(math.isfinite(x) for x in r["mse"] + r["alpha"]),
            "physical evidence",
        )
        key = r["window"]
        if r["name"] == "base":
            origins[key] = r.get("effect", {}).get("hashes", {})
        require(key in origins, "missing physical base")
        check_change(r, origins[key], doc)
        mask_key = key, r["index"]
        require(selections.setdefault(mask_key, r["n"]) == r["n"], "physical selection changed size")
        if r["name"] not in ("base", "sh0"):
            field = "opacity" if r["name"] == "opacity" else "xyz"
            value = r["effect"]["hashes"][field]
            require(value not in edits[key, field], "identical physical endpoints across interventions")
            edits[key, field].add(value)
        require(
            key in sources
            and (r["valid"] == 0) == (sources[key] == "dl3dv")
            and valid.setdefault(key, r["valid"]) == r["valid"],
            "GT support drift",
        )
        if r["name"] in ("base", "sh0"):
            require(r["unreachable"] == 0 and (not r["valid"] or r["hit"] > 0), "empty reference")
            support = (r["index"], r["alpha"], r["hit"], r["mae"])
            if key in references:
                other = references[key]
                require(
                    other[0] == support[0]
                    and other[2:] == support[2:]
                    and all(
                        abs(x - y) <= doc.get("endpoint_atol", 0.0) for x, y in zip(other[1], support[1])
                    ),
                    "SH changed geometry",
                )
            references[key] = support
        actual[r["window"], r["name"], r["requested"]] += 1
        if r["name"] in ("base", "sh0"):
            errors[r["window"], r["name"]] = r["mse"]
    require(actual == expected, "incomplete B-physical")
    for w in windows:
        key = digest(w)
        # A large SH1 advantage in context but not novel views can hide directional memorization.
        benefit = [a - b for a, b in zip(errors[key, "sh0"], errors[key, "base"])]
        require(sum(benefit[:10]) / 10 - sum(benefit[10:]) / 5 <= doc["sh_novel_gap"], "SH1 novel regression")


def is_sha(value):
    return (
        isinstance(value, str)
        and value != "0" * 64
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def binding(row):
    return digest(
        {
            k: row.get(k)
            for k in (
                "window",
                "model",
                "order",
                "log",
                "intervention",
                "groups",
                "direct",
                "risk",
                "response",
                "excitation",
                "D",
            )
        }
    )


def mass(log, key):
    support = sum(v["ms"] for v in log["views"])
    return sum(v[key] * v["ms"] for v in log["views"]) / support if support else None


def response_axis(spec):
    name = spec["name"]
    term = {"logit": "guard", "offset": "direction", "distance": "input"}.get(name, "rgb")
    return term, {"distance": "depth", "logit": "opacity"}.get(name, name)


def check_excitation(row, doc):
    spec = row["intervention"]
    term, axis = response_axis(spec)
    obs = row.get("excitation", {})
    require(obs.get("term") == term and obs.get("row") == axis, "missing excited row")
    norm, grad, slope = obs["delta_norm"], obs["grad_norm"], row["response"]
    require(
        all(math.isfinite(x) for x in (norm, grad, slope)) and norm >= 0 and grad >= 0,
        "invalid response norm",
    )
    require(
        (norm > 0) == (spec["eligible"] > 0)
        and grad <= row["direct"][term][axis] * (1 + 1e-5)
        and abs(slope) <= grad * norm * (1 + 1e-5),
        "impossible directional derivative",
    )
    if spec["name"] in ("sh0", "sh1", "logit"):
        multiplier = 1 / 0.28209479177387814 if spec["name"] == "logit" else 1.0
        expected = abs(spec["requested"]) * multiplier * math.sqrt(spec["eligible"] * len(C.ROWS[axis]))
        require(math.isclose(norm, expected, rel_tol=1e-6), "inconsistent excitation norm")
    elif spec["eligible"]:
        check_samples(spec, norm, doc["endpoint_atol"])
    if spec["name"] == "scale" and spec["eligible"] and spec["clamp"]["nonzero"] == 0:
        require(grad == 0 and slope == 0, "saturated scale response")
    if row["kind"] == "B" and spec["eligible"]:
        # Even if the selected scale axis is clamped, the RGB graph must be alive.
        require(all(row["groups"]["rgb"][g] > doc["min_norm"] for g in C.GROUPS), "dead B gradient")
    return grad > doc["min_norm"] and all(
        row["groups"][term][g] > doc["min_norm"] for g in (*C.GROUPS, "row_" + axis)
    )


def check_samples(spec, norm, tol):
    """Reconstruct sampled pre-activation moves and bound the whole selected vector."""
    name, count = spec["name"], spec["eligible"]
    probe = spec.get("sample", {})
    ids = probe.get("index", [])
    require(
        len(ids) == min(count, 8)
        and ids == sorted(set(ids))
        and all(type(i) is int and 0 <= i < count + spec["skipped"] for i in ids),
        "missing or invalid excitation sample",
    )
    x, delta, tau = [torch.tensor(probe[k], dtype=torch.float32) for k in ("before", "delta", "unit")]
    require(
        all(v.shape == (len(ids),) and torch.isfinite(v).all() for v in (x, delta, tau)) and (tau > 0).all(),
        "bad excitation sample",
    )
    c0 = 0.28209479177387814
    activation = {
        "distance": lambda t: 500 * t.sigmoid(),
        "offset": torch.tanh,
        "opacity": lambda t: ((t - 2) * c0).sigmoid(),
    }
    if name == "scale":
        moved = x + delta
    else:
        fn = activation[name]
        moved = fn(x + delta) - fn(x)
    require(
        (tau.min() >= spec["tau_min"] if name == "distance" else (tau == 1).all())
        and ((moved - spec["requested"] * tau).abs() <= tol).all(),
        "raw sample endpoint",
    )
    # A tanh offset cannot move faster than its input, nor can a sigmoid
    # move faster than one quarter of its logit. Use achieved units for all cells.
    if name != "scale":
        max_slope = {"distance": 125.0, "offset": 1.0, "opacity": c0 / 4}[name]
        unit = spec["tau_min"] if name == "distance" else 1.0
        lower = min(map(abs, spec["units"])) * unit * math.sqrt(count) / max_slope
        require(norm * (1 + 1e-5) >= lower, "unreachable excitation norm")
    tail = probe["other_squared"]
    require(
        math.isfinite(tail)
        and tail >= 0
        and (count > len(ids) or tail == 0)
        and math.isclose(norm**2, float(delta.double().square().sum()) + tail, rel_tol=1e-6),
        "sample and total perturbation mismatch",
    )


def verify(rows, doc):
    natural = {r["window"]: r for r in rows if r["kind"] == "A"}
    pending = Counter((k, *p) for k, r in natural.items() for p in plan(r["log"]["source"], doc))
    active = defaultdict(set)
    reached = defaultdict(set)
    expected = defaultdict(set)
    sample_sets = {}
    originals = {}
    movements = set()
    for r in natural.values():
        src = r["log"]["source"]
        for key in plan(src, doc):
            expected[key].add(src)
    for r in rows:
        kind = r["kind"]
        if kind in ("A", "wild", "diagnostic"):
            continue
        win = r["window"]
        require(win in natural and r["model"] == "A5", "unknown B window")
        base = natural[win]["log"]
        source = base["source"]
        if kind == "unreachable":
            require(
                r["status"] in ("empty", "unreachable", "nonmonotone", "unresolved")
                and (r["actual"] is None or math.isfinite(r["actual"])),
                "bad search status",
            )
            key = (win, "guard", r["mass"], r["target"])
        else:
            spec = r["intervention"]
            name = spec["name"]
            require(
                spec["layer"] == "raw_pre_activation"
                and spec["rows"] == digest(C.ROWS)
                and is_sha(spec["indices"])
                and is_sha(spec["delta"])
                and r.get("binding") == binding(r),
                "untrusted perturbation",
            )
            require(kind == {"logit": "guard", "offset": "direction"}.get(name, "B"), "perturbation kind")
            require(all(base[k] == r["log"][k] for k in ("source", "bg_rgb", "selection")), "B context drift")
            response(r)
            coverage(r)
            require(set(r["risk"]) == set(C.RISKS), "risk schema")
            for k, v in r["risk"].items():
                require(v is None or math.isfinite(v) and 0 <= v <= doc["limits"][k], "B exceeded " + k)
                require(
                    v is not None or natural[win]["risk"][k] is None or k in ("negative_D", "mixed_bias"),
                    "missing B risk " + k,
                )
            require(
                spec["eligible"] >= 0
                and spec["skipped"] >= 0
                and spec["eligible"] + spec["skipped"] == 10 * 384 * 384,
                "B denominator",
            )
            if spec["eligible"]:
                require(
                    spec["actual"] is not None
                    and math.isfinite(spec["actual"])
                    and 0 <= spec["endpoint_error"] <= doc["endpoint_atol"],
                    "unreached activation endpoint",
                )
            else:
                require(spec["actual"] is None and kind != "guard", "empty B")
            endpoint(spec, doc)
            live = check_excitation(r, doc)
            if spec["eligible"] and name in ("scale", "opacity", "offset", "distance"):
                sample = spec["sample"]
                support = (spec["eligible"], sample["index"])
                require(
                    sample_sets.setdefault((win, spec["indices"]), support) == support,
                    "same selection has different witnesses",
                )
                for i, raw in zip(sample["index"], sample["before"], strict=True):
                    coord = (win, name, spec["axis"], i)
                    require(
                        originals.setdefault(coord, raw) == raw,
                        "different raw reference across interventions",
                    )
                require((win, spec["delta"]) not in movements, "duplicate raw move")
                movements.add((win, spec["delta"]))
            if kind == "guard":
                before, after = [mass(log, spec["mass"]) for log in (base, r["log"])]
                require(
                    spec["requested"] < 0
                    and spec["actual"] < 0
                    and spec["axis"] == 0
                    and before is not None
                    and after is not None
                    and math.isclose(before - after, spec["achieved"], abs_tol=1e-8)
                    and abs(spec["achieved"] - spec["drop"]) <= doc["search_tol"],
                    "invalid guard endpoint",
                )
                key = (win, "guard", spec["mass"], spec["drop"])
            else:
                key = (win, name, spec["axis"], spec["requested"])
            if spec["eligible"]:
                reached[key[1:]].add(source)
            if kind == "B" and live and spec["eligible"]:
                active[key[1:]].add(source)
            if kind in ("guard", "direction"):
                slope = r["response"]
                require(math.isfinite(slope) and slope >= -doc["grad_atol"], "reverse recovery gradient")
                if spec["eligible"]:
                    if (
                        live
                        and slope > doc["min_norm"]
                        and all(r["groups"][kind][g] > doc["min_norm"] for g in C.GROUPS)
                    ):
                        active[key[1:]].add(source)
        require(pending[key] > 0, "duplicate or wrong B intervention")
        pending[key] -= 1
    require(not any(pending.values()), "missing reachable B evidence")
    for key, sources in expected.items():
        require(reached[key] == sources, "missing reachable source " + str(key))
        if not (key[0] == "scale" and key[2] > 5.7):
            require(active[key] == sources, "missing restoring gradient " + str(key))


def response(row):
    # Recompute risk from per-view counts and signed group comparisons, never from a cached maximum.
    log = row["log"]
    groups = row.get("groups", {})
    axes = set(C.GROUPS) | {"row_" + k for k in C.ROWS}
    terms = {"rgb", "rgb_c", "rgb_n", "pg", "gp", "guard", "coverage", "radial", "direction", *C.TERMS}
    if log["source"] != "dl3dv":
        terms.update(("full", "allow", "used"))
    for name in terms:
        values = groups.get(name, {})
        require(
            set(values) == axes and all(math.isfinite(x) and x >= 0 for x in values.values()),
            "missing gradient " + name,
        )
    for term in ("rgb", "edge", "surface", "ray", "radial", "direction", "guard", "input"):
        direct = row.get("direct", {}).get(term, {})
        require(
            set(direct) == set(C.ROWS) and all(math.isfinite(x) and x >= 0 for x in direct.values()),
            "missing direct response " + term,
        )
        allowed = C.DIRECT.get(term, set(C.ROWS))
        require(
            all(v == 0 for k, v in direct.items() if k not in allowed), "forbidden direct response " + term
        )
    dirs = row.get("D")
    require(
        isinstance(dirs, dict) and set(dirs) == (axes if "full" in terms else set()),
        "missing direction evidence",
    )
    for g, v in dirs.items():
        den = groups["full"][g] * groups["used"][g]
        require(
            math.isfinite(v["dot"])
            and (
                abs(v["cos"]) <= 1 + 1e-5 and math.isclose(v["cos"], v["dot"] / den, abs_tol=1e-6)
                if den
                else v["cos"] is None and v["dot"] == 0
            ),
            "direction mismatch",
        )
    require(row["risk"] == C.risk(log, dirs), "risk differs from observations")


def coverage(row):
    log = row["log"]
    activity = log.get("decoder_activity", {})
    for k in ("all", "wall", "floor", "hand", "frame", "gap", "reflection", "excluded"):
        a = activity.get(k, {})
        require(
            "area" in a
            and all(
                type(a.get(n)) is int and 0 <= a[n] <= a["area"]
                for n in ("edge", "ray", "source", "surface", "none", "edge_only")
            )
            and a["none"] + a["edge_only"] <= a["area"],
            "decoder coverage " + k,
        )
    require(activity["all"]["area"] == 10 * 768**2, "input area")
    for name, key in (("hand", "hand"), ("frame", "frame"), ("gap", "gap"), ("reflect", "reflection")):
        require(log["thin"]["C"][name] == activity[key]["area"], "region mismatch")
    if log["source"] == "dl3dv":
        require(not log.get("anchors") and not log.get("views"), "DL3DV geometry")
        return
    anchors = log.get("anchors", [])
    require(len(anchors) == 10 and len(log.get("views", [])) == 15, "missing anchor audit")
    for a in anchors:
        require(
            0 <= a["valid"] <= 384**2
            and a["valid"] == a["grid"] + a["fixed"] + a["dynamic"]
            and a["paired"] + a["local_only"] == a["fixed"] + a["dynamic"]
            and all(a[k] >= 0 for k in ("grid", "fixed", "dynamic", "paired", "local_only"))
            and all(
                math.isfinite(a[k]) and a[k] >= 0
                for k in ("old_grid_mae", "anchor_mae", "intersection_shift", "offset")
            ),
            "anchor partition",
        )
        require(a["paired"] <= sum(q["n"] for q in a["pairs"]), "missing witnesses")
        for q in a["pairs"]:
            n = q["n"] - q["behind"]
            require(
                0 <= q["outside"] <= n <= q["n"]
                and 0 <= q["target"] < 15
                and all(
                    math.isfinite(q[k]) and q[k] >= 0 if n else q[k] is None
                    for k in ("pixel_mae", "pixel_p95")
                ),
                "anchor pairs",
            )
    require(log["anchor_n"] == sum(a["fixed"] + a["dynamic"] for a in anchors), "anchor denominator")
    for j, v in enumerate(log["views"]):
        require(
            v.get("reach", {}).get("all", {}).get("area") == 768**2
            and (j < 10 or len(v.get("grid", {})) == 2),
            "missing view reach or grid",
        )


def endpoint(spec, doc):
    n = spec["eligible"]
    name = spec["name"]
    if not n:
        require(
            all(spec.get(k) is None for k in ("units", "target_mean", "absolute", "endpoint_error")),
            "empty response",
        )
        return
    tol = doc["endpoint_atol"]
    request = spec["requested"]
    actual = spec["actual"]
    amplitude = spec.get("absolute")
    require(
        amplitude is not None
        and math.isfinite(amplitude)
        and amplitude >= 0
        and abs(actual - spec["target_mean"]) <= tol
        and abs(actual) <= amplitude + tol,
        "endpoint mean",
    )
    lo, hi = spec["units"]
    require(
        math.isfinite(lo) and math.isfinite(hi) and lo <= hi and lo * request > 0 and hi * request > 0,
        "endpoint sign",
    )
    # Distance units are tau multiples. Its error bound is in physical length.
    if name != "distance":
        require(max(abs(lo - request), abs(hi - request)) <= tol, "wrong achieved units")
    else:
        require(
            spec["tau_min"] > 0 and max(abs(lo - request), abs(hi - request)) <= tol / spec["tau_min"] + 1e-5,
            "distance units",
        )
    if name == "scale":
        cut = spec.get("clamp")
        require(
            cut
            and all(len(cut[k]) == 3 and sum(cut[k]) == n and min(cut[k]) >= 0 for k in ("before", "after"))
            and cut["nonzero"] == sum(cut["after"][:2])
            and cut["saturated"] == cut["after"][2]
            and 0 <= cut["returned"] <= min(cut["before"][2], cut["after"][0]),
            "scale side",
        )
        require(
            (request >= 5.7 or cut["nonzero"] == n) and (request <= 5.7 or cut["nonzero"] == 0),
            "wrong scale Jacobian",
        )
    elif name.startswith("sh"):
        require(
            abs(amplitude - abs(request)) <= tol and amplitude > 0 and abs(actual) <= tol,
            "SH signed excitation",
        )
    else:
        require(
            actual * request > 0 and (name not in ("offset", "opacity") or abs(actual - request) <= tol),
            "reverse or empty endpoint",
        )
