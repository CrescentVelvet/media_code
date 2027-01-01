"""Cross-check the intervention ledger against the fixed natural windows at both boundaries."""

import math
from collections import Counter, defaultdict

import a8_calibration as C
from a8_data import digest, require

MASSES = ("surface_A", "surface_m")
DROPS = (0.01, 0.03, 0.05)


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
    actual = Counter()
    errors = {}
    for r in rows:
        require(
            r["kind"] == "physical"
            and is_sha(r["index"])
            and r["n"] >= 0
            and r["unreachable"] >= 0
            and r["n"] + r["unreachable"] == 10 * 384 * 384
            and len(r["mse"]) == len(r["alpha"]) == 15
            and all(math.isfinite(x) for x in r["mse"] + r["alpha"]),
            "physical evidence",
        )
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
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def binding(row):
    return digest([row["window"], row["model"], row["log"]["source"], row["intervention"]])


def mass(log, key):
    support = sum(v["ms"] for v in log["views"])
    return sum(v[key] * v["ms"] for v in log["views"]) / support if support else None


def verify(rows, doc):
    natural = {r["window"]: r for r in rows if r["kind"] == "A"}
    pending = Counter((k, *p) for k, r in natural.items() for p in plan(r["log"]["source"], doc))
    active = defaultdict(set)
    reached = defaultdict(set)
    expected = defaultdict(set)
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
            if kind in ("guard", "direction"):
                slope = r["response"]
                require(math.isfinite(slope) and slope >= -doc["grad_atol"], "reverse recovery gradient")
                if spec["eligible"]:
                    if slope > doc["min_norm"] and all(
                        r["groups"][kind][g] > doc["min_norm"] for g in C.GROUPS
                    ):
                        active[key[1:]].add(source)
        require(pending[key] > 0, "duplicate or wrong B intervention")
        pending[key] -= 1
    require(not any(pending.values()), "missing reachable B evidence")
    for key, sources in expected.items():
        require(reached[key] == sources, "missing reachable source " + str(key))
        if key[0] in ("guard", "offset"):
            require(active[key] == sources, "missing restoring gradient " + str(key))
