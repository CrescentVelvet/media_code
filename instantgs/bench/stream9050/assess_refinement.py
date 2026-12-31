"""Estimate progressive rendering costs from measured runs, without simulating a resume."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from compare_modes import ADAM, CASES, LIVE, MODES, load, rows, save


def pairs(data):
    # Only the last comparison tests a late-stage change at fixed step count.
    for src, dst in (("quick_speed", "balanced"), ("balanced_speed", "balanced"),
                     ("online", "balanced"), ("control", "polish")):
        for case in CASES:
            a, b = data[src, case], data[dst, case]
            for i in sorted(a[0]["held"]):
                record = dict(source=src, target=dst, case=case, frame=i)
                for field in ("full", "face"):
                    old = mean(float(r["held"][i][field]) for r in a)
                    new = mean(float(r["held"][i][field]) for r in b)
                    record[field + "_from"] = old
                    record[field + "_to"] = new
                    record[field + "_delta"] = new - old
                yield record


def extract(folder, r):
    p = folder / r["case"] / r["run"]
    t = json.loads((p / "training.json").read_bytes())
    rec = json.loads((p / "record.json").read_bytes())
    scene = p / "scene.ply"
    if (hashlib.sha256(scene.read_bytes()).hexdigest() != r["sha256"]
            or rec["id"] != (p / "ok").read_text().strip()
            or rec["firstFrameMs"] + rec["reviewMs"] != int(r["firstMs"])
            or scene.stat().st_size != t["plyBytes"] or int(r["points"]) != t["numSplats"]
            or t["stateDownloads"] != 1 or t["vkPhases"][-1]["gpuMs"] != r["high_ms"]):
        raise ValueError(f"{p}: mismatched source or unexpected readback")
    return dict(case=r["case"], run=r["run"], sha256=r["sha256"], ply_bytes=t["plyBytes"],
                train_buffer_bytes=t["vkAllocatedBytes"], state_out_bytes=t["stateOutBytes"],
                segment_readback_ms=t["vkTrainSegReadbackMs"], load_ms=rec["loadMs"],
                peak_submit_ms=t["vkPeakSubmitMs"], high_step_ms=r["high_ms"]/int(r["high"]))


def report(root):
    data = load(dict(MODES, control=(ADAM, ("Z",), 320), polish=(ADAM, ("P",), 320)))
    results = list(pairs(data))
    save("refine_pairs.csv", results)
    for src in ("quick_speed", "balanced_speed", "online", "control"):
        group = [r for r in results if r["source"] == src]
        print(src, "->", group[0]["target"])
        for field in ("full", "face"):
            deltas = [r[field + "_delta"] for r in group]
            print(field, "mean / improved / worst", round(mean(deltas), 5),
                  sum(d > 0 for d in deltas), "/", len(deltas), round(min(deltas), 5))
    live = [r for c in CASES for r in data["online", c]]
    if root:
        save("viewer_costs.csv", [extract(root, r) for r in live])
    costs = rows(LIVE / "viewer_costs.csv")
    if len(costs) != len(live):
        raise ValueError("Missing or repeated trial")
    for run in live:
        row, = [v for v in costs if (v["case"], v["run"]) == (run["case"], run["run"])]
        if (row["sha256"] != run["sha256"] or
                abs(float(row["high_step_ms"]) - run["high_ms"]/int(run["high"])) > 1e-5):
            raise ValueError("Viewer and training records disagree")
    for field in list(costs[0])[3:]:
        numbers = [float(r[field]) for r in costs]
        print(field, "min / mean / max", min(numbers), round(mean(numbers), 6), max(numbers))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, help="Re-extract costs from the archived Stream80 folder")
    report(p.parse_args().models)
