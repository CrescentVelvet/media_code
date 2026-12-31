"""Compare archived K9050 modes, keeping tap, prepared-input and capture clocks separate."""
import csv
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ADAM = HERE.parent / "adam9050"
LIVE = HERE / "hd600"
CASES = ("004", "034", "037")
MODES = {
    "quick_limit": (ADAM, ("T3",), 480),
    "quick_speed": (ADAM, ("Q3", "R3"), 240),
    "balanced_speed": (ADAM, ("New",), 320),
    "balanced": (ADAM, ("After",), 900),
    "online": (LIVE, ("J", "J2"), 600),
}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def load(modes):
    result, frames = {}, {}
    for folder in {spec[0] for spec in modes.values()}:
        runs = rows(folder / "runs.csv")
        views = rows(folder / "views.csv")
        quality = rows(folder / "quality.csv") if folder == LIVE else []
        for mode, (source, tags, budget) in modes.items():
            if folder != source:
                continue
            for case in CASES:
                trials = []
                for tag in tags:
                    key = (case, tag)
                    r, = [v for v in runs if (v["case"], v["run"]) == key]
                    selected = [v for v in views if (v["case"], v["run"]) == key]
                    by_id = {int(v["frame"]): v for v in selected}
                    if len(selected) != 5 or len(by_id) != 5 or frames.setdefault(case, set(by_id)) != set(by_id):
                        raise ValueError(f"{key}: inconsistent held-out split")
                    for metric in ("full", "face"):
                        if abs(mean(float(v[metric]) for v in selected) - float(r[metric])) > 1e-5:
                            raise ValueError(f"{key}: inconsistent {metric}")
                    if folder == LIVE:
                        q, = [v for v in quality if (v["case"], v["run"]) == key]
                        if (r["fps"] or int(r["steps"]) != budget or int(r["high"]) != 120 or
                                int(r["firstMs"]) + int(r["captureMs"]) != int(r["fromRawMs"])):
                            raise ValueError(f"{key}: wrong capture timing or budget")
                        high_ms = float(q["gpu336"])
                    else:
                        if (int(r["requested"]) != budget or int(r["degree"]) != 3 or
                                int(r["highSide"]) != 336 or int(r["diagnostic"]) or
                                not 0 < int(r["steps"]) <= budget or
                                (budget != 480 and int(r["steps"]) != budget)):
                            raise ValueError(f"{key}: wrong preset")
                        high_ms = float(r["msHigh"])
                    trials.append(dict(r, held=by_id, high_ms=high_ms))
                result[mode, case] = trials
    return result


def summarize(data):
    for mode, (folder, _, _) in MODES.items():
        live = folder == LIVE
        for case in (*CASES, "mean"):
            batch = [r for c in CASES if case in (c, "mean") for r in data[mode, c]]
            def avg(field):
                return mean(float(r[field]) for r in batch)
            # fromRawMs includes capture only in the stream experiment.
            yield dict(mode=mode, case=case, n=len(batch), steps=avg("steps"),
                       tap_ms="" if live else avg("firstMs"),
                       ready_ms="" if live else avg("fromRawMs"),
                       stop_ms=avg("firstMs") if live else "",
                       capture_to_first_ms=avg("fromRawMs") if live else "",
                       high_ms=avg("high_ms"), full_db=avg("full"), face_db=avg("face"))


def save(name, table):
    table = list(table)
    with (LIVE / name).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, table[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    samples = load(MODES)
    save("modes.csv", summarize(samples))
