"""Recompute the paper tables using only the recorded counts and timings."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np


RESULTS = Path(__file__).parent / "results"


def read(name):
    with (RESULTS / name).open(newline="", encoding="ascii") as f:
        return list(csv.DictReader(f))


def groups(rows, *columns):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in columns)].append(row)
    for key, records in grouped.items():
        if sorted(int(r["seed"]) for r in records) != [1572, 1582, 1592]:
            raise ValueError(f"Missing or duplicate seed in {key}")
    return grouped


def metrics(row):
    tn, fp, fn, tp = (int(row[k]) for k in ("tn", "fp", "fn", "tp"))
    fg = tp / (tp + fp + fn)
    bg = tn / (tn + fp + fn)
    return 100 * np.array([fg, (tn + tp) / (tn + fp + fn + tp),
                           (fg + bg) / 2, fn / (tp + fn), fp / (tn + fp)])


def boundary(row):
    p = int(row["pred_matches"]) / int(row["pred_boundary"])
    r = int(row["target_matches"]) / int(row["target_boundary"])
    return 100 * np.array([p, r, 2 * p * r / (p + r)])


def score_line(name, rows, decimals=2):
    params, = {int(r["parameters"]) for r in rows}
    values = np.stack([metrics(r) for r in rows])
    fg, acc, miou = values.mean(axis=0)[:3]
    sd = stdev(values[:, 2])
    pixel = f"{acc:6.2f}" if decimals == 2 else "      "
    print(f"{name:28} {params / 1e6:7.3f} {fg:7.{decimals}f} {pixel} "
          f"{miou:7.{decimals}f} +/- {sd:.{decimals}f}")


def segmentation():
    tests = groups(read("test.csv"), "method", "backbone")
    ablations = groups(read("ablation.csv"), "variant")
    mobile = [k for k in tests if k[0] in ("LR-ASPP", "DeepLabV3")]
    main = [k for k in tests if k not in mobile or k[1] == "V3-Large"]
    main.sort(key=lambda k: mean(metrics(r)[2] for r in tests[k]), reverse=True)
    for title, keys, source, digits in [
        ("Table 1: MobileNet", mobile, tests, 2),
        ("Table 2: validation", ablations, ablations, 3),
        ("Table 3: test", main, tests, 2),
    ]:
        print(f"\n{title:28}       M  FG IoU    Acc    mIoU +/- SD")
        for key in keys:
            score_line(" ".join(key), source[key], digits)

    print("\nFigure 7: boundary alignment       F1 +/- SD       P       R")
    for key, rows in tests.items():
        values = np.stack([boundary(r) for r in rows])
        p, r, f1 = values.mean(axis=0)
        print(f"{' '.join(key):28} {f1:7.2f} +/- {stdev(values[:, 2]):.2f} {p:7.2f} {r:7.2f}")

    print("\nSection 4.8: foreground occupancy      n    mIoU    Miss")
    for key, rows in groups(read("occupancy.csv"), "subset", "foreground_percent").items():
        miou, miss = np.mean([metrics(r) for r in rows], axis=0)[2:4]
        print(f"{' '.join(key):35} {rows[0]['images']:>4} {miou:7.2f} {miss:7.2f}")


def device():
    records = read("timing.csv")
    values = {k: np.array([float(row[k]) for row in records]) for k in records[0]}
    duration = 15.0
    points = int(values["new_points"].sum())
    print(f"\n{len(records)} updates ({len(records)/duration:.2f} Hz); "
          f"{points} nonempty ({points/duration:.2f} Hz)")
    print("Table 4 (ms)               Mean  Median     P95")
    values["output_interval_ms"] = np.diff(values["output_ms"])
    for key in ("preprocess_ms", "network_ms", "postprocess_ms", "segmentation_ms",
                "handoff_ms", "geometry_map_ms", "process_ms", "camera_to_output_ms",
                "output_interval_ms"):
        v = values[key]
        print(f"{key:23} {v.mean():7.2f} {np.median(v):7.2f} {np.percentile(v, 95):7.2f}")


if __name__ == "__main__":
    segmentation()
    device()
