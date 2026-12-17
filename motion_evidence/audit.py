"""Recompute per-joint comparisons from sufficient statistics."""
import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
METHODS = ("e2d", "anchored", "hold", "derpof")
JOINTS = ("shoulder", "elbow", "wrist")
HORIZONS = (80, 160)


def forecast_table(path=DATA / "forecast.csv"):
    """Return matched source sums [clips, horizons, joints, count + 4 methods]."""
    grouped = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = int(row["clip"]), int(row["ms"]), row["joint"]
            if key in grouped or key[1] not in HORIZONS or key[2] not in JOINTS:
                raise ValueError(f"Unexpected or duplicate cell {key}")
            n = int(row["points"])
            errors = [float(row[m]) for m in METHODS]
            if n < 0 or min(errors) < 0 or not np.isfinite(errors).all() or (not n and any(errors)):
                raise ValueError(f"Invalid count or error sum at {key}")
            grouped[key] = [n, *errors]
    clips = sorted({key[0] for key in grouped})
    if not clips or len(grouped) != len(clips) * len(HORIZONS) * len(JOINTS):
        raise ValueError("Expected every joint and horizon for each clip")
    return np.array([[[grouped[c, h, j] for j in JOINTS] for h in HORIZONS] for c in clips])


def summarize(cells):
    """Pool the sums before dividing so a point has equal weight across clips."""
    s = cells.sum(axis=0)
    if (s[..., 0] == 0).any():
        raise ValueError("No scorable joints in at least one cell")
    return s[..., 0].astype(int), s[..., 1:] / s[..., :1]


def paired_gains(table, draws=10_000, seed=20261204):
    """Comparator minus anchored error. Draw whole clips with replacement."""
    n = len(table)
    cells = table.sum(axis=2)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    pooled = (weights @ cells.reshape(n, -1)).reshape(draws, len(HORIZONS), -1)
    if (pooled[..., 0] == 0).any():
        raise ValueError("A resample had no valid joints")
    means = pooled[..., 1:] / pooled[..., :1]
    ref = METHODS.index("anchored")
    return np.quantile(means - means[..., [ref]], [0.025, 0.975], axis=0)


def control_summary(run, n):
    """Mean TV is a sensitivity diagnostic. Accuracy uses the paired answer counts."""
    for name, data in run["controls"].items():
        tv = np.asarray(data["tv"])
        if tv.shape != (n,) or not ((tv >= 0) & (tv <= 1)).all():
            raise ValueError(f"Expected {n} total variation distances for {name}")
        if not 0 <= data["correct"] <= n or not 0 <= data["flips"] <= n:
            raise ValueError(f"Invalid answer counts for {name}")
        yield name, float(tv.mean()), data["flips"], data["correct"]


def report():
    work = json.loads((DATA / "scheduling.json").read_text(encoding="utf-8"))
    print("PoseTrack21 | recorded work per 100 frames")
    print("policy           detector calls    people processed by pose estimator")
    for row in work:
        factor = 100 / row["frames"]
        print(f"{row['policy']:<16}{row['detector_calls'] * factor:>10.2f}"
              f"{row['pose_persons_logged'] * factor:>22.2f}")

    table = forecast_table()
    intervals = paired_gains(table)
    print(f"\nSoMoF 2D | {len(table)} development clips | mean error in pixels (lower is better)")
    print("joint         ms    points" + "".join(f"{m:>11}" for m in METHODS))
    for label, cells in [*((j, table[:, :, i]) for i, j in enumerate(JOINTS)),
                         ("pooled", table.sum(axis=2))]:
        counts, means = summarize(cells)
        for h, n, values in zip(HORIZONS, counts, means):
            print(f"{label:<12}{h:>4}{n:>10}" + "".join(f"{x:11.2f}" for x in values))
    _, pooled = summarize(table.sum(axis=2))
    print("Pooled error reduction vs. comparator in px [paired 95% bootstrap interval]")
    for m in ("e2d", "hold"):
        i = METHODS.index(m)
        for k, h in enumerate(HORIZONS):
            delta = pooled[k, i] - pooled[k, METHODS.index("anchored")]
            lo, hi = intervals[:, k, i]
            print(f"  {m:<6} {h:>3} ms  {delta:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]")

    qa = json.loads((DATA / "qa.json").read_text(encoding="utf-8"))
    print("\nMotionBench DEV subset | correct by group")
    print("model            " + "".join(f"{x:>14}" for x in qa["groups"]))
    def scores(label, counts):
        ratios = [f"{x}/{n}" for x, n in zip(counts, qa["n"], strict=True)]
        print(f"{label:<17}" + "".join(f"{x:>14}" for x in ratios))
    scores("pretrained RGB", qa["pretrained"])
    for run in qa["runs"]:
        for arm in ("rgb", "pose"):
            scores(f"{run['seed']} {arm}", run[arm])
    print("Body questions only | control vs. observed pose")
    print("seed        intervention    mean TV    answer flips    correct")
    for run in qa["runs"]:
        for name, tv, flips, correct in control_summary(run, qa["n"][0]):
            print(f"{run['seed']}    {name:<14} {tv:.5f} {flips:14} {correct:9}")
