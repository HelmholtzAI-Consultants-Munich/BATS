"""Benchmark the Compute4Mask functions that run when switching channels and saving.

Builds a synthetic 1024x1024 instance mask with ~600 touching objects (some with holes)
and times each function. With --baseline, the same functions are also timed on
compute4mask.py as of a git ref (e.g. main) and a before/after table is printed.

Usage (from src/client):
    python test/benchmarks/bench_compute4mask.py --baseline main
"""
import argparse
import subprocess
import time
import types
from pathlib import Path

import numpy as np
from skimage.segmentation import expand_labels

from bats_client.utils.compute4mask import Compute4Mask

MODULE_PATH = "src/client/bats_client/utils/compute4mask.py"


def make_masks(size=1024, n_objects=600, seed=0):
    rng = np.random.default_rng(seed)
    instance_mask = np.zeros((size, size), dtype=np.int32)
    seeds = rng.integers(0, size, size=(n_objects, 2))
    instance_mask[seeds[:, 0], seeds[:, 1]] = np.arange(1, n_objects + 1)
    instance_mask = expand_labels(instance_mask, distance=12)
    # punch a hole into every 7th object
    for instance_id in range(1, n_objects + 1, 7):
        rows, cols = np.nonzero(instance_mask == instance_id)
        if rows.size > 50:
            instance_mask[int(rows.mean()), int(cols.mean())] = 0
    class_mask = np.where(instance_mask > 0, instance_mask % 3 + 1, 0)
    return instance_mask, class_mask


def load_baseline(ref):
    """Import compute4mask.py as it is in the given git ref."""
    repo_root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True, cwd=Path(__file__).parent
    ).strip()
    source = subprocess.check_output(
        ["git", "show", f"{ref}:{MODULE_PATH}"], text=True, cwd=repo_root
    )
    module = types.ModuleType(f"compute4mask_{ref}")
    exec(compile(source, f"{ref}:{MODULE_PATH}", "exec"), module.__dict__)
    return module.Compute4Mask


def benchmarks(c4m, instance_mask, class_mask):
    old_instances = c4m.get_unique_objects(instance_mask)
    return {
        "get_contours": lambda: c4m.get_contours(instance_mask, contours_level=0.8),
        "add_contour": lambda: c4m.add_contour(class_mask, instance_mask),
        "compute_new_labels_mask": lambda: c4m.compute_new_labels_mask(
            class_mask, instance_mask, instance_mask, old_instances
        ),
        "assert_connected_objects": lambda: c4m.assert_connected_objects(instance_mask),
        "assert_filled_objects": lambda: c4m.assert_filled_objects(instance_mask),
    }


def best_time(func, repeat):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", help="git ref to compare against, e.g. main")
    parser.add_argument("--repeat", type=int, default=3, help="report the best of this many runs")
    args = parser.parse_args()

    instance_mask, class_mask = make_masks()
    print(f"mask {instance_mask.shape}, {len(np.unique(instance_mask)) - 1} objects, best of {args.repeat}\n")

    after = benchmarks(Compute4Mask, instance_mask, class_mask)
    before = benchmarks(load_baseline(args.baseline), instance_mask, class_mask) if args.baseline else None

    if before:
        print(f"| {'function':<26} | {'before (s)':>10} | {'after (s)':>10} | {'speedup':>8} |")
        print(f"|{'-' * 28}|{'-' * 12}|{'-' * 12}|{'-' * 10}|")
    for name, func in after.items():
        t_after = best_time(func, args.repeat)
        if before:
            t_before = best_time(before[name], args.repeat)
            print(f"| {name:<26} | {t_before:>10.3f} | {t_after:>10.3f} | {t_before / t_after:>7.0f}x |")
        else:
            print(f"{name:<26} {t_after:.3f} s")


if __name__ == "__main__":
    main()
