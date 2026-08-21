"""Aggregate per-scene results of a training sweep into one table.

    python scripts/summarize_results.py outputs/free_h265_qp37_ours

Reads ``<scene>/results.json`` written by ``metrics.py`` and
``<scene>/test/ours_*/poses/pose_eval.txt`` written by ``render.py``, and prints
the per-scene rows plus the scene-averaged row reported in the paper.
"""

import argparse
import json
import os
import re
import glob


def read_metrics(scene_dir):
    path = os.path.join(scene_dir, "results.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        results = json.load(f)
    # Keep the highest iteration if several checkpoints were evaluated.
    key = sorted(results, key=lambda k: int(re.findall(r"\d+", k)[-1]))[-1]
    entry = results[key]
    return {"iteration": key,
            "PSNR": entry["PSNR"], "SSIM": entry["SSIM"], "LPIPS": entry["LPIPS"]}


def read_pose(scene_dir):
    matches = sorted(glob.glob(os.path.join(scene_dir, "test", "ours_*", "poses", "pose_eval.txt")))
    if not matches:
        return {}
    with open(matches[-1]) as f:
        text = f.read()
    values = dict(re.findall(r"(\w+):\s*([-\d.eE]+)", text))
    return {k: float(v) for k, v in values.items()}


def read_comp_log(scene_dir):
    path = os.path.join(scene_dir, "compression_log.csv")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return max(0, sum(1 for _ in f) - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dirs", nargs="+",
                        help="sweep directories, e.g. outputs/free_h265_qp37_ours")
    args = parser.parse_args()

    for model_dir in args.model_dirs:
        scenes = sorted(d for d in glob.glob(os.path.join(model_dir, "*")) if os.path.isdir(d))
        rows = []
        for scene_dir in scenes:
            metrics = read_metrics(scene_dir)
            if metrics is None:
                continue
            metrics["scene"] = os.path.basename(scene_dir)
            metrics.update(read_pose(scene_dir))
            metrics["comp_rows"] = read_comp_log(scene_dir)
            rows.append(metrics)

        print(f"\n=== {model_dir} ({len(rows)}/{len(scenes)} scenes evaluated) ===")
        if not rows:
            continue

        header = f"{'scene':<20}{'PSNR':>8}{'SSIM':>8}{'LPIPS':>8}{'RPEt':>8}{'RPEr':>8}{'ATE':>8}{'comp':>8}"
        print(header)
        print("-" * len(header))
        for r in rows:
            print(f"{r['scene']:<20}{r['PSNR']:>8.2f}{r['SSIM']:>8.3f}{r['LPIPS']:>8.3f}"
                  f"{r.get('RPE_trans', float('nan')):>8.3f}{r.get('RPE_rot', float('nan')):>8.3f}"
                  f"{r.get('ATE', float('nan')):>8.3f}"
                  f"{'-' if r['comp_rows'] is None else r['comp_rows']:>8}")
        print("-" * len(header))

        def mean(key):
            vals = [r[key] for r in rows if key in r]
            return sum(vals) / len(vals) if vals else float("nan")

        print(f"{'mean':<20}{mean('PSNR'):>8.2f}{mean('SSIM'):>8.3f}{mean('LPIPS'):>8.3f}"
              f"{mean('RPE_trans'):>8.3f}{mean('RPE_rot'):>8.3f}{mean('ATE'):>8.3f}{'':>8}")


if __name__ == "__main__":
    main()
