"""Validate compression logs against the scenes they describe.

    python scripts/check_comp_log.py --dataset free --codec h265 --qp qp37

For every scene it reports the number of coded frames in the log, the number of
frames on disk, the evaluation hold-out stride implied by the log's ``Is_Test``
column, and the hold-out the data loader will actually use. A row is ``OK`` only
when the log describes exactly the sequence that will be trained on -- otherwise
the frame confidence would be read for the wrong frames.

Run it before training a dataset/codec/QP combination for the first time.
"""

import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.compression_utils import (FrameConfidence, holdout_spec,  # noqa: E402
                                     resolve_comp_log_path)

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")

# --mode passed to train.py for each dataset.
DATASET_MODE = {"free": "free", "tnt": "tanks", "hike": "hike"}


def count_images(scene_dir):
    image_dir = os.path.join(scene_dir, "images")
    if not os.path.isdir(image_dir):
        return -1
    return len([f for f in os.listdir(image_dir) if f.endswith(IMAGE_EXT)])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_MODE))
    parser.add_argument("--codec", required=True, choices=["h264", "h265", "vvc"])
    parser.add_argument("--qp", required=True, help="e.g. qp37")
    parser.add_argument("--comp_log_root", default="comp_log")
    parser.add_argument("--data_root", default="data/core_nvs")
    args = parser.parse_args()

    comp_log_dir = os.path.join(args.comp_log_root, args.dataset, args.codec)
    data_dir = os.path.join(args.data_root, args.dataset, args.codec, args.qp)
    scenes = sorted(os.path.basename(p).rsplit("_", 1)[0]
                    for p in glob.glob(os.path.join(comp_log_dir, f"*_{args.qp}.csv")))
    if not scenes:
        sys.exit(f"No compression logs matching *_{args.qp}.csv in {comp_log_dir}")

    print(f"log dir : {comp_log_dir}")
    print(f"data dir: {data_dir}")
    header = (f"{'scene':<16}{'coded':>7}{'train':>7}{'frames':>8}"
              f"{'log holdout':>13}{'loader holdout':>16}  status")
    print(header)
    print("-" * len(header))

    failures = 0
    holdout_notes = 0
    for scene in scenes:
        stride, first_test = holdout_spec(DATASET_MODE[args.dataset], scene)
        path = resolve_comp_log_path(comp_log_dir, scene, args.qp)
        conf = FrameConfidence(path)
        coded = len(conf.bit_conf)
        train = len(conf.qp_conf)
        frames = count_images(os.path.join(data_dir, scene))

        flags = pd.read_csv(path)
        flags.columns = flags.columns.str.strip()
        test_rows = [i for i, v in enumerate(flags["Is_Test"]) if bool(v)]
        log_stride = (test_rows[1] - test_rows[0]) if len(test_rows) > 1 else 0
        log_first = test_rows[0] if test_rows else -1

        # A frame-count mismatch means the log describes a different sequence and
        # no indexing mode can repair it. A hold-out mismatch only matters under
        # --comp_log_index original, which trusts the log's Is_Test column;
        # the default 'aligned' derives the split from the loader instead.
        problems = []
        if frames >= 0 and frames != coded:
            problems.append(f"log has {coded} frames, scene has {frames}")

        status = "OK"
        if problems:
            status = "; ".join(problems)
            failures += 1
        elif (log_stride, log_first) != (stride, first_test):
            status = (f"OK (aligned); Is_Test marks every {log_stride}th from {log_first}, "
                      f"so --comp_log_index original would be off")
            holdout_notes += 1
        print(f"{scene:<16}{coded:>7}{train:>7}"
              f"{(frames if frames >= 0 else '-'):>8}"
              f"{f'{log_stride}@{log_first}':>13}{f'{stride}@{first_test}':>16}  {status}")

    print()
    if failures:
        print(f"{failures}/{len(scenes)} scenes are misaligned: the log describes a different "
              f"sequence from the one being trained on, so the frame confidence would be read "
              f"for the wrong frames. Regenerate them with scripts/make_comp_log.py.")
        sys.exit(1)
    if holdout_notes:
        print(f"All {len(scenes)} scenes aligned under the default --comp_log_index aligned. "
              f"{holdout_notes} carry an Is_Test column that disagrees with the loader, so "
              f"--comp_log_index original would read neighbouring frames.")
    else:
        print(f"All {len(scenes)} scenes aligned.")


if __name__ == "__main__":
    main()
