"""Generate a CompSplat compression log for a directory of frames.

Re-encodes the frames with x265 using the CoRe-NVS settings and keeps only the
per-frame CSV the encoder emits -- the bitstream is discarded, so this is cheap
and needs no extra disk.

    python scripts/make_comp_log.py \
        --frames data/hike/forest1/images_4 \
        --out comp_log/hike/h265/forest1_qp37.csv \
        --qp 37 --holdout 10

Use it to add a sequence of your own, or to regenerate a log whose frames no
longer match the sequence being trained on -- run scripts/check_comp_log.py to
find out whether that is the case.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def encode(frames_dir, qp, gop_len, fps, csv_path, preset="medium"):
    """Run the CoRe-NVS x265 encode, writing only the per-frame CSV."""
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(IMAGE_EXT))
    if not files:
        sys.exit(f"no frames found in {frames_dir}")

    tmp = tempfile.mkdtemp()
    try:
        list_path = os.path.join(tmp, "frames.txt")
        with open(list_path, "w") as f:
            for name in files:
                f.write("file '%s'\n" % os.path.join(os.path.abspath(frames_dir), name))

        params = (f"qp={qp}:keyint={gop_len}:min-keyint=1:scenecut=40:open-gop=0:"
                  f"csv={csv_path}:csv-log-level=1:psnr=1:ssim=1:aq-mode=0")
        cmd = [
            "ffmpeg", "-hide_banner", "-y", "-f", "concat", "-safe", "0",
            "-r", str(fps), "-i", list_path, "-vsync", "0",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p,setsar=1",
            "-pix_fmt", "yuv420p", "-c:v", "libx265", "-preset", preset,
            "-tune", "psnr", "-profile:v", "main", "-g", str(gop_len),
            "-x265-params", params, "-f", "null", "-",
        ]
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if result.returncode != 0:
            sys.stderr.write(result.stderr.decode(errors="replace")[-2000:])
            sys.exit(f"ffmpeg failed for {frames_dir}")
        return len(files)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def to_comp_log(raw_csv, out_csv, gop_len, holdout, first_test, num_frames):
    """Turn the raw x265 CSV into the display-ordered CompSplat log."""
    enc = pd.read_csv(raw_csv, sep=r"\t|,", engine="python")
    enc.columns = enc.columns.str.strip().str.replace(" ", "_")

    i_frames = enc.index[enc["Type"].str.strip().str.upper() == "I-SLICE"].tolist()
    if not i_frames:
        sys.exit(f"no I-frames in {raw_csv}")

    # Frames are logged in encode order; recover display order by sorting on the
    # GOP each frame belongs to and its POC inside that GOP. The row's position
    # after that sort *is* the display index -- deriving it as
    # GOP_Index * gop_len + POC instead breaks whenever a scene cut ends a GOP
    # early, which x265 does with scenecut enabled.
    enc["GOP_Index"] = [sum(i >= start for start in i_frames) - 1 for i in range(len(enc))]
    enc = enc.sort_values(by=["GOP_Index", "POC"]).reset_index(drop=True)
    enc["Global_Frame_ID"] = enc.index
    enc["Is_Test"] = enc["Global_Frame_ID"].apply(
        lambda i: i >= first_test and (i - first_test) % holdout == 0)

    lead = ["GOP_Index", "Global_Frame_ID", "Is_Test"]
    enc = enc[lead + [c for c in enc.columns if c not in lead]]

    if len(enc) != num_frames:
        print(f"warning: {len(enc)} logged frames for {num_frames} input frames")
    gop_sizes = enc.groupby("GOP_Index").size()
    if (gop_sizes[:-1] != gop_len).any():
        short = int((gop_sizes[:-1] != gop_len).sum())
        print(f"note: {short} GOP(s) ended early (scene cuts); display order was "
              f"recovered from the GOP/POC ranking")

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    enc.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}  ({len(enc)} frames, "
          f"{int(enc['Is_Test'].sum())} hold-out views)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", required=True, help="directory of source frames")
    parser.add_argument("--out", required=True, help="destination CSV")
    parser.add_argument("--qp", type=int, required=True)
    parser.add_argument("--holdout", type=int, default=9,
                        help="evaluation hold-out stride of the dataset (free/tnt 9, hike 10)")
    parser.add_argument("--first_test", type=int, default=0,
                        help="index of the first hold-out view (tnt uses holdout // 2)")
    parser.add_argument("--gop_len", type=int, default=32)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--preset", default="medium")
    args = parser.parse_args()

    raw = args.out + ".x265.raw"
    n = encode(args.frames, args.qp, args.gop_len, args.fps, os.path.abspath(raw), args.preset)
    to_comp_log(raw, args.out, args.gop_len, args.holdout, args.first_test, n)
    os.remove(raw)


if __name__ == "__main__":
    main()
