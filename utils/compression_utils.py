# CompSplat: Compression-aware 3D Gaussian Splatting for Real-world Video
#
# Utilities that turn per-frame codec statistics (QP / bits) into the frame
# confidence signal used by Quality-guided Density Control (Sec. 4.2) and the
# view-level inlier ratio used by Quality Gap-aware Masking (Sec. 4.3).

import csv
import os

import numpy as np
import pandas as pd

# Columns the loader understands. The released CoRe-NVS logs keep the full
# encoder console output, so only a small subset is required here.
FRAME_ID_COLUMNS = ["Global_Frame_ID", "Frame_ID"]
QP_COLUMNS = ["QP", "qp"]
BIT_COLUMNS = ["Bits", "bits", "FrameBits", "Frame_Bits"]


def resolve_comp_log_path(comp_log_dir, scene_name, qp_level):
    """Locate the per-frame compression log of a (scene, QP) pair.

    Expected layout: ``comp_log/<dataset>/<codec>/<scene>_<qp>.csv``.
    The legacy ``<scene>_<qp>_trustmap.csv`` name is accepted as a fallback.
    """
    candidates = [
        os.path.join(comp_log_dir, f"{scene_name}_{qp_level}.csv"),
        os.path.join(comp_log_dir, f"{scene_name}_{qp_level}_trustmap.csv"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Compression log not found. Tried:\n  " + "\n  ".join(candidates) +
        "\nPass --comp_log_dir <dir> pointing at comp_log/<dataset>/<codec>."
    )


def _read_comp_log(comp_log_csv):
    """Read a codec log and normalise the column names shared by all codecs."""
    if not os.path.isfile(comp_log_csv):
        raise FileNotFoundError(f"Compression log not found: {comp_log_csv}")

    df = pd.read_csv(comp_log_csv)
    df.columns = df.columns.str.strip()

    qp_col = next((c for c in QP_COLUMNS if c in df.columns), None)
    if qp_col is None:
        raise KeyError(f"No QP column found in {comp_log_csv}")
    if qp_col != "QP":
        df["QP"] = df[qp_col]

    bit_col = next((c for c in BIT_COLUMNS if c in df.columns), None)
    if bit_col is None:
        raise KeyError(f"No bits column found in {comp_log_csv}")
    if bit_col != "Bits":
        df["Bits"] = df[bit_col]

    frame_col = next((c for c in FRAME_ID_COLUMNS if c in df.columns), None)
    if frame_col is None:
        raise KeyError(f"No frame-id column found in {comp_log_csv}")
    if frame_col != "Frame_ID":
        df = df.rename(columns={frame_col: "Frame_ID"})

    return df


def _select_training_frames(df, holdout):
    """Drop the evaluation views and re-index the rest from zero.

    ``holdout`` is ``None`` to trust the log's ``Is_Test`` column, or a
    ``(stride, first)`` pair -- from :func:`holdout_spec` -- to reproduce the
    split ``scene/dataset_readers.py`` applies.
    """
    if holdout is None:
        if "Is_Test" in df.columns:
            df = df[df["Is_Test"] == False]  # noqa: E712 (pandas mask)
    else:
        stride, first = holdout
        ids = df["Frame_ID"]
        df = df[~((ids >= first) & ((ids - first) % stride == 0))]

    df = df.sort_values("Frame_ID").reset_index(drop=True).copy()
    df["Train_ID"] = df.index
    return df


def compute_bit_confidence(comp_log_csv, lambda_b=0.5, holdout=None, debug=False):
    """Bitrate-based confidence q^b_t (Eq. 3, right term).

    Bits are linearly normalised over the whole sequence and scaled by
    ``lambda_b``; frames that received more bits carry more information and are
    therefore trusted more.

    With ``holdout`` set the evaluation views are dropped and the result is
    keyed by the training view index, matching ``compute_qp_confidence``.
    Without it the dictionary is keyed by the coded frame index, which is what
    the original implementation did.

    Returns:
        (dict mapping frame index -> q^b, sequence mean of q^b)
    """
    df = _read_comp_log(comp_log_csv)
    if holdout is not None:
        df = _select_training_frames(df, holdout)

    min_bits = df["Bits"].min()
    max_bits = df["Bits"].max()
    df["bit_conf"] = (df["Bits"] - min_bits) / (max_bits - min_bits + 1e-8)
    df["bit_conf"] = df["bit_conf"] * lambda_b

    avg_bit_conf = float(df["bit_conf"].mean())

    if debug:
        print("\n[CompLog] === Bitrate confidence q^b ===")
        print(f"  bits range   : {min_bits:.1f} -> {max_bits:.1f}")
        print(f"  lambda_b     : {lambda_b}")
        print(f"  mean q^b     : {avg_bit_conf:.4f}")
        print(df[["Frame_ID", "Bits", "bit_conf"]].head(10).to_string(index=False))

    key = "Train_ID" if holdout is not None else "Frame_ID"
    return df.set_index(key)["bit_conf"].to_dict(), avg_bit_conf


def compute_qp_confidence(comp_log_csv, lambda_q=1.0, holdout=None, debug=False):
    """QP-based confidence q^q_t (Eq. 3, left term).

    Test views are dropped first so the returned dictionary is indexed by the
    *training* view index, matching ``viewpoint_cam.uid``. QP is linearly
    normalised over the training frames: the lowest QP maps to ``lambda_q`` and
    the highest to 0.

    ``holdout`` selects which frames are dropped: ``None`` trusts the log's
    ``Is_Test`` column (the original behaviour), a ``(stride, first)`` pair
    reproduces the data loader's own split.

    Returns:
        (dict mapping training view index -> q^q, sequence mean of q^q)
    """
    df = _read_comp_log(comp_log_csv)
    df_train = _select_training_frames(df, holdout)

    min_qp = df_train["QP"].min()
    max_qp = df_train["QP"].max()
    df_train["qp_conf"] = (max_qp - df_train["QP"]) / (max_qp - min_qp + 1e-8)
    df_train["qp_conf"] = (df_train["qp_conf"] * lambda_q).clip(0.0, 1.0)

    avg_qp_conf = float(df_train["qp_conf"].mean())

    if debug:
        print("\n[CompLog] === QP confidence q^q ===")
        print(f"  QP range     : {min_qp:.2f} -> {max_qp:.2f}")
        print(f"  lambda_q     : {lambda_q}")
        print(f"  mean q^q     : {avg_qp_conf:.4f}")
        print(df_train[["Frame_ID", "QP", "qp_conf"]].head(10).to_string(index=False))

    return df_train.set_index("Train_ID")["qp_conf"].to_dict(), avg_qp_conf


class FrameConfidence:
    """Per-frame confidence q_t = q^q_t + q^b_t derived from a codec log.

    The log is parsed once at construction time; ``get(uid)`` is then a cheap
    dictionary lookup during training.
    """

    def __init__(self, comp_log_csv, lambda_q=1.0, lambda_b=0.5, holdout=None,
                 debug=False):
        """``holdout`` is ``None`` for the original indexing, or the
        ``(stride, first)`` pair of :func:`holdout_spec` to key both terms by
        the training view index the loader actually uses."""
        self.path = comp_log_csv
        self.lambda_q = lambda_q
        self.lambda_b = lambda_b
        self.holdout = holdout

        self.bit_conf, self.avg_bit_conf = compute_bit_confidence(
            comp_log_csv, lambda_b=lambda_b, holdout=holdout, debug=debug)
        self.qp_conf, self.avg_qp_conf = compute_qp_confidence(
            comp_log_csv, lambda_q=lambda_q, holdout=holdout, debug=debug)

        # Mean confidence over the sequence; used to seed the EMA baseline so
        # that the first densification step already compares against a
        # sequence-level reference instead of the first frame alone.
        self.baseline_init = self.avg_bit_conf + self.avg_qp_conf

    def __len__(self):
        return len(self.qp_conf)

    def get(self, uid):
        """Return ``(q^q, q^b, q)`` for a training view index."""
        qp_conf = float(self.qp_conf.get(uid, 1.0))
        bit_conf = float(self.bit_conf.get(uid, 0.0))
        return qp_conf, bit_conf, qp_conf + bit_conf

    def summary(self):
        qp_vals = np.array(list(self.qp_conf.values()), dtype=np.float64)
        bit_vals = np.array(list(self.bit_conf.values()), dtype=np.float64)
        return (
            f"{os.path.basename(self.path)} "
            f"[{'aligned' if self.holdout else 'original'} indexing]: "
            f"{len(self.qp_conf)} train / {len(self.bit_conf)} coded frames | "
            f"q^q mean={qp_vals.mean():.4f} [{qp_vals.min():.4f}, {qp_vals.max():.4f}] | "
            f"q^b mean={bit_vals.mean():.4f} [{bit_vals.min():.4f}, {bit_vals.max():.4f}] | "
            f"baseline_init={self.baseline_init:.4f}"
        )


class CompressionLogWriter:
    """Appends one row per compression-aware densification step.

    Written to ``<model_path>/compression_log.csv``; it is the record of which
    confidence value was applied to which view and how it moved the density
    thresholds, so a finished run can be audited without re-training.
    """

    FIELDS = [
        "stage", "view_id", "num_views", "iteration",
        "qp_conf", "bit_conf", "frame_conf", "ema_conf",
        "grad_threshold", "prune_threshold_mean", "prune_threshold_ema",
        "mean_scale_weight",
        "num_anchors_before", "num_anchors_after", "num_pruned",
    ]

    def __init__(self, model_path, filename="compression_log.csv"):
        self.path = os.path.join(model_path, filename)
        self.num_rows = 0
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(self.FIELDS)

    def write(self, stage, view_id, num_views, iteration, qp_conf, bit_conf, stats):
        row = {
            "stage": stage,
            "view_id": view_id,
            "num_views": num_views,
            "iteration": iteration,
            "qp_conf": f"{qp_conf:.6f}",
            "bit_conf": f"{bit_conf:.6f}",
        }
        for key in ("frame_conf", "ema_conf", "grad_threshold",
                    "prune_threshold_mean", "prune_threshold_ema",
                    "mean_scale_weight"):
            row[key] = f"{stats[key]:.8g}"
        for key in ("num_anchors_before", "num_anchors_after", "num_pruned"):
            row[key] = stats[key]

        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in self.FIELDS])
        self.num_rows += 1


def holdout_spec(mode, source_path=""):
    """Evaluation hold-out used by ``scene/dataset_readers.py``.

    Returns ``(stride, first_test_index)``: the loader keeps every frame except
    ``first_test_index + k * stride``.
    """
    if mode == "hike":
        return 10, 0                      # readHikeSceneInfo: idx % 10 == 0
    if mode == "tanks":
        stride = 3 if "Family" in source_path else 9
        return stride, stride // 2        # readTanksSceneInfo: ids[stride // 2 :: stride]
    return 9, 0                           # readFreeSceneInfo / readCustomSceneInfo


def train_index_to_frame_index(train_index, stride, first_test):
    """Map a training view index back to its index in the full video."""
    if train_index < first_test:
        return train_index
    return train_index + 1 + (train_index - first_test) // (stride - 1)


def get_drop_rate(viewpoint_cam, eta=0.5, max_drop=0.5):
    """Quality Gap-aware Masking drop rate d_t = eta * (1 - r_t)  (Eq. 10).

    ``r_t`` is the MASt3R inlier ratio recorded during pose estimation of this
    view (Eq. 9); views that were never registered default to r_t = 1, i.e. no
    masking.
    """
    inlier_ratio = getattr(viewpoint_cam, "inlier_ratio", 1.0)
    return min(eta * (1.0 - inlier_ratio), max_drop)
