# CompSplat: Compression-aware 3D Gaussian Splatting for Real-world Video

Official PyTorch implementation of the paper **"CompSplat: Compression-aware 3D Gaussian Splatting for Real-world Video"**, accepted to **British Machine Vision Conference (BMVC), 2026**.

[Hojun Song](https://hojunking.github.io/webpages/hojunsong/)<sup>1,\*</sup>, [Heejung Choi](https://scholar.google.com/citations?view_op=list_works&hl=ko&user=zocGdPwAAAAJ)<sup>1,\*</sup>, Aro Kim<sup>1</sup>, [Chae-yeong Song](https://scholar.google.co.kr/citations?user=m-NwAdUAAAAJ&hl=ko&oi=sra)<sup>1</sup>, Gahyeon Kim<sup>1</sup>, [Soo Ye Kim](https://sites.google.com/view/sooyekim)<sup>2,†</sup>, [Jaehyup Lee](https://scholar.google.com/citations?user=RNXzPWEAAAAJ&hl=ko&oi=ao)<sup>1,†</sup>, and [Sang-hyo Park](https://scholar.google.com/citations?user=ZG8REuYAAAAJ&hl=en)<sup>1,†</sup>

<sup>1</sup> Kyungpook National University, South Korea
<sup>2</sup> Adobe Research, USA

<sup>\*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2602.09816-red)](https://arxiv.org/abs/2602.09816) [![Project Page](https://img.shields.io/badge/Project%20Page-CompSplat-green)](https://hdddhdd.github.io/CompSplat-page/)

---

## 📰 News

- **2026-08** Paper accepted to BMVC 2026.
- **2026-08** Code released.

## TODO

- [x] Release the main code (compression-aware training, rendering, evaluation)
- [x] Release the CoRe-NVS compression logs
- [ ] Release the CoRe-NVS compressed sequences (download link)
- [ ] Release pre-trained checkpoints

## Overview

Real-world videos are almost always lossily compressed, and the frame-wise
quality fluctuations that causes destabilise unposed 3D Gaussian Splatting:
densification and pruning treat every frame alike, and quality gaps between
neighbouring frames degrade feature matching and pose estimation.

We read the coding statistics every codec already exposes -- frame-level QP and
bits per frame -- turn them into a frame confidence, and use it to modulate the
densification and pruning thresholds per frame (Sec. 4.2) and to down-weight
views whose correspondences degraded under compression (Sec. 4.3). The
implementation builds on [LongSplat](https://github.com/NVlabs/LongSplat);
`train.py` without `--compression_aware` is the LongSplat baseline.

## Installation

All experiments run on a single NVIDIA RTX 3080, inside a prebuilt image that
already carries PyTorch 2.5.1 + CUDA 12.1 and the compiled CUDA extensions
(`diff-gaussian-rasterization`, `simple-knn`, `fused-ssim`, `torch_scatter`).

```bash
git clone --recursive https://github.com/hojunking/CompSplat.git && cd CompSplat
docker pull hojunqueen/longsplat:1014
```

`--recursive` matters: the MASt3R submodule is imported from `submodules/mast3r`
at runtime. Its checkpoint (2.7 GB) downloads automatically on the first run.

`scripts/run_docker.sh` mounts the repository at `/workdir` and pins one GPU per
container, so two methods can train side by side:

```bash
GPU=0 bash scripts/run_docker.sh bash -c "METHOD=ours     bash scripts/train_free.sh"
GPU=1 bash scripts/run_docker.sh bash -c "METHOD=baseline bash scripts/train_free.sh"
```

Set `SUBMODULES=` if the submodules live outside the repository, and `DATA_DIR=`
if `data/` contains symlinks into another filesystem.

To build an environment yourself instead, `Dockerfile` has the base image and
`requirements.txt` / `submodules.sh` the remaining dependencies. Install PyTorch
first: `torch_scatter` and the three CUDA extensions compile against it, and
`nvcc` has to match the CUDA version PyTorch was built with.

Optionally compile the CUDA kernels for RoPE (as in CroCo v2), which speeds up
MASt3R matching:

```bash
cd submodules/mast3r/dust3r/croco/models/curope/
python setup.py build_ext --inplace && cd ../../../../../../
```

## Data preparation

```
data/
├── free/<scene>/{images,sparse}                             # original frames, evaluation GT
├── tnt/<scene>/{images,sparse}
├── hike/<scene>/{images_4,sparse}
└── core_nvs/<dataset>/<codec>/<qp>/<scene>/{images,sparse}   # compressed inputs
```

`<codec>` is `h264`, `h265` or `vvc`; `<qp>` is `qp27`, `qp37` or `qp47`. Models
train on the compressed frames and are evaluated against the original
uncompressed ones.

CoRe-NVS ships as one archive per dataset, each extracting into the tree above.
**The download link is not up yet** -- see the TODO. Once it is:

```bash
tar -I zstd -xf core_nvs_free.tar.zst -C data/
```

Until then the benchmark can be rebuilt from the original datasets: the
uncompressed sources come from the original releases of
[Free](https://www.dropbox.com/sh/jmfao2c4dp9usji/AAC7Ydj6rrrhy1-VvlAVjyE_a?dl=0),
[Hike](https://drive.google.com/drive/folders/1kGY-VijIbXNsNb7ghEywi1fvkH4BaIEz?usp=share_link)
and Tanks and Temples (as preprocessed by
[NoPe-NeRF](https://github.com/ActiveVisionLab/nope-nerf/?tab=readme-ov-file#Data)).
Re-encoding and log export use
[video-codec-compression-suite](https://github.com/hojunking/video-codec-compression-suite),
which runs one input through several codecs and QP levels and exports a
normalised per-frame CSV for each.

## Compression logs

`comp_log/<dataset>/<codec>/<scene>_<qp>.csv` holds one row per coded frame.
Four columns drive the method -- `Global_Frame_ID`, `Is_Test`, `qp` and `Bits`
-- and the rest is raw encoder output, kept for reference.

```bash
python scripts/check_comp_log.py --dataset free --codec h265 --qp qp37   # validate
python scripts/make_comp_log.py --frames data/free/grass/images \
    --out comp_log/free/h265/grass_qp37.csv --qp 37                      # or generate
```

`check_comp_log.py` compares a log against the frames on disk and against the
hold-out the data loader applies, and should be run once per dataset/codec/QP
combination before training it; `make_comp_log.py` re-encodes a frame directory
with x265 and keeps only the CSV, for sequences of your own.

## Training

Each script runs training, rendering and evaluation in sequence.

```bash
METHOD=ours     bash scripts/train_free.sh    # CompSplat
METHOD=baseline bash scripts/train_free.sh    # LongSplat, same data

CODEC=vvc QP=qp27 SCENES="grass lab" METHOD=ours bash scripts/train_free.sh
METHOD=ours bash scripts/train_tnt.sh
METHOD=ours bash scripts/train_hike.sh
```

The equivalent single-scene commands:

```bash
python train.py --eval \
    -s data/core_nvs/free/h265/qp37/grass \
    -m outputs/free_h265_qp37_ours/grass \
    -r 2 --mode free --min_opacity 0.007 \
    --compression_aware \
    --comp_log_dir comp_log/free/h265 --scene_name grass --qp_level qp37

python render.py -m outputs/free_h265_qp37_ours/grass \
    --original_images_path data/free/grass/images
python metrics.py -m outputs/free_h265_qp37_ours/grass
python scripts/summarize_results.py outputs/free_h265_qp37_ours
```

Each model directory receives `compression_log.csv` (the confidences, the EMA
baseline, the thresholds applied and the anchor counts, one row per
compression-aware densification step) and `keypoint_match_log.csv` (MASt3R
keypoints, PnP inliers and the inlier ratio of Eq. 9).

## Configurations

| Flag | Default | Paper |
| --- | --- | --- |
| `--compression_aware` | off | enables CompSplat; without it, LongSplat baseline |
| `--comp_log_dir`, `--scene_name`, `--qp_level` | – | select the codec log |
| `--lambda_q` | 1.0 | `lambda^q`, QP confidence weight (Eq. 3) |
| `--lambda_b` | 0.5 | `lambda^b`, bitrate confidence weight (Eq. 3) |
| `--conf_momentum` | 0.95 | `beta`, EMA momentum of the frame confidence (Eq. 4) |
| `--eta` | 0.5 | drop-rate scaling of Quality Gap-aware Masking (Eq. 10) |
| `--min_opacity` | 0.005 | `omega_0`, base pruning threshold (Eq. 7) |
| `--densify_grad_threshold` | 0.0002 | `theta_0`, base densification threshold (Eq. 8) |
| `--comp_log_index` | `aligned` | `original` trusts the log's `Is_Test` column instead |
| `--debug_comp_log` | off | print the confidence and thresholds of every step |

Iterations per stage follow LongSplat: 400 local, 900 global, 10000 refinement.

## Citation

```bibtex
@article{song2026compsplat,
  title={CompSplat: Compression-aware 3D Gaussian splatting for real-world video},
  author={Song, Hojun and Choi, Heejung and Kim, Aro and Song, Chae-yeong and Kim, Gahyeon and Kim, Soo Ye and Lee, Jaehyup and Park, Sang-hyo},
  journal={arXiv preprint arXiv:2602.09816},
  year={2026}
}
```

## Acknowledgements

Built on [LongSplat](https://github.com/NVlabs/LongSplat). The renderer comes
from [3DGS](https://github.com/graphdeco-inria/gaussian-splatting) and the data
processing and visualisation code partially from
[Scaffold-GS](https://github.com/city-super/Scaffold-GS); pose estimation uses
[MASt3R](https://github.com/naver/mast3r). We thank all the authors for their
great repos.

## License

The LongSplat-derived code keeps its original NVIDIA license
([LICENSE.md](LICENSE.md)); the 3DGS-derived renderer keeps the Inria/MPII
license ([LICENSE_inria.md](LICENSE_inria.md)). CoRe-NVS is derived from Free,
Tanks and Temples and Hike; obtain the original datasets from their sources and
follow the terms there.
