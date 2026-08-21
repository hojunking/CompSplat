#!/bin/bash
# Run a CompSplat command inside the training container.
#
#   GPU=0 bash scripts/run_docker.sh METHOD=ours bash scripts/train_free.sh
#   GPU=1 bash scripts/run_docker.sh METHOD=baseline bash scripts/train_free.sh
#
# The repository is mounted at /workdir. Point SUBMODULES at a directory that
# holds the built submodules (in particular submodules/mast3r together with its
# MASt3R checkpoint) if they live outside this repository, and DATA_DIR at the
# dataset root if data/ contains symlinks into it.

set -eu

GPU=${GPU:-0}
IMAGE=${IMAGE:-hojunqueen/longsplat:1014}
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
SUBMODULES=${SUBMODULES:-${REPO}/submodules}
DATA_DIR=${DATA_DIR:-}
NAME=${NAME:-compsplat_gpu${GPU}}
SHM_SIZE=${SHM_SIZE:-16g}

# Fail early rather than half-way through a sweep: docker creates the mount
# point inside the repository, so a missing or emptied submodules directory
# only surfaces as "No module named 'mast3r'" once training starts.
if [ ! -d "${SUBMODULES}/mast3r" ]; then
    echo "error: ${SUBMODULES}/mast3r not found." >&2
    echo "       run 'git submodule update --init --recursive', or set SUBMODULES=<dir>." >&2
    exit 1
fi

MOUNTS=(-v "${REPO}:/workdir" -v "${SUBMODULES}:/workdir/submodules")
if [ -n "${DATA_DIR}" ]; then
    MOUNTS+=(-v "${DATA_DIR}:${DATA_DIR}:ro")
fi

exec docker run --rm \
    --name "${NAME}" \
    --gpus "\"device=${GPU}\"" \
    --shm-size="${SHM_SIZE}" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e MAST3R_CACHE_DIR="${MAST3R_CACHE_DIR:-tmp/cache_gpu${GPU}}" \
    "${MOUNTS[@]}" \
    -w /workdir \
    "${IMAGE}" "$@"
