#!/bin/bash
# Package CoRe-NVS for distribution as one archive per dataset (free / tnt /
# hike). Each archive is self-contained: the compressed inputs, the original
# frames used as evaluation ground truth, and the per-frame codec logs.
#
#   bash scripts/package_dataset.sh /raid/core_nvs /raid/core_nvs_release
#
# Artefacts the training code never opens are stripped from the *compressed*
# inputs only (compress-o): COLMAP feature databases, pre-computed depth and
# alternate-resolution image copies. The original scenes (compress-x) are
# archived untouched, so COLMAP can still be re-run from them.

set -euo pipefail

SRC=${1:?usage: package_dataset.sh <core_nvs dir> <output dir>}
OUT=${2:?usage: package_dataset.sh <core_nvs dir> <output dir>}
THREADS=${THREADS:-8}
LEVEL=${LEVEL:-3}

# dataset name in the archive  ->  directory name under compress-o / compress-x
declare -A SOURCE_DIR=( [free]=free [tnt]=tnt [hike]=hike_half )

mkdir -p "${OUT}"

for ds in free tnt hike; do
    dir=${SOURCE_DIR[$ds]}
    if [ ! -d "${SRC}/compress-o/${dir}" ]; then
        echo "==> skipping ${ds}: ${SRC}/compress-o/${dir} not found"
        continue
    fi
    archive="${OUT}/core_nvs_${ds}.tar.zst"
    list=$(mktemp)
    echo "==> ${archive}"

    (
        cd "${SRC}"
        # Compressed inputs, minus the artefacts the code never reads. Only the
        # three codec directories: sibling folders hold other methods' outputs.
        for codec in h264 h265 vvc; do
            [ -d "compress-o/${dir}/${codec}" ] || continue
            find "compress-o/${dir}/${codec}" \
                -type d \( -name dpt -o -name images_2 -o -name images_4 \
                           -o -name sparse_prev -o -name stereo -o -name distorted \
                           -o -name colmap_undistorted \) -prune -o \
                \( -name database.db -o -name .DS_Store \) -prune -o -print
        done
        echo "compress-o/${dir}"
        # Original scenes and codec logs, untouched.
        [ -d "compress-x/${dir}" ] && find "compress-x/${dir}" -print
    ) | LC_ALL=C sort > "${list}"

    echo "    $(grep -c . "${list}") entries"
    # Rewrite the paths so the archive extracts straight into DATAROOT:
    #   compress-o/<dir>/...  ->  core_nvs/<ds>/...      (compressed inputs)
    #   compress-x/<dir>/...  ->  <ds>/...               (original frames)
    tar -C "${SRC}" --no-recursion -T "${list}" \
        --transform "s|^compress-o/${dir}|core_nvs/${ds}|" \
        --transform "s|^compress-x/${dir}|${ds}|" \
        --transform "s|^compress-o$||" --transform "s|^compress-x$||" \
        --use-compress-program "zstd -T${THREADS} -${LEVEL}" -cf "${archive}"
    rm -f "${list}"

    ls -l "${archive}" | awk '{printf "    %.1f GB\n", $5/1073741824}'
done

cd "${OUT}"
sha256sum core_nvs_*.tar.zst > SHA256SUMS
echo
echo "packaged into ${OUT}:"
ls -la "${OUT}"
echo
echo "extract with:  tar -I zstd -xf core_nvs_free.tar.zst -C data/"
