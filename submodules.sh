#!/bin/bash
set -e
echo "=== Installing CUDA Extensions (submodules) ==="
# --no-build-isolation: each setup.py imports torch, which pip's isolated
# build environment does not have. Install torch before running this.

# Target architecture (RTX 3080/3090/A6000 = 8.6); adjust for your GPU.
export TORCH_CUDA_ARCH_LIST="8.6"

# 1️⃣ simple-knn
if [ -d "./submodules/simple-knn" ]; then
    echo "[1/3] Installing simple-knn..."
    pip install ./submodules/simple-knn --no-build-isolation --no-cache-dir --force-reinstall
else
    echo "[1/3] Skipped: ./submodules/simple-knn not found."
fi

# 2️⃣ diff-gaussian-rasterization
if [ -d "./submodules/diff-gaussian-rasterization" ]; then
    echo "[2/3] Installing diff-gaussian-rasterization..."
    pip install ./submodules/diff-gaussian-rasterization --no-build-isolation --no-cache-dir --force-reinstall
else
    echo "[2/3] Skipped: ./submodules/diff-gaussian-rasterization not found."
fi

# 3️⃣ fused-ssim (CUDA Extension)
if [ -d "./submodules/fused-ssim" ]; then
    echo "[3/3] Installing fused-ssim..."
    rm -rf ./submodules/fused-ssim/build ~/.cache/torch_extensions
    pip install ./submodules/fused-ssim --no-build-isolation --no-cache-dir --force-reinstall -v
else
    echo "[3/3] Skipped: ./submodules/fused-ssim not found."
fi

echo "=== All submodules installed successfully! ==="
