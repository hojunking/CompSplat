# CUDA 12.1 + nvcc, Ubuntu 22.04
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Seoul
WORKDIR /workspace

# 1. base dependencies
RUN apt-get update && apt-get install -y \
    python3.10 python3.10-dev python3.10-distutils python3-pip \
    git wget curl ninja-build build-essential cmake pkg-config \
    libgl1-mesa-glx libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# python3 -> python alias
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1
RUN update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# 2. up-to-date pip
RUN pip install --upgrade pip setuptools wheel

# 3. target GPU architecture (RTX 3080/3090/A6000 = 8.6)
ENV TORCH_CUDA_ARCH_LIST="8.6+PTX"

# 4. PyTorch (CUDA 12.1 wheel)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 5. remaining Python deps (run after mounting the repository).
#    torch_scatter and the CUDA submodules build against the installed torch,
#    so they need --no-build-isolation or a matching prebuilt wheel.
# RUN pip install torch_scatter -f https://data.pyg.org/whl/torch-2.5.1+cu121.html \
#     && pip install -r requirements.txt

# 6. CUDA submodules (run after mounting the repository)
# RUN bash submodules.sh
