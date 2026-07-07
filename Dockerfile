FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

ARG ENABLE_CUDA=OFF
ARG ENABLE_ROCM=OFF
ARG ENABLE_VULKAN=OFF

RUN apt-get update && apt-get install -y \
    build-essential \
    ninja-build \
    cmake \
    clang \
    lld \
    git \
    python3 \
    python3-pip \
    python3-venv \
    graphviz \
    && rm -rf /var/lib/apt/lists/*

RUN if [ "$ENABLE_CUDA" = "ON" ]; then \
    apt-get update && apt-get install -y nvidia-cuda-toolkit && rm -rf /var/lib/apt/lists/*; \
    fi

RUN if [ "$ENABLE_ROCM" = "ON" ]; then \
    apt-get update && apt-get install -y rocm-dev && rm -rf /var/lib/apt/lists/*; \
    fi

RUN if [ "$ENABLE_VULKAN" = "ON" ]; then \
    apt-get update && apt-get install -y libvulkan-dev vulkan-tools && rm -rf /var/lib/apt/lists/*; \
    fi

WORKDIR /app

COPY requirements.txt .

RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY conquer-opt conquer-opt
COPY CMakeLists.txt CMakeLists.txt

RUN cmake -G Ninja \
    -S conquer-opt \
    -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=clang \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DCONQUER_ENABLE_IREE=ON \
    -DIREE_INPUT_ONNX=ON \
    -DCONQUER_BACKEND_CUDA=${ENABLE_CUDA} \
    -DCONQUER_BACKEND_ROCM=${ENABLE_ROCM} \
    -DCONQUER_BACKEND_VULKAN=${ENABLE_VULKAN} \
    && cmake --build build --target conquer-opt -j $(nproc)

COPY . .

CMD ["/bin/bash"]
