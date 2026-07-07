#!/bin/bash
set -e

RUN_TESTS=0
ENABLE_CUDA="OFF"
ENABLE_ROCM="OFF"
ENABLE_VULKAN="OFF" 

for arg in "$@"; do
    case $arg in
        --test) RUN_TESTS=1 ;;
        --cuda) ENABLE_CUDA="ON" ;;
        --rocm) ENABLE_ROCM="ON" ;;
        --vulkan) ENABLE_VULKAN="ON" ;;
        *) echo "Unknown parameter passed: $arg"; exit 1 ;;
    esac
done

echo "========================================"
echo "Initialising CONQuER Artifact..."
echo "========================================"
echo "Configuration:"
echo "  Tests:  $RUN_TESTS"
echo "  CUDA:   $ENABLE_CUDA"
echo "  ROCm:   $ENABLE_ROCM"
echo "  Vulkan: $ENABLE_VULKAN"
echo "========================================"

echo ""
echo "[1/3] Initialising git submodules..."
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "Git repository detected."
    git submodule update --init --recursive
else
    echo "Anonymous artifact detected (not a git repository)."

    mkdir -p conquer-opt/third_party

    if [ ! -d conquer-opt/third_party/iree/.git ]; then
        git clone https://github.com/iree-org/iree.git conquer-opt/third_party/iree
        git -C conquer-opt/third_party/iree checkout 51a03bcd7b8f6816e94a13b9ce756888ac4ce3b6
    fi
fi
git submodule update --init --recursive

echo ""
echo "[2/3] Building the Docker image (conquer:latest)..."
# We pass the build args into the Dockerfile
docker build \
    --build-arg ENABLE_CUDA=$ENABLE_CUDA \
    --build-arg ENABLE_ROCM=$ENABLE_ROCM \
    --build-arg ENABLE_VULKAN=$ENABLE_VULKAN \
    -t conquer:latest -f Dockerfile .

if [ "$RUN_TESTS" -eq 1 ]; then
    echo ""
    echo "[3/3] Building and Running the Test Docker image (conquer:test)..."
    docker run --rm conquer:latest /bin/bash -c "cmake --build build --target conquer_test -j \$(nproc) && ./build/tests/conquer_test"
else
    echo ""
    echo "[3/3] Skipping tests (--test not provided)."
fi

echo ""
echo "========================================"
echo "Initialisation Complete!"
echo "========================================"
echo "You can now start the interactive container using:"
echo "  docker run -it --rm conquer:latest"
