#!/bin/bash
set -e

CLI_PATH="./build/bin/conquer-opt"
MODEL="examples/ResNet-18/model.mlir" 
DATA_DIR="dataset_splits"
TEST_INPUTS="${DATA_DIR}/final_test"
TARGET="iree-llvm-cpu"
OUT_DIR="ga_output_artifact"

ARGS=("$@")

GENS=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --gens)
      shift
      while [[ $# -gt 0 && ! $1 == --* ]]; do
        GENS="$GENS $1"
        shift
      done
      ;;
    *)
      shift
      ;;
  esac
done

BENCHMARK_INPUT=$(ls ${DATA_DIR}/calib/*.npy | head -n 1)

echo "========================================"
echo "Evaluating Compiled CONQuER Models"
echo "========================================"

echo "[*] Triggering Compilation Script for requested generations..."
./scripts/02_compile_policies.sh "${ARGS[@]}"

echo ""
echo "[*] Beginning Evaluation..."

evaluate_bin() {
    local bin_file=$1
    local prefix=$2
    
    echo ""
    echo "----------------------------------------"
    echo "Evaluating: $prefix"
    echo "----------------------------------------"
    
    local bench_json="${OUT_DIR}/benchmark_${prefix}.json"
    local results_txt="${OUT_DIR}/predictions_${prefix}.txt"
    
    echo "  -> Benchmarking Hardware Latency..."
    $CLI_PATH benchmark-precompiled \
        -m $MODEL \
        -c "$bin_file" \
        -t $TARGET \
        -i "$BENCHMARK_INPUT" \
        --warmup 10 \
        --iterations 100 \
        --json-out "$bench_json"

    echo "  -> Running Final Test Set for Accuracy..."
    $CLI_PATH run-precompiled \
        -m $MODEL \
        -c "$bin_file" \
        -t $TARGET \
        -i "$TEST_INPUTS" \
        -o "$results_txt"
        
    echo "  -> Saved benchmark to $bench_json"
    echo "  -> Saved predictions to $results_txt"
}

for bin_file in ${OUT_DIR}/compiled_final_*.bin; do
    if [ -f "$bin_file" ]; then
        prefix=$(basename "$bin_file" .bin | sed 's/compiled_//')
        evaluate_bin "$bin_file" "$prefix"
    fi
done

for g in $GENS; do
    for bin_file in ${OUT_DIR}/compiled_gen${g}_*.bin; do
        if [ -f "$bin_file" ]; then
            prefix=$(basename "$bin_file" .bin | sed 's/compiled_//')
            evaluate_bin "$bin_file" "$prefix"
        fi
    done
done

echo ""
echo "========================================"
echo "All Evaluations Complete!"
echo "Check $OUT_DIR for benchmark JSONs and prediction text files."
echo "========================================"
