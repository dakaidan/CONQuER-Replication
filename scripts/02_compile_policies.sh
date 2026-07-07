#!/bin/bash
set -e

CLI_PATH="./build/bin/conquer-opt"
MODEL="examples/ResNet-18/model.mlir" 
DATA_DIR="dataset_splits"
CALIB="${DATA_DIR}/calib"
TARGET="iree-llvm-cpu"
OUT_DIR="ga_output_artifact"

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
      echo "Unknown argument to compile script: $1"
      exit 1
      ;;
  esac
done

echo "========================================"
echo "Compiling GA Policies to IREE Modules"
echo "========================================"

compile_policy() {
    local policy_file=$1
    local out_bin=$2
    
    if [ ! -f "$policy_file" ]; then
        return
    fi

    echo "[*] Compiling: $policy_file -> $out_bin"
    $CLI_PATH compile \
        -m $MODEL \
        -c "$policy_file" \
        --calibration-inputs "$CALIB" \
        -t "$TARGET" \
        -o "$out_bin"
}

echo "--- Compiling Final Front ---"
for policy in ${OUT_DIR}/pareto_solution_*.json; do
    if [ -f "$policy" ]; then
        idx=$(echo "$policy" | grep -o -E '[0-9]+' | tail -1)
        out_bin="${OUT_DIR}/compiled_final_pareto_${idx}.bin"
        compile_policy "$policy" "$out_bin"
    fi
done

for policy in ${OUT_DIR}/surrogate_solution_*.json; do
    if [ -f "$policy" ]; then
        idx=$(echo "$policy" | grep -o -E '[0-9]+' | tail -1)
        out_bin="${OUT_DIR}/compiled_final_surrogate_${idx}.bin"
        compile_policy "$policy" "$out_bin"
    fi
done

for g in $GENS; do
    echo "--- Compiling Generation $g Front ---"
    gen_dir="${OUT_DIR}/generation_${g}"
    if [ -d "$gen_dir" ]; then
        for policy in ${gen_dir}/pareto_*.json; do
            if [ -f "$policy" ]; then
                idx=$(echo "$policy" | grep -o -E '[0-9]+' | tail -1)
                out_bin="${OUT_DIR}/compiled_gen${g}_pareto_${idx}.bin"
                compile_policy "$policy" "$out_bin"
            fi
        done
    else
        echo "[!] Warning: Directory $gen_dir not found. Did the GA reach generation $g?"
    fi
done

echo "========================================"
echo "Compilation Complete!"
echo "========================================"
