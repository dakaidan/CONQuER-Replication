#!/bin/bash
set -e

CLI_PATH="./build/conquer-opt"
MODEL="examples/ResNet-18/model.mlir" 
DATA_DIR="dataset_splits"
INPUTS="${DATA_DIR}/ga_eval"
CALIB="${DATA_DIR}/calib"
HW_PROFILE="hardware/intel_1145g7_cpu.json"
TARGET="iree-llvm-cpu"
OUT_DIR="ga_output_artifact"
POLICY_FILE="${OUT_DIR}/base_policy.json"
DRY_RUN_FILE="${OUT_DIR}/dry_run_quantised.mlir"

echo "========================================"
echo "Starting CONQuER GA Artifact Evaluation"
echo "========================================"

mkdir -p $OUT_DIR

echo ""
echo "[1/5] Generating Dataset Splits (ImageNet)..."
hf auth login --token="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"
python3 examples/Imagenet/inputs.py \
    --base_folder $DATA_DIR \
    --num_calib 32 \
    --num_eval 128 \
    --num_test 128

echo ""
echo "[2/5] Exporting PyTorch Model to MLIR..."
python3 examples/ResNet-18/model.py
mv model_tosa.mlir $MODEL

echo ""
echo "[3/5] Generating base policy..."
$CLI_PATH generate-policy -m $MODEL -o $POLICY_FILE

echo ""
echo "[4/5] Performing Dry-Run of Policy Application..."
$CLI_PATH apply-policy \
    -m $MODEL \
    -c $POLICY_FILE \
    --calibration-inputs $CALIB \
    -o $DRY_RUN_FILE
echo "  -> Dry run successful. Quantised MLIR saved to $DRY_RUN_FILE."


export CONQUER_TMPDIR="/tmp"
echo ""
echo "[5/5] Starting GA Search (10 generations)..."
python3 conquer-search/ga.py \
    --cli $CLI_PATH \
    --target $TARGET \
    --model $MODEL \
    --policy $POLICY_FILE \
    --hw $HW_PROFILE \
    --inputs $INPUTS \
    --calib $CALIB \
    --pop-size 48 \
    --offsprings 96 \
    --generations 10 \
    --out-dir $OUT_DIR

echo ""
echo "========================================"
echo "Search Complete! Results saved to $OUT_DIR"
echo "========================================"

