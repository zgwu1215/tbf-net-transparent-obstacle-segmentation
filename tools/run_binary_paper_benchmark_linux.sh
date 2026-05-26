#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

DATA_ROOT="${1:-}"
if [[ -z "$DATA_ROOT" ]]; then
  echo "Usage: bash tools/run_binary_paper_benchmark_linux.sh /path/to/Trans10K_cls12"
  exit 1
fi

export MPLBACKEND=Agg
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.hf_cache}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda}"
VIS_DEVICE="${VIS_DEVICE:-cpu}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
IMAGE_H="${IMAGE_H:-384}"
IMAGE_W="${IMAGE_W:-384}"
SEED="${SEED:-42}"
SCREEN_EPOCHS="${SCREEN_EPOCHS:-15}"
FORMAL_EPOCHS="${FORMAL_EPOCHS:-40}"
VAL_EVERY="${VAL_EVERY:-2}"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
AMP_FLAG="${AMP_FLAG:---amp}"

run_one() {
  local run_name="$1"
  local model_family="$2"
  local model_variant="$3"
  local epochs="$4"
  shift 4

  echo "========== running ${run_name} =========="
  "$PYTHON_BIN" tools/run_single_experiment.py \
    --run-name "$run_name" \
    --task binary \
    --model-family "$model_family" \
    --model-variant "$model_variant" \
    --data-root "$DATA_ROOT" \
    --epochs "$epochs" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --image-size "$IMAGE_H" "$IMAGE_W" \
    --device "$DEVICE" \
    --eval-device "$EVAL_DEVICE" \
    --vis-device "$VIS_DEVICE" \
    --val-every "$VAL_EVERY" \
    --seed "$SEED" \
    --num-samples "$NUM_SAMPLES" \
    $AMP_FLAG \
    "$@"
}

echo "========== Stage 1: quick screening =========="
run_one "paper_S0_tbfnet_${SCREEN_EPOCHS}ep" "mobile_trans_segnet" "fusion_edge_aux" "$SCREEN_EPOCHS" \
  --edge-weight 0.05 --edge-radius 2 --boundary-weight 2.0
run_one "paper_S1_baseline_${SCREEN_EPOCHS}ep" "legacy_mobilenet_aspp" "full" "$SCREEN_EPOCHS"
run_one "paper_S2_lraspp_mnv3_${SCREEN_EPOCHS}ep" "torchvision_lraspp_mnv3" "full" "$SCREEN_EPOCHS"
run_one "paper_S3_deeplab_mnv3_${SCREEN_EPOCHS}ep" "torchvision_deeplab_mnv3" "full" "$SCREEN_EPOCHS"
run_one "paper_S4_fcn_r50_${SCREEN_EPOCHS}ep" "torchvision_fcn_resnet50" "full" "$SCREEN_EPOCHS"
run_one "paper_S5_deeplab_r50_${SCREEN_EPOCHS}ep" "torchvision_deeplab_resnet50" "full" "$SCREEN_EPOCHS"
run_one "paper_S6_segformer_b0_${SCREEN_EPOCHS}ep" "hf_segformer_b0" "full" "$SCREEN_EPOCHS"

"$PYTHON_BIN" tools/summarize_run_group.py \
  --task binary \
  --output-prefix "paper_screen_${SCREEN_EPOCHS}ep_summary" \
  --runs \
  "paper_S0_tbfnet_${SCREEN_EPOCHS}ep" \
  "paper_S1_baseline_${SCREEN_EPOCHS}ep" \
  "paper_S2_lraspp_mnv3_${SCREEN_EPOCHS}ep" \
  "paper_S3_deeplab_mnv3_${SCREEN_EPOCHS}ep" \
  "paper_S4_fcn_r50_${SCREEN_EPOCHS}ep" \
  "paper_S5_deeplab_r50_${SCREEN_EPOCHS}ep" \
  "paper_S6_segformer_b0_${SCREEN_EPOCHS}ep"

echo "========== Stage 2: formal comparison =========="
run_one "paper_F0_tbfnet_${FORMAL_EPOCHS}ep" "mobile_trans_segnet" "fusion_edge_aux" "$FORMAL_EPOCHS" \
  --edge-weight 0.05 --edge-radius 2 --boundary-weight 2.0
run_one "paper_F1_baseline_${FORMAL_EPOCHS}ep" "legacy_mobilenet_aspp" "full" "$FORMAL_EPOCHS"
run_one "paper_F2_lraspp_mnv3_${FORMAL_EPOCHS}ep" "torchvision_lraspp_mnv3" "full" "$FORMAL_EPOCHS"
run_one "paper_F3_deeplab_mnv3_${FORMAL_EPOCHS}ep" "torchvision_deeplab_mnv3" "full" "$FORMAL_EPOCHS"
run_one "paper_F4_fcn_r50_${FORMAL_EPOCHS}ep" "torchvision_fcn_resnet50" "full" "$FORMAL_EPOCHS"
run_one "paper_F5_deeplab_r50_${FORMAL_EPOCHS}ep" "torchvision_deeplab_resnet50" "full" "$FORMAL_EPOCHS"
run_one "paper_F6_segformer_b0_${FORMAL_EPOCHS}ep" "hf_segformer_b0" "full" "$FORMAL_EPOCHS"

"$PYTHON_BIN" tools/summarize_run_group.py \
  --task binary \
  --output-prefix "paper_formal_${FORMAL_EPOCHS}ep_summary" \
  --runs \
  "paper_F0_tbfnet_${FORMAL_EPOCHS}ep" \
  "paper_F1_baseline_${FORMAL_EPOCHS}ep" \
  "paper_F2_lraspp_mnv3_${FORMAL_EPOCHS}ep" \
  "paper_F3_deeplab_mnv3_${FORMAL_EPOCHS}ep" \
  "paper_F4_fcn_r50_${FORMAL_EPOCHS}ep" \
  "paper_F5_deeplab_r50_${FORMAL_EPOCHS}ep" \
  "paper_F6_segformer_b0_${FORMAL_EPOCHS}ep"

echo "Done."
echo "Screen summary: runs/paper_screen_${SCREEN_EPOCHS}ep_summary.md"
echo "Formal summary: runs/paper_formal_${FORMAL_EPOCHS}ep_summary.md"
