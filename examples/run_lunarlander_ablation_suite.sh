set -euo pipefail

TRACE_SHELL="${TRACE_SHELL:-false}"
if [[ "$TRACE_SHELL" == "true" ]]; then
  set -x
fi

PROJECT_NAME="${PROJECT_NAME:-SimpleVLA-RL}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-lunarlander_comparison_suite}"
CKPT_PATH="${CKPT_PATH:-checkpoints}"
NUM_GPUS="${NUM_GPUS:-0}"
NUM_NODES="${NUM_NODES:-1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
METRIC_KEY="${METRIC_KEY:-val/test_reward/success_rate}"
CHECKPOINT_MODE="${CHECKPOINT_MODE:-best_saved}"
POST_TRAIN_EVAL_ENABLED="${POST_TRAIN_EVAL_ENABLED:-true}"
POST_TRAIN_EVAL_MODE="${POST_TRAIN_EVAL_MODE:-latest_saved}"
POST_TRAIN_EVAL_OUTPUT_NAME="${POST_TRAIN_EVAL_OUTPUT_NAME:-post_train_checkpoint_eval.json}"
PROFILES="${PROFILES:-env_usual binary_scratch binary_warmstart phase_sparse_no_limit_smooth phase_sparse_no_limit_no_smooth phase_sparse_step_limit_smooth phase_sparse_step_limit_no_smooth phase_sparse_reward_limit_smooth phase_sparse_reward_limit_no_smooth}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RUN_DIRS=()
WARMSTART_PROFILE="binary_warmstart"
WARMSTART_CHECKPOINT="${INIT_POLICY_PATH:-}"

for RUN_PROFILE in $PROFILES; do
  RUN_INIT_POLICY_PATH=""
  if [[ "$RUN_PROFILE" == "$WARMSTART_PROFILE" && -z "$WARMSTART_CHECKPOINT" ]]; then
    BASELINE_RUN_DIR="$CKPT_PATH/$PROJECT_NAME/${EXPERIMENT_NAME}_env_usual"
    if ! WARMSTART_CHECKPOINT="$(
      PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
      "$PYTHON_BIN" "$REPO_ROOT/examples/select_lunarlander_checkpoint.py" \
        --run-dir "$BASELINE_RUN_DIR" \
        --mode "$CHECKPOINT_MODE" \
        --metric-key "$METRIC_KEY"
    )"; then
      echo "Failed to resolve a warm-start checkpoint from $BASELINE_RUN_DIR"
      exit 1
    fi
    if [[ -z "$WARMSTART_CHECKPOINT" ]]; then
      echo "Warm-start checkpoint resolver returned an empty path for $BASELINE_RUN_DIR"
      exit 1
    fi
  fi
  if [[ "$RUN_PROFILE" == "$WARMSTART_PROFILE" ]]; then
    RUN_INIT_POLICY_PATH="$WARMSTART_CHECKPOINT"
  fi

  PROJECT_NAME="$PROJECT_NAME" \
  EXPERIMENT_NAME="$EXPERIMENT_NAME" \
  CKPT_PATH="$CKPT_PATH" \
  NUM_GPUS="$NUM_GPUS" \
  NUM_NODES="$NUM_NODES" \
  PYTHON_BIN="$PYTHON_BIN" \
  RUN_PROFILE="$RUN_PROFILE" \
  INIT_POLICY_PATH="$RUN_INIT_POLICY_PATH" \
  bash "$REPO_ROOT/examples/run_lunarlander_rl.sh"

  RUN_DIR="$CKPT_PATH/$PROJECT_NAME/${EXPERIMENT_NAME}_${RUN_PROFILE}"
  if [[ "$POST_TRAIN_EVAL_ENABLED" == "true" ]]; then
    PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON_BIN" "$REPO_ROOT/examples/evaluate_lunarlander_checkpoint.py" \
      "$RUN_DIR" \
      --mode "$POST_TRAIN_EVAL_MODE" \
      --metric-key "$METRIC_KEY" \
      --output "$RUN_DIR/$POST_TRAIN_EVAL_OUTPUT_NAME"
  fi

  RUN_DIRS+=("$RUN_DIR")
done

PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
"$PYTHON_BIN" "$REPO_ROOT/examples/generate_lunarlander_report.py" \
  "${RUN_DIRS[@]}" \
  --output "$CKPT_PATH/$PROJECT_NAME/${EXPERIMENT_NAME}_report.md"
