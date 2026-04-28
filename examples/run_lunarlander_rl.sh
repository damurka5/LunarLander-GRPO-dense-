set -euo pipefail

TRACE_SHELL="${TRACE_SHELL:-false}"
if [[ "$TRACE_SHELL" == "true" ]]; then
  set -x
fi

PROJECT_NAME="${PROJECT_NAME:-SimpleVLA-RL}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-lunarlander_comparison}"
CKPT_PATH="${CKPT_PATH:-checkpoints}"
NUM_GPUS="${NUM_GPUS:-0}"
NUM_NODES="${NUM_NODES:-1}"
RUN_PROFILE="${RUN_PROFILE:-${ABLATION:-phase_sparse_no_limit_smooth}}"
AUDIT_ENABLED="${AUDIT_ENABLED:-true}"
AUDIT_MAX_TRAIN_EPISODES="${AUDIT_MAX_TRAIN_EPISODES:-128}"
AUDIT_MAX_VAL_EPISODES="${AUDIT_MAX_VAL_EPISODES:-32}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-256}"
N_SAMPLES="${N_SAMPLES:-4}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-8}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-20}"
TEST_FREQ="${TEST_FREQ:-10}"
SAVE_FREQ="${SAVE_FREQ:-25}"
MAX_STEPS="${MAX_STEPS:-400}"
EVAL_DUMP_NUM_TRAJECTORIES="${EVAL_DUMP_NUM_TRAJECTORIES:-2}"
EVAL_DUMP_EVERY_N_VALIDATIONS="${EVAL_DUMP_EVERY_N_VALIDATIONS:-1}"
EVAL_DUMP_ON_FINAL_VALIDATION="${EVAL_DUMP_ON_FINAL_VALIDATION:-true}"
TRAINER_LOGGER="${TRAINER_LOGGER:-['console','tensorboard']}"
TRAINER_VERBOSE="${TRAINER_VERBOSE:-true}"
TRAINER_PRINT_CONFIG="${TRAINER_PRINT_CONFIG:-true}"
TRAINER_RAY_LOG_TO_DRIVER="${TRAINER_RAY_LOG_TO_DRIVER:-true}"
TRAINER_PROGRESS_BAR="${TRAINER_PROGRESS_BAR:-true}"
TRAINER_PROGRESS_BAR_REFRESH_SECS="${TRAINER_PROGRESS_BAR_REFRESH_SECS:-1.0}"
TRAINER_METRIC_LOG_EVERY_N_STEPS="${TRAINER_METRIC_LOG_EVERY_N_STEPS:-1}"
AUTO_TENSORBOARD="${AUTO_TENSORBOARD:-false}"
TENSORBOARD_HOST="${TENSORBOARD_HOST:-127.0.0.1}"
TENSORBOARD_PORT="${TENSORBOARD_PORT:-6006}"
INIT_POLICY_PATH="${INIT_POLICY_PATH:-}"

APPROACH_STEP_LIMIT="${APPROACH_STEP_LIMIT:-120}"
ALIGN_STEP_LIMIT="${ALIGN_STEP_LIMIT:-100}"
DESCEND_STEP_LIMIT="${DESCEND_STEP_LIMIT:-100}"
TOUCHDOWN_STEP_LIMIT="${TOUCHDOWN_STEP_LIMIT:-80}"
APPROACH_REWARD_PATIENCE="${APPROACH_REWARD_PATIENCE:-40}"
ALIGN_REWARD_PATIENCE="${ALIGN_REWARD_PATIENCE:-35}"
DESCEND_REWARD_PATIENCE="${DESCEND_REWARD_PATIENCE:-30}"
TOUCHDOWN_REWARD_PATIENCE="${TOUCHDOWN_REWARD_PATIENCE:-20}"
PHASE_REWARD_GROWTH_EPS="${PHASE_REWARD_GROWTH_EPS:-0.01}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PY_EXECUTABLE="$("$PYTHON_BIN" -c 'import sys; print(sys.executable)' 2>/dev/null || true)"
if [[ "$PY_EXECUTABLE" == *" "* ]]; then
  SHIM_DIR="${LUNARLANDER_PYTHON_SHIM_DIR:-/tmp/lunarlander-python-bin}"
  mkdir -p "$SHIM_DIR"
  rm -f "$SHIM_DIR/python3"
  cat > "$SHIM_DIR/python3" <<EOF
#!/bin/bash
exec "$PY_EXECUTABLE" "\$@"
EOF
  chmod +x "$SHIM_DIR/python3"
  PYTHON_BIN="$SHIM_DIR/python3"
  export PYTHONEXECUTABLE="$PYTHON_BIN"
  echo "Using no-spaces Python wrapper for Ray: $PYTHON_BIN -> $PY_EXECUTABLE"
else
  unset PYTHONEXECUTABLE || true
fi

RAY_VERSION="$("$PYTHON_BIN" -c 'import ray; print(ray.__version__)' 2>/dev/null || true)"
if [[ "$RAY_VERSION" != "2.10.0" ]]; then
  echo "Expected ray==2.10.0 for local LunarLander runs, found '${RAY_VERSION:-missing}'."
  echo "Run: $PYTHON_BIN -m pip install 'ray[default]==2.10.0'"
  exit 1
fi

if ! "$PYTHON_BIN" -c 'import hydra, omegaconf, ray, torch, tensordict, gymnasium' >/dev/null 2>&1; then
  echo "The selected Python runtime is missing one or more LunarLander dependencies."
  echo "Run: $PYTHON_BIN -m pip install -r requirements-lunarlander.txt"
  exit 1
fi

if [[ "$TRAINER_LOGGER" == *"tensorboard"* ]]; then
  if ! "$PYTHON_BIN" -c 'from torch.utils.tensorboard import SummaryWriter' >/dev/null 2>&1; then
    ORIGINAL_TRAINER_LOGGER="$TRAINER_LOGGER"
    TRAINER_LOGGER="$(TRAINER_LOGGER="$TRAINER_LOGGER" "$PYTHON_BIN" - <<'PY'
import ast
import os

loggers = ast.literal_eval(os.environ["TRAINER_LOGGER"])
if isinstance(loggers, str):
    loggers = [loggers]
loggers = [logger for logger in loggers if logger != "tensorboard"]
if not loggers:
    loggers = ["local"]
print(repr(loggers))
PY
)"
    echo "TensorBoard logging requested but unavailable in the selected Python runtime."
    echo "Falling back from $ORIGINAL_TRAINER_LOGGER to $TRAINER_LOGGER"
    echo "Install with: $PYTHON_BIN -m pip install tensorboard"
    echo "Until that package is installed, http://$TENSORBOARD_HOST:$TENSORBOARD_PORT will stay empty for this run."
  fi
fi

if [[ "$TRAINER_PROGRESS_BAR" == "true" && "$TRAINER_RAY_LOG_TO_DRIVER" != "true" ]]; then
  echo "Progress bar is enabled, but Ray stdout forwarding is disabled."
  echo "Set TRAINER_RAY_LOG_TO_DRIVER=true to see the tqdm bar in the terminal."
fi

SMOOTH_WEIGHT=0.0
PHASE_LIMIT_MODE=none
PHASE_LIMIT_ENABLED=false
REWARD_MODE=lunarlander_phase_sparse
REWARD_FAMILY=phase_sparse
W_ENV=0.0
W_SUB=0.0
W_PROG=1.0
W_FINAL=1.0
MICRO_050=0.0
MICRO_035=0.0
WARM_START=false
WARM_START_SOURCE=null
SMOOTH_ENABLED_FLAG=true

case "$RUN_PROFILE" in
  env_usual)
    REWARD_MODE=lunarlander_env
    REWARD_FAMILY=env_usual
    W_ENV=1.0
    W_SUB=0.0
    W_PROG=0.0
    SMOOTH_WEIGHT=0.0
    W_FINAL=0.0
    ;;
  binary_scratch|terminal_only)
    REWARD_MODE=lunarlander_binary
    REWARD_FAMILY=binary_success
    W_ENV=0.0
    W_SUB=0.0
    W_PROG=0.0
    SMOOTH_WEIGHT=0.0
    W_FINAL=1.0
    ;;
  binary_warmstart)
    REWARD_MODE=lunarlander_binary
    REWARD_FAMILY=binary_success
    W_ENV=0.0
    W_SUB=0.0
    W_PROG=0.0
    SMOOTH_WEIGHT=0.0
    W_FINAL=1.0
    WARM_START=true
    ;;
  phase_sparse_no_limit_smooth|terminal_smooth)
    REWARD_MODE=lunarlander_phase_sparse
    REWARD_FAMILY=phase_sparse
    W_ENV=0.0
    W_SUB=0.0
    W_PROG=1.0
    SMOOTH_WEIGHT=0.002
    W_FINAL=1.0
    ;;
  phase_sparse_no_limit_no_smooth|terminal_sub_prog)
    REWARD_MODE=lunarlander_phase_sparse
    REWARD_FAMILY=phase_sparse
    W_ENV=0.0
    W_SUB=0.0
    W_PROG=1.0
    SMOOTH_WEIGHT=0.0
    W_FINAL=1.0
    ;;
  phase_sparse_step_limit_smooth)
    REWARD_MODE=lunarlander_phase_sparse
    REWARD_FAMILY=phase_sparse
    W_ENV=0.0
    W_SUB=0.0
    W_PROG=1.0
    SMOOTH_WEIGHT=0.002
    W_FINAL=1.0
    PHASE_LIMIT_MODE=step_limit
    PHASE_LIMIT_ENABLED=true
    ;;
  phase_sparse_step_limit_no_smooth)
    REWARD_MODE=lunarlander_phase_sparse
    REWARD_FAMILY=phase_sparse
    W_ENV=0.0
    W_SUB=0.0
    W_PROG=1.0
    SMOOTH_WEIGHT=0.0
    W_FINAL=1.0
    PHASE_LIMIT_MODE=step_limit
    PHASE_LIMIT_ENABLED=true
    ;;
  phase_sparse_reward_limit_smooth)
    REWARD_MODE=lunarlander_phase_sparse
    REWARD_FAMILY=phase_sparse
    W_ENV=0.0
    W_SUB=0.0
    W_PROG=1.0
    SMOOTH_WEIGHT=0.002
    W_FINAL=1.0
    PHASE_LIMIT_MODE=reward_plateau
    PHASE_LIMIT_ENABLED=true
    ;;
  phase_sparse_reward_limit_no_smooth)
    REWARD_MODE=lunarlander_phase_sparse
    REWARD_FAMILY=phase_sparse
    W_ENV=0.0
    W_SUB=0.0
    W_PROG=1.0
    SMOOTH_WEIGHT=0.0
    W_FINAL=1.0
    PHASE_LIMIT_MODE=reward_plateau
    PHASE_LIMIT_ENABLED=true
    ;;
  dense_shaped|full)
    REWARD_MODE=lunarlander_shaped
    REWARD_FAMILY=dense_shaped
    W_ENV=0.0
    W_SUB=0.20
    W_PROG=0.40
    SMOOTH_WEIGHT=0.002
    W_FINAL=1.0
    MICRO_050=0.05
    MICRO_035=0.08
    ;;
  dense_only)
    REWARD_MODE=lunarlander_shaped
    REWARD_FAMILY=dense_shaped
    W_ENV=0.0
    W_SUB=0.20
    W_PROG=0.40
    SMOOTH_WEIGHT=0.002
    W_FINAL=0.0
    MICRO_050=0.05
    MICRO_035=0.08
    ;;
  *)
    echo "Unknown RUN_PROFILE: $RUN_PROFILE"
    exit 1
    ;;
esac

if [[ "$WARM_START" == "true" ]]; then
  if [[ -z "$INIT_POLICY_PATH" ]]; then
    echo "RUN_PROFILE=$RUN_PROFILE requires INIT_POLICY_PATH"
    exit 1
  fi
  WARM_START_SOURCE="$INIT_POLICY_PATH"
fi
if [[ "$SMOOTH_WEIGHT" == "0.0" ]]; then
  SMOOTH_ENABLED_FLAG=false
fi

RUN_NAME="${EXPERIMENT_NAME}_${RUN_PROFILE}"
RUN_DIR="$CKPT_PATH/$PROJECT_NAME/$RUN_NAME"

maybe_launch_tensorboard() {
  if [[ "$AUTO_TENSORBOARD" != "true" ]]; then
    return
  fi
  if [[ "$TRAINER_LOGGER" != *"tensorboard"* ]]; then
    return
  fi
  if ! "$PYTHON_BIN" -c 'import tensorboard' >/dev/null 2>&1; then
    echo "TensorBoard auto-launch requested but the Python runtime does not provide the tensorboard package."
    echo "Install with: $PYTHON_BIN -m pip install tensorboard"
    return
  fi

  if TENSORBOARD_HOST="$TENSORBOARD_HOST" TENSORBOARD_PORT="$TENSORBOARD_PORT" "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
import os
import socket

host = os.environ["TENSORBOARD_HOST"]
port = int(os.environ["TENSORBOARD_PORT"])
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(0.25)
try:
    raise SystemExit(0 if sock.connect_ex((host, port)) == 0 else 1)
finally:
    sock.close()
PY
  then
    echo "TensorBoard already available at http://$TENSORBOARD_HOST:$TENSORBOARD_PORT"
    return
  fi

  mkdir -p "$CKPT_PATH/$PROJECT_NAME"
  TENSORBOARD_LOG_PATH="$CKPT_PATH/$PROJECT_NAME/tensorboard_${TENSORBOARD_PORT}.log"
  nohup "$PYTHON_BIN" -m tensorboard.main \
    --logdir "$CKPT_PATH/$PROJECT_NAME" \
    --host "$TENSORBOARD_HOST" \
    --port "$TENSORBOARD_PORT" \
    >"$TENSORBOARD_LOG_PATH" 2>&1 &
  echo "Started TensorBoard at http://$TENSORBOARD_HOST:$TENSORBOARD_PORT"
  echo "TensorBoard log: $TENSORBOARD_LOG_PATH"
}

maybe_launch_tensorboard

EXTRA_ARGS=()
if [[ -n "$INIT_POLICY_PATH" ]]; then
  EXTRA_ARGS+=("actor_rollout_ref.model.init_checkpoint_path=$INIT_POLICY_PATH")
fi
EXTRA_ARGS+=("comparison.warm_start_source=$WARM_START_SOURCE")

HYDRA_FULL_ERROR=1 "$PYTHON_BIN" -u -m verl.trainer.main_ppo \
  data.task_suite_name=lunarlander \
  data.filter_accuracy=False \
  data.filter_format=False \
  data.oversample_factor=1 \
  actor_rollout_ref.model.vla=lunarlander_mlp \
  actor_rollout_ref.model.path='unused_for_lunarlander' \
  actor_rollout_ref.model.action_token_len=1 \
  actor_rollout_ref.model.action_chunks_len=1 \
  actor_rollout_ref.model.hidden_size=128 \
  actor_rollout_ref.model.seed=0 \
  actor_rollout_ref.actor.strategy=fsdp \
  actor_rollout_ref.actor.optim.lr=3e-4 \
  actor_rollout_ref.actor.optim.warmup_style=constant \
  actor_rollout_ref.actor.ppo_mini_batch_size=256 \
  actor_rollout_ref.actor.ppo_micro_batch_size=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.entropy_coeff=0.01 \
  actor_rollout_ref.actor.ppo_epochs=2 \
  actor_rollout_ref.rollout.name=hf \
  actor_rollout_ref.rollout.task_suite_name=lunarlander \
  actor_rollout_ref.rollout.env_name=LunarLander-v3 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.do_sample=True \
  algorithm.adv_estimator=grpo \
  algorithm.kl_ctrl.kl_coef=0.0 \
  verifier.reward_coef=1.0 \
  reward.mode=$REWARD_MODE \
  reward.distribution_mode=last_token_per_step \
  reward.weights.env=$W_ENV \
  reward.weights.sub=$W_SUB \
  reward.weights.prog=$W_PROG \
  reward.weights.smooth=$SMOOTH_WEIGHT \
  reward.weights.final=$W_FINAL \
  reward.phase_thresholds.center_x_abs_for_align=0.30 \
  reward.phase_thresholds.center_x_abs_for_descend=0.25 \
  reward.phase_thresholds.center_x_abs_for_touchdown=0.18 \
  reward.phase_thresholds.angle_abs_for_descend=0.20 \
  reward.phase_thresholds.angle_abs_for_touchdown=0.12 \
  reward.phase_thresholds.height_for_descend=0.90 \
  reward.phase_thresholds.height_for_touchdown=0.35 \
  reward.phase_thresholds.horizontal_speed_abs_for_touchdown=0.25 \
  reward.phase_thresholds.vertical_speed_abs_for_touchdown=0.25 \
  reward.phase_thresholds.vertical_speed_min_for_descend=-0.10 \
  reward.phase_thresholds.descent_target_height=0.50 \
  reward.progress_rewards.enter_align=0.25 \
  reward.progress_rewards.enter_descend=0.30 \
  reward.progress_rewards.enter_touchdown=0.40 \
  reward.micro_progress_rewards.enter_x_corridor_050=$MICRO_050 \
  reward.micro_progress_rewards.enter_x_corridor_035=$MICRO_035 \
  reward.subgoal.deadband_eps=0.01 \
  reward.success.max_abs_x=0.25 \
  reward.success.max_abs_vx=0.25 \
  reward.success.max_abs_vy=0.25 \
  reward.success.max_abs_theta=0.18 \
  phase_curriculum.enabled=$PHASE_LIMIT_ENABLED \
  phase_curriculum.mode=$PHASE_LIMIT_MODE \
  phase_curriculum.apply_on_validation=False \
  phase_curriculum.reset_on_limit=True \
  phase_curriculum.step_limits.approach=$APPROACH_STEP_LIMIT \
  phase_curriculum.step_limits.align=$ALIGN_STEP_LIMIT \
  phase_curriculum.step_limits.descend=$DESCEND_STEP_LIMIT \
  phase_curriculum.step_limits.touchdown=$TOUCHDOWN_STEP_LIMIT \
  phase_curriculum.reward_limits.approach_patience=$APPROACH_REWARD_PATIENCE \
  phase_curriculum.reward_limits.align_patience=$ALIGN_REWARD_PATIENCE \
  phase_curriculum.reward_limits.descend_patience=$DESCEND_REWARD_PATIENCE \
  phase_curriculum.reward_limits.touchdown_patience=$TOUCHDOWN_REWARD_PATIENCE \
  phase_curriculum.reward_limits.growth_eps=$PHASE_REWARD_GROWTH_EPS \
  audit.enabled=$AUDIT_ENABLED \
  audit.max_train_episodes=$AUDIT_MAX_TRAIN_EPISODES \
  audit.max_val_episodes=$AUDIT_MAX_VAL_EPISODES \
  trainer.logger="$TRAINER_LOGGER" \
  trainer.verbose=$TRAINER_VERBOSE \
  trainer.print_config=$TRAINER_PRINT_CONFIG \
  trainer.ray_log_to_driver=$TRAINER_RAY_LOG_TO_DRIVER \
  trainer.progress_bar=$TRAINER_PROGRESS_BAR \
  trainer.progress_bar_refresh_secs=$TRAINER_PROGRESS_BAR_REFRESH_SECS \
  trainer.metric_log_every_n_steps=$TRAINER_METRIC_LOG_EVERY_N_STEPS \
  trainer.project_name=$PROJECT_NAME \
  trainer.experiment_name="$RUN_NAME" \
  trainer.default_local_dir="$RUN_DIR" \
  trainer.n_gpus_per_node=$NUM_GPUS \
  trainer.nnodes=$NUM_NODES \
  trainer.save_freq=$SAVE_FREQ \
  trainer.test_freq=$TEST_FREQ \
  trainer.total_epochs=$TOTAL_EPOCHS \
  trainer.val_only=False \
  trainer.val_before_train=True \
  actor_rollout_ref.rollout.max_steps=$MAX_STEPS \
  eval.dump_num_trajectories=$EVAL_DUMP_NUM_TRAJECTORIES \
  eval.dump_every_n_validations=$EVAL_DUMP_EVERY_N_VALIDATIONS \
  eval.dump_on_final_validation=$EVAL_DUMP_ON_FINAL_VALIDATION \
  data.num_trials_per_task=$NUM_TRIALS_PER_TASK \
  data.n_samples=$N_SAMPLES \
  data.train_batch_size=$TRAIN_BATCH_SIZE \
  data.val_batch_size=$VAL_BATCH_SIZE \
  comparison.reward_family=$REWARD_FAMILY \
  comparison.phase_limit_mode=$PHASE_LIMIT_MODE \
  comparison.smooth_enabled=$SMOOTH_ENABLED_FLAG \
  comparison.warm_start=$WARM_START \
  "${EXTRA_ARGS[@]}"
