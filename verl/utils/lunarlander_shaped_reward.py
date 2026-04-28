"""Reward shaping and phase-curriculum helpers for the LunarLander benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


APPROACH = 0
ALIGN = 1
DESCEND = 2
TOUCHDOWN = 3

PHASE_NAMES = {
    APPROACH: "APPROACH",
    ALIGN: "ALIGN",
    DESCEND: "DESCEND",
    TOUCHDOWN: "TOUCHDOWN",
}

REWARD_MODE_ENV = "lunarlander_env"
REWARD_MODE_BINARY = "lunarlander_binary"
REWARD_MODE_PHASE_SPARSE = "lunarlander_phase_sparse"
REWARD_MODE_PHASE_SHAPED = "lunarlander_shaped"
REWARD_MODE_BINARY_ALIAS = "terminal_only"
LUNARLANDER_STEP_REWARD_MODES = {
    REWARD_MODE_ENV,
    REWARD_MODE_BINARY,
    REWARD_MODE_PHASE_SPARSE,
    REWARD_MODE_PHASE_SHAPED,
    REWARD_MODE_BINARY_ALIAS,
}

PHASE_CURRICULUM_NONE = "none"
PHASE_CURRICULUM_STEP_LIMIT = "step_limit"
PHASE_CURRICULUM_REWARD_PLATEAU = "reward_plateau"
PHASE_STOP_REASON_STEP_LIMIT = "step_limit"
PHASE_STOP_REASON_REWARD_PLATEAU = "reward_plateau"

ACTION_TO_VECTOR = {
    0: np.array([0.0, 0.0], dtype=np.float32),
    1: np.array([-1.0, 0.0], dtype=np.float32),
    2: np.array([0.0, 1.0], dtype=np.float32),
    3: np.array([1.0, 0.0], dtype=np.float32),
}
PHASE_COMPARISON_EPS = 1e-6


def normalize_reward_mode(mode: str | None) -> str:
    if mode in (None, ""):
        return REWARD_MODE_PHASE_SHAPED
    if mode == REWARD_MODE_BINARY_ALIAS:
        return REWARD_MODE_BINARY
    return str(mode)


@dataclass
class LunarLanderRewardState:
    prev_phase: int | None = None
    prev_action: int | None = None
    visited_phases: set[int] = field(default_factory=set)
    visited_micro_progress: set[str] = field(default_factory=set)
    current_phase_step_count: int = 0
    current_phase_cumulative_reward: float = 0.0
    current_phase_best_reward: float = 0.0
    current_phase_steps_since_improvement: int = 0
    phase_stop_triggered: bool = False
    phase_stop_reason: str | None = None
    phase_stop_phase: int | None = None
    phase_stop_step: int | None = None


@dataclass
class LunarLanderRewardConfig:
    reward_mode: str = REWARD_MODE_PHASE_SHAPED
    w_env: float = 0.0
    w_sub: float = 0.20
    w_prog: float = 0.40
    w_smooth: float = 0.002
    w_final: float = 1.00
    center_x_abs_for_align: float = 0.30
    center_x_abs_for_descend: float = 0.25
    center_x_abs_for_touchdown: float = 0.18
    angle_abs_for_descend: float = 0.20
    angle_abs_for_touchdown: float = 0.12
    height_for_descend: float = 0.90
    height_for_touchdown: float = 0.35
    horizontal_speed_abs_for_touchdown: float = 0.25
    vertical_speed_abs_for_touchdown: float = 0.25
    vertical_speed_min_for_descend: float = -0.10
    descent_target_height: float = 0.50
    enter_align: float = 0.25
    enter_descend: float = 0.30
    enter_touchdown: float = 0.40
    enter_x_corridor_050: float = 0.05
    enter_x_corridor_035: float = 0.08
    deadband_eps: float = 0.01
    smoothness_mode: str = "vector_l2"
    switch_penalty: float = 0.10
    max_abs_x: float = 0.25
    max_abs_vx: float = 0.25
    max_abs_vy: float = 0.25
    max_abs_theta: float = 0.18

    @classmethod
    def from_config(cls, config: Any) -> "LunarLanderRewardConfig":
        reward_cfg = config.get("reward", config)
        weights = reward_cfg.get("weights", {})
        thresholds = reward_cfg.get("phase_thresholds", {})
        progress = reward_cfg.get("progress_rewards", {})
        micro_progress = reward_cfg.get("micro_progress_rewards", {})
        subgoal = reward_cfg.get("subgoal", {})
        smoothness = reward_cfg.get("smoothness", {})
        success = reward_cfg.get("success", {})
        return cls(
            reward_mode=normalize_reward_mode(reward_cfg.get("mode", REWARD_MODE_PHASE_SHAPED)),
            w_env=float(weights.get("env", 0.0)),
            w_sub=float(weights.get("sub", 0.20)),
            w_prog=float(weights.get("prog", 0.40)),
            w_smooth=float(weights.get("smooth", 0.002)),
            w_final=float(weights.get("final", 1.00)),
            center_x_abs_for_align=float(thresholds.get("center_x_abs_for_align", 0.30)),
            center_x_abs_for_descend=float(thresholds.get("center_x_abs_for_descend", 0.25)),
            center_x_abs_for_touchdown=float(thresholds.get("center_x_abs_for_touchdown", 0.18)),
            angle_abs_for_descend=float(thresholds.get("angle_abs_for_descend", 0.20)),
            angle_abs_for_touchdown=float(thresholds.get("angle_abs_for_touchdown", 0.12)),
            height_for_descend=float(thresholds.get("height_for_descend", 0.90)),
            height_for_touchdown=float(thresholds.get("height_for_touchdown", 0.35)),
            horizontal_speed_abs_for_touchdown=float(thresholds.get("horizontal_speed_abs_for_touchdown", 0.25)),
            vertical_speed_abs_for_touchdown=float(thresholds.get("vertical_speed_abs_for_touchdown", 0.25)),
            vertical_speed_min_for_descend=float(thresholds.get("vertical_speed_min_for_descend", -0.10)),
            descent_target_height=float(thresholds.get("descent_target_height", 0.50)),
            enter_align=float(progress.get("enter_align", 0.25)),
            enter_descend=float(progress.get("enter_descend", 0.30)),
            enter_touchdown=float(progress.get("enter_touchdown", 0.40)),
            enter_x_corridor_050=float(micro_progress.get("enter_x_corridor_050", 0.05)),
            enter_x_corridor_035=float(micro_progress.get("enter_x_corridor_035", 0.08)),
            deadband_eps=float(subgoal.get("deadband_eps", 0.01)),
            smoothness_mode=str(smoothness.get("mode", "vector_l2")),
            switch_penalty=float(smoothness.get("switch_penalty", 0.10)),
            max_abs_x=float(success.get("max_abs_x", 0.25)),
            max_abs_vx=float(success.get("max_abs_vx", 0.25)),
            max_abs_vy=float(success.get("max_abs_vy", 0.25)),
            max_abs_theta=float(success.get("max_abs_theta", 0.18)),
        )

    @property
    def uses_env_reward(self) -> bool:
        return self.reward_mode == REWARD_MODE_ENV and self.w_env != 0.0

    @property
    def uses_subgoal_reward(self) -> bool:
        return self.reward_mode == REWARD_MODE_PHASE_SHAPED and self.w_sub != 0.0

    @property
    def uses_progress_reward(self) -> bool:
        return self.reward_mode in {REWARD_MODE_PHASE_SPARSE, REWARD_MODE_PHASE_SHAPED} and self.w_prog != 0.0

    @property
    def uses_micro_progress_reward(self) -> bool:
        return self.reward_mode == REWARD_MODE_PHASE_SHAPED and self.w_prog != 0.0

    @property
    def uses_smoothness_reward(self) -> bool:
        return self.reward_mode in {REWARD_MODE_PHASE_SPARSE, REWARD_MODE_PHASE_SHAPED} and self.w_smooth != 0.0

    @property
    def uses_final_reward(self) -> bool:
        return self.reward_mode in {REWARD_MODE_BINARY, REWARD_MODE_PHASE_SPARSE, REWARD_MODE_PHASE_SHAPED} and self.w_final != 0.0


@dataclass
class LunarLanderPhaseCurriculumConfig:
    enabled: bool = False
    mode: str = PHASE_CURRICULUM_NONE
    apply_on_validation: bool = False
    reset_on_limit: bool = True
    approach_step_limit: int | None = None
    align_step_limit: int | None = None
    descend_step_limit: int | None = None
    touchdown_step_limit: int | None = None
    approach_reward_patience: int | None = None
    align_reward_patience: int | None = None
    descend_reward_patience: int | None = None
    touchdown_reward_patience: int | None = None
    reward_growth_eps: float = 0.01

    @classmethod
    def from_config(cls, config: Any) -> "LunarLanderPhaseCurriculumConfig":
        curriculum_cfg = config.get("phase_curriculum", {})
        step_limits = curriculum_cfg.get("step_limits", {})
        reward_limits = curriculum_cfg.get("reward_limits", {})
        mode = str(curriculum_cfg.get("mode", PHASE_CURRICULUM_NONE))
        enabled = bool(curriculum_cfg.get("enabled", False)) and mode != PHASE_CURRICULUM_NONE
        return cls(
            enabled=enabled,
            mode=mode,
            apply_on_validation=bool(curriculum_cfg.get("apply_on_validation", False)),
            reset_on_limit=bool(curriculum_cfg.get("reset_on_limit", True)),
            approach_step_limit=_optional_int(step_limits.get("approach")),
            align_step_limit=_optional_int(step_limits.get("align")),
            descend_step_limit=_optional_int(step_limits.get("descend")),
            touchdown_step_limit=_optional_int(step_limits.get("touchdown")),
            approach_reward_patience=_optional_int(reward_limits.get("approach_patience")),
            align_reward_patience=_optional_int(reward_limits.get("align_patience")),
            descend_reward_patience=_optional_int(reward_limits.get("descend_patience")),
            touchdown_reward_patience=_optional_int(reward_limits.get("touchdown_patience")),
            reward_growth_eps=float(reward_limits.get("growth_eps", 0.01)),
        )

    def applies_to_split(self, split: str) -> bool:
        if not self.enabled or self.mode == PHASE_CURRICULUM_NONE:
            return False
        return split != "val" or self.apply_on_validation

    def step_limit_for_phase(self, phase: int) -> int | None:
        return {
            APPROACH: self.approach_step_limit,
            ALIGN: self.align_step_limit,
            DESCEND: self.descend_step_limit,
            TOUCHDOWN: self.touchdown_step_limit,
        }.get(int(phase))

    def reward_patience_for_phase(self, phase: int) -> int | None:
        return {
            APPROACH: self.approach_reward_patience,
            ALIGN: self.align_reward_patience,
            DESCEND: self.descend_reward_patience,
            TOUCHDOWN: self.touchdown_reward_patience,
        }.get(int(phase))


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _as_obs_array(obs: Any) -> np.ndarray:
    if isinstance(obs, np.ndarray):
        return obs.astype(np.float32)
    return np.asarray(obs, dtype=np.float32)


def _parse_obs(obs: Any) -> tuple[float, float, float, float, float, float, float, float]:
    obs_arr = _as_obs_array(obs)
    if obs_arr.shape[-1] < 8:
        raise ValueError(f"Expected LunarLander observation with at least 8 values, got shape {obs_arr.shape}")
    x, y, vx, vy, theta, omega, left_leg, right_leg = obs_arr[:8]
    return float(x), float(y), float(vx), float(vy), float(theta), float(omega), float(left_leg), float(right_leg)


def classify_phase(obs, config: LunarLanderRewardConfig) -> int:
    x, y, vx, vy, theta, _omega, left_leg, right_leg = _parse_obs(obs)
    both_legs = left_leg > 0.5 and right_leg > 0.5
    near_touchdown_state = (
        y <= config.height_for_touchdown + PHASE_COMPARISON_EPS
        and abs(x) <= config.center_x_abs_for_touchdown + PHASE_COMPARISON_EPS
        and abs(theta) <= config.angle_abs_for_touchdown + PHASE_COMPARISON_EPS
        and abs(vx) <= config.horizontal_speed_abs_for_touchdown + PHASE_COMPARISON_EPS
        and abs(vy) <= config.vertical_speed_abs_for_touchdown + PHASE_COMPARISON_EPS
    )
    if both_legs or near_touchdown_state:
        return TOUCHDOWN
    if (
        y <= config.height_for_descend + PHASE_COMPARISON_EPS
        and abs(x) <= config.center_x_abs_for_descend + PHASE_COMPARISON_EPS
        and abs(theta) <= config.angle_abs_for_descend + PHASE_COMPARISON_EPS
        and vy <= config.vertical_speed_min_for_descend + PHASE_COMPARISON_EPS
    ):
        return DESCEND
    if abs(x) <= config.center_x_abs_for_align + PHASE_COMPARISON_EPS:
        return ALIGN
    return APPROACH


def stabilize_phase(raw_phase: int, prev_phase: int | None) -> int:
    if prev_phase is None:
        return int(raw_phase)
    return int(max(raw_phase, prev_phase))


def phase_threshold_dict(config: LunarLanderRewardConfig) -> dict[str, dict[str, Any]]:
    return {
        "APPROACH": {
            "default_fallback": 1.0,
            "description": "Active when ALIGN, DESCEND, and TOUCHDOWN conditions are not met.",
            "abs_x_gt": config.center_x_abs_for_align,
        },
        "ALIGN": {
            "abs_x_lte": config.center_x_abs_for_align,
            "description": "Centered enough to stop treating the state as APPROACH, but not yet descending cleanly.",
        },
        "DESCEND": {
            "y_lte": config.height_for_descend,
            "abs_x_lte": config.center_x_abs_for_descend,
            "abs_theta_lte": config.angle_abs_for_descend,
            "vy_lte": config.vertical_speed_min_for_descend,
        },
        "TOUCHDOWN": {
            "y_lte": config.height_for_touchdown,
            "abs_x_lte": config.center_x_abs_for_touchdown,
            "abs_theta_lte": config.angle_abs_for_touchdown,
            "abs_vx_lte": config.horizontal_speed_abs_for_touchdown,
            "abs_vy_lte": config.vertical_speed_abs_for_touchdown,
        },
    }


def _compute_subgoal_error(obs, phase: int, config: LunarLanderRewardConfig) -> float:
    x, y, vx, vy, theta, omega, _left_leg, _right_leg = _parse_obs(obs)
    if phase == APPROACH:
        error = abs(x) + 0.2 * abs(vx) + 0.1 * abs(theta)
    elif phase == ALIGN:
        error = 0.7 * abs(x) + 1.0 * abs(theta) + 0.3 * abs(omega)
    elif phase == DESCEND:
        error = 0.5 * abs(y - config.descent_target_height) + 1.0 * abs(vy) + 0.3 * abs(x)
    elif phase == TOUCHDOWN:
        error = 0.7 * abs(vx) + 1.0 * abs(vy) + 0.7 * abs(theta) + 0.3 * abs(omega)
    else:
        raise ValueError(f"Unknown phase: {phase}")
    return float(error)


def compute_subgoal_reward(
    obs,
    phase: int,
    config: LunarLanderRewardConfig,
    prev_obs=None,
    prev_phase: int | None = None,
) -> float:
    if prev_obs is None or prev_phase is None or prev_phase != phase:
        return 0.0
    current_error = _compute_subgoal_error(obs, phase, config)
    prev_error = _compute_subgoal_error(prev_obs, phase, config)
    delta = prev_error - current_error
    if abs(delta) < config.deadband_eps:
        return 0.0
    return float(np.clip(delta, -1.0, 1.0))


def compute_progress_reward(
    prev_phase: int | None,
    phase: int,
    config: LunarLanderRewardConfig,
    visited_phases: set[int] | None = None,
) -> float:
    if prev_phase is None or phase <= prev_phase:
        return 0.0
    if visited_phases is not None and phase in visited_phases:
        return 0.0
    progress_rewards = {
        ALIGN: config.enter_align,
        DESCEND: config.enter_descend,
        TOUCHDOWN: config.enter_touchdown,
    }
    return float(progress_rewards.get(phase, 0.0))


def compute_micro_progress_reward(
    obs,
    prev_obs,
    phase: int,
    config: LunarLanderRewardConfig,
    visited_micro_progress: set[str] | None = None,
) -> tuple[float, list[str]]:
    if phase != APPROACH:
        return 0.0, []
    if prev_obs is None:
        return 0.0, []
    x, _y, _vx, _vy, _theta, _omega, _left_leg, _right_leg = _parse_obs(obs)
    prev_x, _prev_y, _prev_vx, _prev_vy, _prev_theta, _prev_omega, _prev_left_leg, _prev_right_leg = _parse_obs(prev_obs)
    abs_x = abs(x)
    prev_abs_x = abs(prev_x)
    reward = 0.0
    triggered_events: list[str] = []
    thresholds = [
        ("enter_x_corridor_050", 0.50, config.enter_x_corridor_050),
        ("enter_x_corridor_035", 0.35, config.enter_x_corridor_035),
    ]
    for event_name, threshold, event_reward in thresholds:
        if event_reward <= 0.0:
            continue
        if abs_x >= threshold or prev_abs_x < threshold:
            continue
        if visited_micro_progress is not None and event_name in visited_micro_progress:
            continue
        triggered_events.append(event_name)
        reward += float(event_reward)
    return float(reward), triggered_events


def compute_smoothness_reward(prev_action: int | None, action: int, config: LunarLanderRewardConfig) -> float:
    if prev_action is None:
        return 0.0
    if config.smoothness_mode == "switch_penalty":
        return 0.0 if prev_action == action else -float(config.switch_penalty)
    if config.smoothness_mode != "vector_l2":
        raise NotImplementedError(f"Unsupported smoothness mode: {config.smoothness_mode}")
    prev_vec = ACTION_TO_VECTOR[int(prev_action)]
    cur_vec = ACTION_TO_VECTOR[int(action)]
    return -float(np.square(cur_vec - prev_vec).sum())


def infer_success(obs, info: dict | None, config: LunarLanderRewardConfig) -> bool:
    if info is not None:
        for key in ("is_success", "success", "landed"):
            if key in info:
                return bool(info[key])
    x, _y, vx, vy, theta, _omega, left_leg, right_leg = _parse_obs(obs)
    both_legs = left_leg > 0.5 and right_leg > 0.5
    return bool(
        both_legs
        and abs(x) <= config.max_abs_x
        and abs(vx) <= config.max_abs_vx
        and abs(vy) <= config.max_abs_vy
        and abs(theta) <= config.max_abs_theta
    )


def compute_final_reward(obs, terminated: bool, truncated: bool, info: dict | None, config: LunarLanderRewardConfig) -> float:
    if not (terminated or truncated):
        return 0.0
    return 1.0 if infer_success(obs, info, config) else 0.0


def update_phase_curriculum_state(
    reward_state: LunarLanderRewardState,
    phase: int,
    step_reward_total: float,
    curriculum_config: LunarLanderPhaseCurriculumConfig,
) -> dict[str, Any]:
    if reward_state.prev_phase != phase:
        reward_state.current_phase_step_count = 1
        reward_state.current_phase_cumulative_reward = float(step_reward_total)
        reward_state.current_phase_best_reward = float(step_reward_total)
        reward_state.current_phase_steps_since_improvement = 0
    else:
        reward_state.current_phase_step_count += 1
        reward_state.current_phase_cumulative_reward += float(step_reward_total)
        if reward_state.current_phase_cumulative_reward > reward_state.current_phase_best_reward + curriculum_config.reward_growth_eps:
            reward_state.current_phase_best_reward = float(reward_state.current_phase_cumulative_reward)
            reward_state.current_phase_steps_since_improvement = 0
        else:
            reward_state.current_phase_steps_since_improvement += 1

    decision = {
        "triggered": False,
        "reason": None,
        "phase": int(phase),
        "phase_name": PHASE_NAMES[int(phase)],
        "phase_step_count": int(reward_state.current_phase_step_count),
        "phase_cumulative_reward": float(reward_state.current_phase_cumulative_reward),
        "phase_best_reward": float(reward_state.current_phase_best_reward),
        "phase_steps_since_improvement": int(reward_state.current_phase_steps_since_improvement),
    }
    if not curriculum_config.enabled:
        return decision

    if curriculum_config.mode == PHASE_CURRICULUM_STEP_LIMIT:
        step_limit = curriculum_config.step_limit_for_phase(phase)
        if step_limit is not None and reward_state.current_phase_step_count >= step_limit:
            decision["triggered"] = True
            decision["reason"] = PHASE_STOP_REASON_STEP_LIMIT
    elif curriculum_config.mode == PHASE_CURRICULUM_REWARD_PLATEAU:
        patience = curriculum_config.reward_patience_for_phase(phase)
        if patience is not None and reward_state.current_phase_steps_since_improvement >= patience:
            decision["triggered"] = True
            decision["reason"] = PHASE_STOP_REASON_REWARD_PLATEAU
    return decision


def compute_step_reward(
    obs,
    prev_obs,
    action,
    prev_action,
    phase,
    prev_phase,
    terminated,
    truncated,
    info,
    config,
    visited_phases: set[int] | None = None,
    visited_micro_progress: set[str] | None = None,
    env_reward: float = 0.0,
):
    reward_config = config if isinstance(config, LunarLanderRewardConfig) else LunarLanderRewardConfig.from_config(config)
    success = bool((terminated or truncated) and infer_success(obs, info, reward_config))

    r_env = float(env_reward) if reward_config.uses_env_reward else 0.0
    r_sub = compute_subgoal_reward(obs, phase, reward_config, prev_obs=prev_obs, prev_phase=prev_phase) if reward_config.uses_subgoal_reward else 0.0
    r_prog = (
        compute_progress_reward(prev_phase, phase, reward_config, visited_phases=visited_phases)
        if reward_config.uses_progress_reward
        else 0.0
    )
    if reward_config.uses_micro_progress_reward:
        r_micro, micro_events = compute_micro_progress_reward(
            obs,
            prev_obs,
            phase,
            reward_config,
            visited_micro_progress=visited_micro_progress,
        )
    else:
        r_micro, micro_events = 0.0, []
    r_smooth = compute_smoothness_reward(prev_action, action, reward_config) if reward_config.uses_smoothness_reward else 0.0
    r_final = compute_final_reward(obs, terminated, truncated, info, reward_config) if reward_config.uses_final_reward else 0.0

    r_total = (
        reward_config.w_env * r_env
        + reward_config.w_sub * r_sub
        + reward_config.w_prog * (r_prog + r_micro)
        + reward_config.w_smooth * r_smooth
    )
    if terminated or truncated:
        r_total += reward_config.w_final * r_final

    return {
        "r_env": float(r_env),
        "r_sub": float(r_sub),
        "r_prog": float(r_prog),
        "r_micro": float(r_micro),
        "r_smooth": float(r_smooth),
        "r_final": float(r_final),
        "r_total": float(r_total),
        "phase": int(phase),
        "micro_events": micro_events,
        "success": success,
    }
