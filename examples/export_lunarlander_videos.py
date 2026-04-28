from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verl.utils.lunarlander_checkpoint_eval import (
    _load_policy_from_checkpoint,
    load_json,
    select_checkpoint_for_evaluation,
)
from verl.utils.lunarlander_shaped_reward import (
    LunarLanderRewardConfig,
    LunarLanderRewardState,
    PHASE_NAMES,
    classify_phase,
    compute_step_reward,
    stabilize_phase,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render deterministic LunarLander rollout videos from a saved local run checkpoint."
    )
    parser.add_argument("--run-dir", required=True, type=Path, help="Run directory containing metrics and checkpoints.")
    parser.add_argument(
        "--mode",
        default="best_saved",
        choices=("best_saved", "latest_saved"),
        help="Checkpoint selection mode.",
    )
    parser.add_argument("--step", type=int, default=None, help="Explicit checkpoint step to render.")
    parser.add_argument(
        "--metric-key",
        default="val/test_reward/success_rate",
        help="Metric used when --mode=best_saved.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for MP4 files.")
    parser.add_argument("--fps", type=int, default=30, help="Video frames per second.")
    parser.add_argument("--num-success", type=int, default=2, help="Number of successful episodes to save.")
    parser.add_argument("--num-failure", type=int, default=2, help="Number of failed episodes to save.")
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Maximum eval seeds to scan. Defaults to all eval seeds in the config snapshot.",
    )
    return parser.parse_args()


def write_mp4(frames: list[np.ndarray], output_path: Path, fps: int) -> None:
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError("Install imageio video support with: python -m pip install 'imageio[ffmpeg]'") from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(output_path, fps=fps, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def rollout_episode(
    *,
    policy: torch.nn.Module,
    env_name: str,
    seed: int,
    max_steps: int,
    reward_config: LunarLanderRewardConfig,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    import gymnasium as gym

    env = gym.make(env_name, render_mode="rgb_array")
    obs, _info = env.reset(seed=seed)
    frames = [env.render()]
    reward_state = LunarLanderRewardState()
    actions: list[int] = []
    phases: list[str] = []
    cumulative_reward = 0.0
    success = False
    terminated = False
    truncated = False

    for step in range(max_steps):
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = policy(obs_tensor)
        action = int(torch.argmax(logits, dim=-1).item())

        next_obs, _env_reward, terminated_flag, truncated_flag, info = env.step(action)
        forced_truncated = bool(step == max_steps - 1 and not terminated_flag and not truncated_flag)
        step_terminated = bool(terminated_flag)
        step_truncated = bool(truncated_flag or forced_truncated)
        raw_phase = classify_phase(next_obs, reward_config)
        phase = stabilize_phase(raw_phase, reward_state.prev_phase)
        reward_dict = compute_step_reward(
            obs=next_obs,
            prev_obs=obs,
            action=action,
            prev_action=reward_state.prev_action,
            phase=phase,
            prev_phase=reward_state.prev_phase,
            terminated=step_terminated,
            truncated=step_truncated,
            info=info,
            config=reward_config,
            visited_phases=reward_state.visited_phases,
            visited_micro_progress=reward_state.visited_micro_progress,
        )

        frames.append(env.render())
        actions.append(action)
        phases.append(PHASE_NAMES[int(reward_dict["phase"])])
        cumulative_reward += float(reward_dict["r_total"])

        obs = next_obs
        reward_state.prev_action = action
        reward_state.prev_phase = phase
        reward_state.visited_phases.add(phase)
        reward_state.visited_micro_progress.update(reward_dict["micro_events"])
        success = bool(reward_dict["success"])
        terminated = step_terminated
        truncated = step_truncated
        if terminated or truncated:
            break

    env.close()
    final_obs = np.asarray(obs, dtype=np.float32)
    summary = {
        "seed": seed,
        "success": success,
        "terminated": terminated,
        "truncated": truncated,
        "crash": bool(terminated and not success),
        "episode_length": len(actions),
        "total_reward": cumulative_reward,
        "final_obs": {
            "x": float(final_obs[0]),
            "y": float(final_obs[1]),
            "vx": float(final_obs[2]),
            "vy": float(final_obs[3]),
            "theta": float(final_obs[4]),
            "omega": float(final_obs[5]),
        },
        "phase_counts": {phase: phases.count(phase) for phase in sorted(set(phases))},
        "micro_progress_events": sorted(reward_state.visited_micro_progress),
        "action_switches": sum(1 for prev_action, cur_action in zip(actions[:-1], actions[1:]) if prev_action != cur_action),
    }
    return frames, summary


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    output_dir = args.output_dir or run_dir / "videos"
    config = load_json(run_dir / "run_config_snapshot.json")
    eval_cfg = config.get("eval", {})
    rollout_cfg = config.get("actor_rollout_ref", {}).get("rollout", {})
    seeds = list(eval_cfg.get("seed_list", []))
    if not seeds:
        raise ValueError(f"No eval.seed_list found in {run_dir / 'run_config_snapshot.json'}")
    if args.max_episodes is not None:
        seeds = seeds[: args.max_episodes]

    selection = select_checkpoint_for_evaluation(
        run_dir=run_dir,
        mode=args.mode,
        metric_key=args.metric_key,
        explicit_step=args.step,
    )
    policy = _load_policy_from_checkpoint(selection.checkpoint_path)
    reward_config = LunarLanderRewardConfig.from_config(config)
    env_name = rollout_cfg.get("env_name", "LunarLander-v3")
    max_steps = int(rollout_cfg.get("max_steps", 400))

    saved_success = 0
    saved_failure = 0
    manifest: list[dict[str, Any]] = []
    for seed in seeds:
        if saved_success >= args.num_success and saved_failure >= args.num_failure:
            break
        frames, summary = rollout_episode(
            policy=policy,
            env_name=env_name,
            seed=int(seed),
            max_steps=max_steps,
            reward_config=reward_config,
        )
        is_success = bool(summary["success"])
        if is_success and saved_success >= args.num_success:
            continue
        if (not is_success) and saved_failure >= args.num_failure:
            continue

        label = "success" if is_success else "failure"
        output_path = output_dir / f"{label}_seed_{seed}_checkpoint_step_{selection.checkpoint_step}.mp4"
        write_mp4(frames, output_path, fps=args.fps)
        summary["video_path"] = str(output_path)
        summary["checkpoint_step"] = selection.checkpoint_step
        summary["checkpoint_path"] = str(selection.checkpoint_path)
        manifest.append(summary)
        if is_success:
            saved_success += 1
        else:
            saved_failure += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file_obj:
        json.dump(
            {
                "run_dir": str(run_dir),
                "checkpoint_selection": {
                    "mode": selection.mode,
                    "checkpoint_step": selection.checkpoint_step,
                    "checkpoint_path": str(selection.checkpoint_path),
                    "selected_logged_value": selection.selected_logged_value,
                    "selection_warning": selection.selection_warning,
                },
                "videos": manifest,
            },
            file_obj,
            indent=2,
        )

    print(f"Wrote {len(manifest)} videos to {output_dir}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
