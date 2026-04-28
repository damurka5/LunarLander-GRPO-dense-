from __future__ import annotations

import argparse
import json
import sys
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verl.utils.lunarlander_shaped_reward import (  # noqa: E402
    ALIGN,
    DESCEND,
    PHASE_NAMES,
    TOUCHDOWN,
    LunarLanderRewardConfig,
    classify_phase,
)


@dataclass(frozen=True)
class DemoState:
    x: float
    y: float
    vx: float
    vy: float
    theta: float
    omega: float
    left_leg: float = 0.0
    right_leg: float = 0.0

    def obs(self) -> np.ndarray:
        return np.asarray(
            [self.x, self.y, self.vx, self.vy, self.theta, self.omega, self.left_leg, self.right_leg],
            dtype=np.float32,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render controlled LunarLander phase-condition demo videos for the shaped reward classifier."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/SimpleVLA-RL/lunarlander_phase_demos"),
        help="Directory where phase demo MP4s and manifest.json will be written.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=REPO_ROOT / "verl/trainer/config/ppo_trainer.yaml",
        help="Training config whose reward block defines the phase thresholds.",
    )
    parser.add_argument("--fps", type=int, default=20, help="Output video FPS.")
    parser.add_argument("--seconds-per-phase", type=float, default=5.0, help="Length of each per-phase video.")
    parser.add_argument("--env-name", default="LunarLander-v3", help="Gymnasium env id.")
    return parser.parse_args()


def load_reward_config(config_path: Path) -> LunarLanderRewardConfig:
    if not config_path.exists():
        return LunarLanderRewardConfig()

    from omegaconf import OmegaConf

    config = OmegaConf.load(config_path)
    return LunarLanderRewardConfig.from_config(config)


def interpolate(start: DemoState, end: DemoState, frames: int) -> list[DemoState]:
    values = []
    start_dict = asdict(start)
    end_dict = asdict(end)
    for idx in range(frames):
        alpha = 0.0 if frames <= 1 else idx / float(frames - 1)
        values.append(
            DemoState(
                **{
                    key: (1.0 - alpha) * float(start_dict[key]) + alpha * float(end_dict[key])
                    for key in start_dict
                }
            )
        )
    return values


def phase_demo_states(frames: int) -> dict[str, list[DemoState]]:
    return {
        "ALIGN": interpolate(
            DemoState(x=0.78, y=1.25, vx=-0.10, vy=-0.02, theta=0.30, omega=-0.03),
            DemoState(x=0.34, y=1.05, vx=-0.04, vy=-0.04, theta=0.18, omega=-0.01),
            frames,
        ),
        "DESCEND": interpolate(
            DemoState(x=0.22, y=0.86, vx=0.04, vy=-0.14, theta=0.16, omega=-0.02),
            DemoState(x=0.08, y=0.42, vx=0.02, vy=-0.18, theta=0.07, omega=-0.01),
            frames,
        ),
        "TOUCHDOWN": interpolate(
            DemoState(x=0.12, y=0.30, vx=0.04, vy=-0.08, theta=0.05, omega=-0.01, left_leg=0.0, right_leg=0.0),
            DemoState(x=0.01, y=0.08, vx=0.00, vy=-0.02, theta=0.01, omega=0.00, left_leg=1.0, right_leg=1.0),
            frames,
        ),
    }


def condition_rows(state: DemoState, config: LunarLanderRewardConfig) -> list[tuple[str, bool]]:
    obs = state.obs()
    x, y, vx, vy, theta, _omega, left_leg, right_leg = [float(value) for value in obs]
    both_legs = left_leg > 0.5 and right_leg > 0.5
    near_touchdown = (
        y <= config.height_for_touchdown
        and abs(x) <= config.center_x_abs_for_touchdown
        and abs(theta) <= config.angle_abs_for_touchdown
        and abs(vx) <= config.horizontal_speed_abs_for_touchdown
        and abs(vy) <= config.vertical_speed_abs_for_touchdown
    )
    touchdown = both_legs or near_touchdown
    descend = (
        not touchdown
        and y <= config.height_for_descend
        and abs(x) <= config.center_x_abs_for_descend
        and abs(theta) <= config.angle_abs_for_descend
        and vy <= config.vertical_speed_min_for_descend
    )
    align = not touchdown and not descend
    return [
        ("TOUCHDOWN: legs contact OR near touchdown state", touchdown),
        (f"  both legs contact: left>0.5 and right>0.5 ({left_leg:.2f}, {right_leg:.2f})", both_legs),
        (
            "  near state: "
            f"y<={config.height_for_touchdown:.2f}, |x|<={config.center_x_abs_for_touchdown:.2f}, "
            f"|theta|<={config.angle_abs_for_touchdown:.2f}, |vx|<={config.horizontal_speed_abs_for_touchdown:.2f}, "
            f"|vy|<={config.vertical_speed_abs_for_touchdown:.2f}",
            near_touchdown,
        ),
        (
            "DESCEND: no touchdown, "
            f"y<={config.height_for_descend:.2f}, |x|<={config.center_x_abs_for_descend:.2f}, "
            f"|theta|<={config.angle_abs_for_descend:.2f}, vy<={config.vertical_speed_min_for_descend:.2f}",
            descend,
        ),
        ("ALIGN: fallback when TOUCHDOWN and DESCEND are not matched", align),
    ]


def set_lander_from_state(env: Any, state: DemoState) -> None:
    import gymnasium.envs.box2d.lunar_lander as ll

    unwrapped = env.unwrapped
    half_w = ll.VIEWPORT_W / ll.SCALE / 2.0
    half_h = ll.VIEWPORT_H / ll.SCALE / 2.0
    x_world = state.x * half_w + half_w
    y_world = state.y * half_h + (unwrapped.helipad_y + ll.LEG_DOWN / ll.SCALE)
    vx_world = state.vx * ll.FPS / half_w
    vy_world = state.vy * ll.FPS / half_h
    omega_world = state.omega * ll.FPS / 20.0

    unwrapped.lander.position = (x_world, y_world)
    unwrapped.lander.linearVelocity = (vx_world, vy_world)
    unwrapped.lander.angle = state.theta
    unwrapped.lander.angularVelocity = omega_world
    unwrapped.lander.awake = True

    leg_offsets = (-ll.LEG_AWAY / ll.SCALE, ll.LEG_AWAY / ll.SCALE)
    for leg, offset, contact in zip(unwrapped.legs, leg_offsets, (state.left_leg, state.right_leg)):
        leg.position = (x_world + offset, y_world - ll.LEG_DOWN / ll.SCALE)
        leg.linearVelocity = (vx_world, vy_world)
        leg.angle = state.theta
        leg.angularVelocity = omega_world
        leg.ground_contact = bool(contact > 0.5)
        leg.awake = True


def draw_overlay(frame: np.ndarray, state: DemoState, expected_phase: str, config: LunarLanderRewardConfig) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise RuntimeError("Install Pillow to render overlays: python -m pip install Pillow") from exc

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()
    obs = state.obs()
    phase_id = classify_phase(obs, config)
    phase_name = PHASE_NAMES[phase_id]
    rows = condition_rows(state, config)

    panel_w = int(image.width) - 24
    panel_h = 320
    margin = 12
    line_height = 14
    draw.rectangle((margin, margin, margin + panel_w, margin + panel_h), fill=(0, 0, 0, 170))
    y = margin + 10

    def draw_wrapped(text: str, fill: tuple[int, int, int, int], width: int = 88) -> None:
        nonlocal y
        for line in textwrap.wrap(text, width=width, subsequent_indent="  "):
            draw.text((margin + 10, y), line, fill=fill, font=font)
            y += line_height

    draw_wrapped(f"Expected: {expected_phase} | Classifier: {phase_name}", (255, 255, 255, 255))
    draw_wrapped("Order: TOUCHDOWN -> DESCEND -> ALIGN fallback", (230, 230, 230, 255))
    y += 2
    draw_wrapped(
        f"obs: x={state.x:+.2f}, y={state.y:+.2f}, vx={state.vx:+.2f}, vy={state.vy:+.2f}, "
        f"theta={state.theta:+.2f}, omega={state.omega:+.2f}, legs=({state.left_leg:.1f}, {state.right_leg:.1f})",
        (230, 230, 230, 255),
    )
    y += 4

    for label, passed in rows:
        marker = "[OK]" if passed else "[--]"
        color = (120, 255, 150, 255) if passed else (220, 220, 220, 220)
        draw_wrapped(f"{marker} {label}", color)

    return np.asarray(image)


def write_mp4(frames: list[np.ndarray], output_path: Path, fps: int) -> None:
    import imageio.v2 as imageio

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(output_path, fps=fps, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def main() -> None:
    import gymnasium as gym

    args = parse_args()
    config = load_reward_config(args.config_path)
    num_frames = max(1, int(round(args.seconds_per_phase * args.fps)))
    demos = phase_demo_states(num_frames)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "note": "Controlled renderer demos for the current shaped-reward phase classifier. These are not trained policy rollouts.",
        "config_path": str(args.config_path),
        "classifier_order": [PHASE_NAMES[TOUCHDOWN], PHASE_NAMES[DESCEND], PHASE_NAMES[ALIGN]],
        "thresholds": {
            "center_x_abs_for_descend": config.center_x_abs_for_descend,
            "center_x_abs_for_touchdown": config.center_x_abs_for_touchdown,
            "angle_abs_for_descend": config.angle_abs_for_descend,
            "angle_abs_for_touchdown": config.angle_abs_for_touchdown,
            "height_for_descend": config.height_for_descend,
            "height_for_touchdown": config.height_for_touchdown,
            "horizontal_speed_abs_for_touchdown": config.horizontal_speed_abs_for_touchdown,
            "vertical_speed_abs_for_touchdown": config.vertical_speed_abs_for_touchdown,
            "vertical_speed_min_for_descend": config.vertical_speed_min_for_descend,
        },
        "videos": [],
    }

    env = gym.make(args.env_name, render_mode="rgb_array")
    try:
        env.reset(seed=0)
        for phase_name, states in demos.items():
            frames = []
            classified_counts: dict[str, int] = {}
            for state in states:
                set_lander_from_state(env, state)
                rendered = env.render()
                phase_id = classify_phase(state.obs(), config)
                classified_name = PHASE_NAMES[phase_id]
                classified_counts[classified_name] = classified_counts.get(classified_name, 0) + 1
                frames.append(draw_overlay(rendered, state, phase_name, config))

            output_path = args.output_dir / f"{phase_name.lower()}_conditions.mp4"
            write_mp4(frames, output_path, args.fps)
            manifest["videos"].append(
                {
                    "phase": phase_name,
                    "path": str(output_path),
                    "frames": len(frames),
                    "classified_counts": classified_counts,
                    "start_state": asdict(states[0]),
                    "end_state": asdict(states[-1]),
                }
            )
    finally:
        env.close()

    manifest_path = args.output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file_obj:
        json.dump(manifest, file_obj, indent=2)

    print(f"Wrote phase demo videos to {args.output_dir}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
