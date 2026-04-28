#!/usr/bin/env python3
"""Print the resolved LunarLander checkpoint path for a run directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verl.utils.lunarlander_checkpoint_eval import select_checkpoint_for_evaluation


def main():
    parser = argparse.ArgumentParser(description="Resolve a saved LunarLander checkpoint path for warm-starting another run.")
    parser.add_argument("--run-dir", required=True, type=Path, help="Run directory containing actor checkpoints and metrics history.")
    parser.add_argument(
        "--mode",
        default="best_saved",
        choices=("best_saved", "latest_saved"),
        help="How to resolve the checkpoint when --step is not provided.",
    )
    parser.add_argument("--step", type=int, default=None, help="Explicit checkpoint step to use.")
    parser.add_argument(
        "--metric-key",
        default="val/test_reward/success_rate",
        help="Logged metric used when --mode=best_saved.",
    )
    args = parser.parse_args()

    selection = select_checkpoint_for_evaluation(
        run_dir=args.run_dir,
        mode=args.mode,
        metric_key=args.metric_key,
        explicit_step=args.step,
    )
    print(selection.checkpoint_path)


if __name__ == "__main__":
    main()
