#!/usr/bin/env python3
"""Aggregate LunarLander comparison runs into markdown and CSV reports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


PHASES = ("approach", "align", "descend", "touchdown")
MICRO_PROGRESS_KEYS = ("enter_x_corridor_050", "enter_x_corridor_035")
PHASE_STOP_REASON_KEYS = ("step_limit", "reward_plateau")
REWARD_SHARE_KEYS = ("env", "subgoal", "progress", "micro_progress", "smoothness", "final")


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def csv_value(value: Any):
    if value is None:
        return ""
    return value


def nested_value(summary: dict[str, Any], key: str, nested_key: str):
    value = summary.get(key, {})
    if not isinstance(value, dict):
        return None
    return value.get(nested_key)


def summarize_run(run_dir: Path, post_train_eval_name: str) -> dict[str, Any]:
    config = load_json(run_dir / "run_config_snapshot.json")
    summary = load_json(run_dir / "metrics_summary.json")
    post_train_eval = load_json(run_dir / post_train_eval_name)
    reward = config.get("reward", {})
    comparison = config.get("comparison", {})
    trainer = config.get("trainer", {})
    eval_cfg = config.get("eval", {})
    plots_dir = run_dir / "plots"
    trajectory_dir = run_dir / "trajectory_dumps"
    return {
        "dir": run_dir,
        "name": trainer.get("experiment_name", run_dir.name),
        "config": config,
        "summary": summary,
        "post_train_eval": post_train_eval,
        "reward": reward,
        "weights": reward.get("weights", {}),
        "comparison": comparison,
        "eval_seeds": eval_cfg.get("seed_list", []),
        "plot_files": sorted(path.name for path in plots_dir.glob("*.png")) if plots_dir.exists() else [],
        "trajectory_dumps": len(list(trajectory_dir.glob("*.json"))) if trajectory_dir.exists() else 0,
        "report_present": (run_dir / "run_report.md").exists(),
        "metrics_csv_present": (run_dir / "metrics_history.csv").exists(),
        "metrics_jsonl_present": (run_dir / "metrics_history.jsonl").exists(),
    }


def best_run_by_metric(runs: list[dict[str, Any]], metric_key: str):
    candidates = [(run, run["summary"].get(metric_key)) for run in runs if run["summary"].get(metric_key) is not None]
    if not candidates:
        return None, None
    return max(candidates, key=lambda item: item[1])


def find_run(runs: list[dict[str, Any]], predicate):
    for run in runs:
        if predicate(run):
            return run
    return None


def best_run_by_post_train_eval(runs: list[dict[str, Any]]):
    candidates = []
    for run in runs:
        eval_result = run.get("post_train_eval", {}).get("eval", {})
        success_rate = eval_result.get("success_rate")
        if success_rate is None:
            continue
        candidates.append((run, success_rate))
    if not candidates:
        return None, None
    return max(candidates, key=lambda item: item[1])


def build_csv_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        summary = run["summary"]
        post_train_eval = run.get("post_train_eval", {})
        comparison = run["comparison"]
        row = {
            "run": run["name"],
            "dir": str(run["dir"]),
            "reward_mode": csv_value(run["reward"].get("mode")),
            "reward_family": csv_value(comparison.get("reward_family")),
            "phase_limit_mode": csv_value(comparison.get("phase_limit_mode")),
            "smooth_enabled": csv_value(comparison.get("smooth_enabled")),
            "warm_start": csv_value(comparison.get("warm_start")),
            "warm_start_source": csv_value(comparison.get("warm_start_source")),
            "w_env": csv_value(run["weights"].get("env")),
            "w_sub": csv_value(run["weights"].get("sub")),
            "w_prog": csv_value(run["weights"].get("prog")),
            "w_smooth": csv_value(run["weights"].get("smooth")),
            "w_final": csv_value(run["weights"].get("final")),
            "final_train_success_rate": csv_value(summary.get("final_train_success_rate")),
            "best_train_success_rate": csv_value(summary.get("best_train_success_rate")),
            "final_val_success_rate": csv_value(summary.get("final_val_success_rate")),
            "best_val_success_rate": csv_value(summary.get("best_val_success_rate")),
            "final_train_total_reward": csv_value(summary.get("final_train_total_reward")),
            "final_val_total_reward": csv_value(summary.get("final_val_total_reward")),
            "final_reward_hacking_warning": csv_value(summary.get("final_reward_hacking_warning")),
            "final_train_num_phase_transitions": csv_value(summary.get("final_train_num_phase_transitions")),
            "final_val_num_phase_transitions": csv_value(summary.get("final_val_num_phase_transitions")),
            "final_train_episodes_with_approach": csv_value(summary.get("final_train_episodes_with_approach")),
            "final_val_episodes_with_approach": csv_value(summary.get("final_val_episodes_with_approach")),
            "final_train_phase_stop_rate": csv_value(summary.get("final_train_phase_stop_rate")),
            "final_val_phase_stop_rate": csv_value(summary.get("final_val_phase_stop_rate")),
            "post_train_eval_mode": csv_value(nested_value(post_train_eval, "selection", "mode")),
            "post_train_eval_checkpoint_step": csv_value(nested_value(post_train_eval, "selection", "checkpoint_step")),
            "post_train_eval_success_rate": csv_value(nested_value(post_train_eval, "eval", "success_rate")),
            "post_train_eval_total_reward": csv_value(nested_value(post_train_eval, "eval", "mean_total_reward")),
            "post_train_eval_selection_warning": csv_value(nested_value(post_train_eval, "selection", "selection_warning")),
        }
        for phase in PHASES:
            row[f"final_train_phase_counts_{phase}"] = csv_value(nested_value(summary, "final_train_phase_counts", phase))
            row[f"final_val_phase_counts_{phase}"] = csv_value(nested_value(summary, "final_val_phase_counts", phase))
            row[f"final_train_phase_episode_counts_{phase}"] = csv_value(nested_value(summary, "final_train_phase_episode_counts", phase))
            row[f"final_val_phase_episode_counts_{phase}"] = csv_value(nested_value(summary, "final_val_phase_episode_counts", phase))
            row[f"final_train_phase_stop_counts_{phase}"] = csv_value(nested_value(summary, "final_train_phase_stop_counts", phase))
            row[f"final_val_phase_stop_counts_{phase}"] = csv_value(nested_value(summary, "final_val_phase_stop_counts", phase))
        for name in PHASE_STOP_REASON_KEYS:
            row[f"final_train_phase_stop_reasons_{name}"] = csv_value(nested_value(summary, "final_train_phase_stop_reasons", name))
            row[f"final_val_phase_stop_reasons_{name}"] = csv_value(nested_value(summary, "final_val_phase_stop_reasons", name))
        for name in MICRO_PROGRESS_KEYS:
            row[f"final_train_micro_progress_counts_{name}"] = csv_value(nested_value(summary, "final_train_micro_progress_counts", name))
            row[f"final_val_micro_progress_counts_{name}"] = csv_value(nested_value(summary, "final_val_micro_progress_counts", name))
        for name in REWARD_SHARE_KEYS:
            row[f"final_train_reward_shares_{name}"] = csv_value(nested_value(summary, "final_train_reward_shares", name))
            row[f"final_val_reward_shares_{name}"] = csv_value(nested_value(summary, "final_val_reward_shares", name))
        rows.append(row)
    return rows


def write_csv(rows: list[dict[str, Any]], output_path: Path):
    if not rows:
        raise ValueError("No rows to write")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_report(runs: list[dict[str, Any]], output_path: Path):
    if not runs:
        raise ValueError("No run directories provided")

    best_final_val_run, best_final_val = best_run_by_metric(runs, "final_val_success_rate")
    best_final_train_run, best_final_train = best_run_by_metric(runs, "final_train_success_rate")
    best_post_eval_run, best_post_eval = best_run_by_post_train_eval(runs)
    binary_scratch = find_run(runs, lambda run: run["comparison"].get("reward_family") == "binary_success" and not run["comparison"].get("warm_start"))
    binary_warmstart = find_run(runs, lambda run: run["comparison"].get("reward_family") == "binary_success" and run["comparison"].get("warm_start"))

    overview_lines = [
        f"- Best run by final validation success: `{best_final_val_run['name']}` ({format_value(best_final_val)})" if best_final_val_run else "- Best run by final validation success: `n/a`",
        f"- Best run by final train success: `{best_final_train_run['name']}` ({format_value(best_final_train)})" if best_final_train_run else "- Best run by final train success: `n/a`",
        f"- Best run by post-training checkpoint eval success: `{best_post_eval_run['name']}` ({format_value(best_post_eval)})" if best_post_eval_run else "- Best run by post-training checkpoint eval success: `n/a`",
        f"- Total runs summarized: `{len(runs)}`",
    ]
    if binary_scratch and binary_warmstart:
        overview_lines.append(
            f"- Binary warm-start vs scratch final validation success: `{binary_warmstart['name']}` {format_value(binary_warmstart['summary'].get('final_val_success_rate'))} vs `{binary_scratch['name']}` {format_value(binary_scratch['summary'].get('final_val_success_rate'))}"
        )
        overview_lines.append(
            f"- Binary warm-start source: `{binary_warmstart['comparison'].get('warm_start_source')}`"
        )

    table_lines = [
        "| Run | Reward Family | Limit Mode | Smooth | Warm Start | Train Success | Val Success | Post-Train Eval Success | Train Reward | Val Reward | APPROACH Episodes (train/val) | Phase Stop Rate (train/val) |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for run in runs:
        summary = run["summary"]
        post_train_eval = run.get("post_train_eval", {})
        comparison = run["comparison"]
        table_lines.append(
            "| "
            + " | ".join(
                [
                    run["name"],
                    str(comparison.get("reward_family", run["reward"].get("mode"))),
                    str(comparison.get("phase_limit_mode", "none")),
                    str(comparison.get("smooth_enabled")),
                    str(comparison.get("warm_start")),
                    format_value(summary.get("final_train_success_rate")),
                    format_value(summary.get("final_val_success_rate")),
                    format_value(nested_value(post_train_eval, "eval", "success_rate")),
                    format_value(summary.get("final_train_total_reward")),
                    format_value(summary.get("final_val_total_reward")),
                    f"{format_value(summary.get('final_train_episodes_with_approach'))}/{format_value(summary.get('final_val_episodes_with_approach'))}",
                    f"{format_value(summary.get('final_train_phase_stop_rate'))}/{format_value(summary.get('final_val_phase_stop_rate'))}",
                ]
            )
            + " |"
        )

    per_run_lines = []
    for run in runs:
        summary = run["summary"]
        post_train_eval = run.get("post_train_eval", {})
        post_train_eval_metrics = post_train_eval.get("eval", {})
        post_train_eval_selection = post_train_eval.get("selection", {})
        per_run_lines.extend(
            [
                f"### {run['name']}",
                f"- Directory: `{run['dir']}`",
                f"- Reward mode / family: `{run['reward'].get('mode')}` / `{run['comparison'].get('reward_family')}`",
                f"- Post-training checkpoint eval: success=`{format_value(post_train_eval_metrics.get('success_rate'))}`, total reward=`{format_value(post_train_eval_metrics.get('mean_total_reward'))}`, checkpoint step=`{format_value(post_train_eval_selection.get('checkpoint_step'))}`, mode=`{format_value(post_train_eval_selection.get('mode'))}`",
                f"- Reward shares: `{summary.get('final_train_reward_shares')}` (train), `{summary.get('final_val_reward_shares')}` (val)",
                f"- Phase counts: `{summary.get('final_train_phase_counts')}` (train), `{summary.get('final_val_phase_counts')}` (val)",
                f"- Phase stop counts: `{summary.get('final_train_phase_stop_counts')}` (train), `{summary.get('final_val_phase_stop_counts')}` (val)",
                f"- Micro-progress counts: `{summary.get('final_train_micro_progress_counts')}` (train), `{summary.get('final_val_micro_progress_counts')}` (val)",
                f"- Plots present: `{run['plot_files']}`",
                "",
            ]
        )
        selection_warning = post_train_eval_selection.get("selection_warning")
        if selection_warning:
            per_run_lines.extend([f"- Post-training eval warning: `{selection_warning}`", ""])

    report = "\n".join(
        [
            "# LunarLander Comparison Report",
            "",
            "## Overview",
            *overview_lines,
            "",
            "## Summary Table",
            *table_lines,
            "",
            "## Per-Run Details",
            *per_run_lines,
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Aggregate LunarLander comparison runs.")
    parser.add_argument("run_dirs", nargs="+", type=Path, help="Run directories to summarize.")
    parser.add_argument("--output", required=True, type=Path, help="Markdown report output path.")
    parser.add_argument("--csv-output", type=Path, default=None, help="Optional CSV path. Defaults next to --output.")
    parser.add_argument(
        "--post-train-eval-name",
        type=str,
        default="post_train_checkpoint_eval.json",
        help="Checkpoint evaluation JSON filename expected inside each run directory.",
    )
    args = parser.parse_args()

    runs = [summarize_run(run_dir, args.post_train_eval_name) for run_dir in args.run_dirs]
    csv_output = args.csv_output or args.output.with_suffix(".csv")
    write_csv(build_csv_rows(runs), csv_output)
    build_report(runs, args.output)


if __name__ == "__main__":
    main()
