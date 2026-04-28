import csv
import json
import subprocess
import sys
from pathlib import Path


def _write_run(run_dir: Path, name: str, mode: str, comparison: dict, weights: dict, summary: dict):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config_snapshot.json").write_text(
        json.dumps(
            {
                "trainer": {"experiment_name": name},
                "reward": {
                    "mode": mode,
                    "weights": weights,
                    "phase_thresholds": {"center_x_abs_for_align": 0.30},
                    "success": {"max_abs_x": 0.25},
                },
                "comparison": comparison,
                "eval": {"seed_list": [0, 1, 2]},
                "actor_rollout_ref": {"rollout": {"env_name": "LunarLander-v3"}},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "metrics_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "post_train_checkpoint_eval.json").write_text(
        json.dumps(
            {
                "selection": {
                    "mode": "best_saved",
                    "checkpoint_step": 149,
                    "selection_warning": None,
                },
                "eval": {
                    "success_rate": summary["final_val_success_rate"] + 0.01,
                    "mean_total_reward": summary["final_val_total_reward"] + 0.05,
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "run_report.md").write_text("# Stub run report\n", encoding="utf-8")
    (run_dir / "metrics_history.csv").write_text("step,value\n0,1\n", encoding="utf-8")
    (run_dir / "metrics_history.jsonl").write_text('{"step": 0}\n', encoding="utf-8")
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    (plots_dir / "reward_overview.png").write_text("", encoding="utf-8")
    (plots_dir / "success_rate.png").write_text("", encoding="utf-8")
    (plots_dir / "task_metrics_train.png").write_text("", encoding="utf-8")
    trajectory_dir = run_dir / "trajectory_dumps"
    trajectory_dir.mkdir(exist_ok=True)
    (trajectory_dir / "success_seed_0_step_0.json").write_text("{}", encoding="utf-8")


def _summary(train_success: float, val_success: float, reward_shares: dict, *, warm_start=False):
    return {
        "final_train_success_rate": train_success,
        "best_train_success_rate": train_success,
        "final_val_success_rate": val_success,
        "best_val_success_rate": val_success,
        "final_train_total_reward": train_success,
        "final_val_total_reward": val_success,
        "final_reward_hacking_warning": 0.0,
        "final_train_phase_counts": {"approach": 4.0, "align": 6.0, "descend": 2.0, "touchdown": 1.0},
        "final_val_phase_counts": {"approach": 2.0, "align": 4.0, "descend": 2.0, "touchdown": 1.0},
        "final_train_phase_episode_counts": {"approach": 3.0, "align": 4.0, "descend": 2.0, "touchdown": 1.0},
        "final_val_phase_episode_counts": {"approach": 2.0, "align": 3.0, "descend": 2.0, "touchdown": 1.0},
        "final_train_num_phase_transitions": 1.5,
        "final_val_num_phase_transitions": 1.2,
        "final_train_episodes_with_approach": 3.0,
        "final_val_episodes_with_approach": 2.0,
        "final_train_phase_stop_rate": 0.25 if not warm_start else 0.0,
        "final_val_phase_stop_rate": 0.0,
        "final_train_phase_stop_counts": {"approach": 1.0, "align": 0.0, "descend": 0.0, "touchdown": 0.0},
        "final_val_phase_stop_counts": {"approach": 0.0, "align": 0.0, "descend": 0.0, "touchdown": 0.0},
        "final_train_phase_stop_reasons": {"step_limit": 1.0, "reward_plateau": 0.0},
        "final_val_phase_stop_reasons": {"step_limit": 0.0, "reward_plateau": 0.0},
        "final_train_micro_progress_counts": {"enter_x_corridor_050": 2.0, "enter_x_corridor_035": 1.0},
        "final_val_micro_progress_counts": {"enter_x_corridor_050": 1.0, "enter_x_corridor_035": 1.0},
        "final_train_reward_shares": reward_shares,
        "final_val_reward_shares": reward_shares,
    }


def test_report_script_generates_markdown_and_csv(tmp_path):
    run_env = tmp_path / "env_usual"
    run_binary = tmp_path / "binary_scratch"
    run_warm = tmp_path / "binary_warmstart"

    _write_run(
        run_env,
        "env_usual",
        "lunarlander_env",
        {"reward_family": "env_usual", "phase_limit_mode": "none", "smooth_enabled": False, "warm_start": False, "warm_start_source": None},
        {"env": 1.0, "sub": 0.0, "prog": 0.0, "smooth": 0.0, "final": 0.0},
        _summary(0.18, 0.22, {"env": 1.0, "subgoal": 0.0, "progress": 0.0, "micro_progress": 0.0, "smoothness": 0.0, "final": 0.0}),
    )
    _write_run(
        run_binary,
        "binary_scratch",
        "lunarlander_binary",
        {"reward_family": "binary_success", "phase_limit_mode": "none", "smooth_enabled": False, "warm_start": False, "warm_start_source": None},
        {"env": 0.0, "sub": 0.0, "prog": 0.0, "smooth": 0.0, "final": 1.0},
        _summary(0.12, 0.20, {"env": 0.0, "subgoal": 0.0, "progress": 0.0, "micro_progress": 0.0, "smoothness": 0.0, "final": 1.0}),
    )
    _write_run(
        run_warm,
        "binary_warmstart",
        "lunarlander_binary",
        {
            "reward_family": "binary_success",
            "phase_limit_mode": "none",
            "smooth_enabled": False,
            "warm_start": True,
            "warm_start_source": "/tmp/good_checkpoint/lunarlander_policy.pt",
        },
        {"env": 0.0, "sub": 0.0, "prog": 0.0, "smooth": 0.0, "final": 1.0},
        _summary(0.28, 0.31, {"env": 0.0, "subgoal": 0.0, "progress": 0.0, "micro_progress": 0.0, "smoothness": 0.0, "final": 1.0}, warm_start=True),
    )

    output_path = tmp_path / "report.md"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "examples" / "generate_lunarlander_report.py"),
            str(run_env),
            str(run_binary),
            str(run_warm),
            "--output",
            str(output_path),
        ],
        check=True,
    )

    report = output_path.read_text(encoding="utf-8")
    csv_path = output_path.with_suffix(".csv")
    assert csv_path.exists()
    assert "## Overview" in report
    assert "## Summary Table" in report
    assert "binary_warmstart" in report
    assert "Binary warm-start vs scratch final validation success" in report
    assert "Best run by post-training checkpoint eval success" in report
    assert "Post-Train Eval Success" in report
    assert "/tmp/good_checkpoint/lunarlander_policy.pt" in report

    with csv_path.open("r", encoding="utf-8", newline="") as file_obj:
        rows = list(csv.DictReader(file_obj))
    rows_by_run = {row["run"]: row for row in rows}
    assert rows_by_run["env_usual"]["reward_family"] == "env_usual"
    assert rows_by_run["env_usual"]["final_train_reward_shares_env"] == "1.0"
    assert rows_by_run["env_usual"]["post_train_eval_checkpoint_step"] == "149"
    assert rows_by_run["env_usual"]["post_train_eval_success_rate"] == "0.23"
    assert rows_by_run["binary_scratch"]["warm_start"] == "False"
    assert rows_by_run["binary_warmstart"]["warm_start"] == "True"
    assert rows_by_run["binary_warmstart"]["warm_start_source"] == "/tmp/good_checkpoint/lunarlander_policy.pt"
