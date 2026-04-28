import json
from pathlib import Path

from verl.utils.lunarlander_logging import LunarLanderArtifactLogger


def test_artifact_logger_writes_metrics_and_report(tmp_path):
    logger = LunarLanderArtifactLogger(
        output_dir=tmp_path,
        config={
            "trainer": {"experiment_name": "unit_test_run"},
            "data": {"train_batch_size": 4, "val_batch_size": 2, "n_samples": 2},
            "reward": {
                "mode": "lunarlander_shaped",
                "weights": {"env": 0.0, "sub": 0.2, "prog": 0.4, "smooth": 0.002, "final": 1.0},
                "phase_thresholds": {"center_x_abs_for_align": 0.30},
                "subgoal": {"deadband_eps": 0.01},
                "success": {"max_abs_x": 0.25},
            },
            "phase_curriculum": {"mode": "none"},
            "comparison": {"reward_family": "phase_sparse", "phase_limit_mode": "none", "warm_start": False},
            "eval": {"seed_list": [0, 1]},
            "actor_rollout_ref": {
                "model": {"init_checkpoint_path": None},
                "actor": {"ppo_epochs": 2, "optim": {"lr": 3e-4}},
                "rollout": {"env_name": "LunarLander-v3"},
            },
        },
        reset_existing=True,
    )

    logger.log_metrics(
        step=0,
        data={
            "train_reward/mean_total_reward": 0.5,
            "train_reward/success_rate": 0.25,
            "train_reward/mean_fuel_proxy": 10.0,
            "val/test_reward/mean_total_reward": 0.4,
            "val/test_reward/success_rate": 0.20,
            "val/test_reward/mean_fuel_proxy": 9.0,
            "val/test_meta/num_eval_episodes": 2,
            "val/test_meta/num_eval_seeds_configured": 2,
            "val/test_meta/eval_full_seed_coverage": 1.0,
            "val/test_meta/eval_seed_hash": "abc123",
            "val/test_meta/eval_seed_list": "[0, 1]",
            "val/test_meta/deterministic_eval": 1.0,
            "train_reward/phase_counts/approach": 4.0,
            "train_reward/phase_counts/align": 8.0,
            "train_reward/phase_counts/descend": 6.0,
            "train_reward/phase_counts/touchdown": 2.0,
            "train_reward/phase_episode_counts/approach": 1.0,
            "train_reward/phase_episode_counts/align": 2.0,
            "train_reward/phase_episode_counts/descend": 1.0,
            "train_reward/phase_episode_counts/touchdown": 1.0,
            "val/test_reward/phase_counts/approach": 1.0,
            "val/test_reward/phase_counts/align": 2.0,
            "val/test_reward/phase_counts/descend": 3.0,
            "val/test_reward/phase_counts/touchdown": 4.0,
            "val/test_reward/phase_episode_counts/approach": 1.0,
            "val/test_reward/phase_episode_counts/align": 2.0,
            "val/test_reward/phase_episode_counts/descend": 2.0,
            "val/test_reward/phase_episode_counts/touchdown": 2.0,
            "train_reward/episodes_with_approach": 1.0,
            "val/test_reward/episodes_with_approach": 1.0,
            "train_reward/episodes_with_micro_progress/enter_x_corridor_050": 3.0,
            "train_reward/episodes_with_micro_progress/enter_x_corridor_035": 2.0,
            "val/test_reward/episodes_with_micro_progress/enter_x_corridor_050": 2.0,
            "val/test_reward/episodes_with_micro_progress/enter_x_corridor_035": 1.0,
            "train_reward/share_abs_weighted_r_env": 0.0,
            "train_reward/share_abs_weighted_r_micro": 0.12,
            "val/test_reward/share_abs_weighted_r_env": 0.0,
            "val/test_reward/share_abs_weighted_r_micro": 0.11,
            "train_reward/phase_stop_rate": 0.25,
            "val/test_reward/phase_stop_rate": 0.0,
            "train_reward/phase_stop_counts/approach": 1.0,
            "train_reward/phase_stop_counts/align": 0.0,
            "train_reward/phase_stop_counts/descend": 0.0,
            "train_reward/phase_stop_counts/touchdown": 0.0,
            "val/test_reward/phase_stop_counts/approach": 0.0,
            "val/test_reward/phase_stop_counts/align": 0.0,
            "val/test_reward/phase_stop_counts/descend": 0.0,
            "val/test_reward/phase_stop_counts/touchdown": 0.0,
            "train_reward/episodes_stopped_by/step_limit": 1.0,
            "train_reward/episodes_stopped_by/reward_plateau": 0.0,
            "val/test_reward/episodes_stopped_by/step_limit": 0.0,
            "val/test_reward/episodes_stopped_by/reward_plateau": 0.0,
            "diagnostics/reward_hacking_warning": 0.0,
        },
    )

    assert (tmp_path / "metrics_history.jsonl").exists()
    assert (tmp_path / "metrics_history.csv").exists()
    assert (tmp_path / "metrics_summary.json").exists()
    assert (tmp_path / "run_report.md").exists()
    assert (tmp_path / "run_config_snapshot.json").exists()

    summary = json.loads((tmp_path / "metrics_summary.json").read_text(encoding="utf-8"))
    assert summary["final_train_success_rate"] == 0.25
    assert summary["final_val_fuel_proxy"] == 9.0
    assert summary["final_eval_full_seed_coverage"] == 1.0
    assert summary["final_val_phase_counts"]["touchdown"] == 4.0
    assert summary["final_train_episodes_with_approach"] == 1.0
    assert summary["final_train_micro_progress_counts"]["enter_x_corridor_050"] == 3.0
    assert summary["final_train_phase_stop_rate"] == 0.25
    assert summary["final_train_phase_stop_counts"]["approach"] == 1.0
    assert summary["final_train_reward_shares"]["micro_progress"] == 0.12
    assert summary["final_train_reward_shares"]["env"] == 0.0

    report = (tmp_path / "run_report.md").read_text(encoding="utf-8")
    assert "LunarLander Run Report" in report
    assert "Success-rate plot" in report
    assert "Final validation fuel proxy" in report
    assert "Validation seed coverage" in report
    assert "Final train episodes with APPROACH" in report
    assert "Final train phase stop rate" in report
    assert "Final train micro-progress counts" in report
    assert "LunarLander-v3" in report
