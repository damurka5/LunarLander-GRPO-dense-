import sys
import types

from verl.utils.tracking import Tracking


def test_tracking_tensorboard_backend_logs_numeric_scalars(tmp_path, monkeypatch):
    events = []

    class FakeSummaryWriter:
        def __init__(self, log_dir):
            events.append(("init", log_dir))

        def add_scalar(self, key, value, step):
            events.append(("scalar", key, value, step))

        def flush(self):
            events.append(("flush",))

    fake_torch = types.ModuleType("torch")
    fake_torch_utils = types.ModuleType("torch.utils")
    fake_torch_tensorboard = types.ModuleType("torch.utils.tensorboard")
    fake_torch_tensorboard.SummaryWriter = FakeSummaryWriter
    fake_torch.utils = fake_torch_utils
    fake_torch_utils.tensorboard = fake_torch_tensorboard

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.utils", fake_torch_utils)
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", fake_torch_tensorboard)

    tracking = Tracking(
        project_name="unit-test",
        experiment_name="tensorboard-backend",
        default_backend=["tensorboard"],
        local_dir=str(tmp_path),
    )

    tracking.log(
        data={
            "train_reward/success_rate": 0.25,
            "val/test_reward/success_rate": 0.5,
            "train_reward/episodes_with_approach": 1,
            "val/test_meta/eval_seed_hash": "skip-me",
            "diagnostics/reward_hacking_warning": False,
        },
        step=7,
    )

    assert events[0] == ("init", str(tmp_path / "tensorboard"))
    assert ("scalar", "train_reward/success_rate", 0.25, 7) in events
    assert ("scalar", "val/test_reward/success_rate", 0.5, 7) in events
    assert ("scalar", "success_rate/train", 0.25, 7) in events
    assert ("scalar", "success_rate/val", 0.5, 7) in events
    assert ("scalar", "train_reward/episodes_with_approach", 1.0, 7) in events
    assert ("scalar", "diagnostics/reward_hacking_warning", 0.0, 7) in events
    assert not any(event[:2] == ("scalar", "val/test_meta/eval_seed_hash") for event in events if len(event) > 1)


def test_tracking_local_backend_writes_file_without_console_output(tmp_path, capsys):
    tracking = Tracking(
        project_name="unit-test",
        experiment_name="local-backend",
        default_backend=["local"],
        local_dir=str(tmp_path),
    )

    tracking.log(
        data={
            "train_reward/success_rate": 0.5,
            "val/test_reward/success_rate": 0.25,
            "diagnostics/reward_hacking_warning": False,
        },
        step=3,
    )

    captured = capsys.readouterr()
    assert captured.out == ""

    log_files = list(tmp_path.glob("run_*.log"))
    assert len(log_files) == 1
    contents = log_files[0].read_text()
    assert '"train_reward/success_rate": 0.5' in contents
    assert '"success_rate/train": 0.5' in contents
    assert '"success_rate/val": 0.25' in contents
