import csv
from datetime import datetime, timedelta, timezone
import pytest

from revision.autodl.autodl import (
    AutoDLError,
    _remaining_work_estimate,
    budget_window,
    estimate_required,
    sha256_file,
    verify_split_layout,
)


def _write_manifest(path, rows):
    fields = ["name", "scene_id", "width", "height", "low_sha256", "reference_sha256"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _image(path, value):
    from PIL import Image

    Image.new("RGB", (16, 16), (value, value, value)).save(path)
    return {"width": 16, "height": 16, "sha256": sha256_file(path)}


def test_budget_window_reserves_shutdown_and_caps_hours():
    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    shutdown = (now + timedelta(hours=3)).isoformat()
    assert budget_window(10, shutdown, now=now, reserve_seconds=1800) == 9000
    assert budget_window(1, shutdown, now=now, reserve_seconds=1800) == 3600


def test_estimate_accounts_for_both_models_evaluation_and_margin():
    result = estimate_required(2, 3, 0.1, 0.2, 10, overhead_seconds=20, margin_ratio=0.1, epochs=4)
    assert result == pytest.approx({
        "training_seconds": 20,
        "evaluation_seconds": 3.0,
        "overhead_seconds": 20,
        "margin_ratio": 0.1,
        "margin_seconds": 4.3,
        "profile_seconds": 0.0,
        "total_seconds": 47.3,
    })


def test_split_preflight_checks_scene_disjointness_and_manifest_content(tmp_path):
    root = tmp_path
    data = root / "lol_controlled" / "data"
    manifests = root / "lol_controlled" / "manifests"
    for directory in (
        "train_low", "val_low", "val_reference", "test_low", "test_reference",
    ):
        (data / directory).mkdir(parents=True)
    timing_reference_dir = root / "lol_controlled" / "timing_reference"
    timing_reference_dir.mkdir(parents=True)
    rows = {}
    for split, name, scene, low_dir, ref_dir, value in (
        ("train", "train.png", "train-scene", "train_low", None, 10),
        ("val", "val.png", "val-scene", "val_low", "val_reference", 20),
        ("test", "test.png", "test-scene", "test_low", "test_reference", 30),
    ):
        low = _image(data / low_dir / name, value)
        reference = None
        if ref_dir:
            reference = _image(data / ref_dir / name, value + 1)
        rows[split] = {
            "name": name, "scene_id": scene, "width": 16, "height": 16,
            "low_sha256": low["sha256"],
            "reference_sha256": reference["sha256"] if reference else "",
        }
    timing_reference = _image(timing_reference_dir / "train.png", 11)
    rows["train"]["reference_sha256"] = timing_reference["sha256"]
    manifests.mkdir(parents=True)
    for split in ("train", "val", "test"):
        _write_manifest(manifests / f"{split}.csv", [rows[split]])
    _write_manifest(manifests / "timing.csv", [{
        **rows["train"], "reference_sha256": timing_reference["sha256"],
    }])

    assert verify_split_layout({"root": root, "test_mode": True}) == {
        "train": 1, "val": 1, "test": 1, "timing_train_references": 1,
    }

    rows["test"]["scene_id"] = rows["train"]["scene_id"]
    _write_manifest(manifests / "test.csv", [rows["test"]])
    with pytest.raises(AutoDLError, match="share a scene group"):
        verify_split_layout({"root": root, "test_mode": True})


def test_resume_estimate_skips_only_hash_valid_checkpoints_and_evaluations(tmp_path):
    import torch
    import yaml

    root = tmp_path
    manifests = root / "lol_controlled" / "manifests"
    manifests.mkdir(parents=True)
    _write_manifest(manifests / "val.csv", [{"name": "v.png"}])
    _write_manifest(manifests / "test.csv", [{"name": "t.png"}])
    config_dir = root / "configs"
    config_dir.mkdir()
    train_configs = {}
    for name in ("pairlie", "hidenet"):
        path = config_dir / f"{name}.yml"
        path.write_text(yaml.safe_dump({
            "training": {"epochs": 3},
            "experiments": {"model": {}},
        }), encoding="utf-8")
        train_configs[name] = path

    train_state = root / "pairlie-run" / "model" / "train_state.pt"
    train_state.parent.mkdir(parents=True)
    torch.save({"epoch": 1}, train_state)
    valid_checkpoint = root / "hidenet-model.pth"
    valid_checkpoint.write_bytes(b"verified model")
    completed_eval = root / "pairlie-eval.json"
    completed_eval.write_bytes(b"verified evaluation")
    stale_eval = root / "hidenet-eval.json"
    stale_eval.write_bytes(b"changed evaluation")

    config = {
        "tasks": [
            {"id": "lol-pairlie-original", "operation": "resumable_train",
             "config_path": str(train_configs["pairlie"])},
            {"id": "lol-hidenet-full", "operation": "resumable_train",
             "config_path": str(train_configs["hidenet"])},
            {"id": "lol-pairlie-original-eval", "kind": "external_ablation", "operation": "controlled_eval"},
            {"id": "lol-hidenet-full-eval", "kind": "external_ablation", "operation": "controlled_eval"},
        ],
    }
    state = {"tasks": {
        "lol-pairlie-original": {
            "run_output_dir": str(train_state.parents[1]),
        },
        "lol-hidenet-full": {
            "status": "complete",
            "completed_experiments": {
                "model": {"path": str(valid_checkpoint), "sha256": sha256_file(valid_checkpoint)},
            },
        },
        "lol-pairlie-original-eval": {
            "status": "complete",
            "artifacts": [{"path": str(completed_eval), "sha256": sha256_file(completed_eval)}],
            "training_dependency": {
                "task_id": "lol-pairlie-original", "checkpoints": {"model": "a" * 64},
            },
        },
        "lol-hidenet-full-eval": {
            "status": "complete",
            "artifacts": [{"path": str(stale_eval), "sha256": "0" * 64}],
            "training_dependency": {
                "task_id": "lol-hidenet-full",
                "checkpoints": {"model": sha256_file(valid_checkpoint)},
            },
        },
    }}
    profile = {
        "pairlie_epoch_seconds": 2,
        "hidenet_epoch_seconds": 4,
        "pairlie_eval_seconds_per_image": 1,
        "hidenet_eval_seconds_per_image": 2,
    }
    assert _remaining_work_estimate(
        {"root": root}, profile, config, state, overhead_seconds=10, margin_ratio=0.15,
    ) == pytest.approx(21.5)
