import sys
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from net.net import HiDeNet
from revision import metrics, runner


def test_sice_exposure_names_map_to_scene_reference():
    assert runner._reference_name({"reference_mode": "sice_exposure_scene", "reference_extension": "JPG"}, "10_1.JPG") == "10.JPG"
    assert runner._reference_name({"reference_mode": "sice_exposure_scene", "reference_extension": "JPG"}, "11_3.JPG") == "11.JPG"
    with pytest.raises(runner.RunnerError):
        runner._reference_name({"reference_mode": "sice_exposure_scene"}, "invalid.JPG")


def test_same_directory_pair_uses_aligned_crop_and_training_gamma(tmp_path):
    data_root = tmp_path / "data"
    group = data_root / "training" / "1"
    group.mkdir(parents=True)
    Image.fromarray(np.full((32, 32, 3), 32, dtype=np.uint8)).save(group / "a.png")
    Image.fromarray(np.full((32, 32, 3), 64, dtype=np.uint8)).save(group / "b.png")
    config = {
        "data_root": str(data_root),
        "pairing_mode": "same_directory_distinct_files",
        "training_exposure": 2.0,
        "training_gamma": 2.0,
        "training": {"data_dir": "training", "patch_size": 16},
    }
    first, second = runner._load_training_pair(config, 0, {"kind": "train"})
    assert first.shape == second.shape == (1, 3, 16, 16)
    assert torch.allclose(first, torch.full_like(first, (64 / 255) ** 2))
    assert torch.allclose(second, torch.full_like(second, (128 / 255) ** 2))


def test_photometric_mode_returns_two_views_with_same_geometry():
    config = {
        "pairing_mode": "photometric_two_views",
        "training_exposure": 1.0,
        "training_gamma": 1.0,
        "training": {"patch_size": 32, "view_strength": 0.15},
    }
    first, second = runner._load_training_pair(config, 0, {"kind": "train_smoke"})
    assert first.shape == second.shape == (1, 3, 32, 32)
    assert not torch.equal(first, second)


def test_training_protocol_names_keep_the_two_entry_points_distinct(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    config = {
        "data_root": str(data_root),
        "work_dir": str(tmp_path / "work"),
        "pairing_mode": "photometric_two_views",
        "training_exposure": 1.0,
        "training_gamma": 1.0,
        "inference_gamma": 0.2,
        "training_protocols": {
            "main.py": "same_directory_distinct_files",
            "ablation.py": "photometric_two_views",
        },
        "tasks": [{"id": "protocol-smoke", "kind": "train_smoke"}],
    }
    assert runner._config_errors(config) == []
    config["training_protocols"]["ablation.py"] = "same_directory_distinct_files"
    assert any("unsupported training protocol" in error for error in runner._config_errors(config))


def test_external_ablation_list_uses_configured_source_root_and_logs_command(tmp_path):
    pytest.importorskip("yaml")
    source_root = tmp_path / "peerj_source"
    source_root.mkdir()
    config_dir = source_root / "configs"
    config_dir.mkdir()
    external_script = source_root / "ablation.py"
    external_script.write_text(
        "import sys\nprint('candidate list invoked:', ' '.join(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    external_config = config_dir / "ablation.yml"
    external_config.write_text("{}\n", encoding="utf-8")
    data_root = tmp_path / "data"
    data_root.mkdir()
    config = {
        "run_id": "external-ablation-list",
        "data_root": str(data_root),
        "work_dir": str(tmp_path / "work"),
        "device": "cpu",
        "gpu_budget_hours": 0,
        "pairing_mode": "photometric_two_views",
        "training_exposure": 1.0,
        "training_gamma": 1.0,
        "inference_gamma": 0.2,
        "training_protocols": {
            "main.py": "same_directory_distinct_files",
            "ablation.py": "photometric_two_views",
        },
        "tasks": [{
            "id": "external-list",
            "kind": "external_ablation",
            "entry_point": "ablation.py",
            "source_root": str(source_root),
            "config_path": "configs/ablation.yml",
            "operation": "list",
            "execution_device": "cpu",
        }],
    }
    config_path = tmp_path / "run.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    args = runner._parser().parse_args(["run", "--config", str(config_path)])
    assert runner._command(args) == 0
    state = json.loads((tmp_path / "work" / "state.json").read_text())
    entry = state["tasks"]["external-list"]
    assert entry["status"] == "complete"
    assert "--config" in Path(entry["log"]).read_text()
    assert "--list" in Path(entry["log"]).read_text()
    assert runner._artifacts_valid(config, entry)


def test_training_and_inference_gamma_are_independent():
    torch.manual_seed(5)
    model = HiDeNet(num=4, proxy_num=4, gamma=0.6).eval()
    image = torch.rand(1, 3, 16, 16)
    with torch.no_grad():
        output_a = model(image, gamma=0.2, return_dict=True)
        output_b = model(image, gamma=0.8, return_dict=True)
    assert not torch.allclose(output_a["enhanced"], output_b["enhanced"])
    assert model.gamma == 0.6


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.reflectance = nn.Conv2d(3, 3, 1)
        self.illumination = nn.Conv2d(3, 1, 1)

    def forward(self, image, gamma=None, return_dict=False):
        reflectance = torch.sigmoid(self.reflectance(image))
        illumination = torch.sigmoid(self.illumination(image))
        result = {
            "reflectance": reflectance,
            "illumination": illumination,
            "proxy": image,
            "enhanced": reflectance * illumination.clamp_min(1e-4).pow(0.6 if gamma is None else gamma),
        }
        return result if return_dict else result["enhanced"]


def test_paired_loss_covers_both_views_and_all_terms():
    model = TinyModel()
    first = torch.rand(1, 3, 16, 16, requires_grad=True)
    second = torch.rand(1, 3, 16, 16, requires_grad=True)
    total, components, output = runner._paired_loss(model, first, second, {}, 0.2)
    total.backward()
    assert set(components) == {"reconstruction", "reflectance_consistency", "illumination_smoothness", "total"}
    assert output["illumination"].shape == (1, 1, 16, 16)
    assert all(np.isfinite(value) for value in components.values())
    assert first.grad is not None and torch.count_nonzero(first.grad) > 0
    assert second.grad is not None and torch.count_nonzero(second.grad) > 0
    assert model.reflectance.weight.grad is not None


def test_complete_training_checkpoint_restores_model_optimizer_scheduler_and_rng(tmp_path):
    torch.manual_seed(17)
    source = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(source.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    loss = source(torch.ones(1, 2)).square().mean()
    loss.backward()
    optimizer.step()
    scheduler.step()
    random.seed(29)
    np.random.seed(30)
    torch.manual_seed(31)
    path = tmp_path / "full-checkpoint.pt"
    runner._save_training_checkpoint(path, source, optimizer, scheduler, 1, 4, "fingerprint", {"device": "cpu"})
    expected_rng = (random.random(), np.random.random(), torch.rand(1))
    expected = {key: value.detach().clone() for key, value in source.state_dict().items()}
    restored = nn.Linear(2, 1)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.01)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, step_size=1)
    payload = runner._restore_training_checkpoint(path, restored, restored_optimizer, restored_scheduler, "fingerprint")
    assert payload["step"] == 1
    assert payload["epoch"] == 0
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    for key, value in restored.state_dict().items():
        assert torch.equal(value, expected[key])
    assert restored_optimizer.state_dict()["state"].keys() == optimizer.state_dict()["state"].keys()
    actual_rng = (random.random(), np.random.random(), torch.rand(1))
    assert actual_rng[0] == expected_rng[0]
    assert actual_rng[1] == expected_rng[1]
    assert torch.equal(actual_rng[2], expected_rng[2])


def test_artifact_skip_requires_matching_hash(tmp_path):
    artifact = tmp_path / "result.json"
    artifact.write_text("valid")
    entry = {"artifacts": [{"path": str(artifact), "sha256": runner._sha256(artifact)}]}
    assert runner._artifacts_valid({}, entry)
    artifact.write_text("changed")
    assert not runner._artifacts_valid({}, entry)


def test_export_includes_external_generated_artifact_with_safe_archive_path(tmp_path):
    external = tmp_path / "private-output" / "exp1" / "model.pth"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"generated candidate checkpoint")
    work_dir = tmp_path / "work"
    config = {"work_dir": str(work_dir), "run_id": "external-export"}
    state = {
        "tasks": {
            "external": {
                "status": "complete",
                "artifacts": [{
                    "path": str(external),
                    "sha256": runner._sha256(external),
                    "bytes": external.stat().st_size,
                    "archive_path": "external_ablation/exp1/model.pth",
                }],
            }
        }
    }
    result = runner._export(config, state)
    with zipfile.ZipFile(result["bundle"]) as archive:
        assert archive.read("external_ablation/exp1/model.pth") == b"generated candidate checkpoint"
        manifest = archive.read("export/SHA256SUMS.txt").decode()
        assert "external_ablation/exp1/model.pth" in manifest


def test_zero_gpu_budget_rejects_full_training():
    config = {"device": "cpu", "gpu_budget_hours": 0}
    with pytest.raises(runner.RunnerError, match="full-training tasks are disabled"):
        runner._train_task(config, {"id": "full", "kind": "train", "steps": 10}, {}, "fingerprint", None, False)


def test_deadline_exports_resumable_checkpoint(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    work_dir = tmp_path / "run"
    config = {
        "run_id": "deadline-smoke",
        "data_root": str(data_root),
        "work_dir": str(work_dir),
        "device": "cpu",
        "gpu_budget_hours": 0,
        "pairing_mode": "photometric_two_views",
        "training_exposure": 1.0,
        "training_gamma": 1.0,
        "inference_gamma": 0.2,
        "model": {"channels": 4, "proxy_channels": 4},
        "training": {"patch_size": 8, "checkpoint_interval": 1},
        "loss": {},
        "tasks": [{"id": "deadline-smoke", "kind": "train_smoke"}],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    args = runner._parser().parse_args([
        "run", "--config", str(config_path), "--deadline-seconds", "-1",
    ])
    assert runner._command(args) == 130
    checkpoint = work_dir / "checkpoints" / "deadline-smoke.pt"
    assert checkpoint.is_file()
    state = json.loads((work_dir / "state.json").read_text())
    entry = state["tasks"]["deadline-smoke"]
    assert entry["status"] == "interrupted"
    assert any(item["path"] == str(checkpoint) for item in entry["artifacts"])
    bundle = work_dir / "export" / "deadline-smoke.zip"
    assert bundle.is_file()
    with zipfile.ZipFile(bundle) as archive:
        assert "checkpoints/deadline-smoke.pt" in archive.namelist()


def test_resume_ignores_checkpoint_from_a_different_task_fingerprint(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    work_dir = tmp_path / "run"
    checkpoint = work_dir / "checkpoints" / "stale-smoke.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint from an old task fingerprint")
    work_dir.mkdir(exist_ok=True)
    (work_dir / "state.json").write_text(json.dumps({
        "schema_version": 1,
        "run_id": "stale-smoke",
        "tasks": {
            "stale-smoke": {
                "status": "interrupted",
                "fingerprint": "old-fingerprint",
                "items": {},
                "artifacts": [],
            }
        },
    }))
    config = {
        "run_id": "stale-smoke",
        "data_root": str(data_root),
        "work_dir": str(work_dir),
        "device": "cpu",
        "gpu_budget_hours": 0,
        "pairing_mode": "photometric_two_views",
        "training_exposure": 1.0,
        "training_gamma": 1.0,
        "inference_gamma": 0.2,
        "model": {"channels": 4, "proxy_channels": 4},
        "training": {"patch_size": 8, "checkpoint_interval": 1},
        "loss": {},
        "tasks": [{"id": "stale-smoke", "kind": "train_smoke"}],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    args = runner._parser().parse_args(["resume", "--config", str(config_path)])
    assert runner._command(args) == 0
    state = json.loads((work_dir / "state.json").read_text())
    summary = json.loads((work_dir / "artifacts" / "stale-smoke" / "summary.json").read_text())
    assert state["tasks"]["stale-smoke"]["status"] == "complete"
    assert summary["restored_from_step"] == 0


def test_metric_implementation_matches_fixed_rgb_reference():
    reference = np.full((32, 32, 3), 90, dtype=np.uint8)
    identical = reference.copy()
    brighter = np.full((32, 32, 3), 100, dtype=np.uint8)
    assert np.isinf(metrics.calculate_psnr(identical, reference))
    assert metrics.calculate_ssim(identical, reference) == pytest.approx(1.0)
    assert metrics.calculate_psnr(brighter, reference) == pytest.approx(28.1308036)
