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


def test_external_data_manifest_fingerprints_images_and_detects_overlap(tmp_path):
    pytest.importorskip("yaml")
    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    (source / "ablation.py").write_text("pass\n")
    train, test, reference = (tmp_path / name for name in ("train", "test", "reference"))
    for folder, value in ((train, 30), (test, 40), (reference, 50)):
        folder.mkdir()
        Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(folder / "sample.png")
    external_config = source / "configs" / "ablation.yml"
    external_config.write_text(json.dumps({"data": {"train_low": str(train), "test_low": str(test), "test_reference": str(reference)},
                                           "training": {"epochs": 1, "patch_size": 8},
                                           "experiments": {"exp": {}}, "output_dir": str(tmp_path / "output")}))
    config = {"data_root": str(tmp_path), "work_dir": str(tmp_path / "work"), "pairing_mode": "photometric_two_views",
              "training_exposure": 1.0, "training_gamma": 1.0, "inference_gamma": 0.2,
              "tasks": [{"id": "smoke", "kind": "external_ablation", "operation": "cpu_smoke", "entry_point": "ablation.py",
                         "source_root": str(source), "config_path": "configs/ablation.yml", "execution_device": "cpu"}]}
    manifest_a, errors = runner._manifest(config)
    assert not errors
    assert str(test / "sample.png") in {entry["path"] for entry in manifest_a}
    digest_a = runner._canonical_hash(manifest_a)
    Image.fromarray(np.full((8, 8, 3), 60, dtype=np.uint8)).save(test / "sample.png")
    manifest_b, errors = runner._manifest(config)
    assert not errors
    assert runner._canonical_hash(manifest_b) != digest_a
    overlap = {"data": {"train_low": str(train), "test_low": str(train), "test_reference": str(reference)}}
    assert any("overlap" in error for error in runner._external_data_overlap_errors("smoke", source, overlap))


def test_external_smoke_requires_expected_model_checkpoint(tmp_path):
    pytest.importorskip("yaml")
    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    (source / "ablation.py").write_text("pass\n")
    (source / "configs" / "ablation.yml").write_text(json.dumps({"device": "cpu", "experiments": {"exp": {}}, "output_dir": "out"}))
    task = {"id": "smoke", "operation": "cpu_smoke", "entry_point": "ablation.py", "source_root": str(source), "config_path": "configs/ablation.yml"}
    config = {"data_root": str(tmp_path), "work_dir": str(tmp_path / "work"), "deadline_buffer_seconds": 0}
    state = {"tasks": {"smoke": {"status": "running", "artifacts": []}}}
    with pytest.raises(runner.RunnerError, match="did not create expected checkpoint"):
        runner._external_ablation_task(config, task, state["tasks"]["smoke"], "fingerprint", None, state)


def test_external_smoke_skips_hash_valid_completed_variant(tmp_path):
    pytest.importorskip("yaml")
    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    (source / "ablation.py").write_text("raise SystemExit(91)\n")
    (source / "configs" / "ablation.yml").write_text(json.dumps({"device": "cpu", "experiments": {"exp": {}}, "output_dir": "out"}))
    work = tmp_path / "work"
    checkpoint = work / "outputs" / "exp" / "model.pth"
    checkpoint.parent.mkdir(parents=True)
    torch.save({"weight": torch.ones(1)}, checkpoint)
    record = {"path": str(checkpoint), "sha256": runner._sha256(checkpoint), "bytes": checkpoint.stat().st_size}
    entry = {"status": "running", "run_output_dir": str(work / "outputs"), "completed_experiments": {"exp": record}, "artifacts": []}
    state = {"tasks": {"smoke": entry}}
    task = {"id": "smoke", "operation": "cpu_smoke", "entry_point": "ablation.py", "source_root": str(source), "config_path": "configs/ablation.yml"}
    runner._external_ablation_task({"data_root": str(tmp_path), "work_dir": str(work), "deadline_buffer_seconds": 0}, task, entry, "fingerprint", None, state)
    assert entry["status"] == "complete"


def test_external_reload_validates_every_dependency_before_execution(tmp_path):
    pytest.importorskip("yaml")
    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    marker = tmp_path / "eval-ran"
    (source / "ablation.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    (source / "configs" / "ablation.yml").write_text(json.dumps({"device": "cpu", "experiments": {"exp1": {}, "exp2": {}}, "output_dir": "out"}))
    checkpoint = tmp_path / "exp2-model.pth"
    checkpoint.write_bytes(b"verified second checkpoint")
    smoke = {"id": "smoke", "kind": "external_ablation", "operation": "cpu_smoke", "entry_point": "ablation.py",
             "source_root": str(source), "config_path": "configs/ablation.yml"}
    evaluate = {**smoke, "id": "eval", "operation": "reload_eval"}
    state = {"tasks": {"smoke": {"status": "complete", "completed_experiments": {
                            "exp2": {"path": str(checkpoint), "sha256": runner._sha256(checkpoint)}}, "artifacts": []},
                        "eval": {"status": "running", "artifacts": []}}}
    with pytest.raises(runner.RunnerError, match="fresh verified training checkpoint"):
        runner._external_ablation_task({"data_root": str(tmp_path), "work_dir": str(tmp_path / "work"), "tasks": [smoke, evaluate]}, evaluate,
                                       state["tasks"]["eval"], "fingerprint", None, state)
    assert not marker.exists()


def test_external_eval_dependency_invalidates_when_checkpoint_changes(tmp_path):
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"verified checkpoint")
    digest = runner._sha256(checkpoint)
    training = {"status": "complete", "completed_experiments": {
        "exp": {"path": str(checkpoint), "sha256": digest},
    }}
    evaluate = {"id": "eval", "kind": "external_ablation", "operation": "reload_eval"}
    entry = {"training_dependency": {"task_id": "train", "checkpoints": {"exp": digest}}}
    state = {"tasks": {"train": training}}
    assert runner._external_dependencies_valid({}, evaluate, entry, state)
    checkpoint.write_bytes(b"changed checkpoint")
    assert not runner._external_dependencies_valid({}, evaluate, entry, state)


def test_run_skips_verified_external_training_task(tmp_path):
    pytest.importorskip("yaml")
    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    data_dirs = [tmp_path / name for name in ("train", "test", "reference")]
    for index, folder in enumerate(data_dirs, start=10):
        folder.mkdir()
        Image.fromarray(np.full((8, 8, 3), index, dtype=np.uint8)).save(folder / "sample.png")
    counter = tmp_path / "external-invocations.txt"
    script = source / "ablation.py"
    script.write_text(
        "import argparse\nfrom pathlib import Path\nimport torch\nimport yaml\n"
        "p=argparse.ArgumentParser(); p.add_argument('--config'); p.add_argument('--stage'); "
        "p.add_argument('--experiment'); p.add_argument('--list', action='store_true'); a=p.parse_args()\n"
        f"counter=Path({str(counter)!r}); counter.write_text(str(int(counter.read_text())+1) if counter.exists() else '1')\n"
        "settings=yaml.safe_load(Path(a.config).read_text()); "
        "output=Path(settings['output_dir'])/a.experiment/'model.pth'; output.parent.mkdir(parents=True, exist_ok=True); "
        "torch.save({'weight': torch.ones(1)}, output)\n",
        encoding="utf-8",
    )
    external_config = source / "configs" / "ablation.yml"
    external_config.write_text(json.dumps({
        "device": "cpu",
        "data": {key: str(path) for key, path in zip(("train_low", "test_low", "test_reference"), data_dirs)},
        "training": {"epochs": 1, "patch_size": 8}, "experiments": {"exp": {}},
        "output_dir": str(tmp_path / "external-output"),
    }))
    config = {
        "run_id": "skip-external-training", "data_root": str(tmp_path), "work_dir": str(tmp_path / "work"),
        "device": "cpu", "gpu_budget_hours": 0, "pairing_mode": "photometric_two_views",
        "training_exposure": 1.0, "training_gamma": 1.0, "inference_gamma": 0.2,
        "training_protocols": {"main.py": "same_directory_distinct_files", "ablation.py": "photometric_two_views"},
        "tasks": [{"id": "smoke", "kind": "external_ablation", "entry_point": "ablation.py",
                   "source_root": str(source), "config_path": "configs/ablation.yml", "operation": "cpu_smoke",
                   "execution_device": "cpu"}],
    }
    config_path = tmp_path / "run.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    args = runner._parser().parse_args(["run", "--config", str(config_path)])
    assert runner._command(args) == 0
    assert runner._command(args) == 0
    assert counter.read_text() == "1"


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
    artifact = tmp_path / "exp1" / "model.pth"
    artifact.parent.mkdir()
    artifact.write_text("valid")
    entry = {"artifacts": [{"path": str(artifact), "sha256": runner._sha256(artifact)}]}
    assert runner._artifacts_valid({}, entry)
    artifact.write_text("changed")
    assert not runner._artifacts_valid({}, entry)


def test_eval_artifact_change_does_not_invalidate_training_artifact(tmp_path):
    checkpoint, report = tmp_path / "model.pth", tmp_path / "table3.csv"
    checkpoint.write_bytes(b"validated model")
    report.write_text("score\n1\n")
    training_entry = {"artifacts": [{"path": str(checkpoint), "sha256": runner._sha256(checkpoint)}]}
    evaluation_entry = {"artifacts": [{"path": str(report), "sha256": runner._sha256(report)}]}
    report.write_text("score\n2\n")
    assert runner._artifacts_valid({}, training_entry)
    assert not runner._artifacts_valid({}, evaluation_entry)


def test_export_includes_external_generated_artifact_with_safe_archive_path(tmp_path):
    external = tmp_path / "private-output" / "exp1" / "model.pth"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"generated candidate checkpoint")
    (external.parent.parent / "unrelated-private-image.png").write_bytes(b"must not be exported")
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
        assert all("unrelated-private-image.png" not in name for name in archive.namelist())
        manifest = archive.read("export/SHA256SUMS.txt").decode()
        assert "external_ablation/exp1/model.pth" in manifest


def test_export_rejects_archive_path_collision(tmp_path):
    first, second = tmp_path / "one.pth", tmp_path / "two.pth"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    def artifact(path):
        return {"path": str(path), "sha256": runner._sha256(path), "bytes": path.stat().st_size,
                "archive_path": "external_ablation/exp1/model.pth"}
    state = {"tasks": {"one": {"artifacts": [artifact(first)]}, "two": {"artifacts": [artifact(second)]}}}
    with pytest.raises(runner.RunnerError, match="multiple artifacts map"):
        runner._export({"work_dir": str(tmp_path / "work")}, state)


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


def test_alternate_jpeg_decoder_applies_only_to_jpeg_inputs(tmp_path):
    pixels = np.random.default_rng(0).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "a.png")
    Image.fromarray(pixels).save(tmp_path / "a.JPG", quality=90)
    fake = tmp_path / "djpeg"
    fake.write_text("#!/bin/sh\nprintf 'P6\\n1 1\\n255\\n\\001\\002\\003'\n", encoding="utf-8")
    fake.chmod(0o755)
    assert np.array_equal(metrics.decode_rgb(tmp_path / "a.png", fake), pixels)
    assert metrics.decode_rgb(tmp_path / "a.JPG", fake).tolist() == [[[1, 2, 3]]]
    assert metrics.decode_rgb(tmp_path / "a.JPG").shape == (16, 16, 3)


FAKE_RESUMABLE_SOURCE = """
import random
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent
class net(torch.nn.Module):
    def __init__(self, width=2):
        super().__init__()
        self.layer = torch.nn.Conv2d(3, width, 3, padding=1)
        self.out = torch.nn.Conv2d(width, 3, 1)
    def forward(self, image):
        return self.out(torch.relu(self.layer(image)))
class PhotometricPairDataset(torch.utils.data.Dataset):
    def __init__(self, paths, patch_size, exposure_range, gamma_range):
        self.paths, self.exposure_range = paths, exposure_range
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, index):
        image = torch.rand(3, 8, 8) * (index + 1) / len(self.paths)
        return image * random.uniform(*self.exposure_range), image * random.uniform(*self.exposure_range)
def training_images(data):
    return sorted(Path(data["train_low"]).iterdir())
def paired_loss(model, first, second, weights):
    return ((model(first) - second) ** 2).mean() + weights["proxy"] * ((model(second) - first) ** 2).mean()
def reference_train(config, name):
    settings, seed = config["training"], config["seed"]
    dataset = PhotometricPairDataset(training_images(config["data"]), None, settings["exposure_range"], None)
    torch.manual_seed(seed)
    model = net(**config["experiments"][name])
    random.seed(seed)
    torch.manual_seed(seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True,
                                         num_workers=0, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=settings["lr_step_epochs"], gamma=settings["lr_multiplier"])
    model.train()
    for _ in range(settings["epochs"]):
        for first, second in loader:
            optimizer.zero_grad()
            paired_loss(model, first, second, settings["loss_weights"]).backward()
            optimizer.step()
        scheduler.step()
    return model.state_dict()
"""


def test_external_resumable_train_matches_uninterrupted_reference_and_exports_partial_state(tmp_path):
    yaml = pytest.importorskip("yaml")
    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    (source / "ablation.py").write_text(FAKE_RESUMABLE_SOURCE, encoding="utf-8")
    folders = [tmp_path / name for name in ("train", "test", "reference")]
    for offset, folder in enumerate(folders):
        folder.mkdir()
        for index in range(3):
            Image.fromarray(np.full((8, 8, 3), 10 * offset + index, dtype=np.uint8)).save(folder / f"{index}.png")
    settings = {
        "device": "cpu", "seed": 7, "output_dir": str(tmp_path / "unused-output"),
        "data": {key: str(path) for key, path in zip(("train_low", "test_low", "test_reference"), folders)},
        "training": {"epochs": 5, "batch_size": 2, "patch_size": 8, "workers": 0, "learning_rate": 0.01,
                     "lr_step_epochs": 2, "lr_multiplier": 0.5, "exposure_range": [0.6, 1.4], "gamma_range": [0.8, 1.2],
                     "loss_weights": {"proxy": 2}},
        "experiments": {"small": {"width": 2}, "large": {"width": 4}},
    }
    (source / "configs" / "ablation.yml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    config = {
        "run_id": "resumable", "data_root": str(tmp_path), "work_dir": str(tmp_path / "work"), "device": "cpu",
        "gpu_budget_hours": 0, "pairing_mode": "photometric_two_views", "training_exposure": 1.0,
        "training_gamma": 1.0, "inference_gamma": 0.2,
        "training_protocols": {"main.py": "same_directory_distinct_files", "ablation.py": "photometric_two_views"},
        "tasks": [{"id": "train", "kind": "external_ablation", "entry_point": "ablation.py", "source_root": str(source),
                   "config_path": "configs/ablation.yml", "operation": "resumable_train", "execution_device": "cpu"}],
    }
    config_path = tmp_path / "run.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    parse = runner._parser().parse_args
    assert runner._command(parse(["run", "--config", str(config_path), "--interrupt-after-items", "2"])) != 0
    state = json.loads((tmp_path / "work" / "state.json").read_text())
    assert state["tasks"]["train"]["status"] == "interrupted"
    partial = [item for item in state["tasks"]["train"]["artifacts"] if item["path"].endswith("train_state.pt")]
    assert len(partial) == 1 and torch.load(partial[0]["path"], weights_only=False)["epoch"] == 2
    assert runner._command(parse(["export", "--config", str(config_path)])) == 0
    with zipfile.ZipFile(next((tmp_path / "work").rglob("*.zip"))) as archive:
        assert any(name.startswith("external_ablation/train/") and name.endswith("/train_state.pt") for name in archive.namelist())
    assert runner._command(parse(["resume", "--config", str(config_path), "--interrupt-after-items", "2"])) != 0
    assert runner._command(parse(["resume", "--config", str(config_path)])) == 0
    state = json.loads((tmp_path / "work" / "state.json").read_text())
    entry = state["tasks"]["train"]
    assert entry["status"] == "complete"
    sys.path.insert(0, str(source))
    try:
        sys.modules.pop("ablation", None)
        import ablation
        for name in ("small", "large"):
            resumed = torch.load(entry["completed_experiments"][name]["path"], weights_only=True)
            reference = ablation.reference_train(settings, name)
            assert resumed.keys() == reference.keys()
            assert all(torch.equal(resumed[key], reference[key]) for key in reference)
    finally:
        sys.path.remove(str(source))
        sys.modules.pop("ablation", None)
    assert runner._command(parse(["run", "--config", str(config_path)])) == 0
    assert runner._command(parse(["export", "--config", str(config_path)])) == 0


def test_controlled_comparison_preflight_and_model_override(tmp_path):
    yaml = pytest.importorskip("yaml")
    import csv
    import hashlib

    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    (source / "ablation.py").write_text(FAKE_RESUMABLE_SOURCE, encoding="utf-8")
    other = tmp_path / "other_net.py"
    other.write_text(
        "import torch\nclass net(torch.nn.Module):\n    def __init__(self):\n        super().__init__()\n"
        "        self.only = torch.nn.Conv2d(3, 3, 1)\n    def forward(self, image):\n        return self.only(image)\n",
        encoding="utf-8")
    keys = ("train_low", "val_low", "val_reference", "test_low", "test_reference")
    folders = {key: tmp_path / key for key in keys}
    for offset, folder in enumerate(folders.values()):
        folder.mkdir()
        for index in range(3):
            Image.fromarray(np.full((8, 8, 3), 10 * offset + index, dtype=np.uint8)).save(folder / f"{index}.png")
    manifest = tmp_path / "train.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", "low_sha256"])
        for path in sorted(folders["train_low"].iterdir()):
            writer.writerow([path.name, hashlib.sha256(path.read_bytes()).hexdigest()])
    base = {
        "device": "cpu", "seed": 7, "output_dir": str(tmp_path / "unused-output"),
        "data": {**{key: str(path) for key, path in folders.items()}, "train_manifest": str(manifest)},
        "training": {"epochs": 2, "batch_size": 1, "patch_size": 8, "workers": 0, "learning_rate": 0.01,
                     "lr_step_epochs": 1, "lr_multiplier": 0.5, "exposure_range": [0.6, 1.4], "gamma_range": [0.8, 1.2],
                     "loss_weights": {"proxy": 2}},
        "evaluation": {"enhancement_gamma": 0.14},
    }
    reference = {**base, "model": {"file": str(other), "sha256": hashlib.sha256(other.read_bytes()).hexdigest()},
                 "experiments": {"reference_net": {}}}
    candidate = {**base, "experiments": {"small": {"width": 2}}}

    def write(reference_settings, candidate_settings):
        (source / "configs" / "reference.yml").write_text(yaml.safe_dump(reference_settings), encoding="utf-8")
        (source / "configs" / "candidate.yml").write_text(yaml.safe_dump(candidate_settings), encoding="utf-8")

    def task(task_id, name):
        return {"id": task_id, "kind": "external_ablation", "entry_point": "ablation.py", "source_root": str(source),
                "config_path": f"configs/{name}.yml", "operation": "resumable_train", "execution_device": "cpu"}

    config = {
        "run_id": "controlled", "data_root": str(tmp_path), "work_dir": str(tmp_path / "work"), "device": "cpu",
        "gpu_budget_hours": 0, "pairing_mode": "photometric_two_views", "training_exposure": 1.0,
        "training_gamma": 1.0, "inference_gamma": 0.14,
        "training_protocols": {"main.py": "same_directory_distinct_files", "ablation.py": "photometric_two_views"},
        "controlled_comparisons": [["reference", "candidate"]],
        "tasks": [task("reference", "reference"), task("candidate", "candidate")],
    }
    write(reference, candidate)
    assert runner._external_ablation_errors(config) == []

    write(reference, {**candidate, "training": {**base["training"], "epochs": 3}})
    assert any("training settings differ" in error for error in runner._external_ablation_errors(config))
    write({**reference, "model": {**reference["model"], "sha256": "0" * 64}}, candidate)
    assert any("model file SHA-256 differs" in error for error in runner._external_ablation_errors(config))

    write(reference, candidate)
    Image.fromarray(np.full((8, 8, 3), 200, dtype=np.uint8)).save(folders["train_low"] / "extra.png")
    assert any("does not match train_manifest" in error for error in runner._external_ablation_errors(config))
    (folders["train_low"] / "extra.png").unlink()
    Image.open(folders["train_low"] / "0.png").save(folders["val_low"] / "copy.png")
    assert any("identical image content" in error for error in runner._external_ablation_errors(config))
    (folders["val_low"] / "copy.png").unlink()

    config_path = tmp_path / "run.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert runner._command(runner._parser().parse_args(["run", "--config", str(config_path)])) == 0
    state = json.loads((tmp_path / "work" / "state.json").read_text())
    weights = torch.load(state["tasks"]["reference"]["completed_experiments"]["reference_net"]["path"], weights_only=True)
    assert set(weights) == {"only.weight", "only.bias"}
    weights = torch.load(state["tasks"]["candidate"]["completed_experiments"]["small"]["path"], weights_only=True)
    assert "layer.weight" in weights


def test_lol_split_holds_out_validation_scenes_and_flags_test_scene_reuse(tmp_path, monkeypatch):
    from revision import lol_split

    monkeypatch.setattr(lol_split, "SPLITS", {"our485": 12, "eval15": 2})
    rng = np.random.default_rng(0)
    scenes = [rng.integers(0, 255, (40, 60, 3), dtype=np.uint8) for _ in range(7)]

    def save(split, name, scene, level):
        for kind, pixels in (("high", scenes[scene]), ("low", scenes[scene] // level)):
            folder = tmp_path / "lol" / split / kind
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(folder / f"{name}.png")

    for index in range(12):
        save("our485", index + 1, index // 2, 8 + index)
    save("eval15", 100, 0, 30)
    save("eval15", 101, 6, 31)
    parts, summary = lol_split.build(tmp_path / "lol", seed=1, val_fraction=0.34, scene_threshold=0.85,
                                     isolation_threshold=0.75)
    assert [len(parts[key]) for key in ("train", "val", "test")] == [8, 4, 2]
    assert summary["overlap_checks"]["train_vs_val"]["shared_scene_groups"] == 0
    assert summary["overlap_checks"]["val_vs_test"]["shared_scene_groups"] == 0
    assert summary["official_split_scene_leak"]["our485_images_flagged"] == ["1.png", "2.png"]
    assert summary["overlap_checks"]["train_vs_test"]["shared_scene_groups"] == 1
    parts, summary = lol_split.build(tmp_path / "lol", seed=1, val_fraction=0.34, scene_threshold=0.85,
                                     isolation_threshold=0.75, train_policy="exclude_test_scenes")
    assert summary["overlap_checks"]["train_vs_test"]["shared_scene_groups"] == 0
    assert [(row["name"], row["test_images_in_scene"]) for row in parts["excluded"]] == [("1.png", "100.png"), ("2.png", "100.png")]
    counts = lol_split.materialize(tmp_path / "lol", parts, tmp_path / "data")
    assert counts == {"test_low": 2, "test_reference": 2, "train_low": 6, "val_low": 4, "val_reference": 4}


TRIPLE_SOURCE = FAKE_RESUMABLE_SOURCE.replace(
    "        return self.out(torch.relu(self.layer(image)))",
    "        value = torch.sigmoid(self.out(torch.relu(self.layer(image))))\n        return value, value, image",
).replace("model(first) - second", "model(first)[0] - second").replace("model(second) - first", "model(second)[0] - first")
TRIPLE_OTHER = (
    "import torch\nclass net(torch.nn.Module):\n    def __init__(self):\n        super().__init__()\n"
    "        self.only = torch.nn.Conv2d(3, 3, 1)\n    def forward(self, image):\n"
    "        value = torch.sigmoid(self.only(image))\n        return value, value, image\n")


def test_controlled_eval_exports_and_scores_both_networks_with_one_rule_set(tmp_path):
    yaml = pytest.importorskip("yaml")
    pytest.importorskip("lpips")
    import csv
    import hashlib

    from revision import external_controlled_eval as controlled

    if not (Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth").is_file():
        pytest.skip("LPIPS needs pre-downloaded AlexNet weights (set TORCH_HOME)")

    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    source = tmp_path / "source"
    (source / "configs").mkdir(parents=True)
    (source / "ablation.py").write_text(TRIPLE_SOURCE, encoding="utf-8")
    other = tmp_path / "other_net.py"
    other.write_text(TRIPLE_OTHER, encoding="utf-8")
    random_state = np.random.RandomState(0)
    data = {}
    for split, count in (("train", 2), ("val", 2), ("test", 3)):
        rows = []
        for kind in ("low", "reference"):
            if split == "train" and kind == "reference":
                continue
            folder = tmp_path / f"{split}_{kind}"
            folder.mkdir()
            data[f"{split}_{kind}"] = str(folder)
            for index in range(count):
                Image.fromarray(random_state.randint(0, 255, (48, 64, 3), dtype=np.uint8)).save(folder / f"{index}.png")
        for index in range(count):
            row = {"name": f"{index}.png", "low_sha256": digest(tmp_path / f"{split}_low" / f"{index}.png"),
                   "width": 64, "height": 48}
            if split != "train":
                row["reference_sha256"] = digest(tmp_path / f"{split}_reference" / f"{index}.png")
            rows.append(row)
        with (tmp_path / f"{split}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        data[f"{split}_manifest"] = str(tmp_path / f"{split}.csv")
    base = {
        "device": "cpu", "seed": 7, "output_dir": str(tmp_path / "unused-output"), "data": data,
        "training": {"epochs": 2, "batch_size": 1, "patch_size": 8, "workers": 0, "learning_rate": 0.01,
                     "lr_step_epochs": 1, "lr_multiplier": 0.5, "exposure_range": [0.6, 1.4], "gamma_range": [0.8, 1.2],
                     "loss_weights": {"proxy": 2}},
        "evaluation": {"enhancement_gamma": 0.14, "checkpoint": "final_epoch"},
    }
    settings = {
        "reference": {**base, "model": {"file": str(other), "sha256": digest(other)}, "experiments": {"reference_net": {}}},
        "candidate": {**base, "experiments": {"small": {"width": 2}}},
    }
    for name, value in settings.items():
        (source / "configs" / f"{name}.yml").write_text(yaml.safe_dump(value), encoding="utf-8")

    def task(task_id, name, operation):
        return {"id": task_id, "kind": "external_ablation", "entry_point": "ablation.py", "source_root": str(source),
                "config_path": f"configs/{name}.yml", "operation": operation, "execution_device": "cpu"}

    config = {
        "run_id": "controlled-eval", "data_root": str(tmp_path), "work_dir": str(tmp_path / "work"), "device": "cpu",
        "gpu_budget_hours": 0, "pairing_mode": "photometric_two_views", "training_exposure": 1.0,
        "training_gamma": 1.0, "inference_gamma": 0.14,
        "training_protocols": {"main.py": "same_directory_distinct_files", "ablation.py": "photometric_two_views"},
        "controlled_comparisons": [["train-reference", "train-candidate"]],
        "tasks": [task("train-reference", "reference", "resumable_train"), task("train-candidate", "candidate", "resumable_train"),
                  task("eval-reference", "reference", "controlled_eval"), task("eval-candidate", "candidate", "controlled_eval")],
    }
    config_path = tmp_path / "run.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert runner._external_ablation_errors(config) == []
    assert runner._command(runner._parser().parse_args(["run", "--config", str(config_path)])) == 0
    state = json.loads((tmp_path / "work" / "state.json").read_text())

    if metrics.calculate_lpips.model is None:
        import lpips
        metrics.calculate_lpips.model = lpips.LPIPS(net="alex", verbose=False).eval().cpu()
    summaries = {}
    for task_id, name in (("eval-reference", "reference_net"), ("eval-candidate", "small")):
        entry = state["tasks"][task_id]
        assert entry["status"] == "complete"
        summary_path = next(Path(item["path"]) for item in entry["artifacts"] if item["path"].endswith("summary.json"))
        summary = summaries[task_id] = json.loads(summary_path.read_text())
        assert {split: values["n"] for split, values in summary["splits"].items()} == {"val": 2, "test": 3}
        trained = state["tasks"][task_id.replace("eval", "train")]["completed_experiments"][name]
        assert summary["checkpoint"] == {"file": "model.pth", "sha256": trained["sha256"], "load": "strict",
                                         "epoch": 2, "selection": "final_epoch"}
        with (summary_path.parent / "per_image.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert [(row["split"], row["name"]) for row in rows] == [("val", "0.png"), ("val", "1.png"), ("test", "0.png"),
                                                               ("test", "1.png"), ("test", "2.png")]
        for row in rows:
            prediction = summary_path.parent / row["prediction"]
            assert Image.open(prediction).size == (64, 48) and digest(prediction) == row["prediction_sha256"]
            expected = metrics.evaluate_pair(prediction, tmp_path / f"{row['split']}_reference" / row["name"])
            assert float(row["psnr"]) == pytest.approx(expected["psnr"]) and float(row["lpips_alex"]) == pytest.approx(expected["lpips_alex"])
        assert summary["splits"]["test"]["psnr"] == pytest.approx(np.mean([float(r["psnr"]) for r in rows if r["split"] == "test"]))
    assert summaries["eval-reference"]["protocol"] == summaries["eval-candidate"]["protocol"]
    assert summaries["eval-reference"]["model"]["sha256"] == digest(other)
    assert summaries["eval-reference"]["model"]["sha256"] != summaries["eval-candidate"]["model"]["sha256"]

    assert runner._command(runner._parser().parse_args(["export", "--config", str(config_path)])) == 0
    archive = next((tmp_path / "work" / "export").glob("*.zip"))
    names = zipfile.ZipFile(archive).namelist()
    assert sum(name.startswith("controlled_eval/eval-candidate/small/predictions/test/") for name in names) == 3
    assert any(name.endswith("eval-reference/reference_net/per_image.csv") for name in names)

    # Every mismatch stops the evaluation with an explicit error.
    reference_run = Path(state["tasks"]["train-reference"]["completed_experiments"]["reference_net"]["path"])
    candidate_run = Path(state["tasks"]["train-candidate"]["completed_experiments"]["small"]["path"])
    runtime = tmp_path / "runtime.yml"
    runtime.write_text(yaml.safe_dump(settings["candidate"]), encoding="utf-8")

    def evaluate(checkpoint, train_state=None, epochs=None):
        if epochs:
            runtime.write_text(yaml.safe_dump({**settings["candidate"], "training": {**base["training"], "epochs": epochs}}))
        return controlled.main(["--source-root", str(source), "--config", str(runtime), "--experiment", "small",
                                "--checkpoint", str(checkpoint), "--checkpoint-sha256", digest(checkpoint),
                                "--train-state", str(train_state or checkpoint.with_name("train_state.pt")),
                                "--output-dir", str(tmp_path / "direct")])

    assert evaluate(candidate_run) == 0
    assert evaluate(reference_run, candidate_run.with_name("train_state.pt")) == 4  # another network's checkpoint
    assert evaluate(candidate_run, epochs=3) == 4  # not the final epoch
    runtime.write_text(yaml.safe_dump(settings["candidate"]), encoding="utf-8")

    def split_error(match):
        with pytest.raises(controlled.EvalError, match=match):
            controlled.check_split("test", tmp_path / "test.csv", tmp_path / "test_low", tmp_path / "test_reference")

    moved = tmp_path / "moved.png"
    (tmp_path / "test_reference" / "2.png").rename(moved)
    split_error("reference image.s. listed in the manifest are missing")
    assert any("are missing" in error for error in runner._external_ablation_errors(config))
    moved.rename(tmp_path / "test_reference" / "2.png")
    Image.open(tmp_path / "test_low" / "0.png").save(tmp_path / "test_low" / "9.png")
    split_error("not in the manifest")
    (tmp_path / "test_low" / "9.png").unlink()
    original = (tmp_path / "test_reference" / "1.png").read_bytes()
    Image.fromarray(np.zeros((32, 64, 3), dtype=np.uint8)).save(tmp_path / "test_reference" / "1.png")
    split_error("differs from the manifest SHA-256")
    (tmp_path / "test_reference" / "1.png").write_bytes(original)
    manifest_text = (tmp_path / "test.csv").read_text()
    (tmp_path / "test.csv").write_text(manifest_text.replace(",64,48", ",64,32", 1))
    split_error("size .* differs from the manifest")
    (tmp_path / "test.csv").write_text(manifest_text + manifest_text.splitlines()[1] + "\n")
    split_error("duplicate names")


def test_gpu_device_for_external_tasks_needs_a_budget():
    def errors(budget):
        config = {"work_dir": "/tmp/outside", "data_root": "/tmp", "pairing_mode": "photometric_two_views",
                  "training_exposure": 1.0, "training_gamma": 1.0, "inference_gamma": 0.14, "gpu_budget_hours": budget,
                  "device": "cuda:0", "training_protocols": {"ablation.py": "photometric_two_views"},
                  "tasks": [{"id": "t", "kind": "external_ablation", "entry_point": "ablation.py", "source_root": "/tmp",
                             "config_path": "/tmp/none.yml", "operation": "resumable_train", "execution_device": "cuda:0"}]}
        return [error for error in runner._config_errors(config) if "CPU-only" in error]

    assert errors(0) and not errors(4)
