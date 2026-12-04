import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

AUTODL_DIR = Path(__file__).resolve().parent
REVISION_DIR = AUTODL_DIR.parent
PROJECT_DIR = REVISION_DIR.parent
REPO_ROOT = PROJECT_DIR.parent
EXPECTED_PACKAGES = {
    "lpips": "0.1.4",
    "opencv-python-headless": "4.10.0.84",
    "numpy": "2.2.6",
    "scipy": "1.15.3",
    "Pillow": "12.3.0",
    "PyYAML": "6.0.4",
}
EXPORT_RESERVE_DEFAULT = 1800
TRAIN_EPOCHS = 400
TIMING_EPOCHS = 3
TIMING_WARMUP_EPOCHS = 1
OVERHEAD_SECONDS = 600
MARGIN_RATIO = 0.15
RUNNER_START_GUARD_SECONDS = 60


class AutoDLError(RuntimeError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def budget_window(budget_hours, shutdown_at, now=None, reserve_seconds=EXPORT_RESERVE_DEFAULT):
    if budget_hours <= 0:
        raise AutoDLError("GPU_BUDGET_HOURS must be greater than zero")
    try:
        shutdown = datetime.fromisoformat(shutdown_at)
    except ValueError as error:
        raise AutoDLError("SHUTDOWN_AT must be an ISO 8601 timestamp with timezone") from error
    if shutdown.tzinfo is None:
        raise AutoDLError("SHUTDOWN_AT must include a timezone offset, e.g. 2027-01-15T22:00:00+08:00")
    if reserve_seconds < 0:
        raise AutoDLError("shutdown reserve must be nonnegative")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    remaining_to_shutdown = shutdown.timestamp() - now.timestamp()
    available = min(budget_hours * 3600, remaining_to_shutdown - reserve_seconds)
    return max(0.0, available)


def estimate_required(pairlie_epoch, hidenet_epoch, pairlie_eval_per_image, hidenet_eval_per_image,
                      eval_images, profile_seconds=0.0, overhead_seconds=OVERHEAD_SECONDS,
                      margin_ratio=MARGIN_RATIO, epochs=TRAIN_EPOCHS):
    training = epochs * (pairlie_epoch + hidenet_epoch)
    evaluation = eval_images * (pairlie_eval_per_image + hidenet_eval_per_image)
    base = training + evaluation + overhead_seconds
    margin = base * margin_ratio
    return {
        "training_seconds": training,
        "evaluation_seconds": evaluation,
        "overhead_seconds": overhead_seconds,
        "margin_ratio": margin_ratio,
        "margin_seconds": margin,
        "profile_seconds": profile_seconds,
        "total_seconds": profile_seconds + base + margin,
    }


def _env(name, default=None, required=False):
    value = os.environ.get(name, default)
    if required and not value:
        raise AutoDLError(f"{name} is required")
    return value


def _context(require_backup=True):
    root_text = _env("ROOT", required=True)
    root = Path(root_text).expanduser().resolve()
    if not root.is_dir():
        raise AutoDLError(f"ROOT must be an existing extracted input directory: {root}")
    expected_commit = _env("EXPECTED_COMMIT", required=True).lower()
    if len(expected_commit) != 40 or any(c not in "0123456789abcdef" for c in expected_commit):
        raise AutoDLError("EXPECTED_COMMIT must be a full 40-character Git SHA")
    try:
        budget = float(_env("GPU_BUDGET_HOURS", required=True))
    except ValueError as error:
        raise AutoDLError("GPU_BUDGET_HOURS must be numeric") from error
    if budget <= 0:
        raise AutoDLError("GPU_BUDGET_HOURS must be greater than zero")
    device = _env("DEVICE", "cuda:0")
    if device != "cpu" and not device.startswith("cuda:"):
        raise AutoDLError("DEVICE must be cpu or a CUDA device such as cuda:0")
    code_root = Path(_env("CODE_ROOT", str(REPO_ROOT))).expanduser().resolve()
    project_dir = code_root / "HiDeNet"
    python = _env("PYTHON", sys.executable)
    backup_text = _env("BACKUP_DIR", required=require_backup)
    backup = Path(backup_text).expanduser().resolve() if backup_text else None
    price_text = _env("PRICE_PER_HOUR")
    try:
        price = float(price_text) if price_text else None
    except ValueError as error:
        raise AutoDLError("PRICE_PER_HOUR must be numeric") from error
    if price is not None and price < 0:
        raise AutoDLError("PRICE_PER_HOUR is reporting-only and must not be negative")
    test_mode = _env("AUTODL_TEST_MODE", "0") == "1"
    if test_mode and device != "cpu":
        raise AutoDLError("AUTODL_TEST_MODE is allowed only with DEVICE=cpu")
    return {
        "root": root,
        "expected_commit": expected_commit,
        "budget_hours": budget,
        "device": device,
        "code_root": code_root,
        "project_dir": project_dir,
        "python": python,
        "backup": backup,
        "price_per_hour": price,
        "test_mode": test_mode,
        "config_dir": root / "lol_controlled" / "configs",
        "work_dir": root / "lol_controlled" / "runner-work",
        "autodl_state_dir": root / "lol_controlled" / "autodl",
        "runner_config": root / "lol_controlled" / "configs" / "runner.json",
    }


def _runner_command(ctx, operation, *extra):
    return [ctx["python"], "-m", "revision.runner", operation, "--config", str(ctx["runner_config"]), *extra]


def _run(command, ctx, check=True, cwd=None):
    result = subprocess.run(
        command,
        cwd=cwd or ctx["project_dir"],
        env={**os.environ, "TORCH_HOME": str(ctx["root"] / "torch-cache"), "PYTHONUNBUFFERED": "1"},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n", flush=True)
    if check and result.returncode:
        raise AutoDLError(f"command exited {result.returncode}: {' '.join(map(str, command))}")
    return result


def verify_code(ctx):
    result = subprocess.run(
        ["git", "-C", str(ctx["code_root"]), "rev-parse", "HEAD"],
        text=True, capture_output=True, check=False,
    )
    actual = result.stdout.strip()
    if result.returncode or actual != ctx["expected_commit"]:
        raise AutoDLError(f"code HEAD mismatch: expected {ctx['expected_commit']}, got {actual or 'not a Git checkout'}")
    status = subprocess.run(
        ["git", "-C", str(ctx["code_root"]), "status", "--porcelain", "--untracked-files=all"],
        text=True, capture_output=True, check=False,
    )
    if status.returncode or (status.stdout.strip() and not ctx["test_mode"]):
        raise AutoDLError("code worktree must be clean at the expected commit")
    if not ctx["project_dir"].is_dir():
        raise AutoDLError(f"expected code project directory missing: {ctx['project_dir']}")
    return actual


def verify_input_sums(root):
    sums_path = root / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise AutoDLError(f"input checksum manifest missing: {sums_path}")
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            expected, name = line.split("  ", 1)
        except ValueError as error:
            raise AutoDLError(f"malformed checksum line: {line[:120]}") from error
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise AutoDLError(f"unsafe path in input checksum manifest: {name}")
        path = root / relative
        if not path.is_file():
            raise AutoDLError(f"input listed in SHA256SUMS.txt is missing: {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise AutoDLError(f"input SHA-256 mismatch for {name}: expected {expected}, got {actual}")
        checked += 1
    if checked == 0:
        raise AutoDLError("input checksum manifest is empty")
    expected_assets = {
        "torch-cache/hub/checkpoints/alexnet-owt-7be5be79.pth":
            "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
        "lpips-cache/weights/v0.1/alex.pth":
            "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
        "lol_controlled/pairlie_upstream/net/net.py":
            "1b2942aa8457ba3c30615dd94226826f9bd415807b41db86902a3a29397d3008",
    }
    for name, expected in expected_assets.items():
        path = root / name
        if not path.is_file() or sha256_file(path) != expected:
            raise AutoDLError(f"required pinned input is missing or changed: {name}")
    for name in ("supplement/peerj_source/ablation.py", "supplement/peerj_source/dataset.py",
                 "supplement/peerj_source/net/net.py"):
        if not (root / name).is_file():
            raise AutoDLError(f"candidate runtime input missing: {name}")
    return checked


def verify_outer_bundle(root=None, required=False):
    bundle = _env("INPUTS_BUNDLE")
    expected = _env("INPUTS_BUNDLE_SHA256")
    if not bundle and not expected:
        if required:
            raise AutoDLError("set INPUTS_BUNDLE and INPUTS_BUNDLE_SHA256 to verify the transferred ZIP")
        return None
    if not bundle or not expected:
        raise AutoDLError("set both INPUTS_BUNDLE and INPUTS_BUNDLE_SHA256 to verify the transferred ZIP")
    bundle_path = Path(bundle).expanduser().resolve()
    if not bundle_path.is_file():
        raise AutoDLError(f"INPUTS_BUNDLE not found: {bundle_path}")
    actual = sha256_file(bundle_path)
    if actual != expected.lower():
        raise AutoDLError(f"input ZIP SHA-256 mismatch: expected {expected}, got {actual}")
    if root is not None:
        try:
            with zipfile.ZipFile(bundle_path) as archive:
                bundled_sums = archive.read("SHA256SUMS.txt")
        except (KeyError, zipfile.BadZipFile) as error:
            raise AutoDLError(f"input ZIP lacks a readable SHA256SUMS.txt: {error}") from error
        if bundled_sums != (Path(root) / "SHA256SUMS.txt").read_bytes():
            raise AutoDLError("extracted SHA256SUMS.txt does not match the verified input ZIP")
    return actual


def _stage_manifest_subset(root, split, destination, limit):
    manifests = root / "lol_controlled" / "manifests"
    data = root / "lol_controlled" / "data"
    if split == "timing":
        source_manifest = manifests / "timing.csv"
        low_source = data / "train_low"
        reference_source = root / "lol_controlled" / "timing_reference"
    else:
        source_manifest = manifests / f"{split}.csv"
        low_name = {"train": "train_low", "val": "val_low", "test": "test_low"}[split]
        reference_name = {"val": "val_reference", "test": "test_reference"}.get(split)
        low_source = data / low_name
        reference_source = data / reference_name if reference_name else None
    if limit < 1:
        raise AutoDLError("CPU test image limit must be at least one")
    with source_manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        rows = list(reader)[:limit]
    if not rows:
        raise AutoDLError(f"cannot stage an empty {split} manifest")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    low_dir = destination / f"{split}_low"
    reference_dir = destination / f"{split}_reference"
    for path in (low_dir, reference_dir):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)
    for row in rows:
        name = row["name"]
        if Path(name).name != name:
            raise AutoDLError(f"unsafe sample name in {split} manifest: {name}")
        low_path = low_source / name
        if not low_path.is_file():
            raise AutoDLError(f"cannot stage missing {split} input: {low_path}")
        os.symlink(low_path, low_dir / name)
        if reference_source is not None:
            reference_path = reference_source / name
            if not reference_path.is_file():
                raise AutoDLError(f"cannot stage missing {split} reference: {reference_path}")
            os.symlink(reference_path, reference_dir / name)
    manifest = destination / f"{split}.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return manifest, low_dir, reference_dir


def _read_manifest(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify_split_layout(ctx):
    root = ctx["root"]
    manifests = root / "lol_controlled" / "manifests"
    data = root / "lol_controlled" / "data"
    train = _read_manifest(manifests / "train.csv")
    val = _read_manifest(manifests / "val.csv")
    test = _read_manifest(manifests / "test.csv")
    timing = _read_manifest(manifests / "timing.csv")
    if not all((train, val, test, timing)):
        raise AutoDLError("train/val/test/timing manifests must all be non-empty")
    if not ctx["test_mode"] and (len(train), len(val), len(test)) != (420, 41, 15):
        raise AutoDLError(f"expected approved 420/41/15 split, got {len(train)}/{len(val)}/{len(test)}")
    if any(row.get("shares_scene_with_test") == "1" for row in train):
        raise AutoDLError("training manifest contains a scene marked as overlapping the test split")
    if any(not row.get("scene_id") for split in (train, val, test) for row in split):
        raise AutoDLError("split manifest is missing scene_id values")
    scene_sets = [{row["scene_id"] for row in split} for split in (train, val, test)]
    if scene_sets[0] & scene_sets[1] or scene_sets[0] & scene_sets[2] or scene_sets[1] & scene_sets[2]:
        raise AutoDLError("train, validation and test manifests share a scene group")
    train_by_name = {row["name"]: row for row in train}
    if len(train_by_name) != len(train):
        raise AutoDLError("training manifest has duplicate names")
    for split_name, rows in (("train", train), ("validation", val), ("test", test), ("timing", timing)):
        if len({row["name"] for row in rows}) != len(rows):
            raise AutoDLError(f"{split_name} manifest has duplicate names")
    for row in timing:
        source = train_by_name.get(row["name"])
        if (not source or source["low_sha256"] != row["low_sha256"]
                or source["reference_sha256"] != row["reference_sha256"]
                or source["scene_id"] != row["scene_id"]):
            raise AutoDLError(f"timing sample is not a byte-identical training row: {row['name']}")
        if source.get("shares_scene_with_test") == "1":
            raise AutoDLError("timing manifest contains a test-overlapping training scene")
        reference = root / "lol_controlled" / "timing_reference" / row["name"]
        if not reference.is_file() or sha256_file(reference) != row["reference_sha256"]:
            raise AutoDLError(f"training-only timing reference missing or changed: {row['name']}")
    if len({row.get("scene_id") for row in timing}) != len(timing):
        raise AutoDLError("timing evaluation must use distinct training scene groups")
    from PIL import Image
    for split, rows, low_name, ref_name in (
        ("train", train, "train_low", None),
        ("val", val, "val_low", "val_reference"),
        ("test", test, "test_low", "test_reference"),
    ):
        low_dir = data / low_name
        names = {path.name for path in low_dir.iterdir() if path.is_file()} if low_dir.is_dir() else set()
        expected = {row["name"] for row in rows}
        if names != expected:
            raise AutoDLError(f"{split} low-light directory names differ from its manifest")
        for row in rows:
            low_path = low_dir / row["name"]
            if sha256_file(low_path) != row["low_sha256"]:
                raise AutoDLError(f"{split} low-light image differs from the manifest: {row['name']}")
            with Image.open(low_path) as image:
                if image.size != (int(row["width"]), int(row["height"])):
                    raise AutoDLError(f"{split} low-light size differs from the manifest: {row['name']}")
        if ref_name:
            ref_dir = data / ref_name
            ref_names = {path.name for path in ref_dir.iterdir() if path.is_file()} if ref_dir.is_dir() else set()
            if ref_names != expected:
                raise AutoDLError(f"{split} reference directory names differ from its manifest")
            for row in rows:
                ref_path = ref_dir / row["name"]
                if sha256_file(ref_path) != row["reference_sha256"]:
                    raise AutoDLError(f"{split} reference image differs from the manifest: {row['name']}")
                with Image.open(ref_path) as image:
                    if image.size != (int(row["width"]), int(row["height"])):
                        raise AutoDLError(f"{split} reference size differs from the manifest: {row['name']}")
    return {"train": len(train), "val": len(val), "test": len(test), "timing_train_references": len(timing)}


def _ensure_dependencies(ctx):
    mismatches = []
    for package, version in EXPECTED_PACKAGES.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        if actual != version:
            mismatches.append(f"{package}=={version}")
    if mismatches:
        requirements = AUTODL_DIR / "requirements-metrics.txt"
        print("Installing pinned metric dependencies: " + ", ".join(mismatches), flush=True)
        _run([ctx["python"], "-m", "pip", "install", "--disable-pip-version-check", "-r", str(requirements)], ctx)
    actual = {name: importlib.metadata.version(name) for name in EXPECTED_PACKAGES}
    mismatches = [f"{name}: expected {version}, got {actual[name]}" for name, version in EXPECTED_PACKAGES.items()
                  if actual[name] != version]
    if mismatches:
        raise AutoDLError("metric dependency versions do not match pins: " + "; ".join(mismatches))
    lpips_cache = ctx["root"] / "lpips-cache" / "weights" / "v0.1" / "alex.pth"
    import lpips
    package_cache = Path(lpips.__file__).resolve().parent / "weights" / "v0.1" / "alex.pth"
    if not lpips_cache.is_file():
        raise AutoDLError(f"LPIPS calibration cache missing from inputs: {lpips_cache}")
    package_cache.parent.mkdir(parents=True, exist_ok=True)
    if not package_cache.is_file() or sha256_file(package_cache) != sha256_file(lpips_cache):
        shutil.copy2(lpips_cache, package_cache)
    return actual


def _cuda_preflight(ctx, versions):
    result = {
        "device_request": ctx["device"],
        "torch": None,
        "torchvision": None,
        "cuda": None,
        "cudnn": None,
        "gpu_name": None,
        "gpu_total_memory_bytes": None,
        "nvidia_smi": None,
        "cuda_verified": False,
        "metric_dependencies": versions,
        "python": sys.version.split()[0],
    }
    import torch
    import torchvision
    result["torch"] = torch.__version__
    result["torchvision"] = torchvision.__version__
    result["cuda"] = torch.version.cuda
    result["cudnn"] = torch.backends.cudnn.version()
    def reject(message):
        atomic_json(ctx["autodl_state_dir"] / "diagnostics.json", {
            "status": "cuda_preflight_failed",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "hardware": result,
            "error": message,
        })
        raise AutoDLError(message)

    if ctx["device"] == "cpu":
        if torch.__version__.split("+")[0] != "2.5.1" or torchvision.__version__.split("+")[0] != "0.20.1":
            reject("expected torch 2.5.1 and torchvision 0.20.1")
        result["warning"] = "CPU-only path; CUDA and RTX 4090 requirements were not checked"
        return result
    smi = shutil.which("nvidia-smi")
    if not smi:
        reject("nvidia-smi is not installed")
    full_smi = subprocess.run([smi], text=True, capture_output=True, check=False)
    if full_smi.returncode:
        reject(f"nvidia-smi failed: {full_smi.stderr.strip()}")
    result["nvidia_smi_output"] = full_smi.stdout[:12000]
    smi_result = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                text=True, capture_output=True, check=False)
    if smi_result.returncode:
        reject(f"nvidia-smi query failed: {smi_result.stderr.strip()}")
    result["nvidia_smi"] = smi_result.stdout.strip()
    if torch.__version__.split("+")[0] != "2.5.1" or torchvision.__version__.split("+")[0] != "0.20.1":
        reject("expected torch 2.5.1 and torchvision 0.20.1")
    if not torch.version.cuda or not torch.version.cuda.startswith("12."):
        reject(f"expected a CUDA 12.x PyTorch build, got {torch.version.cuda}")
    if not torch.cuda.is_available():
        reject("torch.cuda.is_available() is false")
    device_index = int(ctx["device"].split(":", 1)[1]) if ":" in ctx["device"] else 0
    try:
        properties = torch.cuda.get_device_properties(device_index)
    except Exception as error:
        reject(f"cannot inspect requested CUDA device {device_index}: {error}")
    result["gpu_name"] = properties.name
    result["gpu_total_memory_bytes"] = properties.total_memory
    if "4090" not in properties.name.casefold() and _env("ALLOW_NON_4090", "0") != "1":
        reject(f"expected an RTX 4090 device, detected {properties.name}; set ALLOW_NON_4090=1 to override")
    if "4090" not in properties.name.casefold():
        result["warning"] = f"non-4090 GPU explicitly allowed: {properties.name}"
    if properties.total_memory < 23 * 1024**3:
        reject(f"expected a 24 GB-class GPU, detected {properties.total_memory} bytes")
    result["cuda_verified"] = True
    return result


def _now_utc():
    return datetime.now(timezone.utc).isoformat()


def _profile_configs(ctx, split_counts):
    import yaml
    root = ctx["root"]
    source_timing_manifest = root / "lol_controlled" / "manifests" / "timing.csv"
    timing_rows = _read_manifest(source_timing_manifest)
    profile_epochs = int(_env("AUTODL_TEST_PROFILE_EPOCHS", "2" if ctx["test_mode"] else str(TIMING_EPOCHS)))
    if profile_epochs < 2:
        raise AutoDLError("timing needs at least two epochs so the warm-up can be discarded")
    profile_digest = canonical_sha256({
        "commit": ctx["expected_commit"],
        "device": ctx["device"],
        "train_manifest": sha256_file(root / "lol_controlled" / "manifests" / "train.csv"),
        "timing_manifest": sha256_file(source_timing_manifest),
        "pairlie_config": sha256_file(REVISION_DIR / "lol_controlled" / "pairlie_original.yml"),
        "hidenet_config": sha256_file(REVISION_DIR / "lol_controlled" / "hidenet_full.yml"),
        "epochs": profile_epochs,
        "patch_size": int(_env("AUTODL_TEST_PATCH_SIZE", "32")) if ctx["test_mode"] else 128,
        "test_images": int(_env("AUTODL_TEST_IMAGES", "1")) if ctx["test_mode"] else None,
        "split_counts": split_counts,
    })
    profile_json = ctx["autodl_state_dir"] / "timing.json"
    if profile_json.is_file():
        saved = json.loads(profile_json.read_text(encoding="utf-8"))
        if (saved.get("profile_digest") == profile_digest and saved.get("pairlie_epoch_seconds", 0) > 0
                and saved.get("hidenet_epoch_seconds", 0) > 0):
            return saved
    profile_root = ctx["autodl_state_dir"] / "profile" / profile_digest[:12]
    profile_data = profile_root / "eval_data"
    if profile_data.exists():
        shutil.rmtree(profile_data)
    timing_limit = int(_env("AUTODL_TEST_IMAGES", "1")) if ctx["test_mode"] else len(timing_rows)
    timing_manifest, eval_low, eval_reference = _stage_manifest_subset(
        root, "timing", profile_data, timing_limit)
    if ctx["test_mode"]:
        train_manifest, train_low, _ = _stage_manifest_subset(
            root, "train", profile_root / "train_data", timing_limit)
    else:
        train_manifest = root / "lol_controlled" / "manifests" / "train.csv"
        train_low = root / "lol_controlled" / "data" / "train_low"
    timing_results = {}
    eval_start = time.monotonic()
    for model_name, template_name, experiment in (
        ("pairlie", "pairlie_original.yml", "pairlie_original"),
        ("hidenet", "hidenet_full.yml", "exp5_full"),
    ):
        template = REVISION_DIR / "lol_controlled" / template_name
        text = template.read_text(encoding="utf-8").replace("<PRIVATE_ROOT>", str(root)).replace("<DEVICE>", ctx["device"])
        config = yaml.safe_load(text)
        config["data"]["train_manifest"] = str(train_manifest)
        config["data"]["train_low"] = str(train_low)
        config["training"]["epochs"] = profile_epochs
        if ctx["test_mode"]:
            config["training"]["patch_size"] = int(_env("AUTODL_TEST_PATCH_SIZE", "32"))
        config["output_dir"] = str(profile_root / model_name / "output")
        config["data"]["val_manifest"] = str(timing_manifest)
        config["data"]["val_low"] = str(eval_low)
        config["data"]["val_reference"] = str(eval_reference)
        config_path = profile_root / model_name / "runtime.yml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        output = Path(config["output_dir"])
        command = [
            ctx["python"], "-u", str(REVISION_DIR / "external_resumable_train.py"),
            "--source-root", str(root / "supplement" / "peerj_source"),
            "--config", str(config_path),
            "--experiment", experiment,
            "--output-dir", str(output),
            "--identity", profile_digest,
        ]
        _run(command, ctx, cwd=root / "supplement" / "peerj_source")
        history_path = output / "history.json"
        if not history_path.is_file():
            raise AutoDLError(f"timing run did not create history.json: {history_path}")
        history = json.loads(history_path.read_text(encoding="utf-8"))
        epoch_seconds = history.get("epoch_seconds", [])
        stable = epoch_seconds[TIMING_WARMUP_EPOCHS:]
        if not stable or any(float(value) <= 0 for value in stable):
            raise AutoDLError(f"timing history lacks stable epoch_seconds for {model_name}")
        per_epoch = sorted(float(value) for value in stable)[len(stable) // 2]
        eval_start_one = time.monotonic()
        checkpoint = output / "model.pth"
        eval_out = profile_root / model_name / "eval"
        if eval_out.exists():
            shutil.rmtree(eval_out)
        _run([
            ctx["python"], "-u", str(REVISION_DIR / "external_controlled_eval.py"),
            "--source-root", str(root / "supplement" / "peerj_source"),
            "--config", str(config_path),
            "--experiment", experiment,
            "--checkpoint", str(checkpoint),
            "--checkpoint-sha256", sha256_file(checkpoint),
            "--train-state", str(output / "train_state.pt"),
            "--output-dir", str(eval_out),
            "--splits", "val",
        ], ctx, cwd=root / "supplement" / "peerj_source")
        elapsed_eval = time.monotonic() - eval_start_one
        eval_seconds_per_image = elapsed_eval / len(timing_rows)
        timing_results[model_name] = {
            "training_images": split_counts["train"],
            "profile_epochs": profile_epochs,
            "all_epoch_seconds": [float(value) for value in epoch_seconds],
            "warmup_epochs_discarded": TIMING_WARMUP_EPOCHS,
            "stable_epoch_seconds": per_epoch,
            "timing_eval_images": len(timing_rows),
            "timing_eval_elapsed_seconds": elapsed_eval,
            "eval_seconds_per_image": eval_seconds_per_image,
        }
    result = {
        "profile_digest": profile_digest,
        "completed_utc": _now_utc(),
        "device": ctx["device"],
        "profile_elapsed_seconds": time.monotonic() - eval_start,
        "pairlie_epoch_seconds": timing_results["pairlie"]["stable_epoch_seconds"],
        "hidenet_epoch_seconds": timing_results["hidenet"]["stable_epoch_seconds"],
        "pairlie_eval_seconds_per_image": timing_results["pairlie"]["eval_seconds_per_image"],
        "hidenet_eval_seconds_per_image": timing_results["hidenet"]["eval_seconds_per_image"],
        "models": timing_results,
        "timing_data_policy": "training split only; profile eval uses only names in manifests/timing.csv and their train references",
    }
    atomic_json(profile_json, result)
    return result


def _usage_path(ctx):
    return ctx["autodl_state_dir"] / "usage.json"


def _load_usage(ctx):
    path = _usage_path(ctx)
    usage = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"used_seconds": 0.0}
    active = usage.pop("active_started_utc", None)
    if active:
        started = datetime.fromisoformat(active).timestamp()
        usage["used_seconds"] = float(usage.get("used_seconds", 0.0)) + max(0.0, time.time() - started)
        usage["recovered_interrupted_session_utc"] = _now_utc()
    return usage


def _begin_usage(ctx, usage):
    usage["active_started_utc"] = _now_utc()
    usage["budget_hours"] = ctx["budget_hours"]
    atomic_json(_usage_path(ctx), usage)


def _finish_usage(ctx, usage):
    started = usage.pop("active_started_utc", None)
    if started:
        usage["used_seconds"] = float(usage.get("used_seconds", 0.0)) + max(
            0.0, time.time() - datetime.fromisoformat(started).timestamp())
    usage["updated_utc"] = _now_utc()
    atomic_json(_usage_path(ctx), usage)


def _usage_elapsed(usage):
    active = usage.get("active_started_utc")
    active_elapsed = max(0.0, time.time() - datetime.fromisoformat(active).timestamp()) if active else 0.0
    return float(usage.get("used_seconds", 0.0)) + active_elapsed


def _verify_backup_path(ctx):
    backup = ctx["backup"]
    if not backup or not backup.is_dir() or not os.access(backup, os.W_OK):
        raise AutoDLError(f"BACKUP_DIR must already exist and be writable on an external mounted filesystem: {backup}")
    root = ctx["root"]
    if backup == root or root in backup.parents:
        raise AutoDLError("BACKUP_DIR must not be inside ROOT")
    same_filesystem_test = ctx["test_mode"] and _env("ALLOW_SAME_FILESYSTEM", "0") == "1"
    if not same_filesystem_test and backup.stat().st_dev == root.stat().st_dev:
        raise AutoDLError("BACKUP_DIR is on the same filesystem as ROOT; mount and provide the external backup volume")


def _formal_config(ctx):
    config_dir = ctx["config_dir"]
    runner_config = ctx["runner_config"]
    state_path = ctx["work_dir"] / "state.json"
    anchor = ctx["autodl_state_dir"] / "formal-config.sha256"
    if state_path.is_file():
        if not runner_config.is_file() or not anchor.is_file():
            raise AutoDLError("formal runner config/state anchor missing; restore the same ROOT backup before resume")
        current = sha256_file(runner_config)
        expected = anchor.read_text(encoding="utf-8").strip()
        if current != expected:
            raise AutoDLError("formal runner config changed; resume requires the exact rendered config")
        config = json.loads(runner_config.read_text(encoding="utf-8"))
        if float(config["gpu_budget_hours"]) != ctx["budget_hours"] or config["device"] != ctx["device"]:
            raise AutoDLError("GPU_BUDGET_HOURS and DEVICE must match the frozen formal config on resume")
        if (Path(config["data_root"]).resolve() != ctx["root"] / "lol_controlled" / "data"
                or Path(config["work_dir"]).resolve() != ctx["work_dir"]):
            raise AutoDLError("formal config ROOT/work_dir differs; resume requires the same absolute ROOT")
        return runner_config
    config_dir.mkdir(parents=True, exist_ok=True)
    render = REVISION_DIR / "lol_controlled" / "render.sh"
    result = subprocess.run(["bash", str(render), str(ctx["root"]), ctx["device"], str(ctx["budget_hours"])],
                            text=True, capture_output=True, check=False)
    if result.returncode:
        raise AutoDLError(f"render.sh failed: {result.stderr.strip()}")
    if ctx["test_mode"]:
        import yaml
        epochs = int(_env("AUTODL_TEST_EPOCHS", "2"))
        patch_size = int(_env("AUTODL_TEST_PATCH_SIZE", "32"))
        image_limit = int(_env("AUTODL_TEST_IMAGES", "1"))
        small_data = ctx["autodl_state_dir"] / "test-data"
        train_manifest, train_low, _ = _stage_manifest_subset(
            ctx["root"], "train", small_data, image_limit)
        val_manifest, val_low, val_reference = _stage_manifest_subset(
            ctx["root"], "val", small_data, image_limit)
        test_manifest, test_low, test_reference = _stage_manifest_subset(
            ctx["root"], "test", small_data, image_limit)
        for name in ("pairlie_original.yml", "hidenet_full.yml"):
            path = config_dir / name
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            config["data"].update({
                "train_manifest": str(train_manifest),
                "train_low": str(train_low),
                "val_manifest": str(val_manifest),
                "val_low": str(val_low),
                "val_reference": str(val_reference),
                "test_manifest": str(test_manifest),
                "test_low": str(test_low),
                "test_reference": str(test_reference),
            })
            config["training"]["epochs"] = epochs
            config["training"]["patch_size"] = patch_size
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    anchor.parent.mkdir(parents=True, exist_ok=True)
    anchor.write_text(sha256_file(runner_config) + "\n", encoding="utf-8")
    return runner_config


def _load_runner_config(ctx):
    return json.loads(ctx["runner_config"].read_text(encoding="utf-8"))


def _deadline(ctx, usage):
    shutdown = _env("SHUTDOWN_AT", required=True)
    reserve = int(_env("EXPORT_RESERVE_SECONDS", str(EXPORT_RESERVE_DEFAULT)))
    if reserve < EXPORT_RESERVE_DEFAULT:
        raise AutoDLError("EXPORT_RESERVE_SECONDS cannot be less than 1800 (30 minutes)")
    window = budget_window(ctx["budget_hours"], shutdown, reserve_seconds=reserve)
    remaining_budget = ctx["budget_hours"] * 3600 - _usage_elapsed(usage)
    available = min(window, max(0.0, remaining_budget))
    return available, shutdown, reserve


def _backup(ctx, run_id, diagnostics_only=False):
    _verify_backup_path(ctx)
    target = ctx["backup"] / run_id
    target.mkdir(parents=True, exist_ok=True)
    work = ctx["work_dir"]
    export_zip = None
    if not diagnostics_only and (work / "export").is_dir():
        archives = sorted((work / "export").glob("*.zip"), key=lambda p: p.stat().st_mtime)
        if archives:
            export_zip = archives[-1]
    archive_path = None
    if not diagnostics_only and work.is_dir():
        archive_path = ctx["autodl_state_dir"] / "resume_state.tar.gz"
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(work, arcname="lol_controlled/runner-work")
            if ctx["config_dir"].is_dir():
                archive.add(ctx["config_dir"], arcname="lol_controlled/configs")
            for name in ("diagnostics.json", "timing.json", "usage.json", "formal-config.sha256"):
                path = ctx["autodl_state_dir"] / name
                if path.is_file():
                    archive.add(path, arcname=f"lol_controlled/autodl/{name}")
    files = []
    if export_zip:
        files.append(export_zip)
    if archive_path:
        files.append(archive_path)
    for name in ("diagnostics.json", "timing.json", "usage.json"):
        path = ctx["autodl_state_dir"] / name
        if path.is_file():
            files.append(path)
    copied = []
    for path in files:
        if export_zip and path == export_zip:
            destination = target / "export.zip"
        elif archive_path and path == archive_path:
            destination = target / "resume_state.tar.gz"
        else:
            destination = target / path.name
        shutil.copy2(path, destination)
        copied.append(destination)
    sums = "".join(f"{sha256_file(path)}  {path.name}\n" for path in sorted(copied, key=lambda p: p.name))
    checksum_path = target / "SHA256SUMS.txt"
    checksum_path.write_text(sums, encoding="utf-8")
    for path in copied:
        if sha256_file(path) != next(line.split("  ", 1)[0] for line in sums.splitlines() if line.endswith("  " + path.name)):
            raise AutoDLError(f"external backup hash verification failed: {path.name}")
    print(f"BACKUP_VERIFIED={target}", flush=True)
    print(f"BACKUP_FILES={len(copied)}", flush=True)
    return target


def _diagnostics(ctx, values):
    path = ctx["autodl_state_dir"] / "diagnostics.json"
    atomic_json(path, values)
    print(f"DIAGNOSTICS={path}", flush=True)
    return path


def _preflight(ctx):
    if sys.version_info[:2] != (3, 10):
        raise AutoDLError(f"expected Python 3.10, got {sys.version.split()[0]}")
    versions = _ensure_dependencies(ctx)
    hardware = _cuda_preflight(ctx, versions)
    counts = verify_split_layout(ctx)
    return {"hardware": hardware, "split_counts": counts}


def launch():
    ctx = _context()
    usage = _load_usage(ctx)
    _verify_backup_path(ctx)
    _begin_usage(ctx, usage)
    code = verify_code(ctx)
    outer = verify_outer_bundle(ctx["root"], required=True)
    checked = verify_input_sums(ctx["root"])
    preflight = _preflight(ctx)
    os.environ["TORCH_HOME"] = str(ctx["root"] / "torch-cache")
    _diagnostics(ctx, {
        "status": "preflight_complete",
        "created_utc": _now_utc(),
        "expected_commit": code,
        "input_bundle_sha256": outer,
        "input_files_verified": checked,
        **preflight,
    })
    profile = _profile_configs(ctx, preflight["split_counts"])
    available, shutdown, reserve = _deadline(ctx, usage)
    runner_available = max(0.0, available - RUNNER_START_GUARD_SECONDS)
    eval_images = preflight["split_counts"]["val"] + preflight["split_counts"]["test"]
    overhead_seconds = int(_env("ESTIMATE_OVERHEAD_SECONDS", "60" if ctx["test_mode"] else str(OVERHEAD_SECONDS)))
    margin_ratio = float(_env("ESTIMATE_MARGIN_RATIO", "0.05" if ctx["test_mode"] else str(MARGIN_RATIO)))
    if overhead_seconds < 0 or margin_ratio < 0:
        raise AutoDLError("estimate overhead and margin ratio must be nonnegative")
    estimate = estimate_required(
        profile["pairlie_epoch_seconds"], profile["hidenet_epoch_seconds"],
        profile["pairlie_eval_seconds_per_image"], profile["hidenet_eval_seconds_per_image"],
        eval_images, profile_seconds=0.0,
        epochs=int(_env("AUTODL_TEST_EPOCHS", "2")) if ctx["test_mode"] else TRAIN_EPOCHS,
        overhead_seconds=overhead_seconds,
        margin_ratio=margin_ratio,
    )
    total_required = estimate["total_seconds"]
    price = ctx["price_per_hour"]
    diagnostics = {
        "status": "timing_complete",
        "created_utc": _now_utc(),
        "expected_commit": code,
        "input_bundle_sha256": outer,
        "input_files_verified": checked,
        **preflight,
        "profile": profile,
        "estimate": estimate,
        "estimated_session_seconds_including_profile": (
            total_required + _usage_elapsed(usage)
        ),
        "available_seconds": available,
        "available_hours": available / 3600,
        "runner_deadline_seconds": runner_available,
        "runner_start_guard_seconds": RUNNER_START_GUARD_SECONDS,
        "shutdown_at": shutdown,
        "export_reserve_seconds": reserve,
        "gpu_budget_hours": ctx["budget_hours"],
        "price_per_hour": price,
        "estimated_cost": (
            (total_required + _usage_elapsed(usage)) / 3600 * price
        ) if price is not None else None,
        "fits": total_required <= runner_available,
    }
    if ctx["test_mode"] and _env("AUTODL_TEST_ESTIMATE_SECONDS"):
        forced = float(_env("AUTODL_TEST_ESTIMATE_SECONDS"))
        diagnostics["test_estimate_override_seconds"] = forced
        diagnostics["estimate"]["total_seconds"] = forced
        diagnostics["fits"] = forced <= runner_available
    _diagnostics(ctx, diagnostics)
    if not diagnostics["fits"]:
        diagnostics["status"] = "estimate_does_not_fit"
        _diagnostics(ctx, diagnostics)
        _finish_usage(ctx, usage)
        _backup(ctx, "lol-controlled", diagnostics_only=True)
        print("FORMAL_RUN=NOT_STARTED (estimated time exceeds budget or shutdown window)", flush=True)
        return 3
    _formal_config(ctx)
    _run(_runner_command(ctx, "preflight"), ctx)
    _run(_runner_command(ctx, "plan"), ctx)
    available, shutdown, reserve = _deadline(ctx, usage)
    runner_available = max(0.0, available - RUNNER_START_GUARD_SECONDS)
    diagnostics.update({
        "available_seconds": available,
        "available_hours": available / 3600,
        "runner_deadline_seconds": runner_available,
        "runner_start_guard_seconds": RUNNER_START_GUARD_SECONDS,
        "shutdown_at": shutdown,
        "export_reserve_seconds": reserve,
        "fits": estimate["total_seconds"] <= runner_available,
    })
    _diagnostics(ctx, diagnostics)
    if estimate["total_seconds"] > runner_available:
        diagnostics["status"] = "estimate_does_not_fit_after_preflight"
        _diagnostics(ctx, diagnostics)
        _finish_usage(ctx, usage)
        _backup(ctx, "lol-controlled", diagnostics_only=True)
        print("FORMAL_RUN=NOT_STARTED (preflight and plan consumed the available window)", flush=True)
        return 3
    deadline_seconds = runner_available
    if deadline_seconds <= 0:
        raise AutoDLError("no runner time remains after the export/backup reserve")
    interrupt_after = _env("AUTODL_TEST_INTERRUPT_AFTER_ITEMS") if ctx["test_mode"] else None
    command = _runner_command(ctx, "run", "--deadline-seconds", str(deadline_seconds))
    if interrupt_after:
        command.extend(["--interrupt-after-items", str(int(interrupt_after))])
    result = _run(command, ctx, check=False)
    if result.returncode not in (0, 130):
        _finish_usage(ctx, usage)
        raise AutoDLError(f"runner run failed with exit {result.returncode}")
    if result.returncode == 130:
        print("RUN_STATE=interrupted; completed task state retained for resume", flush=True)
    else:
        print("RUN_STATE=complete", flush=True)
    _run(_runner_command(ctx, "export"), ctx)
    _finish_usage(ctx, usage)
    _backup(ctx, _load_runner_config(ctx).get("run_id", "lol-controlled"))
    return 0


def _read_saved_profile(ctx):
    path = ctx["autodl_state_dir"] / "timing.json"
    if not path.is_file():
        raise AutoDLError(f"timing diagnostics missing; run the guarded launch first: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _remaining_work_estimate(ctx, profile, config, state,
                            overhead_seconds=OVERHEAD_SECONDS, margin_ratio=MARGIN_RATIO):
    entries = state.get("tasks", {})
    import yaml

    model_epochs = {
        "lol-pairlie-original": float(profile["pairlie_epoch_seconds"]),
        "lol-hidenet-full": float(profile["hidenet_epoch_seconds"]),
    }
    total = 0.0
    for task in config["tasks"]:
        task_id = task["id"]
        if task.get("operation") != "resumable_train" or task_id not in model_epochs:
            continue
        entry = entries.get(task_id, {})
        settings = yaml.safe_load(Path(task["config_path"]).read_text(encoding="utf-8"))
        epochs = int(settings["training"]["epochs"])
        run_dir = Path(entry["run_output_dir"]) if entry.get("run_output_dir") else None
        for experiment in settings.get("experiments", {}):
            record = entry.get("completed_experiments", {}).get(experiment, {})
            checkpoint = Path(record["path"]) if record.get("path") else None
            if checkpoint and checkpoint.is_file() and record.get("sha256") == sha256_file(checkpoint):
                continue
            completed = 0
            train_state = run_dir / experiment / "train_state.pt" if run_dir else None
            if entry.get("status") != "complete" and train_state and train_state.is_file():
                try:
                    import torch
                    saved = torch.load(train_state, map_location="cpu", weights_only=False)
                    completed = int(saved.get("epoch", 0))
                except Exception:
                    completed = 0
            total += max(0, epochs - completed) * model_epochs[task_id]
    pending_eval = {
        "lol-pairlie-original-eval": float(profile["pairlie_eval_seconds_per_image"]),
        "lol-hidenet-full-eval": float(profile["hidenet_eval_seconds_per_image"]),
    }
    eval_images = len(_read_manifest(ctx["root"] / "lol_controlled" / "manifests" / "val.csv")) + len(
        _read_manifest(ctx["root"] / "lol_controlled" / "manifests" / "test.csv"))
    sys.path.insert(0, str(ctx.get("project_dir", PROJECT_DIR)))
    from revision.runner import _artifacts_valid, _external_dependencies_valid
    task_definitions = {task["id"]: task for task in config["tasks"]}
    for task_id, seconds_per_image in pending_eval.items():
        entry = entries.get(task_id, {})
        task = task_definitions[task_id]
        valid = (
            entry.get("status") == "complete"
            and _artifacts_valid(config, entry)
            and _external_dependencies_valid(config, task, entry, state)
        )
        if not valid:
            total += eval_images * seconds_per_image
    return total + overhead_seconds + total * margin_ratio


def _saved_config_guard(ctx):
    if not ctx["runner_config"].is_file():
        raise AutoDLError("frozen runner config is missing; restore the original ROOT backup")
    config = _load_runner_config(ctx)
    state_path = ctx["work_dir"] / "state.json"
    anchor = ctx["autodl_state_dir"] / "formal-config.sha256"
    if not state_path.is_file() or not anchor.is_file():
        raise AutoDLError("no formal run state exists; use launch.sh for the first run")
    if sha256_file(ctx["runner_config"]) != anchor.read_text(encoding="utf-8").strip():
        raise AutoDLError("formal config changed; resume requires the exact original file")
    if float(config["gpu_budget_hours"]) != ctx["budget_hours"] or config["device"] != ctx["device"]:
        raise AutoDLError("GPU_BUDGET_HOURS and DEVICE must match the frozen formal config")
    if (Path(config["data_root"]).resolve() != ctx["root"] / "lol_controlled" / "data"
            or Path(config["work_dir"]).resolve() != ctx["work_dir"]):
        raise AutoDLError("formal config ROOT/work_dir differs; resume requires the same absolute ROOT")
    return config


def _start_or_resume(operation):
    ctx = _context()
    _verify_backup_path(ctx)
    usage = _load_usage(ctx)
    _begin_usage(ctx, usage)
    verify_code(ctx)
    verify_outer_bundle(ctx["root"], required=True)
    verify_input_sums(ctx["root"])
    _preflight(ctx)
    os.environ["TORCH_HOME"] = str(ctx["root"] / "torch-cache")
    config = _saved_config_guard(ctx)
    profile = _read_saved_profile(ctx)
    available, shutdown, reserve = _deadline(ctx, usage)
    diagnostics = json.loads((ctx["autodl_state_dir"] / "diagnostics.json").read_text(encoding="utf-8"))
    saved_estimate = diagnostics.get("estimate", {})
    remaining_estimate = _remaining_work_estimate(
        ctx, profile, config, json.loads((ctx["work_dir"] / "state.json").read_text(encoding="utf-8")),
        float(saved_estimate.get("overhead_seconds", OVERHEAD_SECONDS)),
        float(saved_estimate.get("margin_ratio", MARGIN_RATIO)),
    )
    diagnostics.update({
        "status": "resume_estimate",
        "created_utc": _now_utc(),
        "remaining_work_estimate_seconds": remaining_estimate,
        "available_seconds": available,
        "available_hours": available / 3600,
        "shutdown_at": shutdown,
        "export_reserve_seconds": reserve,
        "fits": remaining_estimate <= available,
    })
    _diagnostics(ctx, diagnostics)
    runner_available = max(0.0, available - RUNNER_START_GUARD_SECONDS)
    diagnostics["runner_deadline_seconds"] = runner_available
    diagnostics["runner_start_guard_seconds"] = RUNNER_START_GUARD_SECONDS
    diagnostics["fits"] = remaining_estimate <= runner_available
    if remaining_estimate > runner_available:
        _finish_usage(ctx, usage)
        _backup(ctx, config["run_id"], diagnostics_only=True)
        print("FORMAL_RUN=NOT_STARTED (remaining estimate exceeds the new window/budget)", flush=True)
        return 3
    command = _runner_command(ctx, operation, "--deadline-seconds", str(runner_available))
    result = _run(command, ctx, check=False)
    if result.returncode not in (0, 130):
        _finish_usage(ctx, usage)
        raise AutoDLError(f"runner {operation} failed with exit {result.returncode}")
    _run(_runner_command(ctx, "export"), ctx)
    _finish_usage(ctx, usage)
    _backup(ctx, config["run_id"])
    return 0


def export_and_backup(ctx, diagnostics=None):
    result = _run(_runner_command(ctx, "export"), ctx)
    run_id = _load_runner_config(ctx).get("run_id", "lol-controlled")
    target = _backup(ctx, run_id)
    return result, target


def status():
    ctx = _context(require_backup=False)
    verify_code(ctx)
    if not ctx["runner_config"].is_file():
        print("FORMAL_CONFIG=not-rendered")
        path = ctx["autodl_state_dir"] / "diagnostics.json"
        if path.is_file():
            print(path.read_text(encoding="utf-8"))
        return 0
    _run(_runner_command(ctx, "status"), ctx)
    for name in ("diagnostics.json", "timing.json", "usage.json"):
        path = ctx["autodl_state_dir"] / name
        if path.is_file():
            print(f"{name}: {path}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("launch", "status", "resume", "export"))
    args = parser.parse_args(argv)
    try:
        if args.command == "launch":
            return launch()
        if args.command == "status":
            return status()
        if args.command == "resume":
            return _start_or_resume("resume")
        ctx = _context()
        verify_code(ctx)
        verify_outer_bundle(ctx["root"], required=True)
        verify_input_sums(ctx["root"])
        _saved_config_guard(ctx)
        export_and_backup(ctx)
        return 0
    except Exception as error:
        try:
            ctx = _context(require_backup=False)
            path = ctx["autodl_state_dir"] / "diagnostics.json"
            previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            previous.update({"status": "failed", "error": str(error), "updated_utc": _now_utc()})
            _diagnostics(ctx, previous)
            if ctx["backup"] and ctx["backup"].is_dir() and os.access(ctx["backup"], os.W_OK):
                _backup(ctx, "lol-controlled", diagnostics_only=True)
        except Exception as diagnostics_error:
            print(f"DIAGNOSTICS_BACKUP_FAILED: {diagnostics_error}", file=sys.stderr)
        print(f"AUTODL_ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
