import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image


HIDENET_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = HIDENET_DIR.parent
sys.path.insert(0, str(HIDENET_DIR))

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PAIRING_MODES = {"same_directory_distinct_files", "photometric_two_views"}
TRAINING_PROTOCOLS = {
    "main.py": "same_directory_distinct_files",
    "ablation.py": "photometric_two_views",
}
TASK_KINDS = {"evaluate_archives", "replay_weights", "train", "train_smoke", "external_ablation"}
EXTERNAL_ABLATION_OPERATIONS = {"list", "cpu_smoke", "resumable_train", "reload_eval", "controlled_eval"}
EXTERNAL_EVAL_OPERATIONS = {"reload_eval", "controlled_eval"}
EXTERNAL_GPU_OPERATIONS = {"resumable_train", "controlled_eval"}
EXTERNAL_TRAIN_OPERATIONS = {"cpu_smoke", "resumable_train"}
RESUMABLE_STOP = 75


class RunnerError(RuntimeError):
    pass


class IntentionalInterruption(RunnerError):
    pass


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _event(work_dir, event, **fields):
    target = Path(work_dir) / "logs" / "runner.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def _load_config(args):
    config_path = Path(args.config).expanduser().resolve()
    if not config_path.is_file():
        raise RunnerError(f"Configuration not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["config_path"] = str(config_path)
    root_value = getattr(args, "data_root", None) or config.get("data_root")
    work_value = getattr(args, "work_dir", None) or config.get("work_dir")
    if not root_value or not work_value:
        raise RunnerError("data_root and work_dir must be set in config or on the command line")
    root = Path(root_value).expanduser()
    work = Path(work_value).expanduser()
    if not root.is_absolute():
        root = (config_path.parent / root).resolve()
    if not work.is_absolute():
        work = (config_path.parent / work).resolve()
    config["data_root"] = str(root.resolve())
    config["work_dir"] = str(work.resolve())
    if getattr(args, "device", None):
        config["device"] = args.device
    if getattr(args, "gpu_budget_hours", None) is not None:
        config["gpu_budget_hours"] = args.gpu_budget_hours
    if getattr(args, "csv_path", None):
        config["csv_path"] = args.csv_path
    if getattr(args, "pairing_mode", None):
        config["pairing_mode"] = args.pairing_mode
    if getattr(args, "training_exposure", None) is not None:
        config["training_exposure"] = args.training_exposure
    if getattr(args, "training_gamma", None) is not None:
        config["training_gamma"] = args.training_gamma
    if getattr(args, "inference_gamma", None) is not None:
        config["inference_gamma"] = args.inference_gamma
    if config.get("torch_home"):
        os.environ["TORCH_HOME"] = str(Path(config["torch_home"]).expanduser())
    return config


def _path(config, value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(config["data_root"]) / path
    return path.resolve()


def _external_task_paths(config, task):
    base_value = config.get("config_path") or config["data_root"]
    base = Path(base_value).expanduser().resolve().parent
    source_root = Path(task.get("source_root") or "").expanduser()
    if not source_root.is_absolute():
        source_root = base / source_root
    source_root = source_root.resolve()
    config_path = Path(task.get("config_path") or "").expanduser()
    if not config_path.is_absolute():
        config_path = source_root / config_path
    return source_root, config_path.resolve()


def _candidate_path(source_root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(source_root) / path).resolve()


def _external_data_paths(source_root, settings):
    data = settings.get("data") or {}
    keys = ["train_low", "test_low", "test_reference"] + [key for key in ("val_low", "val_reference") if data.get(key)]
    return {key: _candidate_path(source_root, data.get(key, "")) for key in keys}


def _external_manifest_errors(task_id, source_root, settings):
    """The training directory must hold exactly the files the manifest lists (name and SHA-256)."""
    import csv

    manifest_path = _candidate_path(source_root, settings["data"]["train_manifest"])
    if not manifest_path.is_file():
        return [f"{task_id}: train_manifest missing: {manifest_path}"]
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(not row.get("name") or not row.get("low_sha256") for row in rows):
        return [f"{task_id}: train_manifest needs name and low_sha256 columns: {manifest_path}"]
    excluded = settings["data"].get("train_manifest_exclude_flag")
    listed = {row["name"]: row["low_sha256"] for row in rows if not (excluded and row.get(excluded) == "1")}
    train_dir = _external_data_paths(source_root, settings)["train_low"]
    present = {path.relative_to(train_dir).as_posix(): _sha256(path) for path in _image_files(train_dir)}
    if present != listed:
        different = sorted(set(present.items()) ^ set(listed.items()))
        return [f"{task_id}: train_low does not match train_manifest ({len(present)} files present, "
                f"{len(listed)} listed; first difference: {different[0][0]})"]
    return []


def _external_model_errors(task, source_root, settings):
    model = settings.get("model")
    if model is None:
        return []
    if task.get("operation") not in EXTERNAL_GPU_OPERATIONS:
        return [f"{task['id']}: a model override is supported by resumable_train and controlled_eval only"]
    if not isinstance(model, dict) or not model.get("file") or not model.get("sha256"):
        return [f"{task['id']}: model override requires file and sha256"]
    path = _candidate_path(source_root, model["file"])
    if not path.is_file():
        return [f"{task['id']}: model file missing: {path}"]
    if _sha256(path) != model["sha256"]:
        return [f"{task['id']}: model file SHA-256 differs from the configured value: {path}"]
    return []


def _controlled_eval_splits(task):
    return task.get("splits") or ["val", "test"]


def _controlled_eval_errors(task, source_root, settings):
    """Held-out manifests must match the low and reference directories one to one before any prediction is exported."""
    from . import external_controlled_eval as controlled

    errors = []
    evaluation = settings.get("evaluation") or {}
    if evaluation.get("checkpoint") != "final_epoch" or not isinstance(evaluation.get("enhancement_gamma"), (int, float)):
        errors.append(f"{task['id']}: controlled_eval requires evaluation.checkpoint final_epoch and a numeric enhancement_gamma")
    data = {key: _candidate_path(source_root, value) for key, value in (settings.get("data") or {}).items()
            if key != "train_manifest_exclude_flag"}
    for split in _controlled_eval_splits(task):
        if split not in {"val", "test"}:
            errors.append(f"{task['id']}: unknown evaluation split: {split}")
            continue
        try:
            controlled.check_split(split, *controlled.split_paths(data, split))
        except controlled.EvalError as error:
            errors.append(f"{task['id']}: {error}")
    return errors


def _controlled_comparison_errors(config):
    """Tasks compared as methods must share data, training budget, seed and evaluation settings."""
    errors = []
    tasks = {task["id"]: task for task in config.get("tasks", [])}
    for group in config.get("controlled_comparisons", []):
        sections = {}
        for task_id in group:
            task = tasks.get(task_id)
            if task is None or task.get("kind") != "external_ablation":
                errors.append(f"controlled comparison names an unknown external task: {task_id}")
                continue
            try:
                source_root, _, settings = _external_ablation_settings(config, task)
            except Exception as error:
                errors.append(f"{task_id}: cannot read external ablation config: {error}")
                continue
            data = dict(settings.get("data") or {})
            if not data.get("train_manifest"):
                errors.append(f"{task_id}: a controlled comparison requires data.train_manifest")
            for key, value in list(data.items()):
                if key != "train_manifest_exclude_flag":
                    data[key] = str(_candidate_path(source_root, value))
            sections[task_id] = {"data": data, "training": settings.get("training"), "seed": settings.get("seed"),
                                 "evaluation": settings.get("evaluation"), "device": settings.get("device")}
        if len(sections) == len(group) and len(group) > 1:
            first = group[0]
            for task_id in group[1:]:
                for name in sections[first]:
                    if sections[task_id][name] != sections[first][name]:
                        errors.append(f"controlled comparison {first} vs {task_id}: {name} settings differ")
    return errors


def _external_data_overlap_errors(task_id, source_root, settings):
    paths = _external_data_paths(source_root, settings)
    data = settings.get("data") or {}
    errors = []
    files = {}
    for key, directory in paths.items():
        if not data.get(key):
            errors.append(f"{task_id}: external ablation config must name {key}")
            files[key] = []
            continue
        if not directory.is_dir():
            errors.append(f"{task_id}: external data directory missing: {directory}")
            files[key] = []
            continue
        files[key] = _image_files(directory)
        if not files[key]:
            errors.append(f"{task_id}: external data directory has no images: {directory}")
    train_paths = {path.resolve() for path in files["train_low"]}
    held_out = [key for key in paths if key != "train_low"]
    held_out_paths = {path.resolve() for key in held_out for path in files[key]}
    if train_paths & held_out_paths:
        errors.append(f"{task_id}: external train and held-out manifests overlap by path")
    if files["train_low"] and any(files[key] for key in held_out):
        train_hashes = {_sha256(path) for path in files["train_low"]}
        held_out_hashes = {_sha256(path) for key in held_out for path in files[key]}
        if train_hashes & held_out_hashes:
            errors.append(f"{task_id}: external train and held-out manifests contain identical image content")
    return errors


def _external_ablation_settings(config, task):
    import yaml

    source_root, config_path = _external_task_paths(config, task)
    with config_path.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict):
        raise RunnerError(f"External ablation config must be a YAML mapping: {config_path}")
    return source_root, config_path, settings


def _external_ablation_errors(config):
    errors = []
    external_tasks = [task for task in config.get("tasks", []) if task.get("kind") == "external_ablation"]
    if not external_tasks:
        return errors
    try:
        import yaml  # noqa: F401
    except ImportError as error:
        return [f"external ablation requires PyYAML: {error}"]
    for task in external_tasks:
        operation = task.get("operation")
        if operation == "list":
            try:
                _external_ablation_settings(config, task)
            except Exception as error:
                errors.append(f"{task['id']}: cannot read external ablation config: {error}")
            continue
        try:
            source_root, _, settings = _external_ablation_settings(config, task)
        except Exception as error:
            errors.append(f"{task['id']}: cannot read external ablation config: {error}")
            continue
        if operation in EXTERNAL_GPU_OPERATIONS and float(config.get("gpu_budget_hours", 0)) > 0:
            if settings.get("device") in (None, "auto") or task.get("execution_device") != settings.get("device"):
                errors.append(f"{task['id']}: {operation} requires an explicit device matching execution_device")
        elif settings.get("device") != "cpu" or task.get("execution_device") != "cpu":
            errors.append(f"{task['id']}: external ablation tasks must use CPU while gpu_budget_hours is 0")
        output_value = settings.get("output_dir")
        if not output_value:
            errors.append(f"{task['id']}: external ablation config requires output_dir")
        else:
            output_dir = _candidate_path(source_root, output_value)
            try:
                output_dir.relative_to(REPO_ROOT)
                errors.append(f"{task['id']}: external ablation output_dir must be outside the repository")
            except ValueError:
                pass
        data = settings.get("data", {})
        if not isinstance(data, dict):
            errors.append(f"{task['id']}: external ablation config requires a data mapping")
            continue
        if task["operation"] == "cpu_smoke":
            training = settings.get("training") or {}
            if training.get("epochs") != 1:
                errors.append(f"{task['id']}: cpu_smoke requires exactly one epoch")
            train_dir = _external_data_paths(source_root, settings)["train_low"]
            if len(_image_files(train_dir)) != 1:
                errors.append(f"{task['id']}: cpu_smoke requires exactly one training image in {train_dir}")
            if not isinstance(training.get("patch_size"), int) or training["patch_size"] < 3:
                errors.append(f"{task['id']}: cpu_smoke patch_size must be at least 3")
        if task.get("operation") in EXTERNAL_TRAIN_OPERATIONS | EXTERNAL_EVAL_OPERATIONS:
            errors.extend(_external_data_overlap_errors(task["id"], source_root, settings))
            external_paths = _external_data_paths(source_root, settings)
            test_dir = external_paths["test_low"]
            reference_dir = external_paths["test_reference"]
            if not _image_files(test_dir) or not _image_files(reference_dir):
                errors.append(f"{task['id']}: external evaluation requires test and reference images")
            if data.get("train_manifest"):
                errors.extend(_external_manifest_errors(task["id"], source_root, settings))
        if operation == "controlled_eval":
            errors.extend(_controlled_eval_errors(task, source_root, settings))
        errors.extend(_external_model_errors(task, source_root, settings))
    errors.extend(_controlled_comparison_errors(config))
    return errors


def _image_files(directory):
    path = Path(directory)
    if not path.is_dir():
        return []
    return sorted(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES)


def _config_errors(config):
    errors = []
    work = Path(config["work_dir"])
    try:
        work.relative_to(REPO_ROOT)
        errors.append("work_dir must be outside the repository so private results cannot be committed")
    except ValueError:
        pass
    if not Path(config["data_root"]).is_dir():
        errors.append(f"data_root does not exist: {config['data_root']}")
    if config.get("pairing_mode") not in PAIRING_MODES:
        errors.append(f"pairing_mode must be one of {sorted(PAIRING_MODES)}")
    for key in ("training_exposure", "training_gamma", "inference_gamma"):
        if key not in config:
            errors.append(f"{key} must be explicitly configured")
        elif not isinstance(config[key], (int, float)) or config[key] <= 0:
            errors.append(f"{key} must be a positive number")
    if float(config.get("gpu_budget_hours", 0)) < 0:
        errors.append("gpu_budget_hours cannot be negative")
    if config.get("device", "cpu") not in {"cpu", "cuda"} and not str(config.get("device", "cpu")).startswith("cuda:"):
        errors.append("device must be cpu, cuda, or cuda:<index>")
    protocols = config.get("training_protocols", {})
    if not isinstance(protocols, dict):
        errors.append("training_protocols must map entry-point names to pairing modes")
        protocols = {}
    for entry_point, pairing_mode in protocols.items():
        if entry_point not in TRAINING_PROTOCOLS or pairing_mode != TRAINING_PROTOCOLS.get(entry_point):
            errors.append(f"unsupported training protocol: {entry_point} -> {pairing_mode}")
    tasks = config.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        errors.append("tasks must be a non-empty list")
        return errors
    if any(task.get("kind") == "evaluate_archives" for task in tasks) and not config.get("csv_path"):
        errors.append("csv_path is required for archive evaluation")
    task_ids = set()
    for task in tasks:
        task_id = task.get("id")
        if not task_id or task_id in task_ids:
            errors.append(f"task ids must be unique and non-empty: {task_id!r}")
        task_ids.add(task_id)
        if task.get("kind") not in TASK_KINDS:
            errors.append(f"unknown task kind for {task_id}: {task.get('kind')}")
        if task.get("kind") == "evaluate_archives":
            if not task.get("archives"):
                errors.append(f"{task_id} requires archives")
            for archive in task.get("archives", []):
                if archive.get("reference_mode") not in {"same_name", "sice_exposure_scene"}:
                    errors.append(f"{task_id}/{archive.get('id')}: unsupported reference_mode")
                if "expected_count" in archive and int(archive["expected_count"]) < 1:
                    errors.append(f"{task_id}/{archive.get('id')}: expected_count must be positive")
                if archive.get("split", "test").lower().startswith("train"):
                    errors.append(f"{task_id}/{archive.get('id')}: refusing to evaluate a training split")
                if "test" not in archive.get("split", "test").lower():
                    errors.append(f"{task_id}/{archive.get('id')}: split must be explicitly identified as test")
        if task.get("kind") == "replay_weights" and not task.get("recipes"):
            errors.append(f"{task_id} requires replay recipes")
        if task.get("kind") == "train" and int(task.get("steps", 0)) < 1:
            errors.append(f"{task_id} requires steps >= 1")
        if task.get("kind") == "external_ablation":
            if task.get("entry_point") != "ablation.py":
                errors.append(f"{task_id} must use the external ablation.py entry point")
            if task.get("operation") not in EXTERNAL_ABLATION_OPERATIONS:
                errors.append(f"{task_id} operation must be one of {sorted(EXTERNAL_ABLATION_OPERATIONS)}")
            gpu_allowed = task.get("operation") in EXTERNAL_GPU_OPERATIONS and float(config.get("gpu_budget_hours", 0)) > 0
            if task.get("execution_device") != "cpu" and not gpu_allowed:
                errors.append(f"{task_id} external ablation tasks are CPU-only without a GPU budget")
            if protocols.get("ablation.py") != "photometric_two_views":
                errors.append("training_protocols must identify ablation.py as photometric_two_views")
            source_root, config_path = _external_task_paths(config, task)
            for label, path in (("source_root", source_root), ("config_path", config_path)):
                try:
                    path.relative_to(REPO_ROOT)
                    errors.append(f"{task_id} {label} must remain outside the repository")
                except ValueError:
                    pass
            if not source_root.is_dir():
                errors.append(f"{task_id} external source_root does not exist: {source_root}")
            if not config_path.is_file():
                errors.append(f"{task_id} external config does not exist: {config_path}")
    for task in config.get("tasks", []):
        if task.get("kind") == "external_ablation" and task.get("operation") in EXTERNAL_EVAL_OPERATIONS:
            preceding_smoke = any(
                previous.get("kind") == "external_ablation"
                and previous.get("operation") in EXTERNAL_TRAIN_OPERATIONS
                and previous.get("source_root") == task.get("source_root")
                and previous.get("config_path") == task.get("config_path")
                for previous in config["tasks"][:config["tasks"].index(task)]
            )
            if not preceding_smoke:
                errors.append(f"{task['id']} requires a preceding training task with the same source and config")
    return errors


def _asset_paths(config):
    assets = set()
    csv_value = config.get("csv_path")
    csv_path = _path(config, csv_value) if csv_value else None
    if csv_path:
        assets.add(csv_path)
    for task in config.get("tasks", []):
        if task["kind"] == "evaluate_archives":
            if task.get("alternate_jpeg_decoder"):
                assets.add(Path(task["alternate_jpeg_decoder"]["djpeg"]).expanduser().resolve())
            for archive in task["archives"]:
                for key in ("prediction_dir", "reference_dir", "input_dir"):
                    if archive.get(key):
                        path = _path(config, archive[key])
                        if path.is_dir():
                            assets.update(_image_files(path))
                        else:
                            assets.add(path)
        elif task["kind"] == "replay_weights":
            for recipe in task["recipes"]:
                for key in ("weight", "model_source", "input_dir", "prediction_dir"):
                    if recipe.get(key):
                        path = _path(config, recipe[key])
                        if path.is_dir():
                            assets.update(_image_files(path))
                        else:
                            assets.add(path)
        elif task["kind"] == "train":
            training = config.get("training", {})
            if training.get("data_dir"):
                assets.update(_image_files(_path(config, training["data_dir"])))
        elif task["kind"] == "external_ablation":
            source_root, config_path = _external_task_paths(config, task)
            if source_root.is_dir():
                for path in source_root.rglob("*"):
                    if path.is_file() and path.suffix.lower() in {".py", ".yml", ".yaml", ".md"}:
                        if not {".git", "__pycache__", ".pytest_cache", "results"}.intersection(path.parts):
                            assets.add(path.resolve())
            assets.add(config_path)
            if task.get("operation") in EXTERNAL_TRAIN_OPERATIONS | EXTERNAL_EVAL_OPERATIONS:
                try:
                    import yaml
                    _, _, settings = _external_ablation_settings(config, task)
                    for data_dir in _external_data_paths(source_root, settings).values():
                        assets.update(_image_files(data_dir))
                    for key in ("train_manifest", "val_manifest", "test_manifest"):
                        if settings["data"].get(key):
                            assets.add(_candidate_path(source_root, settings["data"][key]))
                    if settings.get("model"):
                        assets.add(_candidate_path(source_root, settings["model"]["file"]))
                except Exception:
                    pass
    return sorted(assets)


def _manifest(config):
    entries = []
    errors = []
    for path in _asset_paths(config):
        if not path.is_file():
            errors.append(f"input file missing: {path}")
            continue
        entries.append({"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size})
    for task in config.get("tasks", []):
        if task["kind"] == "evaluate_archives":
            for archive in task["archives"]:
                for key in ("prediction_dir", "reference_dir"):
                    if not _path(config, archive[key]).is_dir():
                        errors.append(f"{task['id']}/{archive.get('id')}: directory missing: {_path(config, archive[key])}")
        elif task["kind"] == "replay_weights":
            for recipe in task["recipes"]:
                for key in ("weight", "model_source", "input_dir", "prediction_dir"):
                    path = _path(config, recipe[key])
                    if not path.exists():
                        errors.append(f"{task['id']}/{recipe.get('id')}: input missing: {path}")
        elif task["kind"] == "external_ablation":
            source_root, config_path = _external_task_paths(config, task)
            entry_point = task.get("entry_point")
            if not entry_point or not (source_root / entry_point).is_file():
                errors.append(f"{task['id']} external entry point missing: {source_root / (entry_point or 'ablation.py')}")
            if not config_path.is_file():
                errors.append(f"{task['id']} external config missing: {config_path}")
    if config.get("csv_path") and not _path(config, config["csv_path"]).is_file():
        errors.append(f"metrics CSV missing: {_path(config, config['csv_path'])}")
    training = config.get("training", {})
    if training.get("data_dir") and not _path(config, training["data_dir"]).is_dir():
        errors.append(f"training data directory missing: {_path(config, training['data_dir'])}")
    if training.get("data_dir"):
        training_files = set(_image_files(_path(config, training["data_dir"])))
        for task in config.get("tasks", []):
            if task["kind"] == "evaluate_archives":
                for archive in task["archives"]:
                    for key in ("prediction_dir", "reference_dir", "input_dir"):
                        if archive.get(key):
                            overlap = training_files.intersection(_image_files(_path(config, archive[key])))
                            if overlap:
                                errors.append(f"training/test data overlap in {task['id']}/{archive['id']}: {len(overlap)} file(s)")
            elif task["kind"] == "replay_weights":
                for recipe in task["recipes"]:
                    overlap = training_files.intersection(_image_files(_path(config, recipe["input_dir"])))
                    if overlap:
                        errors.append(f"training/test data overlap in {task['id']}/{recipe['id']}: {len(overlap)} file(s)")
    return entries, errors


def _code_identity():
    tracked_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=False, capture_output=True, text=True
    ).stdout.strip() or "unknown"
    source_files = [
        Path(__file__),
        HIDENET_DIR / "net" / "net.py",
        HIDENET_DIR / "main.py",
        HIDENET_DIR / "eval.py",
        HIDENET_DIR / "revision" / "metrics.py",
        HIDENET_DIR / "revision" / "external_resumable_train.py",
        HIDENET_DIR / "revision" / "external_controlled_eval.py",
    ]
    parts = []
    for source in source_files:
        if source.is_file():
            parts.append({"path": str(source.relative_to(REPO_ROOT)), "sha256": _sha256(source)})
    return {"git_sha": tracked_sha, "source_files": parts, "source_sha256": _canonical_hash(parts)}


def _fingerprints(config, manifest, identity):
    base = {
        "config": {key: value for key, value in config.items() if key != "config_path"},
        "data_manifest": manifest,
        "code": identity,
    }
    all_hash = _canonical_hash(base)
    return {task["id"]: _canonical_hash({"base": all_hash, "task": task}) for task in config["tasks"]}


def _environment(config):
    import torch
    import torchvision
    import cv2
    import lpips

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "opencv": cv2.__version__,
        "lpips": importlib.metadata.version("lpips"),
        "device": config.get("device", "cpu"),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "torch_threads": torch.get_num_threads(),
    }


def _preflight(config, manifest, manifest_errors, identity, fingerprints):
    errors = _config_errors(config) + manifest_errors + _external_ablation_errors(config)
    warnings = []
    blocked = []
    needs_lpips = any(
        task["kind"] == "evaluate_archives"
        or (task["kind"] == "external_ablation" and task.get("operation") in EXTERNAL_EVAL_OPERATIONS)
        for task in config["tasks"]
    )
    try:
        import torch
        if str(config.get("device", "cpu")).startswith("cuda") and not torch.cuda.is_available():
            errors.append("CUDA device requested but CUDA is unavailable")
        if needs_lpips:
            import lpips
            calibration = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
            alexnet = Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth"
            if not calibration.is_file():
                errors.append(f"LPIPS-Alex calibration weights missing: {calibration}")
            if not alexnet.is_file():
                errors.append(f"AlexNet ImageNet weights are not pre-downloaded: {alexnet}")
    except ImportError as error:
        errors.append(f"evaluation dependencies unavailable: {error}")
    for task in config.get("tasks", []):
        if task.get("kind") == "train" and float(config.get("gpu_budget_hours", 0)) <= 0:
            blocked.append(task["id"])
        if str(config.get("device", "cpu")).startswith("cuda") and float(config.get("gpu_budget_hours", 0)) <= 0:
            blocked.append(task["id"])
    if blocked:
        warnings.append("GPU/full-training tasks are blocked until an explicit non-zero GPU budget is authorized")
    result = {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "blocked_tasks": sorted(set(blocked)),
        "device": config.get("device", "cpu"),
        "gpu_budget_hours": float(config.get("gpu_budget_hours", 0)),
        "data_manifest_entries": len(manifest),
        "data_manifest_sha256": _canonical_hash(manifest),
        "code_identity": identity,
        "task_fingerprints": fingerprints,
    }
    if not errors:
        result["environment"] = _environment(config)
    return result


def _state_path(config):
    return Path(config["work_dir"]) / "state.json"


def _load_state(config, fingerprints):
    path = _state_path(config)
    if path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
    else:
        state = {"schema_version": 1, "run_id": config.get("run_id", "revision-run"), "tasks": {}}
    for task in config["tasks"]:
        state["tasks"].setdefault(task["id"], {"status": "pending", "items": {}, "artifacts": []})
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    return state


def _save_state(config, state):
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(_state_path(config), state)


def _artifacts_valid(config, entry):
    artifacts = entry.get("artifacts", [])
    if not artifacts:
        return False
    for artifact in artifacts:
        path = Path(artifact["path"])
        if not path.is_file() or _sha256(path) != artifact["sha256"]:
            return False
    return True


def _remember_artifact(entry, path, archive_path=None):
    path = Path(path)
    record = {"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size}
    if archive_path is not None:
        record["archive_path"] = str(archive_path)
    artifacts = [item for item in entry.get("artifacts", []) if item.get("path") != record["path"]]
    artifacts.append(record)
    entry["artifacts"] = artifacts


def _csv_rows(config):
    path = _path(config, config["csv_path"])
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _normalize_csv_dir(value):
    return str(value).replace("\\", "/").strip("/")


def _reference_name(archive, filename):
    if archive["reference_mode"] == "same_name":
        return filename
    match = re.match(r"^(\d+)_\d+\.[^.]+$", filename, re.IGNORECASE)
    if not match:
        raise RunnerError(f"invalid SICE exposure name: {filename}")
    return f"{match.group(1)}.{archive.get('reference_extension', 'JPG')}"


def _read_item_record(path, fingerprint):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return record if record.get("task_fingerprint") == fingerprint else None
    except (json.JSONDecodeError, OSError):
        return None


def _evaluate_archives(config, task, entry, state, fingerprint, max_items, processed_count, deadline):
    from revision import metrics
    import lpips
    import torch

    root = Path(config["work_dir"])
    output_dir = root / "artifacts" / task["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    if metrics.calculate_lpips.model is None:
        metrics.calculate_lpips.model = lpips.LPIPS(net="alex", verbose=False).eval().cpu()
    rows = _csv_rows(config)
    alternate = task.get("alternate_jpeg_decoder")
    djpeg = str(Path(alternate["djpeg"]).expanduser().resolve()) if alternate else None
    processed = 0
    total = 0
    for archive in task["archives"]:
        pred_dir = _path(config, archive["prediction_dir"])
        ref_dir = _path(config, archive["reference_dir"])
        prefix = _normalize_csv_dir(archive["csv_directory"])
        csv_index = {
            row["预测文件"]: row
            for row in rows
            if _normalize_csv_dir(row["归档预测目录"]) == prefix
        }
        csv_names_all = [
            row["预测文件"]
            for row in rows
            if _normalize_csv_dir(row["归档预测目录"]) == prefix
        ]
        if len(csv_names_all) != len(set(csv_names_all)):
            raise RunnerError(f"duplicate filename rows in CSV directory {prefix}")
        predictions = _image_files(pred_dir)
        if not predictions:
            raise RunnerError(f"no archived predictions in {pred_dir}")
        prediction_names = {item.name for item in predictions}
        csv_names = set(csv_index)
        if archive.get("allow_sample_subset", False):
            if not prediction_names.issubset(csv_names):
                raise RunnerError(f"prediction names are not a subset of the CSV for {prefix}")
        elif prediction_names != csv_names:
            missing = sorted(csv_names - prediction_names)[:5]
            extra = sorted(prediction_names - csv_names)[:5]
            raise RunnerError(f"prediction/CSV file set mismatch for {prefix}: missing={missing}, extra={extra}")
        if "expected_count" in archive and len(predictions) != int(archive["expected_count"]):
            raise RunnerError(f"{archive['id']}: expected {archive['expected_count']} predictions, found {len(predictions)}")
        seen = set()
        for prediction in predictions:
            filename = prediction.name
            if filename in seen:
                raise RunnerError(f"duplicate prediction filename in {pred_dir}: {filename}")
            seen.add(filename)
            expected = csv_index.get(filename)
            if expected is None:
                raise RunnerError(f"CSV mapping missing {prefix}/{filename}")
            ref_name = _reference_name(archive, filename)
            if Path(expected["参考文件"]).name != ref_name:
                raise RunnerError(
                    f"CSV reference mismatch for {prefix}/{filename}: "
                    f"CSV={expected['参考文件']} mapped={ref_name}"
                )
            reference = ref_dir / ref_name
            if not reference.is_file():
                raise RunnerError(f"mapped reference missing for {filename}: {reference}")
            item_key = f"{archive['id']}/{filename}"
            token = hashlib.sha256(item_key.encode("utf-8")).hexdigest()[:20]
            item_path = output_dir / f"{token}.json"
            item_state = entry.setdefault("items", {}).get(item_key, {})
            valid = item_path.is_file() and item_state.get("sha256") == _sha256(item_path)
            if valid:
                record = _read_item_record(item_path, fingerprint)
            else:
                record = None
            if record is None:
                if deadline is not None and deadline - time.monotonic() <= float(config.get("deadline_buffer_seconds", 0)):
                    raise IntentionalInterruption("wall-clock deadline reached; partial results saved")
                scores = metrics.evaluate_pair(prediction, reference)
                expected_metrics = {
                    "psnr": float(expected["PSNR_dB"]),
                    "ssim": float(expected["SSIM"]),
                    "lpips_alex": float(expected["LPIPS_Alex_RGB"]),
                }
                record = {
                    "task_fingerprint": fingerprint,
                    "archive_id": archive["id"],
                    "split": archive.get("split", "test"),
                    "prediction": filename,
                    "reference": ref_name,
                    "prediction_sha256": _sha256(prediction),
                    "reference_sha256": _sha256(reference),
                    "metrics": scores,
                    "csv": expected_metrics,
                    "delta": {key: scores[key] - expected_metrics[key] for key in expected_metrics},
                }
                if djpeg:
                    alt_scores = metrics.evaluate_pair(prediction, reference, djpeg)
                    record["metrics_alternate"] = alt_scores
                    record["delta_alternate"] = {key: alt_scores[key] - expected_metrics[key] for key in expected_metrics}
                _atomic_json(item_path, record)
                entry.setdefault("items", {})[item_key] = {"path": str(item_path), "sha256": _sha256(item_path)}
                _remember_artifact(entry, item_path)
                _save_state(config, state)
                _event(root, "archive_metric", task_id=task["id"], archive_id=archive["id"], filename=filename, metrics=scores)
                processed += 1
                processed_count += 1
                if max_items is not None and processed_count >= max_items:
                    raise IntentionalInterruption(f"controlled interruption after {processed_count} archive/replay items")
            total += 1
    summary_path = output_dir / "summary.json"
    records = []
    for item in sorted(output_dir.glob("*.json")):
        if item.name == "summary.json":
            continue
        record = json.loads(item.read_text(encoding="utf-8"))
        if record.get("task_fingerprint") == fingerprint:
            records.append(record)
    protocols = {"default": ("metrics", "delta")}
    if djpeg:
        protocols[alternate.get("id", "alternate")] = ("metrics_alternate", "delta_alternate")
    keys = ("psnr", "ssim", "lpips_alex")
    archive_means = {}
    per_image_path = output_dir / "per_image.csv"
    with per_image_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["archive_id", "prediction", "reference", "prediction_size", "reference_size", "resized",
                         "protocol", "psnr", "ssim", "lpips_alex", "csv_psnr", "csv_ssim", "csv_lpips_alex",
                         "delta_psnr", "delta_ssim", "delta_lpips_alex", "prediction_sha256", "reference_sha256"])
        for archive in task["archives"]:
            group = sorted((r for r in records if r["archive_id"] == archive["id"]), key=lambda r: r["prediction"])
            archive_means[archive["id"]] = {"count": len(group), "csv": {key: float(np.mean([r["csv"][key] for r in group])) for key in keys}}
            for name, (metric_key, delta_key) in protocols.items():
                archive_means[archive["id"]][name] = {
                    **{key: float(np.mean([r[metric_key][key] for r in group])) for key in keys},
                    **{f"max_abs_delta_{key}": float(np.max(np.abs([r[delta_key][key] for r in group]))) for key in keys},
                }
                for r in group:
                    scores = r[metric_key]
                    writer.writerow([r["archive_id"], r["prediction"], r["reference"],
                                     "x".join(map(str, scores["prediction_size"])), "x".join(map(str, scores["reference_size"])),
                                     scores.get("resized"), name, *(repr(scores[key]) for key in keys),
                                     *(repr(r["csv"][key]) for key in keys), *(repr(r[delta_key][key]) for key in keys),
                                     r["prediction_sha256"], r["reference_sha256"]])
    _remember_artifact(entry, per_image_path)
    versions = metrics.metric_versions()
    if djpeg:
        versions["alternate_jpeg_decoder"] = {
            "id": alternate.get("id", "alternate"),
            "version": metrics.djpeg_version(djpeg),
            "sha256": _sha256(djpeg),
            "scope": "JPEG inputs of PSNR, SSIM and LPIPS; other formats use the default decoder",
        }
    summary = {
        "task_id": task["id"],
        "task_fingerprint": fingerprint,
        "archive_count": len(task["archives"]),
        "item_count": len(records),
        "metrics_versions": versions,
        "csv_full_means_recomputed_from_csv_only": _csv_means(rows),
        "archive_means_recomputed_from_images": archive_means,
        "archive_predictions_recomputed": True,
    }
    _atomic_json(summary_path, summary)
    _remember_artifact(entry, summary_path)
    entry["status"] = "complete"
    entry["item_count"] = len(records)
    entry["summary"] = str(summary_path)
    _save_state(config, state)
    return processed_count


def _csv_means(rows):
    groups = {}
    for row in rows:
        groups.setdefault(_normalize_csv_dir(row["归档预测目录"]), []).append(row)
    return {
        directory: {
            "count": len(group),
            "psnr": float(np.mean([float(row["PSNR_dB"]) for row in group])),
            "ssim": float(np.mean([float(row["SSIM"]) for row in group])),
            "lpips_alex": float(np.mean([float(row["LPIPS_Alex_RGB"]) for row in group])),
            "source": "CSV rows only; not a full prediction-image recomputation",
        }
        for directory, group in sorted(groups.items())
    }


def _load_external_model(recipe, config):
    import torch

    source = _path(config, recipe["model_source"])
    spec = importlib.util.spec_from_file_location(f"revision_model_{recipe['id']}", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model_class = getattr(module, recipe.get("model_class", "net"))
    model = model_class()
    weight = _path(config, recipe["weight"])
    state = torch.load(weight, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RunnerError(f"strict checkpoint load failed for {weight}")
    return model.eval(), state, weight


def _replay_weights(config, task, entry, state, fingerprint, max_items, processed_count, deadline):
    import torch
    from torchvision import transforms

    output_dir = Path(config["work_dir"]) / "artifacts" / task["id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    to_tensor = transforms.ToTensor()
    to_image = transforms.ToPILImage()
    for recipe in task["recipes"]:
        model, checkpoint_state, weight = _load_external_model(recipe, config)
        device = torch.device(config.get("device", "cpu"))
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RunnerError(f"requested device is unavailable: {device}")
        model = model.to(device)
        prediction_dir = _path(config, recipe["prediction_dir"])
        input_files = _image_files(_path(config, recipe["input_dir"]))
        if recipe.get("files"):
            selected = set(recipe["files"])
            input_files = [item for item in input_files if item.name in selected]
        if not input_files:
            raise RunnerError(f"no replay inputs found for {recipe['id']}")
        prediction_names = [item.name for item in _image_files(prediction_dir)]
        input_names = [item.name for item in input_files]
        if len(input_names) != len(set(input_names)) or len(prediction_names) != len(set(prediction_names)) or set(input_names) != set(prediction_names):
            raise RunnerError(
                f"one-to-one replay mapping failed for {recipe['id']}: "
                f"inputs={len(input_files)} predictions={len(prediction_names)}"
            )
        for input_path in input_files:
            item_key = f"{recipe['id']}/{input_path.name}"
            token = hashlib.sha256(item_key.encode("utf-8")).hexdigest()[:20]
            item_path = output_dir / f"{token}.json"
            item_state = entry.setdefault("items", {}).get(item_key, {})
            valid = item_path.is_file() and item_state.get("sha256") == _sha256(item_path)
            record = _read_item_record(item_path, fingerprint) if valid else None
            if record is None:
                if deadline is not None and deadline - time.monotonic() <= float(config.get("deadline_buffer_seconds", 0)):
                    raise IntentionalInterruption("wall-clock deadline reached; partial results saved")
                image = Image.open(input_path).convert("RGB")
                tensor = to_tensor(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    illumination, reflectance, proxy = model(tensor)
                    enhanced = (illumination.clamp_min(1e-4).pow(float(recipe["gamma"])) * reflectance).clamp(0, 1)
                replay = np.asarray(to_image(enhanced.squeeze(0)))
                archived = np.asarray(Image.open(prediction_dir / input_path.name).convert("RGB"))
                if replay.shape != archived.shape:
                    raise RunnerError(f"replay shape mismatch for {recipe['id']}/{input_path.name}")
                difference = np.abs(replay.astype(np.int16) - archived.astype(np.int16))
                record = {
                    "task_fingerprint": fingerprint,
                    "recipe_id": recipe["id"],
                    "filename": input_path.name,
                    "gamma": float(recipe["gamma"]),
                    "weight_sha256": _sha256(weight),
                    "strict_load": True,
                    "state_dict_keys": len(checkpoint_state),
                    "parameter_count": sum(int(value.numel()) for value in checkpoint_state.values()),
                    "input_size": list(image.size),
                    "max_abs_pixel_delta": int(difference.max()),
                    "mean_abs_pixel_delta": float(difference.mean()),
                    "pixel_exact_fraction": float(np.mean(np.all(difference == 0, axis=2))),
                    "max_delta_within_uint8_quantization": bool(difference.max() <= 1),
                    "proxy_mean": float(proxy.mean().item()),
                    "illumination_mean": float(illumination.mean().item()),
                    "reflectance_mean": float(reflectance.mean().item()),
                }
                _atomic_json(item_path, record)
                entry.setdefault("items", {})[item_key] = {"path": str(item_path), "sha256": _sha256(item_path)}
                _remember_artifact(entry, item_path)
                _save_state(config, state)
                _event(Path(config["work_dir"]), "weight_replay", task_id=task["id"], recipe_id=recipe["id"], filename=input_path.name, result=record)
                processed_count += 1
                if max_items is not None and processed_count >= max_items:
                    raise IntentionalInterruption(f"controlled interruption after {processed_count} archive/replay items")
    summary_path = output_dir / "summary.json"
    replay_records = []
    for item in sorted(output_dir.glob("*.json")):
        if item.name != "summary.json":
            candidate = json.loads(item.read_text(encoding="utf-8"))
            if candidate.get("task_fingerprint") == fingerprint:
                replay_records.append(candidate)
    summary = {"task_id": task["id"], "task_fingerprint": fingerprint, "item_count": len(replay_records), "replays": replay_records}
    _atomic_json(summary_path, summary)
    _remember_artifact(entry, summary_path)
    entry["status"] = "complete"
    entry["item_count"] = len(replay_records)
    entry["summary"] = str(summary_path)
    _save_state(config, state)
    return processed_count


def _architecture(model):
    import torch.nn as nn

    convolutions = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    activations = {}
    for module in model.modules():
        name = module.__class__.__name__
        if isinstance(module, (nn.ReLU, nn.Sigmoid, nn.Tanh, nn.GELU, nn.Identity)):
            activations[name] = activations.get(name, 0) + 1
    return {
        "module_layers_including_container": len(list(model.modules())),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "conv2d_count": len(convolutions),
        "conv_channels": [[layer.in_channels, layer.out_channels] for layer in convolutions],
        "activation_counts": activations,
        "division_boundaries": {
            "paired_training_loss": "no explicit division",
            "legacy_utils.R_loss": "X1 / L1.detach() has no epsilon clamp; not used by revision runner",
            "existing_inference_power": "illumination.clamp_min(1e-4) before gamma power",
        },
    }


def _to_tensor(image):
    import torch

    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _load_training_pair(config, step, task):
    import torch

    from net.net import make_photometric_views

    training = config.get("training", {})
    patch_size = int(training.get("patch_size", 32 if task["kind"] == "train_smoke" else 128))
    if task["kind"] == "train_smoke":
        seed = int(config.get("seed", 123456789)) + step
        generator = torch.Generator(device="cpu").manual_seed(seed)
        base = torch.rand((1, 3, patch_size, patch_size), generator=generator)
        mode = config["pairing_mode"]
        if mode == "photometric_two_views":
            view1, view2 = make_photometric_views(base, float(training.get("view_strength", 0.15)))
        else:
            view1, view2 = base, base.flip(-1)
    else:
        data_dir = _path(config, training["data_dir"])
        if config["pairing_mode"] == "photometric_two_views":
            files = _image_files(data_dir)
            if not files:
                raise RunnerError(f"no images in training directory: {data_dir}")
            image = Image.open(files[step % len(files)]).convert("RGB")
            if image.width < patch_size or image.height < patch_size:
                raise RunnerError(f"training image smaller than patch size: {files[step % len(files)]}")
            x = (step * 997) % (image.width - patch_size + 1)
            y = (step * 991) % (image.height - patch_size + 1)
            base = _to_tensor(image.crop((x, y, x + patch_size, y + patch_size))).unsqueeze(0)
            view1, view2 = make_photometric_views(base, float(training.get("view_strength", 0.15)))
        else:
            groups = [path for path in sorted(data_dir.iterdir()) if path.is_dir()]
            valid_groups = [(group, _image_files(group)) for group in groups]
            valid_groups = [(group, files) for group, files in valid_groups if len(files) >= 2]
            if not valid_groups:
                raise RunnerError(f"no paired subdirectories with at least two images in {data_dir}")
            group, files = valid_groups[step % len(valid_groups)]
            first = Image.open(files[0]).convert("RGB")
            second = Image.open(files[1]).convert("RGB")
            if first.size != second.size:
                raise RunnerError(f"paired views are not spatially aligned: {group}")
            if first.width < patch_size or first.height < patch_size:
                raise RunnerError(f"paired images smaller than patch size in {group}")
            x = (step * 997) % (first.width - patch_size + 1)
            y = (step * 991) % (first.height - patch_size + 1)
            box = (x, y, x + patch_size, y + patch_size)
            view1 = _to_tensor(first.crop(box)).unsqueeze(0)
            view2 = _to_tensor(second.crop(box)).unsqueeze(0)
    exposure = float(config["training_exposure"])
    gamma = float(config["training_gamma"])
    view1 = (view1 * exposure).clamp(0, 1).pow(gamma)
    view2 = (view2 * exposure).clamp(0, 1).pow(gamma)
    return view1, view2


def _paired_loss(model, view1, view2, loss_config, inference_gamma):
    import torch.nn.functional as functional

    from net.net import illumination_smoothness_loss

    out1 = model(view1, gamma=inference_gamma, return_dict=True)
    out2 = model(view2, gamma=inference_gamma, return_dict=True)
    reconstruction = functional.l1_loss(out1["reflectance"] * out1["illumination"], view1)
    reconstruction = reconstruction + functional.l1_loss(out2["reflectance"] * out2["illumination"], view2)
    consistency = functional.l1_loss(out1["reflectance"], out2["reflectance"].detach())
    consistency = consistency + functional.l1_loss(out2["reflectance"], out1["reflectance"].detach())
    smoothness = illumination_smoothness_loss(out1["illumination"], view1)
    smoothness = smoothness + illumination_smoothness_loss(out2["illumination"], view2)
    total = (
        float(loss_config.get("lambda_reconstruction", 1.0)) * reconstruction
        + float(loss_config.get("lambda_reflectance", 0.2)) * consistency
        + float(loss_config.get("lambda_smoothness", 0.1)) * smoothness
    )
    return total, {
        "reconstruction": float(reconstruction.detach().item()),
        "reflectance_consistency": float(consistency.detach().item()),
        "illumination_smoothness": float(smoothness.detach().item()),
        "total": float(total.detach().item()),
    }, out1


def _save_training_checkpoint(path, model, optimizer, scheduler, step, steps_per_epoch, fingerprint, environment):
    import torch

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "epoch": step // max(steps_per_epoch, 1),
        "steps_per_epoch": steps_per_epoch,
        "task_fingerprint": fingerprint,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "environment": environment,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _restore_training_checkpoint(path, model, optimizer, scheduler, fingerprint):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("task_fingerprint") != fingerprint:
        raise RunnerError("checkpoint fingerprint does not match current inputs")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    random.setstate(payload["rng"]["python"])
    np.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch"])
    if payload["rng"].get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["rng"]["cuda"])
    return payload


def _train_task(config, task, entry, fingerprint, deadline, resume):
    import torch

    from net.net import HiDeNet

    device_name = config.get("device", "cpu")
    if float(config.get("gpu_budget_hours", 0)) <= 0 and (device_name.startswith("cuda") or task["kind"] == "train"):
        raise RunnerError("GPU and full-training tasks are disabled while gpu_budget_hours is 0")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RunnerError(f"requested device is unavailable: {device}")
    torch.manual_seed(int(config.get("seed", 123456789)))
    np.random.seed(int(config.get("seed", 123456789)) % (2**32))
    random.seed(int(config.get("seed", 123456789)))
    model_config = config.get("model", {})
    model = HiDeNet(
        num=int(model_config.get("channels", 64)),
        proxy_num=int(model_config.get("proxy_channels", 32)),
        gamma=float(config["inference_gamma"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("training", {}).get("learning_rate", 1e-4)))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(config.get("training", {}).get("scheduler_milestones", [100, 200, 300])),
        gamma=float(config.get("training", {}).get("scheduler_gamma", 0.5)),
    )
    steps_per_epoch = int(config.get("training", {}).get("steps_per_epoch", 324))
    target_steps = 1 if task["kind"] == "train_smoke" else int(task["steps"])
    checkpoint_path = Path(config["work_dir"]) / "checkpoints" / f"{task['id']}.pt"
    start_step = 0
    if resume and checkpoint_path.is_file():
        checkpoint = _restore_training_checkpoint(checkpoint_path, model, optimizer, scheduler, fingerprint)
        start_step = int(checkpoint["step"])
    environment = _environment(config)
    architecture = _architecture(model)
    logs_dir = Path(config["work_dir"]) / "artifacts" / task["id"]
    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_interval = max(1, int(config.get("training", {}).get("checkpoint_interval", 20)))
    timing = []
    losses = []
    for step in range(start_step, target_steps):
        if deadline is not None and deadline - time.monotonic() <= float(config.get("deadline_buffer_seconds", 0)):
            _save_training_checkpoint(checkpoint_path, model, optimizer, scheduler, step, steps_per_epoch, fingerprint, environment)
            _remember_artifact(entry, checkpoint_path)
            raise IntentionalInterruption("wall-clock deadline reached; resumable checkpoint saved")
        step_start = time.perf_counter()
        view1, view2 = _load_training_pair(config, step, task)
        view1 = view1.to(device)
        view2 = view2.to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, components, output = _paired_loss(model, view1, view2, config.get("loss", {}), float(config["inference_gamma"]))
        total.backward()
        optimizer.step()
        scheduler.step()
        elapsed = time.perf_counter() - step_start
        timing.append(elapsed)
        components["step_seconds"] = elapsed
        components["step"] = step + 1
        losses.append(components)
        if step == start_step:
            architecture["illumination_initial_mean"] = float(output["illumination"].detach().mean().item())
            architecture["training_gamma"] = float(config["training_gamma"])
            architecture["training_exposure"] = float(config["training_exposure"])
            architecture["inference_gamma"] = float(config["inference_gamma"])
            architecture["training_pairing_mode"] = config["pairing_mode"]
            architecture["loss_weights"] = {
                "lambda_reconstruction": config.get("loss", {}).get("lambda_reconstruction", 1.0),
                "lambda_reflectance": config.get("loss", {}).get("lambda_reflectance", 0.2),
                "lambda_smoothness": config.get("loss", {}).get("lambda_smoothness", 0.1),
            }
            architecture["view_coverage"] = ["view1 reconstruction", "view2 reconstruction", "cross-view reflectance consistency", "view1 smoothness", "view2 smoothness"]
            architecture["numerical_safety"] = {
                "new_division_clamps": [],
                "existing_illumination_power_min": 1e-4,
                "training_loss_divisions": "none",
            }
            architecture["environment"] = environment
            _atomic_json(logs_dir / "architecture.json", architecture)
            _remember_artifact(entry, logs_dir / "architecture.json")
            _event(Path(config["work_dir"]), "model_ready", task_id=task["id"], architecture=architecture)
        _event(Path(config["work_dir"]), "training_step", task_id=task["id"], **components)
        if (step + 1) % checkpoint_interval == 0 or step + 1 == target_steps:
            _save_training_checkpoint(checkpoint_path, model, optimizer, scheduler, step + 1, steps_per_epoch, fingerprint, environment)
        if deadline is not None and deadline - time.monotonic() <= float(config.get("deadline_buffer_seconds", 0)):
            _save_training_checkpoint(checkpoint_path, model, optimizer, scheduler, step + 1, steps_per_epoch, fingerprint, environment)
            _remember_artifact(entry, checkpoint_path)
            raise IntentionalInterruption("wall-clock deadline reached after a saved update")
    if not checkpoint_path.is_file():
        _save_training_checkpoint(checkpoint_path, model, optimizer, scheduler, target_steps, steps_per_epoch, fingerprint, environment)
    summary_path = logs_dir / "summary.json"
    _atomic_json(summary_path, {
        "task_id": task["id"],
        "task_fingerprint": fingerprint,
        "status": "complete",
        "completed_steps": target_steps,
        "restored_from_step": start_step,
        "losses": losses,
        "mean_step_seconds": float(np.mean(timing)) if timing else 0.0,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "architecture": architecture,
    })
    _remember_artifact(entry, checkpoint_path)
    _remember_artifact(entry, summary_path)
    entry.update({"status": "complete", "completed_steps": target_steps, "summary": str(summary_path), "checkpoint": str(checkpoint_path)})
    return target_steps


def _external_ablation_task(config, task, entry, fingerprint, deadline, state, stop_after_epochs=None):
    import yaml
    import torch

    source_root, config_path, settings = _external_ablation_settings(config, task)
    experiments = settings.get("experiments", {})
    names = task.get("experiments") or list(experiments)
    if any(name not in experiments for name in names):
        raise RunnerError("external ablation task names an unknown experiment")
    work = Path(config["work_dir"])
    log_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task["id"])
    log_path = work / "logs" / "external" / f"{log_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    output_files = []
    commands = []
    log_lines = []

    def run(command, resumable=None):
        timeout = None if deadline is None else deadline - time.monotonic() - float(config.get("deadline_buffer_seconds", 0))
        if timeout is not None and timeout <= 0:
            raise IntentionalInterruption("wall-clock deadline reached before external ablation operation")
        try:
            result = subprocess.run(command, cwd=source_root, check=False, capture_output=True, text=True,
                                    timeout=timeout, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        except subprocess.TimeoutExpired as error:
            out = error.stdout or ""
            err = error.stderr or ""
            if isinstance(out, bytes): out = out.decode("utf-8", errors="replace")
            if isinstance(err, bytes): err = err.decode("utf-8", errors="replace")
            log_lines.append(out + err)
            log_path.write_text("\n".join(log_lines), encoding="utf-8")
            _remember_artifact(entry, log_path)
            _save_state(config, state)
            if resumable is not None:
                resumable()
                _save_state(config, state)
                raise IntentionalInterruption("external variant timed out; it resumes from its last saved epoch checkpoint") from error
            raise IntentionalInterruption("external variant timed out; completed variant checkpoints are retained, but the interrupted variant restarts from epoch 1 (optimizer/RNG resume is unsupported)") from error
        commands.append(command)
        log_lines.append(result.stdout + result.stderr)
        if resumable is not None and result.returncode == RESUMABLE_STOP:
            log_path.write_text("\n".join(log_lines), encoding="utf-8")
            _remember_artifact(entry, log_path)
            resumable()
            _save_state(config, state)
            raise IntentionalInterruption("external variant stopped at an epoch boundary; full training checkpoint saved for resume")
        if result.returncode:
            log_path.write_text("\n".join(log_lines), encoding="utf-8")
            _remember_artifact(entry, log_path)
            raise RunnerError(f"external ablation command failed with exit code {result.returncode}; see {log_path}")
        return result.stdout + result.stderr

    operation = task["operation"]
    if operation == "list":
        command = [sys.executable, "-u", str(source_root / task["entry_point"]), "--config", str(config_path), "--list"]
        run(command)
    elif operation == "cpu_smoke":
        run_dir = Path(entry.get("run_output_dir") or work / "external_ablation_runs" / f"{log_name}-{fingerprint[:12]}-{time.time_ns()}")
        run_dir.mkdir(parents=True, exist_ok=True)
        entry["run_output_dir"] = str(run_dir)
        runtime_config = run_dir / "runtime.yml"
        runtime_settings = dict(settings)
        runtime_settings["output_dir"] = str(run_dir)
        runtime_config.write_text(yaml.safe_dump(runtime_settings, sort_keys=False), encoding="utf-8")
        completed = entry.setdefault("completed_experiments", {})
        for name in names:
            record = completed.get(name, {})
            checkpoint = Path(record.get("path", run_dir / name / "model.pth"))
            valid = checkpoint.is_file() and record.get("sha256") == _sha256(checkpoint)
            if valid:
                continue
            checkpoint = run_dir / name / "model.pth"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.unlink(missing_ok=True)
            command = [sys.executable, "-u", str(source_root / task["entry_point"]), "--config", str(runtime_config),
                       "--stage", "train", "--experiment", name]
            run(command)
            if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                raise RunnerError(f"external ablation did not create expected checkpoint for {name}")
            state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if not isinstance(state_dict, dict) or not state_dict:
                raise RunnerError(f"external ablation checkpoint is not a non-empty state dict: {checkpoint}")
            archive_path = Path("external_ablation") / log_name / name / "model.pth"
            _remember_artifact(entry, checkpoint, archive_path)
            completed[name] = {"path": str(checkpoint), "sha256": _sha256(checkpoint), "bytes": checkpoint.stat().st_size}
            _save_state(config, state)
            output_files.append(checkpoint)
        if any(name not in completed for name in names):
            raise RunnerError("external ablation is missing one or more expected experiment checkpoints")
        for name in names:
            checkpoint = Path(completed[name]["path"])
            if not checkpoint.is_file() or _sha256(checkpoint) != completed[name]["sha256"]:
                raise RunnerError(f"validated external checkpoint changed before completion: {checkpoint}")
            if checkpoint not in output_files:
                output_files.append(checkpoint)
        entry["completed_experiments"] = completed
    elif operation == "resumable_train":
        run_dir = Path(entry.get("run_output_dir") or work / "external_ablation_runs" / f"{log_name}-{fingerprint[:12]}")
        run_dir.mkdir(parents=True, exist_ok=True)
        entry["run_output_dir"] = str(run_dir)
        runtime_config = run_dir / "runtime.yml"
        runtime_settings = dict(settings)
        runtime_settings["output_dir"] = str(run_dir)
        runtime_config.write_text(yaml.safe_dump(runtime_settings, sort_keys=False), encoding="utf-8")
        completed = entry.setdefault("completed_experiments", {})
        for name in names:
            record = completed.get(name, {})
            variant_dir = run_dir / name
            checkpoint = variant_dir / "model.pth"
            if checkpoint.is_file() and record.get("sha256") == _sha256(checkpoint):
                output_files.append(checkpoint)
                continue
            completed.pop(name, None)
            checkpoint.unlink(missing_ok=True)
            archive_dir = Path("external_ablation") / log_name / name

            def remember_partial(variant_dir=variant_dir, archive_dir=archive_dir):
                partial = variant_dir / "train_state.pt"
                if partial.is_file():
                    _remember_artifact(entry, partial, archive_dir / "train_state.pt")

            command = [sys.executable, "-u", str(Path(__file__).with_name("external_resumable_train.py")),
                       "--source-root", str(source_root), "--config", str(runtime_config), "--experiment", name,
                       "--output-dir", str(variant_dir), "--identity", fingerprint]
            if deadline is not None:
                command.extend(["--deadline-seconds", str(max(0.0, deadline - time.monotonic() - float(config.get("deadline_buffer_seconds", 0))))])
            if stop_after_epochs is not None:
                command.extend(["--stop-after-epochs", str(stop_after_epochs)])
            run(command, resumable=remember_partial)
            if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                raise RunnerError(f"resumable training did not create expected checkpoint for {name}")
            for filename in ("model.pth", "train_state.pt", "history.json"):
                _remember_artifact(entry, variant_dir / filename, archive_dir / filename)
            completed[name] = {"path": str(checkpoint), "sha256": _sha256(checkpoint), "bytes": checkpoint.stat().st_size}
            _save_state(config, state)
            output_files.append(checkpoint)
    else:
        train_task = next((candidate for candidate in config["tasks"][:config["tasks"].index(task)]
                           if candidate.get("kind") == "external_ablation" and candidate.get("operation") in EXTERNAL_TRAIN_OPERATIONS
                           and candidate.get("source_root") == task.get("source_root")
                           and candidate.get("config_path") == task.get("config_path")), None)
        if train_task is None:
            raise RunnerError(f"{operation} requires a preceding matching training task")
        train_entry = state["tasks"][train_task["id"]]
        completed = train_entry.get("completed_experiments", {})
        for name in names:
            record = completed.get(name, {})
            path = Path(record.get("path", ""))
            if train_entry.get("status") != "complete" or not path.is_file() or record.get("sha256") != _sha256(path):
                raise RunnerError(f"{operation} requires a fresh verified training checkpoint for {name}")
        entry["training_dependency"] = {"task_id": train_task["id"],
                                        "checkpoints": {name: completed[name]["sha256"] for name in names}}
        entry["artifacts"] = []
        entry.pop("output_files", None)
        if operation == "controlled_eval":
            if train_task.get("operation") != "resumable_train":
                raise RunnerError("controlled_eval requires a resumable_train task so the final epoch can be verified")
            eval_dir = work / "controlled_eval" / f"{log_name}-{fingerprint[:12]}"
            shutil.rmtree(eval_dir, ignore_errors=True)
            eval_dir.mkdir(parents=True)
            runtime_config = eval_dir / "runtime.yml"
            runtime_settings = dict(settings)
            runtime_settings["data"] = {
                key: value if key == "train_manifest_exclude_flag" else str(_candidate_path(source_root, value))
                for key, value in settings["data"].items()}
            if settings.get("model"):
                runtime_settings["model"] = {**settings["model"],
                                             "file": str(_candidate_path(source_root, settings["model"]["file"]))}
            runtime_config.write_text(yaml.safe_dump(runtime_settings, sort_keys=False), encoding="utf-8")
            for name in names:
                checkpoint = Path(completed[name]["path"])
                variant_dir = eval_dir / name
                command = [sys.executable, "-u", str(Path(__file__).with_name("external_controlled_eval.py")),
                           "--source-root", str(source_root), "--config", str(runtime_config), "--experiment", name,
                           "--checkpoint", str(checkpoint), "--checkpoint-sha256", completed[name]["sha256"],
                           "--train-state", str(checkpoint.with_name("train_state.pt")),
                           "--output-dir", str(variant_dir), "--splits", *_controlled_eval_splits(task)]
                run(command)
                archive_dir = Path("controlled_eval") / log_name / name
                produced = [variant_dir / "summary.json", variant_dir / "per_image.csv"]
                produced += sorted((variant_dir / "predictions").rglob("*.png"))
                if not produced[0].is_file() or len(produced) < 3:
                    raise RunnerError(f"controlled_eval did not produce a summary and predictions for {name}")
                for path in produced:
                    _remember_artifact(entry, path, archive_dir / path.relative_to(variant_dir))
                output_files.extend(produced[:2])
        else:
            eval_dir = work / "external_ablation_eval" / f"{log_name}-{fingerprint[:12]}-{time.time_ns()}"
            eval_dir.mkdir(parents=True)
            for name in names:
                target = eval_dir / name / "model.pth"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(completed[name]["path"], target)
            runtime_config = eval_dir / "runtime.yml"
            runtime_settings = dict(settings)
            runtime_settings["output_dir"] = str(eval_dir)
            runtime_config.write_text(yaml.safe_dump(runtime_settings, sort_keys=False), encoding="utf-8")
            command = [sys.executable, "-u", str(source_root / task["entry_point"]), "--config", str(runtime_config), "--stage", "eval", "--experiment", *names]
            run(command)
            report_name = "table3.csv" if set(names) == set(experiments) else "table3_" + "_".join(names) + ".csv"
            report = eval_dir / report_name
            if not report.is_file() or report.stat().st_size == 0:
                raise RunnerError(f"reload_eval did not produce the expected report: {report_name}")
            archive_path = Path("external_ablation_eval") / log_name / report_name
            _remember_artifact(entry, report, archive_path)
            output_files.append(report)

    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    _remember_artifact(entry, log_path)
    summary_path = work / "artifacts" / f"{log_name}-external.json"
    _atomic_json(summary_path, {"task_id": task["id"], "fingerprint": fingerprint, "operation": operation,
                               "commands": commands, "returncode": 0, "log": str(log_path),
                               "output_files": [{"path": str(path), "sha256": _sha256(path)} for path in output_files]})
    _remember_artifact(entry, summary_path)
    entry.update({"status": "complete", "operation": operation, "log": str(log_path),
                  "summary": str(summary_path), "output_files": [str(path) for path in output_files]})
    _save_state(config, state)
    _event(work, "external_ablation_complete", task_id=task["id"], operation=operation, returncode=0)


def _plan(config, manifest, identity, fingerprints, preflight):
    tasks = []
    for task in config["tasks"]:
        status = "ready"
        if task["kind"] == "train" and float(config.get("gpu_budget_hours", 0)) <= 0:
            status = "deferred"
        if task.get("requires_material"):
            status = "needs-material"
        tasks.append({
            "id": task["id"],
            "kind": task["kind"],
            "fingerprint": fingerprints[task["id"]],
            "planned_status": status,
            "estimated_hours": task.get("estimated_hours", 0),
        })
    return {
        "run_id": config.get("run_id", "revision-run"),
        "device": config.get("device", "cpu"),
        "gpu_budget_hours": float(config.get("gpu_budget_hours", 0)),
        "pairing_mode": config["pairing_mode"],
        "training_protocols": config.get("training_protocols", {}),
        "training_exposure": config["training_exposure"],
        "training_gamma": config["training_gamma"],
        "inference_gamma": config["inference_gamma"],
        "data_manifest_sha256": _canonical_hash(manifest),
        "data_manifest_count": len(manifest),
        "code_identity": identity,
        "preflight_ok": preflight["ok"],
        "tasks": tasks,
    }


def _external_dependencies_valid(config, task, entry, state):
    if task.get("kind") != "external_ablation" or task.get("operation") not in EXTERNAL_EVAL_OPERATIONS:
        return True
    dependency = entry.get("training_dependency") or {}
    train_entry = state.get("tasks", {}).get(dependency.get("task_id"), {})
    expected = dependency.get("checkpoints", {})
    if train_entry.get("status") != "complete" or not expected:
        return False
    completed = train_entry.get("completed_experiments", {})
    for name, digest in expected.items():
        record = completed.get(name, {})
        path = Path(record.get("path", ""))
        if not path.is_file() or record.get("sha256") != digest or _sha256(path) != digest:
            return False
    return True


def _write_plan(config, plan):
    target = Path(config["work_dir"]) / "plan.json"
    _atomic_json(target, plan)
    _event(config["work_dir"], "plan_written", path=str(target), task_count=len(plan["tasks"]))
    return target


def _export(config, state, plan=None):
    work = Path(config["work_dir"])
    export_dir = work / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = export_dir / "SHA256SUMS.txt"
    summary = {
        "run_id": config.get("run_id", "revision-run"),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "task_status": {},
        "artifacts": [],
        "private_inputs_included": False,
    }
    files = {}
    archive_owners = {}
    task_by_id = {task["id"]: task for task in config.get("tasks", [])}
    for task_id, entry in state.get("tasks", {}).items():
        task = task_by_id.get(task_id, {})
        if entry.get("status") == "complete" and not _artifacts_valid(config, entry):
            summary["task_status"][task_id] = "artifacts_invalid"
        elif not _external_dependencies_valid(config, task, entry, state):
            summary["task_status"][task_id] = "stale_dependency"
        else:
            summary["task_status"][task_id] = entry.get("status", "pending")
    for candidate in [work / "state.json", work / "plan.json", work / "preflight.json", work / "logs" / "runner.jsonl"]:
        if candidate.is_file():
            files[candidate] = candidate.relative_to(work)
    archive_owners.update({archive_path: path for path, archive_path in files.items()})
    for task_id, entry in state.get("tasks", {}).items():
        task = task_by_id.get(task_id, {})
        if not _external_dependencies_valid(config, task, entry, state):
            continue
        for artifact in entry.get("artifacts", []):
            path = Path(artifact["path"])
            if path.is_file() and _sha256(path) == artifact.get("sha256"):
                archive_path = Path(artifact["archive_path"]) if artifact.get("archive_path") else None
                if archive_path is None:
                    try:
                        archive_path = path.relative_to(work)
                    except ValueError as error:
                        raise RunnerError(f"external artifact has no archive_path: {path}") from error
                if archive_path.is_absolute() or ".." in archive_path.parts:
                    raise RunnerError(f"unsafe artifact archive path: {archive_path}")
                if archive_path in {Path("export/SHA256SUMS.txt"), Path("export/summary.json")}:
                    raise RunnerError(f"artifact archive path is reserved: {archive_path}")
                if path in files and files[path] != archive_path:
                    raise RunnerError(f"artifact has conflicting archive paths: {path}")
                owner = archive_owners.get(archive_path)
                if owner is not None and owner != path:
                    raise RunnerError(f"multiple artifacts map to archive path: {archive_path}")
                files[path] = archive_path
                archive_owners[archive_path] = path
    files = sorted(files.items(), key=lambda item: item[1].as_posix())
    lines = []
    for path, archive_path in files:
        digest = _sha256(path)
        lines.append(f"{digest}  {archive_path.as_posix()}")
        summary["artifacts"].append({"path": archive_path.as_posix(), "sha256": digest, "bytes": path.stat().st_size})
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary_path = export_dir / "summary.json"
    _atomic_json(summary_path, summary)
    bundle = export_dir / f"{config.get('run_id', 'revision-run')}.zip"
    temporary = bundle.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, archive_path in files:
            archive.write(path, archive_path.as_posix())
        for path in (manifest_path, summary_path):
            archive.write(path, path.relative_to(work))
    temporary.replace(bundle)
    digest = _sha256(bundle)
    _event(work, "export_created", path=str(bundle), sha256=digest, files=len(files))
    return {"bundle": str(bundle), "sha256": digest, "file_count": len(files), "summary": summary}


def _command(args):
    config = _load_config(args)
    work = Path(config["work_dir"])
    try:
        work.relative_to(REPO_ROOT)
        raise RunnerError("work_dir must be outside the repository")
    except ValueError:
        pass
    work.mkdir(parents=True, exist_ok=True)
    manifest, manifest_errors = _manifest(config)
    identity = _code_identity()
    fingerprints = _fingerprints(config, manifest, identity)
    preflight = _preflight(config, manifest, manifest_errors, identity, fingerprints)
    if args.command == "preflight":
        target = work / "preflight.json"
        _atomic_json(target, preflight)
        _event(work, "preflight", **preflight)
        print(json.dumps(preflight, ensure_ascii=False, indent=2))
        return 0 if preflight["ok"] else 2
    if args.command == "plan":
        plan = _plan(config, manifest, identity, fingerprints, preflight)
        target = _write_plan(config, plan)
        print(json.dumps({"plan": str(target), **plan}, ensure_ascii=False, indent=2))
        return 0 if preflight["ok"] else 2
    if args.command in {"run", "resume"}:
        if not preflight["ok"]:
            _event(work, "run_blocked_preflight", errors=preflight["errors"])
            print(json.dumps({"ok": False, "errors": preflight["errors"]}, ensure_ascii=False, indent=2))
            return 2
        if args.command == "run" and float(config.get("gpu_budget_hours", 0)) <= 0 and (
            any(task["kind"] == "train" for task in config["tasks"])
            or str(config.get("device", "cpu")).startswith("cuda")
        ):
            message = "GPU and full-training tasks are disabled while gpu_budget_hours is 0"
            _event(work, "run_blocked_budget", error=message)
            print(message, file=sys.stderr)
            return 2
        state = _load_state(config, fingerprints)
        _save_state(config, state)
        deadline = time.monotonic() + args.deadline_seconds if args.deadline_seconds else None
        processed = 0
        try:
            for task in config["tasks"]:
                entry = state["tasks"][task["id"]]
                fingerprint_changed = entry.get("fingerprint") != fingerprints[task["id"]]
                if fingerprint_changed:
                    previous_fingerprint = entry.get("fingerprint")
                    entry.clear()
                    entry.update({"status": "pending", "items": {}, "artifacts": [], "fingerprint": fingerprints[task["id"]]})
                    checkpoint = Path(work) / "checkpoints" / f"{task['id']}.pt"
                    if task["kind"] in {"train", "train_smoke"} and checkpoint.is_file():
                        _event(work, "stale_checkpoint_ignored", task_id=task["id"], previous_fingerprint=previous_fingerprint, fingerprint=fingerprints[task["id"]])
                if entry.get("status") == "complete" and _artifacts_valid(config, entry) and _external_dependencies_valid(config, task, entry, state):
                    _event(work, "task_skipped_verified", task_id=task["id"], fingerprint=fingerprints[task["id"]])
                    continue
                entry["status"] = "running"
                entry["error"] = None
                _save_state(config, state)
                _event(work, "task_started", task_id=task["id"], fingerprint=fingerprints[task["id"]], resume=args.command == "resume")
                try:
                    if task["kind"] == "evaluate_archives":
                        processed = _evaluate_archives(config, task, entry, state, fingerprints[task["id"]], args.interrupt_after_items, processed, deadline)
                    elif task["kind"] == "replay_weights":
                        processed = _replay_weights(config, task, entry, state, fingerprints[task["id"]], args.interrupt_after_items, processed, deadline)
                    elif task["kind"] in {"train", "train_smoke"}:
                        _train_task(config, task, entry, fingerprints[task["id"]], deadline, args.command == "resume" and not fingerprint_changed)
                    elif task["kind"] == "external_ablation":
                        _external_ablation_task(config, task, entry, fingerprints[task["id"]], deadline, state, args.interrupt_after_items)
                    _save_state(config, state)
                except IntentionalInterruption as error:
                    entry["status"] = "interrupted"
                    entry["error"] = str(error)
                    _save_state(config, state)
                    _event(work, "task_interrupted", task_id=task["id"], reason=str(error))
                    if deadline is not None:
                        _export(config, state)
                    raise
                except Exception as error:
                    entry["status"] = "failed"
                    entry["error"] = f"{type(error).__name__}: {error}"
                    entry["traceback"] = traceback.format_exc()
                    _save_state(config, state)
                    _event(work, "task_failed", task_id=task["id"], error=entry["error"], traceback=entry["traceback"])
                    raise
            _save_state(config, state)
            print(json.dumps({"ok": True, "state": str(_state_path(config)), "tasks": {key: value.get("status") for key, value in state["tasks"].items()}}, indent=2))
            return 0
        except IntentionalInterruption as error:
            print(json.dumps({"ok": False, "interrupted": True, "reason": str(error), "state": str(_state_path(config))}, indent=2))
            return 130
        except Exception as error:
            print(json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}", "state": str(_state_path(config))}, indent=2), file=sys.stderr)
            return 1
    if args.command == "status":
        state = _load_state(config, fingerprints)
        result = {}
        for task_id, entry in state["tasks"].items():
            result[task_id] = {
                "status": entry.get("status", "pending"),
                "fingerprint_matches": entry.get("fingerprint") == fingerprints[task_id],
                "artifacts_valid": _artifacts_valid(config, entry),
                "dependencies_valid": _external_dependencies_valid(config, next((task for task in config["tasks"] if task["id"] == task_id), {}), entry, state),
                "item_count": entry.get("item_count", len(entry.get("items", {}))),
                "error": entry.get("error"),
            }
        print(json.dumps({"run_id": state["run_id"], "tasks": result}, ensure_ascii=False, indent=2))
        return 0
    if args.command == "export":
        state = _load_state(config, fingerprints)
        result = _export(config, state)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    raise RunnerError(f"unsupported command: {args.command}")


def _parser():
    parser = argparse.ArgumentParser(description="HiDeNet revision preflight, queue, run, resume, status, and export")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "plan", "run", "resume", "status", "export"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--data-root")
        command.add_argument("--work-dir")
        command.add_argument("--csv-path")
        command.add_argument("--device")
        command.add_argument("--gpu-budget-hours", type=float)
        command.add_argument("--pairing-mode", choices=sorted(PAIRING_MODES))
        command.add_argument("--training-exposure", type=float)
        command.add_argument("--training-gamma", type=float)
        command.add_argument("--inference-gamma", type=float)
        if name in {"run", "resume"}:
            command.add_argument("--deadline-seconds", type=float)
            command.add_argument("--interrupt-after-items", type=int, help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        return _command(args)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
