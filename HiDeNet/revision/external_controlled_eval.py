"""One prediction-export and metric entry point for every network in a controlled comparison.

The same rules apply whichever network class the config names: strict load of the
final-epoch checkpoint, RGB input in [0, 1], I = L**gamma * R at the input size,
8-bit PNG export, then PSNR/SSIM/LPIPS-Alex computed from the saved PNG files with
revision.metrics. Any manifest, checkpoint or size mismatch is an error.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
QUANTIZATION = "clamp to [0, 1], multiply by 255, truncate to uint8 (torchvision ToPILImage, as in PairLIE eval.py)"


class EvalError(RuntimeError):
    pass


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory(directory, label):
    directory = Path(directory)
    if not directory.is_dir():
        raise EvalError(f"{label}: directory missing: {directory}")
    return {path.name: path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES}


def check_split(split, manifest_path, low_dir, reference_dir):
    """Match manifest rows to low and reference files one to one; raise on any gap, duplicate or changed file."""
    from PIL import Image

    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise EvalError(f"{split}: manifest missing: {manifest_path}")
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"name", "low_sha256", "reference_sha256", "width", "height"}
    if not rows or not required <= set(rows[0]):
        raise EvalError(f"{split}: manifest needs columns {sorted(required)}: {manifest_path}")
    names = [row["name"] for row in rows]
    stems = [Path(name).stem.lower() for name in names]
    repeated = sorted({name for name in names if names.count(name) > 1} | {s for s in stems if stems.count(s) > 1})
    if repeated:
        raise EvalError(f"{split}: manifest lists duplicate names: {repeated[:5]}")
    items = []
    for label, directory, column in (("low", low_dir, "low_sha256"), ("reference", reference_dir, "reference_sha256")):
        present = _directory(directory, f"{split} {label}")
        missing = sorted(set(names) - set(present))
        extra = sorted(set(present) - set(names))
        if missing:
            raise EvalError(f"{split}: {len(missing)} {label} image(s) listed in the manifest are missing, first: {missing[0]}")
        if extra:
            raise EvalError(f"{split}: {len(extra)} {label} image(s) are not in the manifest, first: {extra[0]}")
        for row in rows:
            if _sha256(present[row["name"]]) != row[column]:
                raise EvalError(f"{split}: {label} image differs from the manifest SHA-256: {row['name']}")
            with Image.open(present[row["name"]]) as image:
                if image.size != (int(row["width"]), int(row["height"])):
                    raise EvalError(f"{split}: {label} image size {image.size} differs from the manifest: {row['name']}")
    low, reference = _directory(low_dir, split), _directory(reference_dir, split)
    for row in rows:
        items.append({"name": row["name"], "low": low[row["name"]], "reference": reference[row["name"]],
                      "size": (int(row["width"]), int(row["height"]))})
    return items


def split_paths(data, split):
    keys = (f"{split}_manifest", f"{split}_low", f"{split}_reference")
    missing = [key for key in keys if not data.get(key)]
    if missing:
        raise EvalError(f"{split}: config data section lacks {missing}")
    return [Path(data[key]) for key in keys]


def build_model(config, experiment, source_root):
    if config.get("model"):
        import importlib.util
        path = Path(config["model"]["file"])
        if _sha256(path) != config["model"]["sha256"]:
            raise EvalError(f"model file SHA-256 differs from the configured value: {path}")
        spec = importlib.util.spec_from_file_location("controlled_model", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        sys.path.insert(0, str(source_root))
        import ablation as module
        path = Path(module.__file__)
    return module.net(**config["experiments"][experiment]), {"file": path.name, "sha256": _sha256(path)}


def load_final_checkpoint(torch, model, checkpoint, train_state, epochs):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise EvalError(f"checkpoint is not a state dict: {checkpoint}")
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise EvalError(f"checkpoint does not match the configured network: {checkpoint}: {str(error)[:400]}") from error
    saved = torch.load(train_state, map_location="cpu", weights_only=False)
    if saved.get("epoch") != epochs:
        raise EvalError(f"training state is at epoch {saved.get('epoch')}, not the final epoch {epochs}: {train_state}")
    if set(saved["model"]) != set(state) or any(not torch.equal(saved["model"][key], state[key]) for key in state):
        raise EvalError(f"model.pth differs from the final-epoch training state: {checkpoint}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--train-state", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except EvalError as error:
        print(f"controlled_eval error: {error}", file=sys.stderr)
        return 4


def _run(args):
    import lpips
    import numpy as np
    import torch
    import yaml
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from revision import metrics

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    gamma = float(config["evaluation"]["enhancement_gamma"])
    if config["evaluation"].get("checkpoint") != "final_epoch":
        raise EvalError("evaluation.checkpoint must be final_epoch")
    if not args.checkpoint.is_file() or _sha256(args.checkpoint) != args.checkpoint_sha256:
        raise EvalError(f"checkpoint missing or changed since training: {args.checkpoint}")
    splits = {split: check_split(split, *split_paths(config["data"], split)) for split in args.splits}

    model, model_identity = build_model(config, args.experiment, args.source_root)
    load_final_checkpoint(torch, model, args.checkpoint, args.train_state, config["training"]["epochs"])
    device = torch.device(config["device"])
    model = model.to(device).eval()
    if metrics.calculate_lpips.model is None:
        metrics.calculate_lpips.model = lpips.LPIPS(net="alex", verbose=False).eval().cpu()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    summary_splits = {}
    for split, items in splits.items():
        target = args.output_dir / "predictions" / split
        target.mkdir(parents=True, exist_ok=True)
        for item in items:
            with Image.open(item["low"]) as image:
                pixels = np.asarray(image.convert("RGB"))
            tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
            with torch.no_grad():
                light, reflectance, _ = model(tensor)
                prediction = (light.pow(gamma) * reflectance).clamp(0, 1)
            if prediction.shape != tensor.shape:
                raise EvalError(f"{split}: prediction shape {tuple(prediction.shape)} differs from the input: {item['name']}")
            output = target / (Path(item["name"]).stem + ".png")
            Image.fromarray(prediction[0].mul(255).byte().permute(1, 2, 0).cpu().numpy(), "RGB").save(output)
            scores = metrics.evaluate_pair(output, item["reference"])
            if scores["resized"]:
                raise EvalError(f"{split}: prediction size {scores['prediction_size']} differs from reference "
                                f"{scores['reference_size']}: {item['name']}")
            rows.append({"split": split, "name": item["name"], "psnr": scores["psnr"], "ssim": scores["ssim"],
                         "lpips_alex": scores["lpips_alex"], "width": item["size"][0], "height": item["size"][1],
                         "prediction": f"predictions/{split}/{output.name}", "prediction_sha256": _sha256(output)})
        chosen = [row for row in rows if row["split"] == split]
        if len(chosen) != len(items) or not chosen:
            raise EvalError(f"{split}: evaluated {len(chosen)} of {len(items)} listed images")
        manifest_path = split_paths(config["data"], split)[0]
        summary_splits[split] = {
            "n": len(chosen), "manifest": manifest_path.name, "manifest_sha256": _sha256(manifest_path),
            **{key: float(np.mean([row[key] for row in chosen])) for key in ("psnr", "ssim", "lpips_alex")},
        }

    with (args.output_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "experiment": args.experiment,
        "model": {**model_identity, "class": type(model).__name__,
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "state_dict_keys": len(model.state_dict())},
        "checkpoint": {"file": args.checkpoint.name, "sha256": args.checkpoint_sha256, "load": "strict",
                       "epoch": config["training"]["epochs"], "selection": "final_epoch"},
        "config": {"file": args.config.name, "sha256": _sha256(args.config)},
        "protocol": {"enhancement_gamma": gamma, "input": "PIL RGB uint8 / 255, full image, no resize or crop",
                     "output": "L**gamma * R at the input size", "quantization": QUANTIZATION, "format": "PNG RGB 8-bit",
                     "metrics": "computed from the saved PNG and the reference file with revision.metrics.evaluate_pair",
                     "device": str(device), "validation_use": "report only"},
        "splits": summary_splits,
        "per_image_sha256": _sha256(args.output_dir / "per_image.csv"),
        "versions": {**metrics.metric_versions(), "python": sys.version.split()[0],
                     "pyyaml": yaml.__version__},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for split, values in summary_splits.items():
        print(f"{args.experiment} {split}: n={values['n']} psnr={values['psnr']:.4f} ssim={values['ssim']:.4f} "
              f"lpips={values['lpips_alex']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
