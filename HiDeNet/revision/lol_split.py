"""Build train/validation/test manifests for the original LOL release (our485 / eval15).

Training and validation both come from our485; the validation scenes are held out
before any training. Scene groups are found from 60x40 grayscale thumbnails of the
normal-light references, because our485 has no scene labels and several low-light
captures share one reference. References are read here and by evaluation only; the
materialized training directory contains low-light files and nothing else.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = {"our485": 485, "eval15": 15}
FIELDS = ["split", "name", "low_sha256", "reference_sha256", "width", "height", "scene_id", "shares_scene_with_test"]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _natural(name):
    stem = Path(name).stem
    return (0, int(stem), name) if stem.isdigit() else (1, 0, name)


def _thumbnail(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").resize((60, 40), Image.BILINEAR), dtype=np.float64)
    return ((gray - gray.mean()) / (gray.std() + 1e-6)).ravel()


def scan(root):
    root = Path(root)
    rows, thumbnails = [], []
    for split, expected in SPLITS.items():
        low = {p.name for p in (root / split / "low").iterdir() if p.suffix.lower() == ".png"}
        high = {p.name for p in (root / split / "high").iterdir() if p.suffix.lower() == ".png"}
        if low != high:
            raise SystemExit(f"{split}: low and high file names differ: {sorted(low ^ high)[:5]}")
        if len(low) != expected:
            raise SystemExit(f"{split}: expected {expected} pairs, found {len(low)}")
        for name in sorted(low, key=_natural):
            low_path, high_path = root / split / "low" / name, root / split / "high" / name
            with Image.open(low_path) as a, Image.open(high_path) as b:
                if a.size != b.size:
                    raise SystemExit(f"{split}/{name}: low and reference sizes differ")
                width, height = a.size
            rows.append({"split": split, "name": name, "low_sha256": _sha256(low_path),
                         "reference_sha256": _sha256(high_path), "width": width, "height": height})
            thumbnails.append(_thumbnail(high_path))
    stack = np.stack(thumbnails)
    return rows, stack @ stack.T / stack.shape[1]


def group_scenes(similarity, threshold):
    parent = list(range(len(similarity)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(*np.where(np.triu(similarity, 1) >= threshold)):
        parent[find(int(a))] = find(int(b))
    return [find(i) for i in range(len(similarity))]


def build(root, seed, val_fraction, scene_threshold, isolation_threshold, train_policy="official"):
    rows, similarity = scan(root)
    roots = group_scenes(similarity, scene_threshold)
    members = {}
    for index, scene in enumerate(roots):
        members.setdefault(scene, []).append(index)
    labels = {scene: f"scene_{rank:03d}" for rank, scene in enumerate(sorted(members, key=lambda s: min(members[s])))}
    test_scenes = {roots[i] for i, row in enumerate(rows) if row["split"] == "eval15"}
    for index, row in enumerate(rows):
        row["scene_id"] = labels[roots[index]]
        row["shares_scene_with_test"] = int(row["split"] == "our485" and roots[index] in test_scenes)

    train_scenes = sorted({roots[i] for i, row in enumerate(rows) if row["split"] == "our485"}, key=lambda s: labels[s])
    target = round(val_fraction * len(train_scenes))

    def isolated(scene):
        inside = members[scene]
        outside = [i for i in range(len(rows)) if roots[i] != scene]
        return float(similarity[np.ix_(inside, outside)].max()) < isolation_threshold

    order = sorted((s for s in train_scenes if s not in test_scenes),
                   key=lambda s: hashlib.sha256(f"{seed}:{rows[min(members[s])]['name']}".encode()).hexdigest())
    val_scenes = []
    for scene in order:
        if len(val_scenes) == target:
            break
        if isolated(scene):
            val_scenes.append(scene)
    if len(val_scenes) < target:
        raise SystemExit(f"only {len(val_scenes)} isolated validation scenes available, need {target}")
    val_scenes = set(val_scenes)

    parts = {"train": [], "val": [], "test": [], "excluded": []}
    index_of = {"train": [], "val": [], "test": [], "excluded": []}
    test_names = {}
    for index, row in enumerate(rows):
        if row["split"] == "eval15":
            test_names.setdefault(row["scene_id"], []).append(row["name"])
    for index, row in enumerate(rows):
        part = "test" if row["split"] == "eval15" else "val" if roots[index] in val_scenes else "train"
        if part == "train" and row["shares_scene_with_test"] and train_policy == "exclude_test_scenes":
            part = "excluded"
            row["test_images_in_scene"] = " ".join(test_names[row["scene_id"]])
        parts[part].append(row)
        index_of[part].append(index)

    def cross(a, b, key):
        return len({r[key] for r in parts[a]} & {r[key] for r in parts[b]})

    def nearest(a, b):
        return round(float(similarity[np.ix_(index_of[a], index_of[b])].max()), 4)

    checks = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        checks[f"{a}_vs_{b}"] = {
            "identical_low_files": cross(a, b, "low_sha256"),
            "identical_reference_files": cross(a, b, "reference_sha256"),
            "shared_scene_groups": cross(a, b, "scene_id"),
            "max_reference_thumbnail_correlation": nearest(a, b),
        }
    checks["train_vs_val"]["shared_file_names"] = cross("train", "val", "name")
    flagged = [r for r in parts["train"] + parts["excluded"] if r["shares_scene_with_test"]]
    excluded = parts.pop("excluded")
    summary = {
        "source": {"splits": SPLITS, "root_layout": "our485/{low,high}, eval15/{low,high}"},
        "parameters": {"train_policy": train_policy, "seed": seed, "val_fraction_of_scenes": val_fraction, "scene_threshold": scene_threshold,
                       "isolation_threshold": isolation_threshold},
        "counts": {part: {"images": len(items), "scene_groups": len({r["scene_id"] for r in items})}
                   for part, items in parts.items() if part != "excluded"},
        "unique_files": {"low": len({r["low_sha256"] for r in rows}), "reference": len({r["reference_sha256"] for r in rows})},
        "overlap_checks": checks,
        "official_split_scene_leak": {
            "test_scene_groups_also_in_our485": len({r["scene_id"] for r in flagged}),
            "test_scene_groups": len({r["scene_id"] for r in parts["test"]}),
            "our485_images_in_those_scenes": len(flagged) + sum(
                1 for r in parts["val"] if r["shares_scene_with_test"]),
            "our485_images_flagged": [r["name"] for r in flagged],
            "excluded_from_training": len(excluded),
        },
    }
    parts["excluded"] = excluded
    return parts, summary


def write(parts, summary, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for part, items in parts.items():
        if part == "excluded" and not items:
            continue
        fields = FIELDS + ["test_images_in_scene"] if part == "excluded" else FIELDS
        with (output / f"{part}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
        summary.setdefault("manifest_sha256", {})[f"{part}.csv"] = _sha256(output / f"{part}.csv")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def materialize(root, parts, target):
    """Copy files into the directory layout the training and evaluation configs point at."""
    root, target = Path(root), Path(target)
    if target.exists():
        shutil.rmtree(target)
    layout = {"train": [("low", "train_low")], "val": [("low", "val_low"), ("high", "val_reference")],
              "test": [("low", "test_low"), ("high", "test_reference")]}
    for part, sources in layout.items():
        for source_kind, directory in sources:
            (target / directory).mkdir(parents=True)
            for row in parts[part]:
                shutil.copyfile(root / row["split"] / source_kind / row["name"], target / directory / row["name"])
    return {directory.name: len(os.listdir(directory)) for directory in sorted(target.iterdir())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lol-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=123456789)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--scene-threshold", type=float, default=0.85)
    parser.add_argument("--isolation-threshold", type=float, default=0.75)
    parser.add_argument("--materialize", type=Path)
    parser.add_argument("--train-policy", choices=("official", "exclude_test_scenes"), default="official")
    args = parser.parse_args(argv)
    parts, summary = build(args.lol_root, args.seed, args.val_fraction, args.scene_threshold, args.isolation_threshold,
                           args.train_policy)
    if args.materialize:
        summary["materialized"] = materialize(args.lol_root, parts, args.materialize)
    write(parts, summary, args.output_dir)
    print(json.dumps({k: summary[k] for k in ("counts", "overlap_checks", "official_split_scene_leak")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
