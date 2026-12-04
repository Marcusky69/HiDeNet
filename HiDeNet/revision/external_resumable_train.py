"""Epoch-resumable driver for an external ablation.py (same-image photometric two-view protocol).

Mirrors the seeding, loader, optimizer and scheduler construction of the external
train() so an uninterrupted run reproduces its model.pth, and adds a full training
checkpoint (model, optimizer, scheduler, epoch, Python/torch/loader RNG) per epoch.
Exit code 75 means "stopped on purpose at an epoch boundary; resume to continue".
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

RESUMABLE_STOP = 75


def _atomic_save(torch, value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--deadline-seconds", type=float)
    parser.add_argument("--stop-after-epochs", type=int)
    args = parser.parse_args(argv)
    started = time.monotonic()
    sys.path.insert(0, str(args.source_root))

    import torch
    import yaml
    from torch.utils.data import DataLoader
    import ablation

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = config["training"]
    seed = config["seed"]
    device = torch.device(config["device"])
    dataset = ablation.PhotometricPairDataset(
        ablation.training_images(config["data"]), settings["patch_size"],
        settings["exposure_range"], settings["gamma_range"],
    )
    torch.manual_seed(seed)
    if config.get("model"):
        # Another network class under the same data, loss and schedule (e.g. the original PairLIE net).
        import importlib.util
        spec = importlib.util.spec_from_file_location("controlled_model", config["model"]["file"])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.net(**config["experiments"][args.experiment]).to(device)
    else:
        model = ablation.net(**config["experiments"][args.experiment]).to(device)
    random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=settings["batch_size"], shuffle=True,
                        num_workers=settings["workers"], generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=settings["lr_step_epochs"], gamma=settings["lr_multiplier"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.output_dir / "train_state.pt"
    identity = {"identity": args.identity, "experiment": args.experiment, "epochs": settings["epochs"]}
    if config.get("model"):
        identity["model_sha256"] = config["model"]["sha256"]
    epoch = 0
    history = []
    epoch_seconds = []
    if state_path.is_file():
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            print(f"refusing to resume: checkpoint identity differs: {state_path}", file=sys.stderr)
            return 3
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"])
        generator.set_state(saved["loader_rng"])
        if device.type == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        epoch = saved["epoch"]
        history = saved["history"]
        epoch_seconds = saved.get("epoch_seconds", [])
        print(f"resumed {args.experiment} after epoch {epoch}", flush=True)

    model.train()
    done_here = 0
    longest = 0.0
    while epoch < settings["epochs"]:
        if args.stop_after_epochs is not None and done_here >= args.stop_after_epochs:
            print(f"controlled stop after epoch {epoch}", flush=True)
            return RESUMABLE_STOP
        if args.deadline_seconds is not None and time.monotonic() - started + 1.5 * longest >= args.deadline_seconds:
            print(f"deadline stop after epoch {epoch}", flush=True)
            return RESUMABLE_STOP
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_started = time.monotonic()
        total = 0.0
        for first, second in loader:
            optimizer.zero_grad()
            loss = ablation.paired_loss(model, first.to(device), second.to(device), settings["loss_weights"])
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * first.size(0)
        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - epoch_started
        epoch += 1
        done_here += 1
        history.append(total / len(dataset))
        epoch_seconds.append(elapsed)
        _atomic_save(torch, {
            "identity": identity, "epoch": epoch, "history": history, "epoch_seconds": epoch_seconds,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(), "loader_rng": generator.get_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }, state_path)
        longest = max(longest, elapsed)
        print(f"  epoch {epoch}/{settings['epochs']}, loss {history[-1]:.6f}, seconds {elapsed:.3f}", flush=True)

    _atomic_save(torch, model.state_dict(), args.output_dir / "model.pth")
    (args.output_dir / "history.json").write_text(
        json.dumps({
            "experiment": args.experiment, "epochs": epoch, "epoch_mean_loss": history,
            "epoch_seconds": epoch_seconds,
            "timing_method": "wall clock around the training loader and scheduler with CUDA synchronization; excludes checkpoint serialization",
        }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
