# Revision runner

`runner.py` is the single command-line entry for preflight, planning, execution, recovery, status, and export. The committed configuration is a path template; replace only private paths on the machine that owns the inputs. Keep input images, CSVs, checkpoints, and run outputs outside this repository.

## Prepare a private run

Install Python 3.10, PyTorch and torchvision built for the selected CPU/CUDA runtime, `opencv-python-headless==4.10.0.84`, Pillow, `lpips==0.1.4`, PyYAML, NumPy, and pytest. Before leasing a GPU, download the LPIPS Alex calibration file and torchvision AlexNet ImageNet weights into the configured `torch_home`, and hash-verify every private input. A GPU run also requires an explicit non-zero `gpu_budget_hours`; zero is the default and blocks CUDA and full-training tasks.

Copy `config.example.json` to a private location and set `data_root`, `csv_path`, `work_dir`, and `torch_home`. The example is intentionally marked `allow_sample_subset`; remove that flag for a full archive run so the prediction filenames must exactly equal the CSV filenames. Keep the two LOL prediction directories as separate sources. SICE references are mapped from `10_1.JPG`–`10_3.JPG` to `10.JPG` and likewise for every other scene.

```bash
python HiDeNet/revision/runner.py preflight --config /private/hidenet/run.json
python HiDeNet/revision/runner.py plan --config /private/hidenet/run.json
python HiDeNet/revision/runner.py run --config /private/hidenet/run.json --deadline-seconds 14400
# If interrupted, resume the same fingerprint and work directory:
python HiDeNet/revision/runner.py resume --config /private/hidenet/run.json --deadline-seconds 14400
python HiDeNet/revision/runner.py status --config /private/hidenet/run.json
python HiDeNet/revision/runner.py export --config /private/hidenet/run.json
```

## Detached execution

After `preflight` has created `work_dir/logs`, the same `run` entry can be detached with `nohup`; the runner remains the single execution interface. Check progress with `status` and the JSONL event log. For recovery, launch `resume` with the same config and work directory.

```bash
RUNNER=HiDeNet/revision/runner.py
CONFIG=/private/hidenet/run.json
WORK=/private/hidenet/runs/revision
nohup python "$RUNNER" run --config "$CONFIG" --deadline-seconds 14400 \
  </dev/null >"$WORK/logs/runner-stdout.log" 2>&1 &
echo $! >"$WORK/runner.pid"
python "$RUNNER" status --config "$CONFIG"
# When recovery is needed:
nohup python "$RUNNER" resume --config "$CONFIG" --deadline-seconds 14400 \
  </dev/null >>"$WORK/logs/runner-stdout.log" 2>&1 &
echo $! >"$WORK/runner.pid"
```

The runner fingerprints source code, canonical configuration, file manifests, and input weights. It only skips tasks whose artifact hashes still match. Per-image metric records and training checkpoints are written incrementally; native training checkpoints include model, optimizer, scheduler, step/epoch, and Python/NumPy/PyTorch RNG states. Before a native-training deadline it checkpoints, stops the queue, and exports a checksum-listed bundle. Run logs include device errors and task failures. The export contains run artifacts and generated checkpoints, never source images or input weights.

## External candidate source and pairing protocols

Keep `peerj_source` outside the repository and set the example task's `source_root` to that directory. For `cpu_smoke` and `reload_eval`, source files and the actual training/test/reference image manifests enter fingerprints by content hash; source files and inputs are not copied into the repository. `training_protocols` records two different data-generation paths: `main.py` samples two distinct files from the same scene directory, while `ablation.py` transforms one source image into two photometric views after a shared crop/flip. Do not describe them as one training protocol. `external_ablation` runs variants separately, verifies each expected checkpoint, and skips a completed variant only while its checkpoint hash remains valid. Reload evaluation requires verified checkpoints and writes into a fresh task-owned directory; changes to those checkpoint hashes invalidate the dependent evaluation. With `cpu_smoke`, an interrupted variant restarts from epoch 1, because the candidate's own checkpoint contains no optimizer, scheduler, epoch, or RNG state. The `resumable_train` operation instead drives the candidate's dataset, model and `paired_loss` through `external_resumable_train.py`, which saves model, optimizer, scheduler, epoch and Python/torch/loader RNG state after every epoch (`train_state.pt`) and resumes from it; a stop at an epoch boundary or at the deadline leaves that checkpoint exportable. On CPU the resumed weights were bitwise identical to the candidate's own uninterrupted `train()`; this has not been checked on CUDA. Exports whitelist expected model checkpoints or evaluation CSVs, plus task logs/summaries; arbitrary candidate output-directory files are never collected. Full candidate GPU training remains blocked while `gpu_budget_hours` is 0; with a budget, `resumable_train` requires an explicit device equal to `execution_device`.

## Recovery and shutdown

Use tmux or the detached command above, monitor `work_dir/logs/runner.jsonl`, and set the AutoDL platform's timed shutdown before launch. Keep at least the configured deadline buffer for checkpoint, export, checksum verification, and transfer. Verify the bundle SHA-256 and a readable external backup before platform shutdown; if backup verification fails, retain the instance data and use the platform console's shutdown flow before the budget deadline. Do not rely on SSH disconnect or process exit as proof that the instance is off.

For CPU tests, use `pytest HiDeNet/revision/test_runner.py`. The synthetic update is a one-step software check, not a model-quality result.
