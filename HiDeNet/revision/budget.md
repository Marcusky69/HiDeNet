# Revision experiment budget (CPU preparation only)

## Authorization

- AutoDL remains off. Authorized GPU budget is 0 hours; this update starts no GPU job or full training.
- Candidate code/configuration and the CPU starter are available, but the submission checkpoint, exact source SHA, training command/logs, and data manifest are still missing.
- The candidate full model has 1,250,615 parameters. Hook-counted 256×256 Conv2d work is 15.5855 GMAC; this is a MAC count, not a verified reproduction of a manuscript “FLOPs” convention.
- The five candidate variants measure 4.5063, 11.9805, 14.5524, 13.0136, and 15.5855 GMAC respectively at 256×256. These are external candidate-source profiles only. The lower-level training estimate counts two views explicitly and uses approximately 6 training FLOPs per forward MAC per view.
- Candidate ablation config specifies one image per batch, 400 epochs, and 128×128 patches. Actual training-image count is unknown; 324 is an unverified planning scenario. The practical wall-time budget cannot be locked until per-model warmup throughput is measured on the selected card, including data loading, validation, startup, export, and restart costs. The prior 10–20% theoretical FP32 throughput scenario is withdrawn as an expected runtime estimate.

## Zero-new-training route (preferred now)

**New complete training runs: 0.** The five-variant CPU smoke performed one optimizer update per variant on synthetic data; those updates are software checks, not complete training runs. Continue only CPU archive/checkpoint verification, source/config provenance, documentation edits, and the R2-4 qualitative-only/claim-withdrawal route.

This route can:

1. Keep the two LOL PairLIE histories separate, report verified sample mapping/replay and clearly label CSV-only means versus pending full image recomputation.
2. Describe candidate model/config architecture as candidate evidence, not as the submitted model, and report the distinct `main.py` same-scene two-file and `ablation.py` same-image photometric-view protocols.
3. Address R2-4 without new detector training: remove unsupported mAP figures and quantitative/generalized detector claims. Use a small enhancement-only qualitative panel only if its input/output source is traceable; otherwise remove the detector claim without a panel.
4. Distinguish `main.py` same-scene distinct-file pairs from `ablation.py` same-image photometric views. State only that the candidate photometric transform adds no independent sensor noise; historical capture-noise relationships remain unknown without capture metadata.
5. Make language/equation/notation updates once the actual manuscript body is available.

This route does **not** verify a same-protocol HiDeNet–PairLIE advantage, the historic ablation scores or causal ablation conclusions, full image-derived archive means, real sensor-noise removal, submission weights/command/log/data provenance, or device-specific GPU latency. If authors accept separate protocol disclosure and claim narrowing, no GPU window is needed.

## Minimum supplementary training (two complete runs)

Only if a controlled comparison is required and data/configuration are recovered: train one PairLIE baseline and one candidate HiDeNet full model with the same-scene two-file (`main.py`) protocol, same data manifest, split, seed, update schedule, preprocessing, and evaluation. This is a new revision comparison, not proof of the submission run. The current external adapter supports CPU list/smoke/reload-evaluation only; before GPU use it needs within-variant resumable model/optimizer/scheduler/RNG checkpointing and deadline-safe export. Do not bypass that requirement with a long uncheckpointed external process.

At the unverified 324-image / 400-epoch / 128-pixel scenario, the two-run PairLIE-plus-candidate comparison is approximately **14.748 PFLOPs** of training work (PairLIE source profile plus candidate profile; two views counted explicitly). This is a theoretical operation estimate, not elapsed time or a booking budget. Practical card-hours remain unestimated until a warmup run is authorized and measured for each model on the chosen instance.

## Optional cross-dataset re-evaluation scenario

If historic artifacts are unavailable and selected Table 3 / cross-dataset claims are retained, one optional upper-bound scenario is five candidate variants on SICE, five on LOL, plus the two controlled comparison runs. This is **up to 12 runs**, not complete coverage of every reviewer concern: it does not establish real sensor-noise removal, baseline fairness unless protocols match, detector generalization, or submission provenance. Reuse a full-model run only when data, protocol, split, objective, schedule, and evaluation are identical. The current `main.py` and `ablation.py` protocols differ, so no reuse between them is assumed.

For one five-variant set at the same 324-image/400-epoch/128-pixel scenario, summed Conv2d MACs imply approximately 23.187 PFLOPs. For both data sets plus the two-run controlled pair, the estimate is 61.123 PFLOPs.

The five-variant set is approximately **23.187 PFLOPs** under that same unverified scenario; the optional two-dataset scenario plus pair is approximately **61.123 PFLOPs** before any reuse. These counts are theoretical. No expected wall-time or practical card-hour range is claimed; measure per-model warmup throughput first.

Recoverable historic checkpoints/predictions can reduce these counts only after their hashes, splits, and provenance are verified. The SICE train list and LOL training manifest are not present, so 324 is strictly a planning case. The CPU smoke does not reduce historic training counts because it used synthetic data and one update per variant.

## Other tasks without full training

- **Full archive metric recomputation:** CPU-only. It needs only the three prediction directories and two reference directories listed in `missing_materials.md`; raw input and training directories are not needed for metrics-only reruns. Estimated GPU time: zero.
- **R2-4 qualitative-only revision:** no detector training and no GPU. A retained figure requires traceable input/output images; no detector overlay or score is supportable without detector identity, weights, preprocessing, sample list, and labels.
- **Table 2 runtime measurement:** candidate CPU complexity is already measurable, but GPU latency needs a selected device, warmup/repetition/synchronization protocol, and model provenance. Reserve 0.5–1.0 card-hour for a short profiling window after GPU approval.
- **Real-noise validation:** not estimated. No independent noise dataset or approved protocol is available. Prefer removing/qualifying the claim; any new training count and hours require the data and protocol first.

## Environment, data transfer, and shutdown plan

1. Use Python 3.10 and a PyTorch/torchvision CUDA wheel compatible with the selected instance driver; candidate execution also needs PyYAML. Current verified environment is CPU-only torch 2.5.1 / torchvision 0.20.1, OpenCV 4.10.0, LPIPS 0.1.4. It is not a GPU environment.
2. Pre-download LPIPS-Alex calibration and torchvision AlexNet weights into the private torch cache; hash-check inputs and record package versions before leasing. Do not depend on instance-time downloads.
3. Upload only after an approved budget to the user-designated private storage path; preserve archive layout and validate SHA manifests. Keep source, images, weights, checkpoints, and outputs outside Git. Metrics-only re-evaluation uses prediction/reference paths only.
4. Before any GPU action, the user will provide budget cap, instance price, private backup destination, and shutdown method. Also confirm actual training-image count, exact card, and maximum wall-clock window.
5. Once authorized, set platform timed shutdown, use `tmux` or detached runner execution, and leave the runner's deadline buffer for checkpoint/export/hash verification. Verify a readable private backup before using the agreed shutdown method and confirm the instance is stopped. The candidate external training path must not be used for full GPU work until it can checkpoint/resume safely.

**Decision:** keep AutoDL off. No user budget details are needed unless the decision changes from CPU preparation to a GPU run.
