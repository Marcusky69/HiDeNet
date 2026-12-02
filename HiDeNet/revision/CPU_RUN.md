# CPU 验收记录（PairLIE CPU Starter 与候选消融源码）

所有私有图片、CSV、权重、缓存、临时配置和结果包都保存在仓库外。本文只列文件名、哈希、聚合结果和样本级指标差值，不包含图像或权重。完整日志与导出包留在本地私有运行目录。

## 输入与环境

- CPU starter ZIP SHA-256：`03c755fd24bc92f1c51b164558e2ba2a0da7266880e7d494336aded2f31d1b58`；包内 `SHA256SUMS` 有 32 个条目，前序完整校验通过。说明书中的完整 `PairLIE.zip` SHA `f074e4ba…bd941` 指另一个未收到的大包。
- CSV SHA-256：`496b7e5b805e7e5b7a34f982d88ecc05d7413dc3604c00e60bbbbbbfd170a961`，共 180 行。
- 两份权重 SHA：`PairLIE.pth` `e223ec9e66504550e69f65b631ce520be9b5c4e8e0aba882768d06af355b0631`；`epoch_400.pth` `9cdfdf0e3958b8bf1f98bf94bd9df9213f7f1620278c996dc533e4e926a37526`。
- 运行预检清单 20 个文件，清单 SHA-256 `88a7fbf926c7068147c89bd888c10f4d27d7d034519872238702d660d552c976`。CSV 和 starter 都在仓库外。
- Python 3.10.12；torch 2.5.1+cpu；torchvision 0.20.1+cpu；OpenCV 4.10.0；LPIPS 0.1.4；8 个 torch 线程；`cuda_available=false`。没有启动 AutoDL 或 GPU 任务。

## 实际命令和输出摘要

以下变量指向本轮已运行的私有配置和环境；该配置文件没有提交到 Git。

```bash
PY=/home/ubuntu/private_inputs/cpu-venv/bin/python
RUNNER=/home/ubuntu/repos/HiDeNet/HiDeNet/revision/runner.py
CONFIG=/home/ubuntu/private_inputs/PairLIE_CPU_Starter/revision_cpu_config_submission.json

$PY -m pytest /home/ubuntu/repos/HiDeNet/HiDeNet/revision/test_runner.py -q
$PY "$RUNNER" preflight --config "$CONFIG"
$PY "$RUNNER" plan --config "$CONFIG"
$PY "$RUNNER" run --config "$CONFIG" --deadline-seconds 3600 --interrupt-after-items 2
$PY "$RUNNER" resume --config "$CONFIG"
$PY "$RUNNER" status --config "$CONFIG"
$PY "$RUNNER" export --config "$CONFIG"
```

`--interrupt-after-items` 是供确定性恢复验收使用的隐藏测试开关；真实预算截止由 `--deadline-seconds` 与 `deadline_buffer_seconds` 控制。实际输出：

```text
..........                                                               [100%]
11 passed, 1 warning in 2.06s
PREFLIGHT True manifest_entries 20 manifest_sha256 88a7fbf926c7068147c89bd888c10f4d27d7d034519872238702d660d552c976 cuda_available False
PLAN True [('pairlie-archive-metrics', 'ready'), ('pairlie-weight-pixel-replay', 'ready'), ('cpu-update-smoke', 'ready')]
CONTROLLED_RUN_EXIT=130 (expected 130)
{
  "ok": false,
  "interrupted": true,
  "reason": "controlled interruption after 2 archive/replay items",
  "state": "/home/ubuntu/private_inputs/PairLIE_CPU_Starter/revision_cpu_run_submission/state.json"
}
RESUME True {'cpu-update-smoke': 'complete', 'pairlie-archive-metrics': 'complete', 'pairlie-weight-pixel-replay': 'complete'}
STATUS [('cpu-update-smoke', 'complete', True, True, 0), ('pairlie-archive-metrics', 'complete', True, True, 10), ('pairlie-weight-pixel-replay', 'complete', True, True, 4)]
EXPORT /home/ubuntu/private_inputs/PairLIE_CPU_Starter/revision_cpu_run_submission/export/pairlie-cpu-starter-submission.zip sha256 6ac2faf4bf8341c1eb154fef22e9d53a4b75d8cb15d0217005aec086d662ae9a file_count 23 private_inputs_included False
BACKGROUND_PID=19793 EXIT=0
LEGACY_HELP main.py: passed; eval.py: passed
```

后台命令也实测：`nohup "$PY" "$RUNNER" run --config "$CONFIG" --deadline-seconds 3600 </dev/null > <private-log> 2>&1 &`，进程退出码 0，三个已验证任务跳过/保持 complete。再执行 `status` 与 `export` 后最终包 SHA-256 为 `6ac2faf4bf8341c1eb154fef22e9d53a4b75d8cb15d0217005aec086d662ae9a`，23 个状态/结果文件；`sha256sum` 与 CLI 返回值一致，`unzip -t` 输出 `No errors detected in compressed data`。结果包只写在私有目录，最终打包摘要明确 `private_inputs_included=false`。

独立截止恢复测试将 deadline 设为已过期，确认 runner 在首个更新前保存完整 checkpoint、把 checkpoint 哈希列入状态，并将 checkpoint 放进自动导出的 ZIP；测试在 `10 passed` 中通过。该测试不启动长训练。

## 归档图像和权重核对

- 归档图像评估 10 张：LOL 归档 A（`results/LOL/I`）2 张；LOL 归档 B（`PairLIE-our-results/LOL-test/I`）2 张；SICE 6 张曝光图映射到两个场景参考 `10.JPG`/`11.JPG`。文件名和 CSV 行一一对应，SICE `10_1..10_3 → 10.JPG`、`11_1..11_3 → 11.JPG`。
- 每行指标差值（runner 重算减 CSV）见 [`evidence_ledger.md`](evidence_ledger.md)。LOL 四张的 PSNR/SSIM/LPIPS 与 CSV 在记录精度内一致。SICE 六张 LPIPS 差在 `3e-8` 内，但 PSNR/SSIM 的可复现差值分别为 `+0.005877…+0.011902 dB` / `+0.001169…+0.002149`；当前没有旧 CSV 评估脚本/环境可解释来源，已保留差值而不掩盖。
- `epoch_400.pth` strict-load 30 keys/341,767 params，γ=0.20 对 `results/LOL/I` 两张复放，max RGB 像素差 1；`PairLIE.pth` 同样 strict-load，γ=0.14 对第二套 LOL 两张复放，max 差 1。两套目录没有混用。轻量包未要求/未据此声称 SICE 权重重放。
- 三组 CSV-only 均值（不是全量图片复算）：`results/LOL/I` 15 行 `18.3318565369 / 0.7455699050 / 0.2537070751`；第二套 LOL 15 行 `19.5137275696 / 0.7358414901 / 0.2477346202`；SICE 150 行/50 场景 `21.3125355275 / 0.8399865529 / 0.2155072019`。**全量预测图均值仍待验证。**

## CPU 模型更新与静态复杂度

合成 32×32 patch 做 1 次 HiDeNet forward/backward/optimizer 更新，CPU step `0.31191167600013614 s`，checkpoint SHA `2b4820070e61410294ecdcc929deac082e7e6f8a64c8ec12ef4af479ae088ad9`。这只是软件 smoke，不是质量指标。

- 当前源码：3,258,183 参数、70 Conv2d、270 个 module（含容器）、ReLU 57 / Identity 3；Meta 张量 256×256 卷积 MAC 计数为 `86,706,749,440`（86.70674944 GMAC）。PairLIE 当前代码为 341,767 参数、15 Conv2d、22.347251712 GMAC。均不代表投稿版 HiDeNet 权重。
- smoke 配置：CPU；`photometric_two_views`；training exposure/gamma `1.0/1.0`；inference gamma `0.2`；seed `123456789`；loss weights reconstruction/reflectance/smoothness `1.0/0.2/0.1`。日志记录初始 illumination 均值 `0.50795555`、两视图 reconstruction、cross-view reflectance consistency、两视图 smoothness；现有 inference 在 gamma power 前 clamp illumination 到 `1e-4`；runner 新增除法保护为 0，loss 无显式除法。旧 `utils.R_loss` 的 `X1 / L1.detach()` 无 epsilon，但 runner 不调用它。

## 非阻塞依赖警告

已确认 CPU venv 的解释器、torch/torchvision/LPIPS 路径与版本正确；repo 没有环境 blueprint。运行时有上游依赖提示：torchvision 的 `pretrained` 参数已弃用；LPIPS 0.1.4 加载其本地校准权重时提示 `torch.load(weights_only=False)` 的 FutureWarning。未改第三方包。pytest 的 1 条 warning 是对完全相同图像计算 PSNR 时除以零，返回预期 `+∞`；测试通过。

## 候选 `peerj_source` 五组 CPU 核对

候选源码、配置、合成样本、权重、日志和导出包均在仓库外的私有目录。实际运行的列表命令及输出：

```text
python ablation.py --config configs/ablation.yml --list
exp1_baseline: {'use_n_net': False, 'use_multiscale': False, 'use_hierarchical_fusion': False}, 487,900 parameters
exp2_n_net: {'use_n_net': True, 'use_multiscale': False, 'use_hierarchical_fusion': False}, 602,207 parameters
exp3_multiscale: {'use_n_net': True, 'use_multiscale': True, 'use_hierarchical_fusion': False}, 1,238,199 parameters
exp4_hierarchical: {'use_n_net': True, 'use_multiscale': False, 'use_hierarchical_fusion': True}, 614,623 parameters
exp5_full: {'use_n_net': True, 'use_multiscale': True, 'use_hierarchical_fusion': True}, 1,250,615 parameters
```

用 revision runner 对外部 `source_root` 执行候选 `list`、CPU smoke train、`reload_eval` 后的摘要：

```text
PREFLIGHT True manifest_entries 14 manifest_sha256 5380b80b0733880c03df728f07465e6cc585a43a682288a672e0796dc6bfbfd5 errors []
PLAN True [('peerj-ablation-list', 'ready'), ('peerj-ablation-cpu-smoke-train', 'ready'), ('peerj-ablation-cpu-smoke-reload-eval', 'ready')]
RUN True {'peerj-ablation-cpu-smoke-reload-eval': 'complete', 'peerj-ablation-cpu-smoke-train': 'complete', 'peerj-ablation-list': 'complete'} None
STATUS [('peerj-ablation-cpu-smoke-reload-eval', 'complete', True, True), ('peerj-ablation-cpu-smoke-train', 'complete', True, True), ('peerj-ablation-list', 'complete', True, True)]
EXPORT .../candidate-ablation-cpu-smoke.zip sha256 88ad2f258b4ba970c205ab8574523576479cc6e1f1928402db2b036f3006a4be file_count 16
unzip -t: No errors detected in compressed data.
```

每个变体在 1 张合成训练图、32×32 patch、1 epoch / 1 次 optimizer update 下均保存 checkpoint；独立 `reload_eval` 阶段用默认 `strict=True` 载入五份权重，并在 1 张合成评估图上运行。该评估只验证流程，不是 LOL/SICE 结果或历史表 3 证据。实际 CPU 训练 loss、合成图指标和五份 checkpoint SHA 保存在私有运行记录中，不写入公开清单。公开代码只记录候选源码与 876ddb9 基线的结构/复杂度差异。

源码比较也确认：candidate 与公开基线的 `data.py`、`utils.py` 字节一致；候选 `main.py` 只改了默认训练数据路径；`dataset.py` 保留同场景双文件 Dataset 并新增光度双视图 Dataset。原 `main.py` 训练损失用两输出做 reflectance consistency，但 proxy/Retinex 项只覆盖第一视图；候选 `ablation.py` 对两视图都计算 proxy/Retinex 项，并跨视图计算 reflectance consistency。两套入口与损失覆盖不能互相替代。候选 `utils.R_loss` 的 `X1 / L1.detach()` 没有显式 epsilon；未改私有源码，CPU smoke 未触发失败。

最近一次代码检查：

```text
......................                                                   [100%]
22 passed, 1 warning in 6.90s
```

唯一 warning 仍是相同图像计算 PSNR 时的预期除零（结果 `+∞`）。候选 LPIPS eval 还产生 torchvision `pretrained` 弃用与 LPIPS `torch.load(weights_only=False)` 上游警告；均未影响退出码或 smoke 结果。CPU venv 已确认加载正确，CUDA 不可用，AutoDL 保持关机。

## External candidate interruption boundary

The candidate runner invokes each variant separately and records its `model.pth` only after validating the non-empty state dict and SHA-256. On `resume`, a completed variant is skipped only while that checkpoint hash still matches; changed or missing checkpoints are retrained. If a timeout interrupts a variant, earlier validated variants remain reusable, but the interrupted variant restarts at epoch 1. The candidate does not save optimizer, scheduler, epoch cursor, or RNG state; so `cpu_smoke` supports no within-variant resume. Full GPU candidate execution remains disabled while the GPU budget is 0. The reload/evaluation task verifies training checkpoint hashes before launching and writes its report to a fresh separate directory.

## Within-variant resume for the candidate two-view protocol (CPU)

`resumable_train` was checked against the private candidate `ablation.py` on four synthetic 48×48 images (4 epochs, 32×32 patches, LR step 2, variants `exp1_baseline` and `exp5_full`). These runs validate the mechanism only; the losses are not paper results.

| Step | Command | Result |
|---|---|---|
| Reference | candidate `run(config, experiments, "train")`, uninterrupted | two `model.pth` |
| 1 | `runner run --interrupt-after-items 1` | exit 130, `exp1_baseline` stopped after epoch 1 |
| 2 | `runner export` | 5 files including the partial `train_state.pt` |
| 3 | `runner resume --interrupt-after-items 2` | exit 130, `exp1_baseline` at epoch 3 |
| 4 | `runner resume --interrupt-after-items 3` | `exp1_baseline` complete; `exp5_full` stopped after epoch 3 |
| 5 | `runner resume` | `exp5_full` resumed after epoch 3, both tasks complete |
| 6 | `runner run` | both tasks skipped as verified |
| 7 | `runner export` | 14 files, `private_inputs_included: false` |

All tensors of both resumed `model.pth` files (36 and 130 keys) are bitwise equal to the uninterrupted reference. Not covered: CUDA determinism, `workers > 0`, and a stop inside an epoch (a hard kill loses at most the epoch in progress). The deadline path uses the same epoch-boundary stop but was not separately exercised against the candidate.

## Archive metrics from images: two JPEG decoding protocols

`evaluate_archives` now writes `per_image.csv` and per-archive image-derived means, and can score a second protocol in which JPEG inputs are decoded by an external `djpeg` (`alternate_jpeg_decoder`). On the full archives (15 + 15 + 150 predictions) the Pillow 12.3.0 / libjpeg-turbo decode differs from the archived CSV on SICE by +0.0206 dB PSNR and +0.0031 SSIM on average, while IJG libjpeg 9e `djpeg` matches the CSV PSNR/SSIM per image (|ΔPSNR| < 4e-6 dB). LPIPS behaves the opposite way (matches under Pillow, +0.0032 under IJG 9e), so both protocols are reported and neither is merged into the other. LOL inputs are PNG and agree under both.

## Controlled LOL comparison: unified export and evaluation (CPU)

`controlled_eval` (`external_controlled_eval.py`) exports predictions and scores them for any network class the
external config names; rules, commands and the AutoDL layout are in `lol_controlled/README.md`. The CPU walk-through
used seven LOL training-pool images (2 train, 2 "val", 3 "test", none from the held-out validation or test split),
150 epochs (300 updates) per model, through `runner preflight / plan / run / export`: save weights, strict load,
export PNG predictions, compute metrics, package. A first 2-epoch attempt left both networks at their initial
near-constant output, so every prediction was the same image and could not show that inputs and predictions were
matched; 150 epochs gives a different prediction per image. The numbers only show that the pipeline runs.
