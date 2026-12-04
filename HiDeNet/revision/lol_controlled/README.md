# LOL 受控对照：数据与配置预检

本目录只含预检产物和配置模板，没有训练结果。GPU 预算为 0，两项训练都没有启动，正式验证集和测试集没有被任何模型预测过。

## 数据来源与划分

- 来源：LOL 原版发布页 <https://daooshee.github.io/BMVC2018website/> 的 Google Drive 链接，`LOLdataset.zip`，
  SHA-256 `47d85314b7927470cd48c97e5c1d6c896a56d6217c8e508d0736aff2d91aadcc`。
- 官方划分：`our485`（485 对）为训练，`eval15`（15 对）为测试；每对 600×400 PNG，低照度与参考同名。
- `eval15/high` 的 15 张与归档 `PairLIE-testing-dataset/LOL-test/reference` 逐字节相同。
- 生成命令：

  ```bash
  python -m revision.lol_split --lol-root <LOL> --output-dir <manifests> --materialize <data> \
      --train-policy exclude_test_scenes
  ```

| 划分 | 图像 | 场景组 | 清单 |
|---|---:|---:|---|
| 训练（仅低照度，已排除测试场景） | 420 | 196 | `manifests/train.csv` |
| 验证（从 our485 按场景留出） | 41 | 23 | `manifests/val.csv` |
| 测试（eval15，未改动） | 15 | 14 | `manifests/test.csv` |
| 从 our485 剔除（与测试同场景） | 24 | 13 | `manifests/excluded.csv` |

这是**基于官方划分排除重叠场景后的修订版划分**，不是 LOL 官方训练集（485 张）；420 + 41 + 24 = 485。

场景组由正常光参考的 60×40 灰度缩略图相关系数（≥0.85 连通）得到，因为 our485 没有场景标签，且 485 张参考只有
399 个不同文件。参考图只用于这一步分组和之后的评估；训练目录 `train_low` 里只有低照度图。验证场景按
`sha256(seed:最小文件名)` 排序后取前 10% 的场景组，并要求与组外任何图像的相关系数低于 0.75。

## 重叠检查（`manifests/summary.json`）

| 对比 | 相同低照度文件 | 相同参考文件 | 共享场景组 | 参考缩略图最大相关 |
|---|---:|---:|---:|---:|
| 训练 vs 验证 | 0 | 0 | 0 | 0.7421 |
| 训练 vs 测试 | 0 | 0 | 0 | 0.7618 |
| 验证 vs 测试 | 0 | 0 | 0 | 0.6458 |

**官方划分本身存在场景复用**：14 个测试场景组里有 13 个在 our485 中有同一场景的其他曝光，共 24 张
（参考缩略图相关系数 0.968–1.000）；`179.png` 所在的测试场景在 our485 中没有对应图像。这 24 张连同各自对应的
测试图列在 `manifests/excluded.csv`（`test_images_in_scene` 列），不进入训练和验证。验证集从剩余图像按场景
留出，因此训练和选参都不接触测试场景。

分组阈值的局限：同一桌面重新摆放物体的拍摄（相关系数 0.75–0.85）不保证被并入同一组；验证集用 0.75 的隔离
阈值排除了这种情况，训练与测试之间只按 0.85 的场景组排除，
排除后训练图与测试图的最大相关系数为 0.7618（`195.png` 对 `1.png`，目视为不同场景）。

## 两项任务

| | `lol-pairlie-original` | `lol-hidenet-full` |
|---|---|---|
| 网络 | PairLIE 原版 `net/net.py`，zhenqifu/PairLIE@`3fd5c1586aa5f8f0736382de36d5bf46a4e208c2`，SHA-256 `1b2942aa…3008`，341,767 参数 | 候选 `ablation.py` 的 `exp5_full`，1,250,615 参数 |
| 配置 | `pairlie_original.yml` | `hidenet_full.yml` |

两份配置的 `data`、`seed`、`training`、`evaluation`、`device` 必须完全一致，`runner.json.template` 的
`controlled_comparisons` 会在预检时强制检查；训练目录必须与 `train.csv` 的文件名和 SHA-256 完全一致。

- 配对：同一张低照度图共享裁剪和翻转后，两个视图各自采样曝光 [0.6, 1.4] 与 gamma [0.8, 1.2]。
- 损失：候选 `paired_loss`（两个视图都计算 proxy 与 Retinex），权重 500 / 1 / 1。候选 `utils.py` 与 PairLIE
  原版 `utils.py` 逐字节相同。
- 预算：400 轮 × 420 步，batch 1，128×128，Adam 1e-4，每 100 轮减半，种子 123456789。
- 选模：固定取第 400 轮，不按验证集或测试集挑选；验证集只用于报告。
- 评估：推理 gamma 0.14（正文对 LOL 的取值），两者相同；测试集只评一次。
- `exp1_baseline` 是消融基线（487,900 参数），不是 PairLIE，不在本对照中。

## 旧 PairLIE 权重不能替代新训练

- 归档 `PairLIE.pth` 与 PairLIE 官方仓库发布的 `weights/PairLIE.pth` 逐字节相同（SHA-256 `e223ec9e…0631`）。
  它由 PairLIE 作者用其发布的训练集和 `main.py`（同场景不同文件配对）训练，与本对照的训练清单和配对规则都不同。
- `epoch_400.pth` 没有训练命令、日志或数据清单。
- 因此队列保持两项训练，不缩减为只训练 HiDeNet。

## 统一预测导出与评估（`controlled_eval`）

队列为四项：两项 `resumable_train`，之后两项 `controlled_eval`。评估任务只在对应训练任务完成且 `model.pth` 哈希未变时
运行，所以正式验证集和 15 张测试图只会在训练结束后各评一次。两个网络走同一个脚本
`revision/external_controlled_eval.py`，规则相同：

| 环节 | 规则 |
|---|---|
| 权重 | 训练任务登记的 `model.pth`，`strict=True` 加载；并要求 `train_state.pt` 的轮次等于配置的总轮数、张量与 `model.pth` 逐一相同 |
| 输入 | Pillow 解码，`convert("RGB")`，uint8 / 255，整图，不缩放不裁剪 |
| 输出 | `I = L ** 0.14 * R`，尺寸必须等于输入 |
| 量化 | 截断到 [0, 1]，乘 255 后向下取整为 uint8（与 PairLIE `eval.py` 的 `ToPILImage` 相同），存 8 位 RGB PNG |
| 指标 | 从保存的 PNG 和参考文件用 `revision/metrics.py` 计算 PSNR、SSIM、LPIPS-Alex（与归档复算同一实现）；预测与参考尺寸不同即报错，不做缩放 |
| 样本 | 按 `val.csv`、`test.csv` 逐行匹配；低照度图和参考图的文件集合、SHA-256、尺寸必须与清单一致 |

以下情况直接报错并停止：清单缺失或缺列、清单内重名、目录缺图或多图、文件哈希或尺寸与清单不符、权重哈希变化、
权重与网络不匹配、不是最终轮、预测尺寸异常。

每个模型输出 `predictions/{val,test}/*.png`、`per_image.csv`（split、name、PSNR、SSIM、LPIPS、预测图哈希）和
`summary.json`（各划分样本数与均值；模型文件、配置、清单、权重的 SHA-256；依赖版本；上表规则）。`runner export` 把它们
连同权重、训练状态和日志打进结果包。验证集结果只用于报告，不参与选模。

## 迁移到 AutoDL

### 私有输入包与可达性

AutoDL 输入包保存在仓库外，不应提交到 Git。当前已构建的包为 401,786,333 bytes（383.17 MiB），超过约 200 MiB 的单文件传输建议阈值：

- 完整 ZIP SHA-256：`e1a0a1241a0072f38d84d398dbf4fdc79f49c22f0ad817f54fed66b2994cb06e`
- 分片：`HiDeNet_AutoDL_inputs.zip.part-01` 188,743,680 bytes，SHA-256 `659a377ab22775084a590d7b1a6c9f2a8e4e51f4535cefb2e063ebb28b220c05`
- `part-02` 188,743,680 bytes，SHA-256 `827e292791484c4a75296d9c856b44c2d13ff32be8cc880cc8d1f7a4acb8f34a`
- `part-03` 24,298,973 bytes，SHA-256 `b6c30fb5d9f9d6020ece11739437b788d3192394f7010d35d837af82cbc51cb2`
- ZIP 内有 562 个成员；`SHA256SUMS.txt` 校验 561 个文件，另有 component hash 清单。

包内组件摘要：对组件内排序后的 `<file_sha256>  <archive_path>\n` 记录再计算 SHA-256。

| 组件 | 文件数 | 摘要 |
|---|---:|---|
| 冻结的 420/41/15 图像数据 | 532 | `1e05353d81c858b269cda328fdcb44d7b12ddc0e45a67a5ba851d7130369bf89` |
| 划分清单与 timing manifest | 6 | `f430a1e0e906c4f3cd923eb70c94106d2cc0b1890e9a1d02376fd9affa69bb44` |
| PairLIE 原版网络文件 | 1 | `66457b8d08eb375684a547e4af818ffcd5a682184178324cf29b6a70f57c97dd` |
| 8 个训练场景 timing 参考 | 8 | `71a14d25eeb86ad7b4640211b99c2313447fd92d36613ed988c4845aff1c89a4` |
| 候选 HiDeNet 运行源码 | 10 | `195493e8ac57b2a332ade0fcf6b7cb3f8cb8ded790b2dd49d13d918f868ff05d` |
| AlexNet checkpoint | 1 | `f16c927822d7f416b8c552d02a7e9b2b1088cdd6c10d33ab3c9374235388bb2e` |
| LPIPS calibration cache | 1 | `bbba1c22db05d5f66bb14e6460802fe36f11d70a6e0b1cd39c0bd252d3424eb9` |

来源记录：LOL 官方页 <https://daooshee.github.io/BMVC2018website/>（本机原始 ZIP SHA-256 `47d85314b7927470cd48c97e5c1d6c896a56d6217c8e508d0736aff2d91aadcc`）；PairLIE 网络来自
<https://github.com/zhenqifu/PairLIE> commit `3fd5c1586aa5f8f0736382de36d5bf46a4e208c2`；AlexNet 来自
<https://download.pytorch.org/models/alexnet-owt-7be5be79.pth>；LPIPS cache 来自 <https://pypi.org/project/lpips/0.1.4/>。这些来源的公开页面/文件曾从准备包的本机得到 HTTP 200；候选源码来自用户提供的 supplement，未声明公开来源。

**尚未验证 AutoDL 可达性。** 当前没有验证可用的 AutoDL API/SSH/上传端点或远端网络盘路径，也没有上传输入。先把完整包或三个分片通过用户认可的私有传输/平台网络盘放到实例可读目录；分片重建后核对完整 ZIP SHA，再解压。不要将私有数据放入仓库或公开对象存储。

```bash
cat HiDeNet_AutoDL_inputs.zip.part-* > HiDeNet_AutoDL_inputs.zip
export ROOT=/root/autodl-tmp/hidenet/private_inputs
export INPUTS_BUNDLE=/root/autodl-tmp/hidenet/HiDeNet_AutoDL_inputs.zip
export INPUTS_BUNDLE_SHA256=e1a0a1241a0072f38d84d398dbf4fdc79f49c22f0ad817f54fed66b2994cb06e
printf '%s  %s\n' "$INPUTS_BUNDLE_SHA256" "$INPUTS_BUNDLE" | sha256sum -c -
mkdir -p "$ROOT"
unzip -q "$INPUTS_BUNDLE" -d "$ROOT"
(cd "$ROOT" && sha256sum -c SHA256SUMS.txt)
```

### 环境、预算与保护条件

要求 Python 3.10、PyTorch 2.5.1、torchvision 0.20.1，以及能与实例驱动匹配的 CUDA 12.x 预编译 wheel；须先选好提供 RTX 4090 24 GB 的镜像。脚本不会替换/安装 PyTorch CUDA wheel。它会核对 CUDA 可用性、`nvidia-smi`、设备名和显存，并把 PyTorch/CUDA/cuDNN、LPIPS 和指标依赖写入 diagnostics JSON。指标依赖固定在 `revision/autodl/requirements-metrics.txt`：
`lpips==0.1.4`、`opencv-python-headless==4.10.0.84`、`numpy==2.2.6`、`scipy==1.15.3`、`Pillow==12.3.0`、`PyYAML==6.0.4`。CPU venv 的上述版本已核对一致。

```bash
python -m pip install -r revision/autodl/requirements-metrics.txt
```

输入包解压到实例持久盘中的 `ROOT`，代码 checkout 必须固定在本次交付报告给出的最终完整 commit SHA。外部 `BACKUP_DIR` 必须已挂载、可写，且与 `ROOT` 位于不同文件系统。每次运行开始前填写：

| 环境变量 | 用途 |
|---|---|
| `ROOT` | 输入包解压目录，示例 `/root/autodl-tmp/hidenet/private_inputs` |
| `INPUTS_BUNDLE` | 完整 ZIP 路径；用于核对完整包 SHA |
| `INPUTS_BUNDLE_SHA256` | 固定为上面的完整 ZIP SHA-256 |
| `EXPECTED_COMMIT` | 固定为上面的完整 Git SHA |
| `GPU_BUDGET_HOURS` | 用户授权的最高 GPU 时数；不在仓库预设 |
| `SHUTDOWN_AT` | 平台计划关机时刻，带时区偏移的 ISO 8601 值 |
| `BACKUP_DIR` | 实例外持久盘/网络盘的已挂载路径 |
| `DEVICE` | 默认 `cuda:0` |
| `PRICE_PER_HOUR` | 可选，仅用于 diagnostics 中的成本估算，不是预算授权 |

可选的估算策略默认是 `ESTIMATE_OVERHEAD_SECONDS=600`、`ESTIMATE_MARGIN_RATIO=0.15`，可在确认后显式修改；它们不是测量结果。可用窗口按 `min(GPU_BUDGET_HOURS × 3600 - 已计入的运行耗时, SHUTDOWN_AT - 当前时刻 - 1800 秒)` 计算，runner deadline 再预留 60 秒启动保护。先用 PairLIE 和 HiDeNet 分别进行 3 轮训练时测（丢弃 warm-up 首轮，取后两轮的较慢值）；每轮用 wall clock 包住数据加载、训练步和 scheduler，并在 CUDA 上同步，计时不含 checkpoint 序列化。训练只读 train-low；评估计时只读 8 张训练场景低照度图及对应训练参考。正式估算为两模型各 400 轮、56 张正式验证/测试图评估、开销和安全余量。训练样本数、128×128 patch 与吞吐在 GPU 上的实际耗时必须以该短测为准；若估算不适配，脚本写 diagnostics 并在正式 preflight/plan/queue 前停止。短测本身会消耗当前 GPU 预算。

runner deadline 设为上述可用窗口再减去启动保护，并至少比 `SHUTDOWN_AT` 早 30 分钟。正常结束或 deadline 停止后，脚本导出结果、打包 runner state/checkpoints 到 resume archive，复制到 `BACKUP_DIR/lol-controlled/` 并回读 SHA256 验证。正式配置渲染后会冻结；恢复必须使用相同 commit、ROOT、DEVICE 和 `GPU_BUDGET_HOURS`（预算在配置指纹内），只更新 `SHUTDOWN_AT` 来计算新窗口。不要改动配置或手工替换状态。

若更换实例但保留同一外部备份卷：先把已验证的输入包解压到相同绝对 `ROOT`，再恢复 runner 状态与冻结配置，然后运行 `resume.sh`：

```bash
(cd "$BACKUP_DIR/lol-controlled" && sha256sum -c SHA256SUMS.txt)
tar -xzf "$BACKUP_DIR/lol-controlled/resume_state.tar.gz" -C "$ROOT"
bash revision/autodl/resume.sh
```

只有正常/中断正式队列的备份才有 `resume_state.tar.gz`；estimate-no-fit 只备份 diagnostics，应重新运行 `launch.sh`。

### 启动、状态、恢复、导出与取回

```bash
cd <repo>/HiDeNet
export ROOT=/root/autodl-tmp/hidenet/private_inputs
export INPUTS_BUNDLE=/root/autodl-tmp/hidenet/HiDeNet_AutoDL_inputs.zip
export INPUTS_BUNDLE_SHA256=e1a0a1241a0072f38d84d398dbf4fdc79f49c22f0ad817f54fed66b2994cb06e
export EXPECTED_COMMIT='<粘贴本次交付报告中的最终完整 SHA>'
export GPU_BUDGET_HOURS='<用户确认的小时数>'
export SHUTDOWN_AT='<例如 2027-01-15T22:00:00+08:00>'
export BACKUP_DIR=/root/autodl-fs/hidenet-backup
export DEVICE=cuda:0
export PYTHON=/path/to/python3.10
# 可选，仅报告：export PRICE_PER_HOUR='<实例单价>'

bash revision/autodl/launch.sh
# 查看 runner 状态和 diagnostics/timing/usage JSON
bash revision/autodl/status.sh
# 新窗口恢复：保持上述 commit/ROOT/DEVICE/budget/config 不变，只更新 SHUTDOWN_AT
bash revision/autodl/resume.sh
# 手动重新导出与备份
bash revision/autodl/export.sh
```

本机取回示例（需要用户配置并验证可用的 SSH/rsync 路由；当前未验证此路由）：

```bash
AUTODL_SSH_TARGET=user@host BACKUP_DIR=/root/autodl-fs/hidenet-backup \
  RUN_ID=lol-controlled LOCAL_DEST=/path/to/local/results \
  bash <repo>/HiDeNet/revision/autodl/retrieve.sh
```

上传方式、AutoDL 网络盘的实例外持久性、CUDA 续训以及 RTX 4090 的真实吞吐仍未实测。**当前 AutoDL 仍保持关机，没有训练、云端状态变更或远程传输。** CPU fixture 可以验证脚本控制流和归档，但不能替代 GPU 预检或实际卡时校准。
