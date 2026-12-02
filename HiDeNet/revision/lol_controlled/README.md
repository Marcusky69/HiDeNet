# LOL 受控对照：数据与配置预检

本目录只含预检产物，没有训练结果。GPU 预算为 0，两项任务都没有启动。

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

两份配置的 `data`、`seed`、`training`、`evaluation`、`device` 必须完全一致，`runner.json` 的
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

## 启动 GPU 之前还缺的东西

- 统一的预测导出与评估任务：现有 `reload_eval` 调用候选 `ablation.py --stage eval`，只能构建候选网络，
  不能评估 PairLIE 原版网络。需要一个对两个模型都导出预测图、再用 `revision/metrics.py` 评估的任务。
- 配置里的 `device: cpu` 和 `gpu_budget_hours: 0` 需在授权后一起改为实际设备和预算。
- GPU 上的续训逐位一致性、实际吞吐和卡时都没有测过。
