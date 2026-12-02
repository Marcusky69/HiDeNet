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

目录约定（`ROOT` 为实例上的私有根目录，例如 `/root/autodl-tmp/hidenet/private_inputs`）：

```text
$ROOT/lol_official/{our485,eval15}/{low,high}   LOLdataset.zip 解压结果（zip SHA-256 见上）
$ROOT/lol_controlled/data/                      由 lol_split 物化：train_low 420、val_low/val_reference 41、test_low/test_reference 15
$ROOT/lol_controlled/manifests/                 由 lol_split 生成，应与本目录 manifests/ 逐字节相同
$ROOT/lol_controlled/pairlie_upstream/net/net.py  PairLIE 原版网络（SHA-256 1b2942aa…3008）
$ROOT/lol_controlled/configs/                   render.sh 的输出
$ROOT/lol_controlled/runner-work/               状态、权重、日志、导出包
$ROOT/supplement/peerj_source/                  候选源码（ablation.py、utils.py 等）
$ROOT/torch-cache/hub/checkpoints/alexnet-owt-7be5be79.pth  LPIPS 用，开机前预下载
```

```bash
cd <repo>/HiDeNet
# 数据：重新生成并与仓库清单比对
python -m revision.lol_split --lol-root $ROOT/lol_official --output-dir $ROOT/lol_controlled/manifests \
    --materialize $ROOT/lol_controlled/data --train-policy exclude_test_scenes
for f in train val test excluded; do cmp $ROOT/lol_controlled/manifests/$f.csv revision/lol_controlled/manifests/$f.csv; done

# 配置：设备和预算只在这里填一次
CONFIG=$(revision/lol_controlled/render.sh $ROOT cuda:0 <授权卡时>)

python -m revision.runner preflight --config $CONFIG
python -m revision.runner plan      --config $CONFIG
# 启动（先设平台定时关机；deadline 留出导出时间）
nohup python -m revision.runner run --config $CONFIG --deadline-seconds <秒> > $ROOT/lol_controlled/run.log 2>&1 &
python -m revision.runner status --config $CONFIG
# 恢复（中断、到点停止或换实例后；从上一个已保存的轮次继续）
nohup python -m revision.runner resume --config $CONFIG --deadline-seconds <秒> >> $ROOT/lol_controlled/run.log 2>&1 &
# 导出（训练中途也可以，含 train_state.pt）
python -m revision.runner export --config $CONFIG
```

注意：

- 任务指纹包含代码提交、配置内容（含路径、设备、预算）和输入哈希。开始训练后不要改配置或换提交，否则已有的
  `train_state.pt` 会被拒绝续训。换实例时保持同一 `ROOT` 路径并整体拷贝 `runner-work/`。
- 到达 `--deadline-seconds` 时在轮边界停止并保存；强杀最多丢当前一轮。
- 没有在 GPU 上验证过的：CUDA 续训是否逐位一致、实际吞吐和卡时。CPU 与 CUDA 的预测可能有末位差异，两个模型必须在
  同一设备上评估（配置已强制一致）。
