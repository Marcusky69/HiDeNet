# 一次性作者材料请求（供 lead 转发）

当前 CPU 准备已继续完成；以下缺失项只阻塞相应的全量复算/审稿结论，不阻塞 runner、CPU 测试或公开代码参数/MAC核对。请作者对每项一次性回复“可提供 / 找不到”，并将可提供材料放到私有渠道；不发入公开仓库。当前没有向作者发送消息，本文是合并后的单条请求草稿。

1. **投稿稿件与完整审稿文本（必须）**：实际投稿版本的 Table 1、Table 2、Table 3 和补充材料；编辑信及 R1、R2-1 至 R2-6 原文；每条对应的正文段落/公式/图号；五组消融的准确模块定义。用途：把候选证据映射到每一条原表行和审稿评论，尤其确认任务书未描述的 R2-5 与所有 Table 3 行。
2. **HiDeNet 投稿版 provenance（公平比较、R1/R2-1/R2-2/R2-3/R2-6）**：投稿 checkpoint（原始文件及 SHA-256）、训练代码提交/分支、完整配置/命令、优化器与 scheduler、seed、epoch/step/batch/patch、gamma/exposure/loss 权重、best/last 选择规则、训练数据目录结构和训练/验证/测试清单、预处理/推理 gamma、每次运行日志。用途：strict-load、确认是否可复用投稿结果和复现相同协议；没有这些材料时不把当前公开版替代成投稿版。
3. **PairLIE 完整归档（仅全量预测图复算或复训必要时）**：完整包及包级 SHA/包内 `SHA256SUMS`；`PairLIE-training-dataset/`（含配对目录和清单）、`PairLIE-testing-dataset/LOL-test/raw/`、`LOL-test/reference/`、`SICE-test/image/`、`SICE-test/label/`；两套 LOL 归档 `results/LOL/I/` 与 `data/PairLIE/PairLIE-our-results/LOL-test/I/`；SICE 归档 `data/PairLIE/PairLIE-our-results/SICE-test/I/`；两份权重及其训练/推理配置。用途：全量指标逐图重算、保留两套 LOL 历史设置、检查 SICE 150 exposure→50 scene mapping。现有 `PairLIE_Devin_CPU_Starter.zip` SHA `03c755…d1b58` 是样本包；任务书完整 ZIP SHA `f074e4…bd941` 并非同一个包。
4. **五组消融材料（R2-3/Table 3）**：每个变体的定义、checkpoint 和哈希、代码/配置/训练数据及 test predictions/CSV；若只有总分，提供来源报告但不得反推逐图结果。用途：判断是否可直接复用；没有旧变体时，再决定是否将 ≤2 次训练额度中的一次用于一个同协议 N-net 消融。
5. **检测材料（R2-4）**：独立检测集实际目录、逐图/逐场景测试清单、标注格式/文件、场景分组、冻结检测器 checkpoint/代码/版本、输入预处理、原始检测输出与分数。用途：仅在材料完整时做配对推理和置信区间；若找不到，请确认同意按任务书改为定性案例并删除摘要、结论和正文中的定量推广，无需训练检测器。
6. **一次性预算/实例选择**：候选卡型及单价/最高金额或卡时、可用私有备份位置、允许的关机方式/自动关机窗口、是否授权后续 0/1/2 次完整训练。用途：把本文估算转换为有上限的实际计划。AutoDL 当前保持关机；本次授权止于 CPU 准备。

如文件太大，优先顺序是 2（HiDeNet 权重/配置/日志）、1（稿件/审稿原文）、4（消融权重/定义）、5（检测清单/标注/冻结模型）、3（只有希望全量图像复算时需要）和 6（只在拟租卡时需要）。所有输入可按上述目录拆分并附 SHA；不要发 Mac 本机绝对路径替代文件。
