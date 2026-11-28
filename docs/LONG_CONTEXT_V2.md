# 改进版 v2：长时间尺度复核

内部版本标识为 `long-context-v2`。这版用现有的 13 路 ROI 光流定位微表情，顺序依次是区域峰值定位、跨区域同步硬筛、0.5 秒时长筛选、长时间尺度复核。

## 长时间复核怎么判

对每条短候选，在主区域检查峰前后各 0.90 秒和各 1.50 秒的二维运动轨迹。平滑后，用上下文两端的位移估计参考状态。如果同一区域在短候选两边都还有持续运动，并能估计出包住短候选的更长区间，就对短候选扣分。峰附近有明显不同方向的快速运动时减少扣分，上下文缺失时沿用原分。候选最后仍由原分数门槛决定是否输出。

推理用光流推断长动作；人工宏表情只用于评测后的误报核对。模型输出保留通过筛选的原候选起止帧和基础得分。评测生成的 `candidate_audit.csv` 另记长动作估计边界、证据强度和扣分后分数。

## 同批留出结果

26 段长视频、2 位被试、67 个微表情标注，时间 IoU ≥ 0.5 一对一匹配。

| 方法 | 候选 | 命中 | 误报 | 宏表情重叠误报 | 精确率 | 召回率 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 同步硬筛＋0.5 秒 | 107 | 29 | 78 | 47 | 27.10% | 43.28% | 33.33% |
| 只提高分数门槛 | 85 | 27 | 58 | 34 | 31.76% | 40.30% | 35.53% |
| **改进版 v2（长时间复核）** | **98** | **29** | **69** | **41** | **29.59%** | **43.28%** | **35.15%** |

两轮分别用开发被试选择扣分权重，开发命中数须达到对照，再在另一位被试上评测。两轮权重为 0.15 和 0。权重为 0 的一轮在开发侧通过冻结流程后没有候选可供校准。本次少报的 9 项均来自同一位被试。宏表情重叠误报指错误候选至少一半落在某一条宏表情标注内。结果描述当前课程数据上的取舍。[分被试指标](../results/long_context_v2/metrics.csv) · [锁定设置](../results/long_context_v2/settings.json)

## 使用锁定参数复跑

先按[交接说明](HANDOFF.md#运行步骤)准备数据并提取窗口光流。在仓库根目录运行：

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B experiment_module1/long_context_refinement.py `
  --parameters results/summary.json `
  --settings results/long_context_v2/settings.json
```

命令使用两份锁定设置，读取光流缓存和帧索引，生成 `experiment_module1/outputs/megc2022_casme3/long-context-v2/predictions.csv`。下游也可直接读取[归档预测](../results/long_context_v2/predictions.csv)。用 `--cache` 可指定其他光流缓存目录，用 `--out` 可指定结果目录。

需要重选权重和评测时，在同一数据上运行：

```powershell
& $python -B experiment_module1/long_context_refinement.py `
  --parameters results/summary.json --evaluate
& $python -B -m unittest discover -s tests -v
```

评测使用相同的候选生成和时间边界规则，输出预测、锁定设置、逐条扣分记录和指标 CSV。新增受试者要重新定义开发和测试参数，当前冻结权重对应课程样本中的两位被试。
