# 跨区域同步硬筛改进实验

同步硬筛是区域峰值校准定位器的可选后处理。输入为主定位器已输出的候选区间及同批窗口光流缓存，输出为有其他面部区域响应支持的候选。保留项沿用原区间、原运动峰、原得分和原 CSV 字段。

## 筛选规则

1. 将 13 个 ROI 划为左眉、右眉、嘴部、鼻侧四组。同一个组内的多个 ROI、重叠窗口的重复峰合并为同组证据。
2. 在同一视频中，查找候选主峰前后各 3 个原始 JPG 帧号内的峰。辅助峰须来自另一组，基础得分须达到该轮原门槛的一半。辅助峰来自原定位器抑制重叠候选之前的峰集合。
3. 有一个合格的其他区域组就保留该候选。每组最多记一次，最强支持峰及其帧差写入筛选记录。

原分数门槛、滤波频率和边界设置沿用各轮已锁定的值。单一区域的真实微表情可能被硬筛漏掉。头动、眨眼和宏表情也可能出现跨区域同步，因此仍会产生误报。筛选记录可用于回看这些区间。

## 实测结果

CAS(ME)³ Part A 课程子集含 26 段长视频、两位被试、67 个微表情标注。对硬筛后结果重新做一对一匹配，时间 IoU 阈值为 0.5。

| 方案 | 输出候选 | 命中 | 误报 | 漏报 | 精确率 | 召回率 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原校准版 | 289 | 36 | 253 | 31 | 12.46% | 53.73% | 20.22% |
| 跨区域同步硬筛 | 129 | 31 | 98 | 36 | 24.03% | 46.27% | 31.63% |

相比原版，误报减少 155 个，命中减少 5 个。`spNO.160` 的命中从 34/57 降为 29/57，`spNO.172` 仍为 2/10。规则在这批样本的探索性分析中得出，表中数字记录当前数据上的精确率与召回率取舍。完整的分被试与不同 IoU 阈值指标见[评测 CSV](../results/synchrony_hard_filter/metrics.csv)。

## 运行与接入

先按[交接说明](HANDOFF.md#运行步骤)准备课程数据并提取窗口光流。以下命令使用本批已归档的主定位结果。新复跑的同批结果可通过 `--predictions` 指定。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B experiment_module1/synchrony_hard_filter.py `
  --parameters results/summary.json `
  --predictions results/calibrated_loso_predictions.csv `
  --evaluate
```

默认输出目录是 `experiment_module1/outputs/megc2022_casme3/synchrony_hard_filter/`。可用 `--cache` 指定窗口缓存目录，用 `--out` 指定另一输出目录。

| 文件 | 用途 |
| --- | --- |
| `synchrony_hard_filter_predictions.csv` | 接入切片与分类的候选。可先用[归档的 129 条预测](../results/synchrony_hard_filter/predictions.csv)。 |
| `support_audit.csv` | 每条原始候选的保留标志、支持组、最强辅助峰、帧差和辅助门槛。 |
| `metrics.csv` | 使用 `--evaluate` 时生成。它比较原候选与筛选子集。 |

省略 `--evaluate` 时，筛选只依赖帧索引、候选和光流缓存。下游按视频内起止帧序号截取，字段含义见[帧号接口](HANDOFF.md#帧号接口)。

```powershell
& $python -B -m unittest discover -s tests -v
```
