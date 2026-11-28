# 定位模块交接

## 帧号接口

先读取 [calibrated_loso_predictions.csv](../results/calibrated_loso_predictions.csv)。每行是一个待确认的微表情候选，文件覆盖本次两轮留出实验。

| 字段 | 含义与用途 |
| --- | --- |
| `sequence_id` | 长视频 ID。先按它关联视频或原始帧目录。 |
| `subject_id` | 数据集的被试编号。按受试者划分实验时使用。 |
| `event_type` | 输出候选类型，校准版统一为 `micro`。 |
| `onset_jpg`、`apex_jpg`、`offset_jpg` | 原始 JPG 文件名中的数字，用于回查标注。运动峰帧由算法给出。 |
| `video_onset_index0`、`video_apex_index0`、`video_offset_index0` | 本视频实际存在的画面从 0 开始的序号。用于对齐同一帧清单生成的视频或特征序列。 |
| `score`、`roi` | 峰评分和产生该候选的区域。分数用于排序，数值没有概率含义。 |

起止帧都包含在区间内。Python 中用 `frames[start:end + 1]` 截取。原始 JPG 可能跳号，按 `long_frame_index.csv` 中的视频顺序取实际存在的图像。原始 JPG 帧号直接用于与官方标注比较，视频内索引用于切片。

例如，`spNO.160_c` 的一个候选起止 JPG 帧号为 `2056–2065`，运动峰为 `2060`，对应视频索引 `2051–2060`。分类阶段可以先用课程组已裁好的短片运行分类验证，再把定位候选接进来检查整条流水线。汇报端到端结果时保留定位阶段的误报与漏报。

## 运行步骤

环境使用 Windows、PowerShell、Git 与 Python 3.11。先通过课程组授权的渠道取得 `CASME3_Part_A.zip` 和 `part4-roi-long-01.zip` 至 `part4-roi-long-04.zip`，放在仓库根目录。后一组包用于一处窗口参考帧的 68 点轨迹回退。本次评测沿用课程 ZIP 的长视频目录及 `labels/long_sequences.csv`、`labels/long_frame_index.csv`、`labels/long_events.csv`。

在仓库根目录运行：

```powershell
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_upstream.ps1
& $python -B experiment_module1/megc2022_extract.py --workers 4
```

用已锁定参数复跑这两位被试的预测。该命令读取视频和帧索引，不读取人工事件区间：

```powershell
& $python -B experiment_module1/megc2022_spot.py --workers 4 --parameters results/summary.json
```

输出是 `experiment_module1/outputs/megc2022_casme3/frozen_predictions.csv`。上游窗口缓存写在同目录下的 `window_cache`，候选缓存写在 `peak_cache`。要重新校准并生成评测表，运行：

```powershell
& $python -B experiment_module1/megc2022_spot.py --workers 4
```

重新校准会读取人工区间并输出 `calibration_grid.csv`、`calibrated_loso_predictions.csv`、逐事件匹配和 `metrics.csv`。加 `--context-rescore` 可以运行区域上下文复核实验。交接的主结果采用区域峰值校准。

## 接入改进版 v2

改进版在同步硬筛和时长筛选之后加入长时间尺度复核。下游可直接使用 [v2 的 98 条候选](../results/long_context_v2/predictions.csv)；帧号字段与原结果一致。跑完窗口光流提取后，按 [v2 复跑说明](LONG_CONTEXT_V2.md#使用锁定参数复跑)使用锁定权重生成预测。

## 已锁定的评测设置

| 开发被试 | 测试被试 | 低通频率 | 取边界方式 | 分数门槛 |
| --- | --- | ---: | --- | ---: |
| `spNO.172` | `spNO.160` | 3.5 Hz | 峰突出度下降 67% 处的左右交点 | 4.6360 |
| `spNO.160` | `spNO.172` | 5.0 Hz | 峰前后各 8 帧 | 6.0501 |

两轮都采用对比度评分。人工标注用于开发集选择和测试集计分，推理阶段用锁定值。当前两套参数分别对应这两位测试被试，加入新受试者时要明确参数选择使用的数据，并保留独立的测试数据。
