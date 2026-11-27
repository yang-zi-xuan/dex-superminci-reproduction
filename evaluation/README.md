# 官方发布权重与自训练权重的配对评估

同一任务的两种权重必须使用相同的发布版场景和运行环境。方块使用发布标签 pretrained-wuji-v1，转笔使用 pretrained-wuji-v2。程序验证实际加载源码的 SHA-256、官方权重的 SHA-256、原始 RunningNorm 状态，以及转笔完整九条轨迹的张量指纹。compare.py 检验软件版本、每个初始物理状态、首帧观测和目标均匹配。

| 任务 | 用例 | 统计口径 |
|---|---|---|
| 方块 | 64 个初态，种子 20261124，每例有独立预生成的均匀四元数目标序列 | 固定 10 秒，报告命中至少一个目标的比例、目标总数、掉落率和姿态误差。成功阈值和保持步数直接读取发布版任务配置。 |
| 转笔 | 连续多轴组 clip_001–009 每条一次，均从中心首帧与发布版的一秒准备开始 | 逐条运行至发布版原生终止。报告到达参考末尾比例，同时报告全程未触发掉落且到达末尾的比例。几何掉落诊断定义为笔心低于同帧参考笔心 8 cm；它只记录首次触发时间，评估仍继续运行。 |

该发布版转笔播放配置移除了位置误差与方向误差提前终止。发生物体掉落后仍有可能到达参考序列末尾，解读时需同时查看无掉落完成率和跟踪误差。九条轨迹均属于本次训练参考库，这组实验用于比较复现质量。先前课程作业七训二测的泛化实验使用了不同的分母与初态。

## 运行

按仓库 README 准备环境并设置单卡 `CUDA_VISIBLE_DEVICES`。以下命令从仓库根目录运行。示例中的默认数据目录为 `.work/`。

```bash
data="${REPRO_DATA:-$PWD/.work}"
bash evaluation/run.sh hand2-pen-spin official "$data/official-checkpoints/hand2-pen-spin.pt" "$data/recheck/pen/official"
bash evaluation/run.sh hand2-pen-spin retrained "$data/runs/hand2-pen-spin/model_final.pt" "$data/recheck/pen/retrained"
"$data/env/bin/python" evaluation/compare.py --official "$data/recheck/pen/official" --retrained "$data/recheck/pen/retrained" --output "$data/recheck/pen/comparison"
```

方块调用同一个脚本，任务名和权重名改为 `hand2-reorient`，输出改用新的目录。

每个策略的 summary.json 含上下文与汇总，episodes.csv 记录逐例数据。metrics_by_step.npz 的每个数组依次储存每步回报、角误差（度）、位置误差（厘米）、物体与参考的高度差（米）；后两列仅用于转笔。方块保留第 0 例物理回放，转笔保留全部九例，每个 replay_XX.npz 的首帧是初态。paired.csv 按每对轨迹中较早的掉落或原生终止步裁剪出共同前缀，在相同时间区间比较误差。转笔全段误差另列于两组 summary.json 和 episodes.csv。

## 观看同屏回放

在 `compare.py` 完成配对核验后，使用同一解释器执行 `evaluation/render_pair.py --official 官方结果目录 --retrained 自训结果目录 --output 回放目录`。左右画面分别为自训和官方模型，沿用相同机位、相同初态与同一目标。程序按 25 fps 原速编码，输出 paired.mp4 和 poster.png，并将选例理由、两份权重指纹与逐帧解码验收写入 selection.json。转笔展示自训策略无掉落完成回合中全程笔轴误差最小的一条；如果无掉落完成数为零，则展示保持进度最高的一条并在画面标明完成数。方块播放预先固定的第一个回合。更早终止的一方在终止帧定格，并显示终止时间。
