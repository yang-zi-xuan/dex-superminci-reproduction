# 评估数据

| 任务 | 官方发布权重 | 自训权重 | 评价口径 |
|---|---:|---:|---|
| [方块定向](hand2-reorient/comparison/comparison.json) | 60/64 | 61/64 | 64 次配对评估中，达到首个姿态目标的回合数 |
| [参考转笔](hand2-pen-spin/comparison/comparison.json) | 8/9 | 8/9 | 九段训练参考中，全程无掉落且完成的段数 |

两个任务目录中的 `official/` 与 `retrained/` 含逐回合结果、初态及逐步指标。方块数据另含目标姿态序列。`comparison/` 存放配对汇总，`replay/` 存放视频选例与校验记录。视频见 [videos/](../videos/)。

在已安装 NumPy 的 Python 环境中，可以从仓库根目录重算两组配对统计。下面的命令读取归档数据并把结果写到新目录。

```bash
for task in hand2-reorient hand2-pen-spin; do
  python evaluation/compare.py \
    --official "results/$task/official" \
    --retrained "results/$task/retrained" \
    --output ".work/recomputed/$task"
done
python report/build_report.py --markdown-only
```

[早期评估](early/)对应报告第 5.4 节。
