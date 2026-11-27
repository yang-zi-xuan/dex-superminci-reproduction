# Wuji Hand 2 灵巧手底层控制复现

## 实验视频

左侧为自训权重，右侧为官方发布权重。点击预览可打开完整视频。

| 掌内方块定向 | 参考转笔 |
|:---:|:---:|
| [![方块定向自训和官方对照动图](videos/hand2-reorient-preview.gif)](videos/hand2-reorient.mp4) | [![转笔自训和官方对照动图](videos/hand2-pen-spin-preview.gif)](videos/hand2-pen-spin.mp4) |
| [完整视频 · 10 秒](videos/hand2-reorient.mp4) | [完整视频 · 20.18 秒](videos/hand2-pen-spin.mp4) |

## 评估结果

本仓库是《基于 SuperMimic 的灵巧手底层控制》的课程实验材料。使用同一只固定腕 Wuji Hand 2 右手，在 MuJoCo Warp 中分别从随机初始化训练方块定向与参考转笔策略。控制频率为 50 Hz，每项执行 8,000 轮。

| 任务 | 自训权重 | 官方发布权重 | 回放 |
|---|---:|---:|---|
| 方块达到首个目标 | 61/64 | 60/64 | [同屏视频](videos/hand2-reorient.mp4) |
| 方块掉落 | 3/64 | 9/64 | [逐回合统计](results/hand2-reorient/comparison/paired.csv) |
| 转笔全程无掉落且完成 | 8/9 | 8/9 | [同屏视频](videos/hand2-pen-spin.mp4) |

两段视频左侧为自训权重，右侧为官方权重。方块回放使用预定用例 0。转笔回放使用自训无掉落片段中平均笔轴误差最小的 `clip_005`。正式转笔评估在九段发布训练轨迹上进行。更多见 [视频说明](videos/README.md)、[逐回合评估](results/README.md) 与 [训练记录](logs/README.md)。

## 代码导读

| 位置 | 内容 |
|---|---|
| [runtime/train.py](runtime/train.py) | 校验发布检查点、加载发布配置、随机初始化与保存训练记录 |
| [source/1fe2d744](source/1fe2d744) | 方块 v1 实际运行源码，中文注释已直接写入 `runner.py`、`networks.py`、`state.py` 和 `mdp.py` |
| [runtime/prepare_inputs.py](runtime/prepare_inputs.py) | 从公开上游取固定转笔 v2，校验提交和参考轨迹，再将 [课程注释](runtime/pen-comments.json)写入同一份运行源码 |
| [evaluation](evaluation/README.md) | 重载策略、测量姿态或笔轴误差、匹配初态、汇总对照与生成视频 |
| [report/build_report.py](report/build_report.py) | 从训练日志和逐回合评估重算结果，支持导出 Markdown |

核心中文注释包括 20 维动作如何转换为关节目标、世界模型的 8 步监督、Actor 在 32 步想象轨迹中的反向传播和 Critic 的价值目标。方块和转笔各使用一份带注释的运行源码。评估指纹会排除新增的整行课程注释，继续核对发布源码的其余内容。

## 从干净目录复跑

准备 Linux、NVIDIA CUDA GPU、Git、Python 3.10 或以上和 `uv`。依赖安装使用仓库锁定的 Python 3.11 环境。准备脚本首次从 Wuji 官方资产包提取九段转笔参考，可复用用相同索引和哈希校验通过的本地轨迹。运行权重、日志与生成视频默认写入 `.work/`。

```bash
git clone https://github.com/yang-zi-xuan/dex-superminci-reproduction.git
cd dex-superminci-reproduction
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
bash runtime/prepare.sh
bash runtime/install.sh
bash runtime/fetch-checkpoints.sh
bash runtime/experiment.sh
```

完整流水线先做小规模冒烟检查，再依次训练和评估两项任务。方块保留原始 320,000 轮扰动课程配置，在第 8,000 轮保存。转笔按原始 8,000 轮计划训练。两项正式训练使用种子 42。若单独运行一项，使用 `bash runtime/run.sh hand2-pen-spin .work/pen-run`，方块任务名为 `hand2-reorient`，并为它指定新的输出目录。

`REPRO_DATA` 可指定另一个可写运行目录。`PEN_CLIPS` 可指定已有参考轨迹目录。`UV` 可指定 `uv` 可执行文件。按 [评估说明](evaluation/README.md) 可单独重载并评估策略。仓库里的配对结果可用已有的逐回合数据重算，流程见 [结果说明](results/README.md)。

## 来源

- 原始算法出自 Liao 等的 [SuperMimic 论文](https://arxiv.org/abs/2610.28480v3)。
- 灵巧手实现来自 CumulusAlpha 的 Dex-SuperMimic。方块使用 [pretrained-wuji-v1](https://github.com/CumulusAlpha/Dex-Supermimic/releases/tag/pretrained-wuji-v1)；训练源码与相关资产保留各自的许可及署名，课程改动以中文注释标记。
- 转笔使用 [pretrained-wuji-v2](https://github.com/CumulusAlpha/Dex-Supermimic/releases/tag/pretrained-wuji-v2) 和 [Wuji 官方动作发布包](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.10.22)。准备脚本从上游取得固定内容并合入本项目注释。
- 本课程实验完成发布配置核对、两个策略的独立训练、逐回合配对评估、视频生成与误差分析。发布出处及参考指纹在 [audit/](audit/) 中记录。

## 许可证

本项目的原创复现脚本、文档与中文注释采用 [MIT License](LICENSE)。Dex-SuperMimic v1 源码及随附资产继续适用其[上游许可证](source/1fe2d744/LICENSE)和各组件的许可声明。准备脚本获取的 Dex-SuperMimic v2 源码及 Wuji 参考资产适用上游发布条款。
