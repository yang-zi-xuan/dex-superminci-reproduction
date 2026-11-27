"""从正式训练记录和配对评估生成发布版复现实验报告。"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

TASKS = {"cube": "hand2-reorient", "pen": "hand2-pen-spin"}
RELEASE = "9d70d45501b82ddf0a2d715c05e1d2f3db271979"
CUBE_RELEASE = "1fe2d744892debd05f6eb8034509cb5873f14ff1"
VERSIONS = {TASKS["cube"]: CUBE_RELEASE, TASKS["pen"]: RELEASE}
TITLE = "Wuji Hand 2 官方发布版策略复现实验"
PAPER = "https://arxiv.org/abs/2610.28480"
REPOSITORY = "https://github.com/CumulusAlpha/Dex-Supermimic/tree/" + RELEASE


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_training(run_dir):
    """检查是否为两项独立的 8000 轮正式训练。拒绝将短跑记录自动写成完整结果。"""
    runs = {}
    for task in TASKS.values():
        folder = run_dir / task
        config = read_json(folder / "config.json")
        summary = read_json(folder / "training_summary.json")
        provenance = read_json(folder / "provenance.json")
        plan = 320_000 if task == TASKS["cube"] else 8_000
        if (config.get("task", TASKS["cube"]) != task or config["control_hz"] != 50
                or summary["iterations"] != 8000 or config["max_iterations"] != plan
                or provenance["smoke"] or provenance["source_commit"] != VERSIONS[task]
                or summary["sim_steps"] != provenance["official_sim_steps"]
                or summary["sim_steps"] <= 0 or summary["training_seconds"] <= 0):
            raise ValueError(f"与两项正式 50 Hz、8000 轮实验不符：{folder}")
        metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
        # v1 原始记录使用未分组的标量名，v2 为同类标量添加了前缀。
        for i, row in enumerate(metrics):
            row.setdefault("training/iteration", i * config["log_interval"])
            for raw, normalized in [("wm_loss","wm/wm_loss"), ("actor_loss","policy/actor_loss")]:
                if raw in row:
                    row.setdefault(normalized, row[raw])
        for key in ("wm/wm_loss", "policy/actor_loss"):
            values = [row[key] for row in metrics if key in row]
            if not values or not all(math.isfinite(v) for v in values):
                raise ValueError(f"{folder} 缺少有效损失历史 {key}")
        runs[task] = {"cfg": config, "summary": summary, "metrics": metrics, "provenance":provenance}
    return runs


class Report:
    """两种导出共用段落、数值与表格，远端可单用 Python 标准库写出 Markdown。"""

    def __init__(self, document=None):
        self.document = document
        self.lines = ["# " + TITLE, ""]
        if document is not None:
            document.core_properties.title = TITLE
            document.add_paragraph(TITLE, "Title")

    def section(self, name, page=False):
        self.lines.extend(["## " + name, ""])
        if self.document is not None:
            p = self.document.add_heading(name, level=1 if page else 2)
            p.paragraph_format.page_break_before = page

    def paragraph(self, value):
        self.lines.extend([value, ""])
        if self.document is not None:
            self.document.add_paragraph(value)

    def table(self, header, rows, widths):
        self.lines.extend(["| " + " | ".join(header) + " |",
                           "| " + " | ".join(["---"]*len(header)) + " |"])
        self.lines.extend("| " + " | ".join(map(str,row)) + " |" for row in rows)
        self.lines.append("")
        if self.document is not None:
            from report_layout import table
            table(self.document, header, rows, widths)

    def link(self, label, url):
        self.lines.extend([f"[{label}]({url})", ""])
        if self.document is not None:
            from report_layout import hyperlink
            hyperlink(self.document.add_paragraph(), label, url)


def training_section(report, runs, out):
    report.section("训练配置与损失", page=True)
    report.paragraph("同一只固定腕 Wuji Hand 2 右手每 20 毫秒执行一个 20 维关节动作。方块策略将目标姿态与手物观测映射为平滑的关节目标；转笔策略以参考关节轨迹为基础，学习附加的动作残差。两个任务分别训练世界模型、策略和价值网络。")
    report.paragraph("训练器从 MuJoCo Warp 采样，用连续多步的状态与接触误差训练世界模型。预热结束后，在世界模型内展开短轨迹，对奖励和末端价值反向传播，更新策略参数。价值网络随后用 λ 回报作为监督目标。")
    entries = [
        ("执行轮数 / 课程计划轮数", lambda c,s: f'{s["iterations"]:,} / {c["max_iterations"]:,}'),
        ("控制频率", lambda c,s: f'{c["control_hz"]} Hz'),
        ("训练种子 / 并行环境", lambda c,s: f'{c["seed"]} / {c["num_envs"]:,}'),
        ("监督步数 / 想象步数", lambda c,s: f'{c["wm_window"]} / {c["horizon"]}'),
        ("世界模型隐层", lambda c,s: " × ".join(map(str,c["wm_hidden"]))),
        ("世界模型 / 策略批量", lambda c,s: f'{c["wm_batch"]:,} / {c["pi_batch"]:,}'),
        ("仿真样本总数", lambda c,s: f'{s["sim_steps"]:,}'),
        ("训练器墙钟时间", lambda c,s: f'{s["training_seconds"]/3600:.2f} 小时'),
    ]
    report.table(["实测量或训练配置", "转方块", "转笔"], [
        [key] + [fmt(runs[t]["cfg"],runs[t]["summary"]) for t in TASKS.values()] for key,fmt in entries
    ], [7.2,4.6,4.6])
    if report.document is not None:
        from docx.shared import Cm
        from plot_training import training_curves
        figure = out / "training_curves.png"
        training_curves(runs, figure)
        report.document.add_picture(str(figure), width=Cm(16.1))
        report.document.add_paragraph("图 1　两项策略的多步预测损失和策略损失。横轴为已完成训练轮数，四个纵轴独立。", "Caption")


def percentage(n, d):
    return f"{n}/{d}（{100*n/d:.1f}%）"


def replay_examples(report, results, groups):
    """用真实已评分回合的选择清单与截图标明代表例的选取方式。"""
    report.section("配对仿真回放", page=True)
    for task in TASKS.values():
        folder = results / task / "replay"
        selection = read_json(folder / "selection.json")
        for key, value in selection["checkpoints"].items():
            if groups[task, key][0]["checkpoint"]["sha256"] != value:
                raise ValueError(f"回放与评估检查点不一致：{folder}")
        own = selection["retrained"]
        public = selection["official"]
        if task == TASKS["cube"]:
            report.section("方块定向")
            caption = (f"固定测试用例 {selection['case_id']}。在 {selection['simulated_seconds']:.0f} 秒内，"
                       f"自训权重命中 {own['goals']} 次目标，发布权重命中 {public['goals']} 次。")
        else:
            report.section("参考转笔")
            caption = (f"按自训策略成功完成片段的全程轴向误差排序，选取误差最小的最佳成功案例。"
                       f"{selection['case_name'].split('/')[-1]} 中自训与发布权重的平均轴向误差"
                       f"分别为 {float(own['angle_deg']):.2f}°、{float(public['angle_deg']):.2f}°。")
        if report.document is not None and (folder / "poster.png").is_file():
            from docx.shared import Cm
            from docx.enum.text import WD_ALIGN_PARAGRAPH
            para = report.document.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.add_run().add_picture(str(folder / "poster.png"), width=Cm(12.6))
        report.paragraph(caption)

def load_comparison(results_dir, audit, cube_audit):
    """从逐回合表重新统计结果，并要求官方与自训使用完全相同的初态。"""
    groups = {}
    for path in results_dir.rglob("summary.json"):
        s = read_json(path)
        key = (s.get("task"), s.get("policy"))
        if key[0] not in TASKS.values() or key[1] not in {"official", "retrained"}:
            continue
        if key in groups:
            raise ValueError(f"同一任务和策略存在多份汇总：{key}。请用 --results 指定本次评估目录。")
        meta = s["checkpoint"]
        release = audit["checkpoints"][key[0]]
        revision = s["source"]
        if revision != VERSIONS[key[0]]:
            raise ValueError(f"意外的评估源码版本：{revision}")
        if (meta["iteration"] != 8000 or meta["normalizer"] != "RunningNorm"
                or s["control_hz"] != release["config"]["control_hz"]):
            raise ValueError(f"检查点或环境不匹配：{path}")
        expected_hashes = {release["sha256"]}
        if key[0] == TASKS["cube"]:
            expected_hashes.add(cube_audit["v1_checkpoint_sha256"])
        if (key[1] == "official") != (meta["sha256"] in expected_hashes):
            raise ValueError(f"官方权重摘要与策略标签不符：{path}")
        if key[0] == TASKS["pen"] and meta["reference_signature"] != release["reference_signature"]:
            raise ValueError(f"转笔参考数据签名不符：{path}")
        with (path.parent/"episodes.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda row:int(row["case_id"]))
        n = 64 if key[0] == TASKS["cube"] else 9
        if s["n"] != n or [int(row["case_id"]) for row in rows] != list(range(n)):
            raise ValueError(f"评估回合不完整：{path}")
        mean = lambda col: statistics.mean(float(row[col]) for row in rows)
        drops = sum(int(row["first_drop_step"])>0 for row in rows)
        checks = {"mean_steps":mean("steps"), "mean_angle_deg":mean("angle_deg"), "drop_rate":drops/n}
        if key[0] == TASKS["cube"]:
            checks["success_rate"] = sum(int(row["goals"])>0 for row in rows)/n
            checks["goals_total"] = sum(int(row["goals"]) for row in rows)
        else:
            checks["mean_position_cm"] = mean("position_cm")
            checks["native_completion_rate"] = sum(row["reason"]=="reference_end" for row in rows)/n
            checks["no_drop_completion_rate"] = mean("completed_without_drop")
        if not all(math.isclose(float(s[k]),v,rel_tol=1e-7,abs_tol=1e-7) for k,v in checks.items()):
            raise ValueError(f"逐例数据与汇总数值不符：{path}")
        groups[key] = (s, rows)
    for task in TASKS.values():
        official, trained = (groups[(task,p)][1] for p in ("official","retrained"))
        if any(a["start_sha256"] != b["start_sha256"] or a["case_name"] != b["case_name"]
               for a,b in zip(official,trained)):
            raise ValueError(f"初态或参考顺序不一致：{task}")
    return groups


def count_success(group, field):
    return sum(int(row[field]) > 0 for row in group[1])


def cube_section(report, groups):
    task = TASKS["cube"]
    official, trained = (groups[task,k] for k in ("official","retrained"))
    s = official[0]
    report.section("掌内方块定向",page=True)
    report.paragraph(f"为 64 个起点分别固定一列标签坐标系下的目标姿态，在物理仿真中各运行至多 10 秒。姿态角误差需连续 {s['hold_steps']} 步小于 {s['threshold_rad']:.2f} rad 才算一次达标。一个回合可先后达到多个目标，首目标达成率与总命中数分开计算。")
    data = []
    for name,g in (("发布权重",official),("自训权重",trained)):
        summary, rows = g
        data.append([name,percentage(count_success(g,"goals"),64),summary["goals_total"],
                     percentage(count_success(g,"first_drop_step"),64),f'{summary["mean_angle_deg"]:.1f}°'])
    report.table(["策略","首目标达成","总命中","掉落","平均角误差"],data,[2.7,4.5,2.3,4.0,2.9])
    pairs = [(int(a["goals"])>0,int(b["goals"])>0) for a,b in zip(official[1], trained[1])]
    report.paragraph(f"逐例配对后，仅发布权重达标 {sum(a and not b for a,b in pairs)} 例，仅自训权重达标 {sum(b and not a for a,b in pairs)} 例，两者都达标 {sum(a and b for a,b in pairs)} 例。角误差先在各回合活动步上取均值，再按回合等权平均。")
    report.paragraph("关于相对差异的判断限于这 64 组固定目标序列。这次复现每项只训练一个随机种子，无法据此估计不同训练种子间的波动。")


def pen_section(report, groups):
    task = TASKS["pen"]
    official, trained = (groups[task,p] for p in ("official","retrained"))
    report.section("九段参考动作的转笔复现",page=True)
    report.paragraph("发布版连续多轴配方的 001 至 009 号轨迹全部参与训练。评估让每段轨迹从对应的居中首帧开始，按 50 Hz 执行，包含首帧静态准备。以下结果衡量九段已知参考的跟踪能力。")
    report.paragraph("发布标签的播放模式关闭位置与轴向误差的提前终止。参考时钟自然走到末尾时，即使笔已偏离手部，仍可能记为原生完成。另按世界竖直方向判断掉落，笔心曾低于同帧参考 8 cm 即记一次；全程无此事件且走到参考末帧才计为无掉落完成。")
    labels = (("发布权重",official),("自训权重",trained))
    data=[]
    for name,g in labels:
        s,rows=g
        data.append([name,percentage(sum(r["reason"]=="reference_end" for r in rows),9),
                     percentage(count_success(g,"completed_without_drop"),9),
                     f'{s["mean_angle_deg"]:.1f}°',f'{s["mean_position_cm"]:.2f} cm'])
    report.table(["策略","原生完成","无掉落完成","全程轴误差","全程中心误差"],data,[2.7,3.6,3.9,3.05,3.15])
    report.paragraph("全程误差包括首次几何掉落后、原生环境仍继续运行的时间。两条轨迹的公共前缀误差只比较同一参考、同一段时间内的跟踪质量。多段结果按轨迹等权平均。")
    report.table(["片段","发布权重首次掉落","自训首次掉落","无掉落完成（发布 / 自训）"],[
        [a["case_name"].split("/")[-1],
         f'{int(a["first_drop_step"])/50:.2f} 秒' if int(a["first_drop_step"]) else "未触发",
         f'{int(b["first_drop_step"])/50:.2f} 秒' if int(b["first_drop_step"]) else "未触发",
         f'{a["completed_without_drop"]} / {b["completed_without_drop"]}']
        for a,b in zip(official[1],trained[1])
    ],[2.6,4.0,4.0,5.8])

def read_paired(results, groups):
    comparisons = {}
    for path in results.rglob("comparison.json"):
        c = read_json(path)
        task = c.get("task")
        if task not in TASKS.values():
            continue
        if task in comparisons or c["paired_starts_equal"] is not True:
            raise ValueError(f"配对结果缺失或重复：{path}")
        for label in ("official","retrained"):
            if c["policies"][label] != groups[(task,label)][0]:
                raise ValueError(f"配对分析引用了另一组评估：{path}")
        comparisons[task] = c
    if set(comparisons) != set(TASKS.values()):
        raise ValueError("两个任务均需先运行 evaluation/compare.py 并保存 comparison.json。")
    return comparisons


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=root,help="官方复现实验的根目录")
    parser.add_argument("--run-data",type=Path,help="训练日志目录，默认读取复跑的 runs 或仓库的 logs")
    parser.add_argument("--results",type=Path,help="同时包含四组评估和两份配对结果的父目录")
    parser.add_argument("--output",type=Path,help="输出目录，默认为复现实验的 report 目录")
    parser.add_argument("--markdown-only",action="store_true",help="服务器只生成中文 Markdown 结果")
    args = parser.parse_args()
    run_dir = args.run_data or args.root / "runs"
    if args.run_data is None and not run_dir.is_dir():
        run_dir = args.root / "logs"
    runs = load_training(run_dir)
    audit = read_json(root/"audit"/"official-release.json")
    cube_audit = read_json(root/"audit"/"cube-provenance.json")
    if (audit["tag_commit"] != RELEASE or cube_audit["v1_commit"] != CUBE_RELEASE
            or not all(cube_audit["v1_vs_v2_state_dict_exact"].values())):
        raise ValueError("官方发布包源码指纹未通过校验")
    results = args.results or args.root/"results"
    groups = load_comparison(results, audit, cube_audit)
    paired = read_paired(results,groups)
    out = args.output or args.root/".work"/"report"
    out.mkdir(exist_ok=True,parents=True)
    doc = None
    if not args.markdown_only:
        from report_layout import new_document
        doc = new_document()
    report = Report(doc)
    report.section("实验结论")
    cube,pen=TASKS["cube"],TASKS["pen"]
    counts = lambda t: [paired[t]["successful_cases"][p] for p in ("official","retrained")]
    oc,tc=counts(cube)
    op,tp=counts(pen)
    report.paragraph(f"发布版方块控制器与本次自训控制器分别在 {oc}/64、{tc}/64 个初态达成第一个目标。转笔使用完整连续多轴动作组，九次回放中全程无几何掉落并完成参考的次数分别为 {op}/9、{tp}/9。两种权重在每个任务内共享相同的物理初态和目标。")
    report.section("复现口径")
    report.paragraph("两项自训都从随机初始化开始。方块使用 pretrained-wuji-v1 的训练和播放实现。其第 8000 轮模型后来重新发布在 v2 标签下，两个文件的策略、世界模型、失败预测头和价值网络逐张量一致。转笔使用 pretrained-wuji-v2 和完整九段参考配方。")
    report.paragraph("方块原始检查点来自 32 万轮计划的前 8000 轮。计划长度决定仿真扰动课程的进度分母；本次保留原计划，在第 8000 轮截取策略。转笔按原始 8000 轮计划训练。两项均沿用对应发布版的 RunningNorm 观测归一化器。")
    report.table(["核对项","方块","转笔"],[
        ["发布权重 SHA-256 前 12 位"]+[groups[t,"official"][0]["checkpoint"]["sha256"][:12] for t in TASKS.values()],
        ["自训权重 SHA-256 前 12 位"]+[groups[t,"retrained"][0]["checkpoint"]["sha256"][:12] for t in TASKS.values()],
        ["评估初态数","64 组","9 段，每段 1 次"]
    ],[7.2,4.6,4.6])
    report.link("方块复现源码（pretrained-wuji-v1）","https://github.com/CumulusAlpha/Dex-Supermimic/tree/"+CUBE_RELEASE)
    report.link("转笔复现源码（pretrained-wuji-v2）", REPOSITORY)
    report.link("发布权重和文件清单",audit["release_page"])
    training_section(report,runs,out)
    cube_section(report,groups)
    pen_section(report,groups)
    report.section("配对时间窗与适用范围",page=True)
    p = paired[pen]
    report.paragraph("对每段转笔轨迹取两个策略中较早触发几何掉落或结束的时刻，含该控制步。把两个策略在这一相同前缀上重新计算的误差并列，可避免一个策略更早掉落造成比较窗口不同。九段轨迹分别计算后等权平均。")
    report.table(["策略","公共前缀轴向误差","公共前缀笔心误差"],[
        [label,f'{p["mean_common_prefix_angle_deg"][k]:.2f}°',f'{p["mean_common_prefix_position_cm"][k]:.2f} cm']
        for k,label in (("official","发布权重"),("retrained","自训权重"))
    ],[4.3,6.0,6.1])
    report.paragraph("物体的长轴方向与笔心位置是不同误差量。继续推进参考时钟不保证持续握持；全程未触发垂直掉落阈值也不保证笔轴严格对准。要判断跟踪质量，应把无掉落完成与公共前缀误差结合起来。")
    report.paragraph("九段转笔轨迹均来自训练配方，每段只测试一个首帧初态。本实验比较发布权重与自训权重在同一批训练分布内参考上的表现；未见轨迹、不同物体和实体硬件上的泛化需要另外测试。")
    report.link("SuperMimic 方法论文（Liao 等）",PAPER)
    report.section("软件与计算环境")
    report.table(["训练运行环境","方块","转笔"], [
        ["GPU"]+[runs[t]["summary"]["gpu"] for t in TASKS.values()],
        ["PyTorch"]+[runs[t]["provenance"]["dependencies"]["torch"] for t in TASKS.values()],
        ["MuJoCo / MuJoCo Warp"]+[" / ".join(runs[t]["provenance"]["dependencies"][k] for k in ("mujoco","mujoco-warp")) for t in TASKS.values()],
        ["mjlab / Warp"]+[" / ".join(runs[t]["provenance"]["dependencies"][k] for k in ("mjlab","warp-lang")) for t in TASKS.values()]
    ],[5.6,5.4,5.4])
    report.paragraph("发布方的原始硬件型号未在其检查点中记录。两种策略的成绩均在本次配对评估环境中实测。各次训练的依赖版本与源码提交号可在 provenance.json 中查阅。")
    if all((results/t/"replay"/"selection.json").is_file() for t in TASKS.values()):
        replay_examples(report,results,groups)
    (out/"复现结果.md").write_text("\n".join(report.lines)+"\n", encoding="utf-8")
    if doc is not None:
        doc.save(out/"官方配置复现实验报告.docx")
    print(out/"复现结果.md")


if __name__ == "__main__":
    main()
