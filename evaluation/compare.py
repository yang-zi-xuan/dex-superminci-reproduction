"""Build an auditable comparison of the published and retrained actors on identical cases."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def compare(official, retrained, output):
    dirs = {"official": official, "retrained": retrained}
    s = {k: json.loads((p / "summary.json").read_text()) for k, p in dirs.items()}
    rows = {k: read_rows(p / "episodes.csv") for k, p in dirs.items()}
    # 配对前核对两次评估的任务、源码与依赖，避免把环境差异当作策略差异。
    for key in ["task", "seed", "n", "control_hz", "source", "source_tree_sha256", "runtime"]:
        if s["official"][key] != s["retrained"][key]:
            raise ValueError(f"Mismatch in {key}")
    for k in dirs:
        assert s[k]["policy"] == k and s[k]["checkpoint"]["iteration"] == 8000
        assert s[k]["checkpoint"]["normalizer"] == "RunningNorm"
        assert len(rows[k]) == s[k]["n"]
    pen = s["official"]["task"] == "hand2-pen-spin"
    # 逐元素核对初始状态及方块目标，确保同编号场景的输入一致。
    inputs = ["starts.npz"] if pen else ["starts.npz", "goals_wxyz_tag.npy"]
    for name in inputs:
        a, b = [np.load(d / name, allow_pickle=False) for d in dirs.values()]
        if name.endswith(".npz"):
            with a, b:
                assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
        else:
            assert np.array_equal(a, b)
    paired = []
    with np.load(official / "metrics_by_step.npz") as aa, np.load(retrained / "metrics_by_step.npz") as bb:
        for i, (a, b) in enumerate(zip(rows["official"], rows["retrained"], strict=True)):
            assert a["case_id"] == b["case_id"] == str(i) and a["case_name"] == b["case_name"]
            assert a["start_sha256"] == b["start_sha256"]
            # 取双方最早的掉落或结束步（含该步）；掉落值为零时表示未掉落。
            n = min(int(r["first_drop_step"]) or int(r["steps"]) for r in [a, b])
            pair = {"case_id": i, "case_name": a["case_name"], "common_prefix_steps": n}
            for k, row, traces in [("official", a, aa), ("retrained", b, bb)]:
                data = traces[f"case_{i:02d}"]
                assert len(data) == int(row["steps"]) and np.isfinite(data).all()
                pair[k + "_steps"] = len(data)
                pair[k + "_first_drop_step"] = int(row["first_drop_step"])
                pair[k + "_reason"] = row["reason"]
                pair[k + "_common_angle_deg"] = float(data[:n, 1].mean())
                pair[k + "_common_position_cm"] = float(data[:n, 2].mean()) if pen else ""
                # 转笔要求无掉落且到达参考末帧；方块要求命中至少一个目标。
                pair[k + "_success"] = int(row["completed_without_drop"]) if pen else int(row["goals"]) > 0
            paired.append(pair)
    counts = {k: sum(int(r[k + "_success"]) for r in paired) for k in dirs}
    comp = {
        "task": s["official"]["task"],
        "matched_n": len(paired),
        "paired_starts_equal": True,
        "policies": s,
        "successful_cases": counts,
        # 先计算每个场景的时间窗均值，再对场景等权平均。
        "mean_common_prefix_angle_deg": {
            k: float(np.mean([r[k + "_common_angle_deg"] for r in paired])) for k in dirs
        },
    }
    if pen:
        comp["mean_common_prefix_position_cm"] = {
            k: float(np.mean([r[k + "_common_position_cm"] for r in paired])) for k in dirs
        }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "paired.csv").open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    (output / "comparison.json").write_text(json.dumps(comp, indent=2) + "\n")
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--official", type=Path, required=True)
    cli.add_argument("--retrained", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    compare(args.official, args.retrained, args.output)
