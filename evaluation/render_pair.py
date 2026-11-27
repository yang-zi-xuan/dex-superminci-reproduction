"""Render the retrained and released policies side by side from their scored MuJoCo poses."""

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

# 服务器安装 Mesa EGL 时，离屏渲染可用 CPU 完成。
mesa_vendor = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
if mesa_vendor.exists():
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(mesa_vendor))
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    os.environ.setdefault("LP_NUM_THREADS", "2")
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg  # noqa: E402  (EGL must be configured first)
import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

WIDTH, HEIGHT = 520, 352
HEADER, FOOTER = 52, 60


def read_cases(directory):
    with (directory / "episodes.csv").open(newline="") as f:
        return {int(r["case_id"]): r for r in csv.DictReader(f)}


def choose(rows, pen):
    # 方块预先固定第 0 场。转笔优先选自训策略无掉落且完整完成的场景，再按误差排序。
    if not pen:
        return 0, "pre-specified cube case 00"
    candidates = [r for r in rows.values() if int(r["completed_without_drop"])]
    if candidates:
        best = min(
            candidates, key=lambda r: (float(r["angle_deg"]), float(r["position_cm"]), int(r["case_id"]))
        )
        return int(best["case_id"]), "lowest full-clip shaft error among retrained drop-free completions"

    def progress(row):
        safe_steps = int(row["first_drop_step"]) - 1 if int(row["first_drop_step"]) else int(row["steps"])
        # 如果没有完整成功的转笔场景，则用无掉落的参考进度排序。
        # 去掉运动开始前的 49 个静止步，再用相应参考片段长度归一化。
        native_lengths = (970, 767, 1054, 1192, 960, 973, 1016, 996, 990)
        length = native_lengths[int(row["case_id"])] - 1
        return min(1.0, max(0.0, (safe_steps - 49) / length))

    best = max(rows.values(), key=lambda r: (progress(r), -float(r["angle_deg"]), -int(r["case_id"])))
    return int(best["case_id"]), "no retrained drop-free completion; highest drop-free reference progress"


def add_segment(scene, start, end, color):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.array([*color, 0.86], dtype=np.float32),
    )
    mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, 0.0018, start, end)


class Panel:
    def __init__(self, path, row, pen):
        self.row, self.pen = row, pen
        self.model = mj.MjModel.from_binary_path(str(path / "scene.mjb"))
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, WIDTH)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, HEIGHT)
        self.data = mj.MjData(self.model)
        i = int(row["case_id"])
        with np.load(path / f"replay_{i:02}.npz", allow_pickle=False) as f:
            self.trace = {k: f[k] for k in f.files}
        if (
            str(self.trace["case_name"]) != row["case_name"]
            or len(self.trace["qpos"]) != int(row["steps"]) + 1
        ):
            raise ValueError("Trace and selected score row disagree.")
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.lookat[:] = self.trace["target_pos"][0] - [0, 0, 0.015]
        self.cam.distance = 0.34 if pen else 0.32
        self.cam.azimuth, self.cam.elevation = 125, -38
        self.view = mj.Renderer(self.model, height=HEIGHT, width=WIDTH)

    def image(self, tick):
        t = min(tick, int(self.row["steps"]))
        # 从打分时记录的状态重建画面，只更新运动学以绘图，不重新运行策略或仿真步。
        for key in ["qpos", "mocap_pos", "mocap_quat"]:
            getattr(self.data, key)[:] = self.trace[key][t]
        mj.mj_forward(self.model, self.data)
        self.view.update_scene(self.data, camera=self.cam)
        axes = np.empty(9)
        mj.mju_quat2Mat(axes, self.trace["target_quat"][t].astype(float))
        axes = axes.reshape(3, 3)
        pos = self.trace["target_pos"][t]
        # 转笔用青色线标出参考笔轴，方块用三色坐标轴标出目标姿态。
        if self.pen:
            add_segment(
                self.view.scene, pos - 0.095 * axes[:, 0], pos + 0.095 * axes[:, 0], [0.08, 0.9, 0.91]
            )
        else:
            origin = pos + [0, 0, 0.065]
            for axis, color in zip(axes.T, np.eye(3)):
                add_segment(self.view.scene, origin, origin + 0.028 * axis, color)
        return Image.fromarray(self.view.render())

    def close(self):
        self.view.close()


def font(size):
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def verify_movie(path, expected, fps):
    # 解码整段成品，并核对帧数、帧率与画面尺寸。
    stream = imageio_ffmpeg.read_frames(str(path))
    try:
        meta = next(stream)
        count = sum(1 for _ in stream)
    finally:
        stream.close()
    if (
        count != expected
        or abs(meta["fps"] - fps) > 0.01
        or tuple(meta["size"]) != (2 * WIDTH, HEIGHT + HEADER + FOOTER)
    ):
        raise ValueError("Decoded length, rate or dimensions differ from the scheduled replay.")
    return {"decoded_frames": count, "fps": meta["fps"], "size": meta["size"]}


def render(official, retrained, output):
    summaries = [json.loads((p / "summary.json").read_text()) for p in [retrained, official]]
    a, b = summaries
    assert a["policy"] == "retrained" and b["policy"] == "official"
    assert a["task"] == b["task"] and a["source_tree_sha256"] == b["source_tree_sha256"]
    assert a["control_hz"] == b["control_hz"] == 50
    pen = a["task"] == "hand2-pen-spin"
    own, ref = read_cases(retrained), read_cases(official)
    i, criterion = choose(own, pen)
    assert own[i]["start_sha256"] == ref[i]["start_sha256"] and own[i]["case_name"] == ref[i]["case_name"]
    entries = [(retrained, own[i]), (official, ref[i])]
    panels = []
    output.mkdir(exist_ok=True, parents=True)
    small, big = font(14), font(21)
    n = max(int(r["steps"]) for _, r in entries)
    # 每两帧 50 Hz 控制记录取一帧，按 25 fps 原速播放，并保留最终状态。
    ticks = list(range(0, n + 1, 2))
    if ticks[-1] != n:
        ticks.append(n)
    fps = 25
    selection = {
        "task": a["task"],
        "case_id": i,
        "case_name": own[i]["case_name"],
        "selection": criterion,
        "native_control_hz": 50,
        "simulated_seconds": n / 50,
        "retrained": own[i],
        "official": ref[i],
        "checkpoints": {s["policy"]: s["checkpoint"]["sha256"] for s in summaries},
    }
    try:
        for path, row in entries:
            panels.append(Panel(path, row, pen))
        with tempfile.TemporaryDirectory(prefix=".render-", dir=output) as td:
            temporary = Path(td)
            video = temporary / "pair.mp4"
            writer = imageio_ffmpeg.write_frames(
                str(video),
                (2 * WIDTH, HEIGHT + HEADER + FOOTER),
                fps=fps,
                codec="libx264",
                pix_fmt_out="yuv420p",
                quality=8,
                macro_block_size=1,
                output_params=["-movflags", "+faststart"],
            )
            writer.send(None)
            # 封面从固定的早期时刻取帧，两侧示例保持时间对齐。
            poster_tick = min(80, ticks[-1])
            poster_tick = min(ticks, key=lambda t: abs(t - poster_tick))
            try:
                for t in ticks:
                    canvas = Image.new("RGB", (2 * WIDTH, HEIGHT + HEADER + FOOTER), (17, 26, 34))
                    draw = ImageDraw.Draw(canvas)
                    for j, ((_, r), panel, s) in enumerate(zip(entries, panels, summaries)):
                        x = j * WIDTH
                        canvas.paste(panel.image(t), (x, HEADER))
                        name = "Retrained" if j == 0 else "Official"
                        if pen:
                            complete = round(s["no_drop_completion_rate"] * s["n"])
                            name += f"  |  {complete}/{s['n']} drop-free completions"
                        draw.text((x + 14, 5), name, fill="white", font=big)
                        case = r["case_name"].split("/")[-1] if pen else f"cube case {i:02d}"
                        draw.text(
                            (x + 14, 30),
                            f"{case}    |    iteration {s['checkpoint']['iteration']}    |    1x",
                            fill="#a8c9d7",
                            font=small,
                        )
                        actual_t = min(t, int(r["steps"]))
                        if t > int(r["steps"]):
                            status = f"episode ended at {actual_t / 50:.2f} s; final frame held"
                        elif int(r["first_drop_step"]) and t >= int(r["first_drop_step"]):
                            status = f"drop at {int(r['first_drop_step']) / 50:.2f} s"
                        elif t == int(r["steps"]):
                            status = r["reason"].replace("_", " ")
                        else:
                            status = "first-frame hold" if pen and t < 49 else "tracking"
                        y = HEADER + HEIGHT + 6
                        draw.text(
                            (x + 14, y),
                            f"t = {actual_t / 50:.2f} s    |    {status}",
                            fill="white",
                            font=small,
                        )
                        legend = "Cyan line: reference shaft" if pen else "RGB axes: goal orientation"
                        draw.text((x + 14, y + 23), legend, fill="#9ec7d5", font=small)
                    draw.line((WIDTH - 1, 0, WIDTH - 1, canvas.height), fill="#50616c", width=2)
                    writer.send(np.asarray(canvas).tobytes())
                    if t == poster_tick:
                        canvas.save(temporary / "poster.png")
            finally:
                writer.close()
            # 核对临时成品后再发布，避免编码中断时覆盖可用的回放文件。
            selection["decoded"] = verify_movie(video, len(ticks), fps)
            os.replace(video, output / "paired.mp4")
            os.replace(temporary / "poster.png", output / "poster.png")
            (temporary / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
            os.replace(temporary / "selection.json", output / "selection.json")
    finally:
        for p in panels:
            p.close()
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path, required=True)
    p.add_argument("--retrained", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    render(a.official, a.retrained, a.output)
