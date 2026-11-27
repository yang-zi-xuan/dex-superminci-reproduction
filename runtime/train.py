"""用官方检查点中的配置，从随机权重重跑发布版训练，并保存复现证据。"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import sys
import time
from dataclasses import fields
from pathlib import Path

import dex_supermimic
import numpy as np
import torch
import warp as wp
from dex_supermimic.rl.dex_supermimic.config import DexSuperMimicCfg
from dex_supermimic.rl.dex_supermimic.runner import DexSuperMimicRunner
from mjlab.envs import ManagerBasedRlEnv

TASKS = {
    "hand2-reorient": "1a057c321872e6c73b62a92ee62f6f5d2c447fa2b7685d89e1129c348be61fdc",
    "hand2-pen-spin": "195dfd8aad944cd2c61e26fae7b899ce1c8a1a6db7231af127dc83084d5c8d7a",
}


class ReachedReleaseCheckpoint(Exception):
    """已到达官方保存轮数，结束长课程计划的复现。"""


def write_json(path, data):
    # 先写临时文件，再替换目标，避免中断时留下半份运行记录。
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def verified_release(args):
    # 只反序列化已经与发布文件校验值匹配的检查点；仅用其中的配置和元数据。
    with args.official.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != TASKS[args.task]:
        raise ValueError(f"官方权重校验失败：{digest}")
    payload = torch.load(args.official, map_location="cpu", weights_only=False)
    config = dict(payload["config"])
    if (config.get("task", "hand2-reorient") != args.task
            or not 0 < payload["iteration"] <= config["max_iterations"]):
        raise ValueError("官方任务或训练轮数与检查点不符")
    if config.get("checkpoint") or config.get("model_checkpoint"):
        raise ValueError("发布配置使用了额外的初始化权重")
    return config, digest, payload.get("reference_signature"), payload["sim_steps"], payload["iteration"]


def training_config(args, official):
    # 从检查点恢复训练设置，显式更改日志后端、设备编号和参考轨迹目录。
    # 缩小网络、步数和环境数量的设置只在冒烟验证模式下启用。
    values = dict(official)
    supported = {field.name for field in fields(DexSuperMimicCfg)}
    if extra := values.keys() - supported:
        raise ValueError(f"当前源码不认识发布配置字段：{sorted(extra)}")
    values.update(logger="tensorboard", wandb_mode=None, device="cuda:0")
    if args.task == "hand2-pen-spin":
        values["clips_root"] = str(args.clips.resolve())
    if args.smoke:
        values.update(num_envs=32, max_iterations=3, buffer_steps=64, warmup_steps=16,
                      wm_only_iters=1, wm_window=4, wm_batches=1, wm_batch=64, wm_hidden=(128, 128),
                      pi_batch=64, horizon=4, max_horizon=4, critic_epochs=1, critic_minibatches=2,
                      compile=False, compile_policy=False, save_interval=3, log_interval=1)
    return DexSuperMimicCfg(**values)


def build_environment(cfg):
    # 两个发布版本的环境构造接口不同。早期方块版本固定使用 Wuji Hand 2。
    if hasattr(cfg, "task"):
        from dex_supermimic.tasks.dex_reorient.config.task import make_env_cfg

        settings = make_env_cfg(cfg.num_envs, cfg.control_hz, task=cfg.task,
                                recipe_path=cfg.recipe_path, clips_root=cfg.clips_root)
    else:
        from dex_supermimic.tasks.dex_reorient.config.wuji_hand2.task import make_env_cfg

        settings = make_env_cfg(cfg.num_envs, cfg.control_hz)
    settings.seed = cfg.seed
    settings.auto_reset = False
    return ManagerBasedRlEnv(settings, device=cfg.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("需分配一张 CUDA 卡")
    if limit := os.getenv("COURSE_TORCH_MEMORY_GIB"):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(float(limit) * 2**30 / total)

    official, digest, reference_signature, expected_steps, release_iteration = verified_release(args)
    cfg = training_config(args, official)
    target_iteration = cfg.max_iterations if args.smoke else release_iteration
    if target_iteration < cfg.max_iterations and target_iteration % cfg.save_interval:
        raise ValueError("官方检查点不在发布版保存周期上")
    args.output.mkdir(parents=True, exist_ok=False)
    # 同时保存发布配置和实际运行配置，便于逐项复核复现条件及差异。
    write_json(args.output / "official_config.json", official)
    write_json(args.output / "config.json", cfg.to_dict())
    write_json(args.output / "provenance.json", {
        "task": args.task, "source_commit": args.source_commit,
        "imported_source": dex_supermimic.__file__, "official_sha256": digest,
        "official_reference_signature": reference_signature,
        "official_sim_steps": expected_steps, "smoke": args.smoke,
        "target_iteration": target_iteration,
        "python": sys.version, "cuda_runtime": torch.version.cuda,
        "dependencies": {name: importlib.metadata.version(name) for name in (
            "torch", "mujoco", "mujoco-warp", "warp-lang", "mjlab", "numpy", "tensordict", "tensorboard"
        )},
        "differences": {key: {"official": official.get(key), "run": value}
                        for key, value in cfg.to_dict().items() if json.dumps(official.get(key)) != json.dumps(value)},
    })
    # 复用发布版 CLI 的初始化顺序和主要训练循环。
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    wp.set_device(cfg.device)
    started = time.perf_counter()
    env = build_environment(cfg)
    runner = None
    try:
        # 创建全新的 Actor、世界模型和 Critic。发布检查点只提供配置与校验数据。
        runner = DexSuperMimicRunner(env, cfg, args.output)
        if getattr(runner.mdp, "reference_signature", None) != reference_signature:
            raise ValueError("训练参考张量与官方权重记录的 SHA-256 不一致")
        # 在首次参数更新前保存随机初始化权重，供训练结束后的参数变化校验。
        runner.save(args.output / "model_initial.pt")
        save_checkpoint = runner.save

        def save_and_stop(path, next_iteration=None):
            save_checkpoint(path, next_iteration)
            if next_iteration == target_iteration and target_iteration < cfg.max_iterations:
                # 方块官方权重是 320,000 轮课程中的第 8,000 轮。
                # 先按原版保存，再结束循环，保留训练环境用到的原课程总步数。
                os.link(path, args.output / "model_final.pt")
                raise ReachedReleaseCheckpoint

        runner.save = save_and_stop
        with (args.output / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as lines:
            log_scalars = runner.writer.log_scalars

            def record(metrics, iteration):
                log_scalars(metrics, iteration)
                # 在保留 TensorBoard 数据的同时，逐行输出可直接用于绘图的 JSON 记录。
                row = {key: value if math.isfinite(value) else None for key, value in metrics.items()}
                row.setdefault("training/iteration", iteration)
                lines.write(json.dumps(row, allow_nan=False) + "\n")

            runner.writer.log_scalars = record
            try:
                # 上游训练器交替执行仿真采样、世界模型监督和基于想象轨迹的策略更新。
                runner.learn()
            except ReachedReleaseCheckpoint:
                pass
        initial = torch.load(args.output / "model_initial.pt", map_location="cpu", weights_only=False)
        final = torch.load(args.output / "model_final.pt", map_location="cpu", weights_only=False)
        # 比较可训练参数，确认三个模型发生了有效的数值更新。
        changes = {
            name: max(float((final["modules"][name][key] - initial["modules"][name][key]).abs().max())
                      for key, _ in runner.modules()[name].named_parameters())
            for name in ("actor", "wm", "critic")
        }
        if final["iteration"] != target_iteration or (not args.smoke and final["sim_steps"] != expected_steps):
            raise RuntimeError("最终检查点的轮数或仿真采样量与目标不符")
        if not all(math.isfinite(v) and v > 0 for v in changes.values()):
            raise RuntimeError(f"训练后参数更新校验失败：{changes}")
        write_json(args.output / "training_summary.json", {
            "task": args.task, "seed": cfg.seed, "iterations": final["iteration"],
            "sim_steps": final["sim_steps"], "training_seconds": final["wall_seconds"],
            "process_seconds": time.perf_counter() - started,
            "max_reserved_torch_mib": torch.cuda.max_memory_reserved() / 2**20,
            "max_parameter_change": changes,
            "cuda_device": os.environ["CUDA_VISIBLE_DEVICES"], "gpu": torch.cuda.get_device_name(0),
        })
    finally:
        if runner is not None:
            runner.close()
        env.close()


if __name__ == "__main__":
    main()
