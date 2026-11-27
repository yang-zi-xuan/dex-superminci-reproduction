"""Paired release-checkpoint evaluation in the simulator used for official-aligned retraining."""

import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import platform
import json
from pathlib import Path
import random

import dex_supermimic
import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply, quat_error_magnitude, quat_mul
from dex_supermimic.rl.dex_supermimic.common import RunningNorm
from dex_supermimic.rl.dex_supermimic.networks import Actor

SEED = 20261124
REVISIONS = {
    "hand2-reorient": "1fe2d744892debd05f6eb8034509cb5873f14ff1",
    "hand2-pen-spin": "9d70d45501b82ddf0a2d715c05e1d2f3db271979",
}
SOURCE_HASHES = {
    "hand2-reorient": "8266ecc14478ed43224a6d891820c972aaae01b7c45c4a5fbc4ec06ef7dc2d44",
    "hand2-pen-spin": "64da8fb76fc39458d4bc3cdcd04c7552d85d073d35b6aa5b3a5d09b756aec122",
}
OFFICIAL_SHA = {
    "hand2-reorient": (
        "1a057c321872e6c73b62a92ee62f6f5d2c447fa2b7685d89e1129c348be61fdc",  # original v1
        "269144cc63858d04730f89a856ccadbc9a8a9a7a7961a21f993ff5aee03f1497",  # v2 metadata repack
    ),
    "hand2-pen-spin": ("195dfd8aad944cd2c61e26fae7b899ce1c8a1a6db7231af127dc83084d5c8d7a",),
}


def release_source_hash():
    # 仅排除新增的整行课程注释，其他字节参与原发布版指纹验证。
    pkg = Path(dex_supermimic.__file__).resolve().parent
    digest = hashlib.sha256()
    for src in sorted(pkg.rglob("*.py"), key=lambda path: path.relative_to(pkg).parts):
        digest.update(src.relative_to(pkg).as_posix().encode() + bytes(1))
        lines = src.read_bytes().replace(b"\r\n", b"\n").splitlines(keepends=True)
        upstream_bytes = b"".join(
            line for line in lines if not line.lstrip().startswith(b"# [coursework-zh] ")
        )
        digest.update(hashlib.sha256(upstream_bytes).digest())
    return digest.hexdigest()


PEN_SIGNATURE = "a6c40b009d7a23993c3d89330aacf86c87f934bccf8a0c869ea335c224ed5d5a"
PEN_CLIPS = [f"03_continuous_multi_axis/clip_{i:03d}" for i in range(1, 10)]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def load_actor(path, task, hz, dim, device, expected_sha):
    file_hash = sha(path)
    if expected_sha and expected_sha.lower() != file_hash:
        raise ValueError("Checkpoint SHA-256 mismatch")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    # 早期检查点没有 task 字段，上游将其解释为 Hand 2 方块任务。
    if ck["config"].get("task", "hand2-reorient") != task or ck["config"]["control_hz"] != hz:
        raise ValueError("Checkpoint task or control rate mismatches evaluation")
    actor = Actor(dim)
    if not isinstance(actor.norm, RunningNorm):
        raise RuntimeError("Release Actor with RunningNorm required. Check PYTHONPATH.")
    # 评估只调用 Actor。完整载入权重与 RunningNorm 的观测统计量。
    actor.load_state_dict(ck["modules"]["actor"], strict=True)
    signature = ck.get("reference_signature")
    if task == "hand2-pen-spin" and signature != PEN_SIGNATURE:
        raise ValueError(f"Checkpoint reference signature {signature} differs from all nine official clips.")
    return actor.eval().to(device), dict(
        sha256=file_hash,
        iteration=ck["iteration"],
        format_version=ck["format_version"],
        reference_signature=signature,
        obs_dim=dim,
        normalizer=type(actor.norm).__name__,
    )


def cube_sequence():
    # 为每个方块场景预生成独立的单位四元数序列，两种策略按相同顺序取目标。
    # 每个场景使用自己的游标，其他场景的完成时刻不会影响本场景。
    values = []
    for case in range(64):
        rng = random.Random(SEED + case)
        q = np.array([[rng.gauss(0, 1) for _ in range(4)] for _ in range(32)])
        values.append(q / np.linalg.norm(q, axis=1, keepdims=True))
    return np.asarray(values, dtype=np.float32)


def install_goals(env, cmd):
    goals = torch.tensor(cube_sequence(), device=env.device)
    cursor = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def sample(ids):
        # 重置后先刷新腕部标签的运动学，再将相对姿态目标转到世界坐标系。
        if (cursor[ids] == 0).any():
            env.scene.write_data_to_sim()
            env.sim.forward()
        tag = cmd.robot.data.site_pose_w[ids, cmd.tag_site_id, 3:7]
        cmd.goal_quat_w[ids] = quat_mul(tag, goals[ids, cursor[ids] % goals.shape[1]])
        cursor[ids] += 1

    cmd._sample_goal_in_world = sample
    return goals


def centered_reset(env, env_ids, **unused):
    from dex_supermimic.tasks.pen_spin.mdp.events import apply_reference_state

    # 两种策略都按固定顺序回放九个片段，从参考首帧姿态开始并预留一秒准备。
    cmd = env.command_manager.get_term("motion")
    cmd.prepare_reset(env_ids)
    cmd.trajectory_ids[env_ids] = env_ids
    cmd.time_steps[env_ids] = -50
    cmd._episode_start_steps[env_ids] = -50
    apply_reference_state(env, env_ids, cmd)


def pen_target(cmd):
    # 参考笔位姿以手腕为坐标系，评分需要与世界坐标系下的实际笔位姿比较。
    wrist, ref = cmd.wrist_pose_w, cmd.object_pose
    return wrist[:, :3] + quat_apply(wrist[:, 3:], ref[:, :3]), quat_mul(wrist[:, 3:], ref[:, 3:])


def reference_hash(cmd):
    h = hashlib.sha256()
    for key in ("joint_pos", "object_pose", "link_pos"):
        h.update(cmd._frames[key].cpu().numpy().tobytes())
    h.update(cmd.group.trajectory_end.cpu().numpy().tobytes())
    return h.hexdigest()


def initial_state(env, target, output):
    # 导出物理状态、首帧观测及目标，逐场计算指纹，供配对脚本检查。
    fields = {k: getattr(env.sim.data, k) for k in ["qpos", "qvel", "mocap_pos", "mocap_quat"]}
    fields.update(observation=env.obs_buf["policy"], target=target)
    arrays = {k: v.cpu().numpy().copy() for k, v in fields.items()}
    np.savez_compressed(output / "starts.npz", **arrays)
    data = np.concatenate([v.reshape(env.num_envs, -1) for v in arrays.values()], axis=1)
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in data]


def pose_errors(obj, pos, quat, cube):
    diff = obj.root_link_pos_w - pos
    if cube:
        # 方块评分关注完整三维姿态，使用两个旋转之间的最短夹角。
        return (
            quat_error_magnitude(obj.root_link_quat_w, quat).rad2deg(),
            diff.norm(dim=-1) * 0,
            diff[:, 2] * 0,
        )
    axis = torch.zeros_like(diff)
    axis[:, 0] = 1
    # 转笔比较实际和参考的长轴方向，不计绕笔轴的自转。中心误差用厘米表示。
    cosine = (quat_apply(obj.root_link_quat_w, axis) * quat_apply(quat, axis)).sum(-1)
    return cosine.clamp(-1, 1).acos().rad2deg(), diff.norm(dim=-1) * 100, diff[:, 2]


def replay_frame(env, ids, pos, quat):
    return {
        k: v[ids].cpu().numpy().copy()
        for k, v in [
            ("qpos", env.sim.data.qpos),
            ("mocap_pos", env.sim.data.mocap_pos),
            ("mocap_quat", env.sim.data.mocap_quat),
            ("target_pos", pos),
            ("target_quat", quat),
        ]
    }


@torch.no_grad()
def score(args, env, cube):
    root = args.output
    n, hz = env.num_envs, round(1 / env.step_dt)
    cmd = env.command_manager.get_term("reorient_command" if cube else "motion")
    goal_sequence = install_goals(env, cmd) if cube else None
    obs, _ = env.reset(seed=SEED)
    if cube:
        tag = cmd.robot.data.site_pose_w[:, cmd.tag_site_id, 3:7]
        assert torch.allclose(cmd.goal_quat_w, quat_mul(tag, goal_sequence[:, 0]), atol=2e-5)
        np.save(root / "goals_wxyz_tag.npy", goal_sequence.cpu().numpy())
    else:
        assert reference_hash(cmd) == PEN_SIGNATURE
        if not torch.equal(cmd.trajectory_ids, torch.arange(n, device=env.device)):
            raise ValueError("Clip enumeration mismatch")
        for clip, length in zip(PEN_CLIPS, cmd.trajectory_lengths.tolist(), strict=True):
            with np.load(args.clips / (clip + ".npz")) as f:
                assert len(f["reference_qpos"]) == length
        target, _ = pen_target(cmd)
        assert torch.allclose(env.scene["object"].data.root_link_pos_w, target, atol=2e-5)
    with torch.random.fork_rng(devices=[]):
        # 重复加载权重并核对首帧动作，以检查恢复过程的可重复性。
        policy, ck = load_actor(
            args.checkpoint, args.task, hz, obs["policy"].shape[1], env.device, args.expected_sha
        )
        copy, _ = load_actor(
            args.checkpoint, args.task, hz, obs["policy"].shape[1], env.device, args.expected_sha
        )
        assert torch.equal(policy(obs["policy"]), copy(obs["policy"]))
    hashes = initial_state(env, cmd.goal_quat_w if cube else cmd.object_pose, root)
    # 保存每个控制步的回报和误差，供后续在双方共同时间窗上比较。
    obj = env.scene["object"].data
    live = np.ones(n, dtype=bool)
    traces = [[] for _ in range(n)]
    reasons = [""] * n
    first_drop = np.zeros(n, dtype=int)
    goals = np.zeros(n, dtype=int)
    ceiling = hz * 10 if cube else max(cmd.trajectory_lengths.tolist()) + 52
    rec_ids = [0] if cube else list(range(n))
    frames = []
    if args.record:
        p, q = (obj.root_link_pos_w, cmd.goal_quat_w) if cube else pen_target(cmd)
        frames.append(replay_frame(env, rec_ids, p, q))
        mujoco.mj_saveModel(env.sim.mj_model, str(root / "scene.mjb"))
    for t in range(1, ceiling + 1):
        if cube:
            # 环境在命中后可能立即换目标，因此使用这次动作执行前的目标评分。
            requested = cmd.goal_quat_w.clone()
        obs, rew, term, trunc, _ = env.step(policy(obs["policy"]))
        native = (term | trunc).cpu().numpy()
        p, q = (obj.root_link_pos_w, requested) if cube else pen_target(cmd)
        angle, cm, dz = pose_errors(obj, p, q, cube)
        vals = torch.stack([rew, angle, cm, dz], -1).cpu().numpy()
        if not np.isfinite(vals[live]).all():
            raise ValueError("Nonfinite state in active trajectory")
        if cube:
            goals[live] += cmd.success_achieved.cpu().numpy()[live]
            drop = env.termination_manager.get_term("cage_drop").cpu().numpy()
            flags = [("drop", drop), ("timeout", trunc.cpu().numpy()), ("other", term.cpu().numpy())]
        else:
            # 笔中心低于参考中心 8 cm 时记录掉落；仍按上游结束条件统计片段时长。
            drop = vals[:, 3] < -0.08
            flags = [
                (name, env.termination_manager.get_term(name).cpu().numpy())
                for name in ["unstable", "reference_end", "time_out"]
            ]
        if args.record:
            frames.append(replay_frame(env, rec_ids, p, q))
        for i in np.flatnonzero(live):
            traces[i].append(vals[i].tolist())
            if drop[i] and not first_drop[i]:
                first_drop[i] = t
            if native[i] or t == ceiling:
                reasons[i] = next(
                    (name for name, flags_i in flags if flags_i[i]), "horizon" if t == ceiling else "other"
                )
                live[i] = False
        if not live.any():
            break
        ids = (term | trunc).nonzero().flatten()
        if len(ids):
            # 重置已结束的并行环境以继续推进同批其他场景，live 掩码阻止重复计分。
            obs, _ = env.reset(env_ids=ids)
    rows = []
    for i, trace in enumerate(traces):
        vals = np.asarray(trace)
        r = dict(
            case_id=i,
            case_name=f"goal_sequence_{i:02d}" if cube else PEN_CLIPS[i],
            start_sha256=hashes[i],
            steps=len(vals),
            reason=reasons[i],
            first_drop_step=int(first_drop[i]),
            goals=int(goals[i]),
            angle_deg=vals[:, 1].mean(),
            return_sum=vals[:, 0].sum(),
        )
        if not cube:
            r.update(
                position_cm=vals[:, 2].mean(),
                completed_without_drop=int(reasons[i] == "reference_end" and not first_drop[i]),
            )
        rows.append(r)
        if args.record and i in rec_ids:
            j = rec_ids.index(i)
            arrays = {key: np.stack([v[key][j] for v in frames[: len(vals) + 1]]) for key in frames[0]}
            np.savez_compressed(
                root / f"replay_{i:02d}.npz",
                **arrays,
                case_id=i,
                task="cube" if cube else "pen",
                policy=args.label,
                case_name=r["case_name"],
                end_reason=reasons[i],
            )
    with (root / "episodes.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        root / "metrics_by_step.npz", **{f"case_{i:02d}": np.asarray(v) for i, v in enumerate(traces)}
    )

    def avg(key):
        return float(np.mean([row[key] for row in rows]))

    result = dict(
        task=args.task,
        policy=args.label,
        seed=SEED,
        n=n,
        control_hz=hz,
        checkpoint=ck,
        mean_steps=avg("steps"),
        mean_return=avg("return_sum"),
        mean_angle_deg=avg("angle_deg"),
        drop_rate=float(np.mean(first_drop > 0)),
        end_counts=dict(Counter(reasons)),
        source=REVISIONS[args.task],
        source_tree_sha256=release_source_hash(),
        runtime={
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            **{
                pkg: importlib.metadata.version(pkg)
                for pkg in ("mujoco", "mujoco-warp", "warp-lang", "mjlab", "numpy")
            },
        },
    )
    if cube:
        # 每场命中至少一个目标算成功，同时保留场内所有命中次数。
        result.update(
            success_rate=float(np.mean(goals > 0)),
            goals_total=int(goals.sum()),
            mean_goals=float(goals.mean()),
            threshold_rad=cmd.cfg.success_threshold,
            hold_steps=cmd.cfg.success_hold_steps,
        )
    else:
        result.update(
            native_completion_rate=reasons.count("reference_end") / n,
            no_drop_completion_rate=avg("completed_without_drop"),
            mean_position_cm=avg("position_cm"),
            drop_vertical_threshold_m=0.08,
            reference_signature=PEN_SIGNATURE,
        )
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["hand2-pen-spin", "hand2-reorient"], required=True)
    p.add_argument("--label", choices=["official", "retrained"], required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--expected-sha")
    p.add_argument("--clips", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    if release_source_hash() != SOURCE_HASHES[a.task]:
        raise RuntimeError(
            "Loaded package differs from the release source. Set PYTHONPATH to the pinned checkout."
        )
    actual_hash = sha(a.checkpoint)
    if a.label == "official":
        if actual_hash not in OFFICIAL_SHA[a.task] or (a.expected_sha and a.expected_sha != actual_hash):
            raise ValueError("File differs from the published checkpoint.")
        a.expected_sha = actual_hash
    elif actual_hash in OFFICIAL_SHA[a.task]:
        raise ValueError("The retrained checkpoint path points to published weights.")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one CUDA GPU before evaluation.")
    a.output.mkdir(parents=True, exist_ok=True)
    cube = a.task == "hand2-reorient"
    # 使用检查点记录的控制频率，本实验两项任务均为 50 Hz。
    hdr = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    hz = hdr["config"]["control_hz"]
    del hdr
    if cube:
        from dex_supermimic.tasks.dex_reorient.config.wuji_hand2.task import make_env_cfg

        cfg = make_env_cfg(64, hz, play=True)
    else:
        from dex_supermimic.tasks.pen_spin.task import make_env_cfg

        cfg = make_env_cfg(9, hz, play=True, clips_root=str(a.clips))
    cfg.seed = SEED
    cfg.auto_reset = False
    if cube:
        cfg.episode_length_s = 10
    else:
        cfg.events["reset_to_reference_state"].func = centered_reset
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        score(a, env, cube)
    finally:
        env.close()


if __name__ == "__main__":
    main()
