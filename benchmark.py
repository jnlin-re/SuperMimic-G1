"""Benchmark ONNX policy calls, then run any bundled MuJoCo clips at 50 Hz."""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


def quat_conj_np(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def compute_mpjpe_local_m(pred_14: np.ndarray, gt_14: np.ndarray) -> float:
    p_rel = pred_14 - pred_14[0:1]
    g_rel = gt_14 - gt_14[0:1]
    return float(np.mean(np.linalg.norm(p_rel - g_rel, axis=-1)))


def eval_survival_ref_aware(z: float, post_g: np.ndarray, ref_z: float, ref_g: np.ndarray) -> bool:
    min_z_ok = (ref_z - 0.22) if ref_z < 0.44 else max(0.28, ref_z - 0.25)
    ori_ok = (post_g[2] < -0.40) or (float(np.dot(post_g, ref_g)) > 0.48)
    return bool((z >= min_z_ok) and ori_ok)


def read_rss_mib() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        return None


def build_session(onnx_path: Path, ep: str, threads: int) -> tuple[ort.InferenceSession, float]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    provs = (
        ["SpaceMITExecutionProvider", "CPUExecutionProvider"]
        if ep == "spacemit"
        else ["CPUExecutionProvider"]
    )
    t0 = time.perf_counter_ns()
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=provs)
    load_ms = (time.perf_counter_ns() - t0) / 1e6
    if provs[0] not in sess.get_providers():
        raise RuntimeError(f"{provs[0]} is unavailable, active providers: {sess.get_providers()}")
    if ep == "spacemit":
        sess.disable_fallback()
    return sess, load_ms


def benchmark_ep_config(
    onnx_path: Path,
    ep: str,
    threads: int,
    obs_pool: np.ndarray,
    goal_pool: np.ndarray,
    pt_act_pool: np.ndarray,
    warmup: int = 30,
    iters: int = 240,
) -> dict[str, Any]:
    sess, load_ms = build_session(onnx_path, ep, threads)
    n_pool = len(obs_pool)

    # Compare outputs on the same inputs used by the PyTorch exporter.
    k3_acts = np.zeros_like(pt_act_pool)
    for i in range(n_pool):
        k3_acts[i] = sess.run(
            None,
            {"obs_hist": obs_pool[i : i + 1], "goal": goal_pool[i : i + 1]},
        )[0][0]
    if not np.isfinite(k3_acts).all():
        raise ValueError("Non-finite policy output")
    diff = np.abs(k3_acts - pt_act_pool)
    max_abs_diff = float(np.max(diff))
    mean_abs_diff = float(np.mean(diff))
    flat_k3 = k3_acts.reshape(-1).astype(np.float64)
    flat_pt = pt_act_pool.reshape(-1).astype(np.float64)
    cos_sim = float(
        np.dot(flat_k3, flat_pt) / (np.linalg.norm(flat_k3) * np.linalg.norm(flat_pt) + 1e-12)
    )

    # Warmup
    for i in range(warmup):
        j = i % n_pool
        _ = sess.run(None, {"obs_hist": obs_pool[j : j + 1], "goal": goal_pool[j : j + 1]})

    # Timed inference loop
    lats = np.zeros(iters, dtype=np.float64)
    for i in range(iters):
        j = i % n_pool
        obs_in = obs_pool[j : j + 1]
        goal_in = goal_pool[j : j + 1]
        t0 = time.perf_counter_ns()
        _ = sess.run(None, {"obs_hist": obs_in, "goal": goal_in})
        lats[i] = (time.perf_counter_ns() - t0) / 1e6

    mean_ms = float(np.mean(lats))
    p50_ms = float(np.percentile(lats, 50))
    p95_ms = float(np.percentile(lats, 95))
    p99_ms = float(np.percentile(lats, 99))
    p999_ms = float(np.percentile(lats, 99.9))
    max_ms = float(np.max(lats))
    miss_20ms = float(np.mean(lats > 20.0) * 100.0)
    miss_10ms = float(np.mean(lats > 10.0) * 100.0)

    rec = {
        "ep": "SpaceMITExecutionProvider" if ep == "spacemit" else "CPUExecutionProvider",
        "ep_short": ep,
        "threads": threads,
        "load_ms": round(load_ms, 2),
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "p999_ms": round(p999_ms, 4),
        "max_ms": round(max_ms, 4),
        "jitter_p99_p50_ms": round(p99_ms - p50_ms, 4),
        "effective_hz": round(1000.0 / mean_ms, 1),
        "deadline_20ms_miss_pct": round(miss_20ms, 3),
        "deadline_10ms_miss_pct": round(miss_10ms, 3),
        "parity_max_abs_diff_vs_pytorch": round(max_abs_diff, 6),
        "parity_mean_abs_diff_vs_pytorch": round(mean_abs_diff, 6),
        "parity_cosine_sim_vs_pytorch": round(cos_sim, 7),
        "rss_mib": read_rss_mib(),
    }
    print(
        f"  [{ep:8s} {threads}T] P50={rec['p50_ms']:6.3f} ms | P99={rec['p99_ms']:6.3f} ms | "
        f"{rec['effective_hz']:6.1f} Hz | miss@20ms={rec['deadline_20ms_miss_pct']:.2f}% | "
        f"max_diff={rec['parity_max_abs_diff_vs_pytorch']:.2e} | cos={rec['parity_cosine_sim_vs_pytorch']:.6f}",
        flush=True,
    )
    return rec


def run_closed_loop_clip(
    model,
    data,
    infer,
    clip_npz_path: Path,
    meta: dict[str, Any],
) -> dict[str, Any]:
    import mujoco

    d = np.load(clip_npz_path)
    T = int(d["T"])
    joint_pos = d["joint_pos"]
    joint_vel = d["joint_vel"]
    root_pos = d["root_pos"]
    root_quat = d["root_quat"]
    root_lin_vel = d["root_lin_vel"]
    root_ang_vel = d["root_ang_vel"]
    tracked14_pos = d["tracked14_pos"]
    goal_feat_68 = d["goal_feat_68"]
    d.close()
    T_goal = len(goal_feat_68)

    default_angles = np.array(meta["default_angles"], dtype=np.float64)
    act_scale = np.array(meta["act_scale"], dtype=np.float64)
    joint_to_ctrl = np.array(meta["joint_to_ctrl"], dtype=np.int64)
    body14_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in meta["tracked_bodies"]
    ]
    if min(body14_ids) < 0:
        raise ValueError(f"Missing tracked bodies: {body14_ids}")

    # MuJoCo free-joint angular velocity is expressed in the body frame.
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = root_pos[0].copy()
    data.qpos[3:7] = root_quat[0] / (np.linalg.norm(root_quat[0]) + 1e-12)
    data.qpos[7:36] = joint_pos[0].copy()
    data.qvel[0:3] = root_lin_vel[0].copy()
    ang_b0 = quat_to_rotmat_np(quat_conj_np(data.qpos[3:7])) @ root_ang_vel[0]
    data.qvel[3:6] = ang_b0
    data.qvel[6:35] = joint_vel[0].copy()
    mujoco.mj_forward(model, data)

    def _obs_terms():
        q_rel = (data.qpos[7:36] - default_angles).astype(np.float32)
        dq = data.qvel[6:35].astype(np.float32)
        ang_b = data.qvel[3:6].astype(np.float32)
        rq = data.qpos[3:7].copy()
        rq /= np.linalg.norm(rq) + 1e-12
        g_b = (quat_to_rotmat_np(quat_conj_np(rq)) @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
        return q_rel, dq, ang_b, g_b

    q_rel0, dq0, ang_b0_f, g_b0 = _obs_terms()
    hist_q = deque([q_rel0.copy() for _ in range(10)], maxlen=10)
    hist_dq = deque([dq0.copy() for _ in range(10)], maxlen=10)
    hist_ang = deque([ang_b0_f.copy() for _ in range(10)], maxlen=10)
    hist_g = deque([g_b0.copy() for _ in range(10)], maxlen=10)
    hist_act = deque([np.zeros(29, dtype=np.float32) for _ in range(10)], maxlen=10)
    last_act = np.zeros(29, dtype=np.float32)

    qpos_traj = np.zeros((T, model.nq), dtype=np.float64)
    policy_ms = np.zeros(T, dtype=np.float32)
    physics_ms = np.zeros(T, dtype=np.float32)
    mpjpe_mm = np.zeros(T, dtype=np.float32)
    up_seq = np.zeros(T, dtype=np.bool_)

    # Term-major layout, oldest to newest within each term.
    obs_930 = np.empty((1, 930), dtype=np.float32)

    for t in range(T):
        q_rel, dq, ang_b, g_b = _obs_terms()
        hist_q.append(q_rel)
        hist_dq.append(dq)
        hist_ang.append(ang_b)
        hist_g.append(g_b)
        hist_act.append(last_act.copy())

        obs_930[0, 0:290] = np.concatenate(list(hist_q))
        obs_930[0, 290:580] = np.concatenate(list(hist_dq))
        obs_930[0, 580:610] = np.concatenate(list(hist_ang))
        obs_930[0, 610:640] = np.concatenate(list(hist_g))
        obs_930[0, 640:930] = np.concatenate(list(hist_act))

        tf_idx = [min(t + k, T_goal - 1) for k in range(10)]
        goal_680 = goal_feat_68[tf_idx].reshape(1, 680).astype(np.float32)

        tp0 = time.perf_counter_ns()
        act = infer(obs_930, goal_680)[0].astype(np.float64)
        policy_ms[t] = (time.perf_counter_ns() - tp0) / 1e6
        if not np.isfinite(act).all():
            raise ValueError(f"Non-finite action at frame {t}")
        last_act = act.astype(np.float32)

        q_target = default_angles + act_scale * act
        data.ctrl[joint_to_ctrl] = q_target

        ts0 = time.perf_counter_ns()
        mujoco.mj_step(model, data, 4)
        physics_ms[t] = (time.perf_counter_ns() - ts0) / 1e6

        qpos_traj[t] = data.qpos.copy()
        err_m = compute_mpjpe_local_m(data.xpos[body14_ids], tracked14_pos[t])
        mpjpe_mm[t] = err_m * 1000.0
        z = float(data.qpos[2])
        _, _, _, post_g = _obs_terms()
        up_seq[t] = eval_survival_ref_aware(z, post_g, float(root_pos[t, 2]), goal_feat_68[t, 58:61])

    return {
        "qpos": qpos_traj,
        "policy_ms": policy_ms,
        "physics_ms": physics_ms,
        "mpjpe_mm": mpjpe_mm,
        "up": up_seq,
    }


def summarize(rollout):
    return {
        "mpjpe_mm": round(float(np.mean(rollout["mpjpe_mm"])), 2),
        "passed": bool(np.all(rollout["up"][-25:])),
        "inference_p50_ms": round(float(np.median(rollout["policy_ms"])), 4),
        "physics_p50_ms": round(float(np.median(rollout["physics_ms"])), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("bundle"))
    parser.add_argument("--spacemit", action="store_true", help="Also benchmark SpaceMIT EP on K3")
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    args = parser.parse_args()
    model_path = args.bundle / "policy.onnx"
    configs = [("cpu", [1, 4, 8])]
    if args.spacemit:
        import spacemit_ort  # noqa: F401  Registers the vendor provider.

        configs.insert(0, ("spacemit", [1, 2, 4, 8]))
    with np.load(args.bundle / "parity_vectors.npz") as vectors:
        obs, goal, action = (vectors[k] for k in ("obs_hist", "goal", "pt_action"))
    rows = [
        benchmark_ep_config(model_path, ep, n, obs, goal, action)
        for ep, counts in configs
        for n in counts
    ]
    target = configs[0][0]
    best = min((r for r in rows if r["ep_short"] == target), key=lambda r: r["p50_ms"])
    results = {"ort_version": ort.__version__, "scaling_sweep": rows, "selected": best}
    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.bundle / "simulation.json"
    if meta_path.exists():
        import mujoco

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model = mujoco.MjModel.from_xml_path(str(args.bundle / "g1.xml"))
        data = mujoco.MjData(model)
        session, _ = build_session(model_path, target, best["threads"])

        def infer(hist, command):
            return session.run(None, {"obs_hist": hist, "goal": command})[0]

        for i in range(25):
            j = i % len(obs)
            infer(obs[j : j + 1], goal[j : j + 1])
        results["mujoco_version"] = mujoco.__version__
        results["clips"] = {}
        trajectories = {}
        for slug, ref in meta["clips"].items():
            clip = args.bundle / "clips" / f"{slug}.npz"
            rollout = run_closed_loop_clip(model, data, infer, clip, meta)
            stats = summarize(rollout)
            stats["pytorch_mpjpe_mm"] = ref["mpjpe_mm"]
            stats["pytorch_passed"] = ref["passed"]
            results["clips"][slug] = stats
            print(slug, stats)
            for key, value in rollout.items():
                trajectories[f"{slug}_{key}"] = value
        np.savez_compressed(args.out / "rollouts.npz", **trajectories)
    path = args.out / "summary.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
