"""Fine-tune a 29-DoF G1 tracker using SuperMimic-Reproduced and 50 Hz clips.

The training loop is adapted from Yuxi Liu's MIT-licensed implementation.
Use trusted full training states, not policy-only weights, for warm starts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from dataclasses import asdict
from pathlib import Path, PurePosixPath

# Pin before importing torch, Warp or mjlab.
_preset = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d]
try:
    _ngpu = len(os.listdir("/proc/driver/nvidia/gpus"))
except OSError:
    _ngpu = 0
_avail = _preset if _preset else [str(i) for i in range(_ngpu)]
if "LOCAL_RANK" in os.environ and int(os.environ.get("LOCAL_WORLD_SIZE", "1")) <= len(_avail):
    os.environ["CUDA_VISIBLE_DEVICES"] = _avail[int(os.environ["LOCAL_RANK"])]
    os.environ["SM_GPU_PINNED"] = "1"
    try:
        cores = sorted(os.sched_getaffinity(0))
        n_local = int(os.environ["LOCAL_WORLD_SIZE"])
        per = len(cores) // n_local
        if per >= 2:
            r = int(os.environ["LOCAL_RANK"])
            os.sched_setaffinity(0, set(cores[r * per : (r + 1) * per]))
    except (AttributeError, OSError, ValueError):
        pass

import supermimic.envs.tracking_env_cfg as sm_env_cfg
import torch
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from supermimic.config import TrainConfig
from supermimic.data import recorder as sm_recorder
from supermimic.policy.nets import Critic
from supermimic.training.distributed import allreduce_mean, broadcast_params, finalize
from supermimic.training.loop import Trainer

# Cut replay sequences at non-finite or implausibly fast states.
_orig_write_rows = sm_recorder.ReplayRecorder._write_rows


def _safe_write_rows(self, ids: torch.Tensor, done_next: torch.Tensor) -> None:
    if ids.numel() > 0:
        s_sub = self.prev_s[ids]
        bad = (~torch.isfinite(s_sub).all(dim=-1)) | (s_sub[:, 36:].abs().amax(dim=-1) > 150.0)
        if bad.any():
            bad_ids = ids[bad]
            self.prev_s[bad_ids] = torch.nan_to_num(
                self.prev_s[bad_ids], nan=0.0, posinf=0.0, neginf=0.0
            ).clamp(-100.0, 100.0)
            self.prev_s[bad_ids, 2] = self.prev_s[bad_ids, 2].clamp(0.05, 2.5)
            self.prev_s[bad_ids, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.prev_s.device)
            self.pending_cut[bad_ids] = True
    _orig_write_rows(self, ids, done_next)


# Randomize the dynamics and use half-second bins without changing the reward.
_orig_make_env_cfg = sm_env_cfg.make_env_cfg

PARALLEL_ROD_JOINTS = (
    "waist_pitch_joint",
    "waist_roll_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
)


def _make_env_cfg(a: sm_env_cfg.SuperMimicEnvCfgArgs):
    cfg = _orig_make_env_cfg(a)
    if "motion" in cfg.commands:
        cfg.commands["motion"].bin_frames = 25

    if a.domain_randomization:
        ev = cfg.events
        # Moderate normal-ground foot friction [0.40, 1.20]
        ev["foot_friction"] = EventTermCfg(
            mode="reset",
            func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=sm_env_cfg.FOOT_GEOM_REGEX),
                "operation": "abs",
                "ranges": (0.40, 1.20),
                "shared_random": True,
            },
        )
        # Moderate encoder zero-offset bias (+-0.015 rad, close to upstream +-0.01 rad)
        ev["encoder_bias"] = EventTermCfg(
            mode="reset",
            func=dr.encoder_bias,
            params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.015, 0.015)},
        )
        # Moderate waist/ankle 4-bar parallel-rod reflected armature scaling [0.82, 1.22]
        ev["parallel_rod_armature"] = EventTermCfg(
            mode="startup",
            func=dr.joint_armature,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=PARALLEL_ROD_JOINTS),
                "operation": "scale",
                "ranges": (0.82, 1.22),
            },
        )
        # Mild Rucker-Wensing SPD link inertia & PD gain jitter
        ev["pseudo_inertia_dr"] = EventTermCfg(
            mode="startup",
            func=dr.pseudo_inertia,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "alpha_range": (-0.035, 0.035),
                "d_range": (-0.018, 0.018),
                "t_range": (-0.015, 0.015),
            },
        )
        ev["pd_gains_dr"] = EventTermCfg(
            mode="startup",
            func=dr.pd_gains,
            params={
                "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
                "kp_range": (0.90, 1.10),
                "kd_range": (0.90, 1.10),
                "operation": "scale",
            },
        )
    return cfg


def scheduled_lr(
    elapsed_s: float, budget_s: float, num_updates: int, peak_lr: float, final_ratio: float = 0.16
) -> float:
    # Smooth 80-update linear warmup after replay refill so fresh clip transitions settle into Adam moments
    if num_updates < 80:
        warm_frac = (num_updates + 1) / 80.0
        return peak_lr * (0.25 + 0.75 * warm_frac)
    frac = min(1.0, max(0.0, elapsed_s / max(budget_s, 1.0)))
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * frac))
    return peak_lr * (final_ratio + (1.0 - final_ratio) * cos_factor)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz-dir", type=Path, required=True)
    ap.add_argument("--warmstart", type=Path, required=True, help="Trusted full training state")
    ap.add_argument("--run-name", default="g1")
    ap.add_argument("--log-root", type=Path, default=Path("runs"))
    ap.add_argument("--out-ckpt", type=Path, default=Path("checkpoints/policy.pt"))
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--total-iters", type=int, default=50000)
    ap.add_argument("--max-minutes", type=float, default=60.5)
    args = ap.parse_args()

    if not args.warmstart.is_file() or not any(args.npz_dir.glob("*.npz")):
        ap.error("Supply a full checkpoint and a directory containing 50 Hz NPZ files")
    if args.max_minutes <= 0 or args.total_iters < 1:
        ap.error("Use a positive time budget and iteration limit")

    sm_recorder.ReplayRecorder._write_rows = _safe_write_rows
    sm_env_cfg.make_env_cfg = _make_env_cfg
    cfg = TrainConfig()
    cfg.run_name = args.run_name
    cfg.log_root = args.log_root
    cfg.data.npz_dir = args.npz_dir

    cfg.env.num_envs = args.num_envs
    cfg.env.episode_length_s = 12.0
    cfg.env.anchor_obs = False
    cfg.env.domain_randomization = True
    cfg.env.obs_noise = True
    cfg.env.action_noise_std = (
        0.08  # Close to upstream default 0.10 for active exploration of takeoff overshoot
    )
    # Allow all episodes to update the return bins.
    cfg.env.immune_probability = 0.0
    cfg.env.lie_probability = 0.0
    cfg.env.push_interval_s = None

    cfg.policy_trainer.batch_size = args.batch_size
    cfg.schedule.total_iterations = args.total_iters
    cfg.schedule.warmup_iterations = 150
    cfg.schedule.log_interval = 100
    cfg.schedule.checkpoint_interval = 1500
    cfg.schedule.max_hours = args.max_minutes / 60.0

    # Use the same base learning rate for all three optimizers.
    # Trainer.__init__ multiplies by sqrt(world_size) (= 2.0 on 4 GPUs) -> effective peak LR = 9.0e-5 -> 1.44e-5.
    cfg.wm_trainer.lr = 4.5e-5
    cfg.policy_trainer.lr = 4.5e-5
    cfg.policy_trainer.critic_lr = 4.5e-5
    cfg.schedule.lr_final_ratio = 0.16

    t_init0 = time.time()
    trainer = Trainer(cfg)

    warm_p = args.warmstart
    if trainer.is_main:
        print(f"Loading training state {warm_p}", flush=True)
    with torch.serialization.safe_globals([(PurePosixPath, "pathlib.PosixPath")]):
        ck = torch.load(warm_p, map_location=trainer.device, weights_only=True)
    trainer.wm.load_state_dict(ck["wm"])
    trainer.policy.load_state_dict(ck["policy"])
    critic_upgraded = Critic.upgrade_state_dict(ck["critic"])
    trainer.critic.load_state_dict(ck["critic"])
    optimizers = {"wm_opt": trainer.wm_trainer.opt, "policy_opt": trainer.policy_trainer.opt}
    if not critic_upgraded:
        optimizers["critic_opt"] = trainer.policy_trainer.critic_opt
    for key, opt in optimizers.items():
        if key in ck:
            opt.load_state_dict(ck[key])
        else:
            warnings.warn(f"Starting {key} without optimizer state")
    del ck
    for m in (trainer.wm, trainer.policy, trainer.critic):
        broadcast_params(m)
    trainer.iteration = 0
    trainer.num_updates = 0

    if trainer.is_main:
        ev_names = getattr(getattr(trainer.env, "event_manager", None), "active_terms", None)
        print(
            f"[START] world={trainer.world} budget={args.max_minutes} min clips={trainer.lib.num_clips} | "
            f"frames={trainer.lib.num_frames:,} | bins={trainer.lib.num_bins} | "
            f"eff_wm_lr={cfg.wm_trainer.lr:.2e} | eff_pi_lr={cfg.policy_trainer.lr:.2e} (1:1) | "
            f"push=None | custom_penalties=NONE | events={ev_names}",
            flush=True,
        )

    t_train0 = time.time()
    budget_s = args.max_minutes * 60.0
    sch = trainer.cfg.schedule
    env = trainer.env
    obs, _ = env.reset()
    start_iteration = trainer.iteration
    agg: dict[str, float] = {}
    agg_n = 0
    finished_returns: list[float] = []
    history_logs: list[dict] = []
    ema_ret: float | None = None
    best_ema_ret = -1e9

    def _models_all_finite() -> bool:
        for mod in (trainer.wm, trainer.policy, trainer.critic):
            for p in mod.parameters():
                if not torch.isfinite(p).all().item():
                    return False
        return True

    def _clone_cpu_sd(mod: torch.nn.Module) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    safe_snap = {
        "wm": _clone_cpu_sd(trainer.wm),
        "policy": _clone_cpu_sd(trainer.policy),
        "critic": _clone_cpu_sd(trainer.critic),
    }

    while trainer.iteration < sch.total_iterations:
        action = trainer.act(obs)
        action = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)
        obs, rew, term, tout, _ = env.step(action)
        if isinstance(obs, dict):
            obs = {
                k: torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) if torch.is_tensor(v) else v
                for k, v in obs.items()
            }
        rew = torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0)
        trainer.ep_reward_sum += rew
        trainer.ep_len += 1
        done = term | tout
        if done.any():
            ids = done.nonzero().squeeze(-1)
            lens = trainer.ep_len[ids]
            norm_ret = trainer.ep_reward_sum[ids] / (trainer.max_step_reward * lens.clamp_min(1))
            norm_ret = norm_ret[torch.isfinite(norm_ret) & (norm_ret > -5.0)]
            if norm_ret.numel() > 0:
                finished_returns.extend(norm_ret.tolist())
            trainer.ep_reward_sum[ids] = 0.0
            trainer.ep_len[ids] = 0.0
        trainer.iteration += 1

        if trainer.iteration - start_iteration >= sch.warmup_iterations:
            trainer._utd_acc += sch.updates_per_env_step
            while trainer._utd_acc >= 1.0:
                trainer._utd_acc -= 1.0
                elapsed_now = time.time() - t_train0
                lr_now = scheduled_lr(
                    elapsed_now, budget_s, trainer.num_updates, cfg.wm_trainer.lr, sch.lr_final_ratio
                )
                trainer.wm_trainer.set_lr(lr_now)
                trainer.policy_trainer.set_lr(lr_now)
                m_wm = trainer.wm_trainer.update(trainer.buffer)
                for _ in range(sch.policy_updates_per_wm_update):
                    m_pi = trainer.policy_trainer.update(trainer.buffer)

                local_ok = float(
                    math.isfinite(float(m_wm.get("loss", float("nan"))))
                    and math.isfinite(float(m_pi.get("imag_objective", float("nan"))))
                    and _models_all_finite()
                )
                global_ok = allreduce_mean(local_ok) if trainer.world > 1 else local_ok
                if global_ok < 0.999:
                    if trainer.is_main:
                        print(
                            f"[NAN-GUARD ROLLBACK at iter {trainer.iteration}] Restoring last finite snapshot",
                            flush=True,
                        )
                    trainer.wm.load_state_dict(
                        {k: v.to(trainer.device) for k, v in safe_snap["wm"].items()}
                    )
                    trainer.policy.load_state_dict(
                        {k: v.to(trainer.device) for k, v in safe_snap["policy"].items()}
                    )
                    trainer.critic.load_state_dict(
                        {k: v.to(trainer.device) for k, v in safe_snap["critic"].items()}
                    )
                    trainer.wm_trainer.opt.state.clear()
                    trainer.policy_trainer.opt.state.clear()
                    trainer.policy_trainer.critic_opt.state.clear()
                    for mod in (trainer.wm, trainer.policy, trainer.critic):
                        broadcast_params(mod)
                    continue

                trainer.num_updates += 1
                for k, v in m_wm.items():
                    agg[f"wm/{k}"] = agg.get(f"wm/{k}", 0.0) + float(v)
                for k, v in m_pi.items():
                    agg[f"policy/{k}"] = agg.get(f"policy/{k}", 0.0) + float(v)
                agg["lr"] = lr_now
                agg_n += 1

        if trainer.iteration % 250 == 0:
            local_ok = float(_models_all_finite())
            global_ok = allreduce_mean(local_ok) if trainer.world > 1 else local_ok
            if global_ok >= 0.999:
                safe_snap = {
                    "wm": _clone_cpu_sd(trainer.wm),
                    "policy": _clone_cpu_sd(trainer.policy),
                    "critic": _clone_cpu_sd(trainer.critic),
                }

        if trainer.iteration % sch.log_interval == 0:
            torch.cuda.synchronize()
            it = trainer.iteration
            elapsed = time.time() - t_train0
            if trainer.world > 1:
                tot = allreduce_mean(float(sum(finished_returns))) * trainer.world
                cnt = allreduce_mean(float(len(finished_returns))) * trainer.world
                tr = (tot / cnt) if cnt > 0 else float("nan")
            else:
                tr = (
                    (sum(finished_returns) / len(finished_returns))
                    if finished_returns
                    else float("nan")
                )

            if trainer.is_main:
                if math.isfinite(tr):
                    ema_ret = tr if ema_ret is None else (0.75 * ema_ret + 0.25 * tr)
                total_steps = it * trainer.world * cfg.env.num_envs
                gpu_minutes = round((elapsed * trainer.world) / 60.0, 2)
                wm_loss = (agg.get("wm/loss", 0.0) / max(agg_n, 1)) if agg_n > 0 else float("nan")
                imag_ret = (
                    (agg.get("policy/imag_return_undisc", 0.0) / max(agg_n, 1))
                    if agg_n > 0
                    else float("nan")
                )
                imag_surv = (
                    (agg.get("policy/imag_survival_H", 0.0) / max(agg_n, 1))
                    if agg_n > 0
                    else float("nan")
                )
                lr_cur = agg.get("lr", cfg.policy_trainer.lr)
                vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                rec = {
                    "iter": it,
                    "updates": trainer.num_updates,
                    "wall_min": round(elapsed / 60.0, 2),
                    "gpu_minutes": gpu_minutes,
                    "total_env_steps": total_steps,
                    "train_norm_return": round(tr, 4) if math.isfinite(tr) else None,
                    "ema_norm_return": round(ema_ret, 4) if ema_ret is not None else None,
                    "wm_loss": round(wm_loss, 5) if math.isfinite(wm_loss) else None,
                    "imag_return_undisc": round(imag_ret, 4) if math.isfinite(imag_ret) else None,
                    "imag_survival_H": round(imag_surv, 4) if math.isfinite(imag_surv) else None,
                    "lr": round(lr_cur, 7),
                    "vram_per_gpu_mib": vram_mib,
                }
                history_logs.append(rec)
                print(
                    f"[iter {it:5d}] wall={elapsed / 60:5.2f}m | GPU time={gpu_minutes:6.2f}m | "
                    f"steps={total_steps:,} | upd={trainer.num_updates} | ret={tr:.4f} (ema={(ema_ret or 0):.4f}) | "
                    f"wm={wm_loss:.4f} | imagR={imag_ret:.3f} | survH={imag_surv:.3f} | lr={lr_cur:.2e}",
                    flush=True,
                )

                if (
                    ema_ret is not None
                    and elapsed >= 900.0
                    and ema_ret > best_ema_ret
                    and _models_all_finite()
                ):
                    best_ema_ret = ema_ret
                    best_p = args.out_ckpt.with_name("best_policy.pt")
                    best_p.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "policy": trainer.policy.state_dict(),
                            "config": {"policy": asdict(trainer.cfg.policy)},
                            "iteration": it,
                            "num_updates": trainer.num_updates,
                            "ema_norm_return": round(best_ema_ret, 4),
                        },
                        best_p,
                    )
            agg, agg_n = {}, 0
            finished_returns = []

        if trainer.iteration % sch.checkpoint_interval == 0:
            local_ok = float(_models_all_finite())
            global_ok = allreduce_mean(local_ok) if trainer.world > 1 else local_ok
            if global_ok >= 0.999:
                trainer.save(f"ckpt_{trainer.iteration:07d}.pt")
                trainer.save("ckpt_latest.pt")

        if sch.max_hours is not None and trainer.iteration % sch.log_interval == 0:
            stop = float((time.time() - t_train0) / 3600.0 >= sch.max_hours)
            if trainer.world > 1:
                stop = allreduce_mean(stop)
            if stop > 0:
                if trainer.is_main:
                    print(
                        f"[TIME BUDGET REACHED] Synchronized stop at iter {trainer.iteration} "
                        f"({(time.time() - t_train0) / 60.0:.2f} min wall-clock)",
                        flush=True,
                    )
                break

    train_wall_s = time.time() - t_train0
    if trainer.is_main:
        trainer.save("ckpt_final_full.pt")
        out_p = args.out_ckpt
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "policy": trainer.policy.state_dict(),
            "config": {"policy": asdict(trainer.cfg.policy)},
            "iteration": trainer.iteration,
            "num_updates": trainer.num_updates,
        }
        torch.save(payload, out_p)

        gpu_min = round((train_wall_s * trainer.world) / 60.0, 2)
        summary = {
            "run_name": cfg.run_name,
            "warmstart": str(warm_p),
            "recipe": "g1_moderate_dr",
            "iterations": trainer.iteration,
            "gradient_updates": trainer.num_updates,
            "total_env_steps": trainer.iteration * trainer.world * cfg.env.num_envs,
            "wall_clock_minutes": round(train_wall_s / 60.0, 2),
            "gpu_minutes": gpu_min,
            "gpu_hours": round(gpu_min / 60.0, 2),
            "best_ema_norm_return": round(best_ema_ret, 4) if best_ema_ret > -1e8 else None,
            "init_compile_seconds": round(t_train0 - t_init0, 2),
            "out_ckpt": str(out_p),
            "history": history_logs,
        }
        sum_dir = Path(cfg.log_root) / cfg.run_name
        sum_dir.mkdir(parents=True, exist_ok=True)
        sum_path = sum_dir / "training_summary.json"
        sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[DONE] Saved {out_p} | GPU time={gpu_min:.1f} min ({gpu_min / 60.0:.2f} h) | Summary -> {sum_path}",
            flush=True,
        )

    if trainer.writer is not None:
        trainer.writer.close()
    finalize()


if __name__ == "__main__":
    main()
