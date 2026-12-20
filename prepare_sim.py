"""Build a portable MuJoCo scene and PyTorch references in the training environment."""

import json
import re
import shutil
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.entity.entity import Entity
from mjlab.utils.lab_api.string import resolve_matching_names_values
from supermimic.data.motion_convert import G1_JOINT_NAMES, g1_xml_path
from supermimic.envs.tracking_env_cfg import TRACKED_BODIES
from supermimic.kinematics.rotations import (
    projected_gravity,
    quat_apply_inverse,
    yaw_quat,
)

from benchmark import run_closed_loop_clip, summarize

DEFAULT_ANGLES = np.array(
    [
        -0.312,
        0.0,
        0.0,
        0.669,
        -0.363,
        0.0,
        -0.312,
        0.0,
        0.0,
        0.669,
        -0.363,
        0.0,
        0.0,
        0.0,
        0.0,
        0.2,
        0.2,
        0.0,
        0.6,
        0.0,
        0.0,
        0.0,
        0.2,
        -0.2,
        0.0,
        0.6,
        0.0,
        0.0,
        0.0,
    ],
    dtype=np.float64,
)


def export_standalone_g1_xml(out_dir: Path):
    robot = Entity(get_g1_robot_cfg())
    spec = robot.spec
    spec.option.timestep = 0.005
    spec.option.iterations = 10
    spec.option.ls_iterations = 20

    # Use the same 200 Hz model and contact parameters for reference and ONNX.
    spec.worldbody.add_geom(
        name="stage_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        condim=3,
        friction=[1.0, 0.005, 0.0001],
        contype=1,
        conaffinity=1,
    )

    for g in spec.geoms:
        if "foot" in (g.name or ""):
            g.friction = [1.0, g.friction[1], g.friction[2]]

    model = spec.compile()
    xml_path = out_dir / "g1.xml"
    xml_path.write_text(spec.to_xml(), encoding="utf-8")

    # Copy only meshes referenced by the exported XML.
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    xml_txt = xml_path.read_text(encoding="utf-8")

    # Find meshdir if set
    meshdir_m = re.search(r'meshdir="([^"]+)"', xml_txt)
    meshdir = Path(meshdir_m.group(1)) if meshdir_m else None

    mesh_root = g1_xml_path().parent
    mesh_files = {p.name: p for p in mesh_root.rglob("*") if p.is_file()}

    def rewrite_file(match):
        src = Path(match.group(1))
        if not src.is_absolute() and meshdir:
            src = meshdir / src
        if not src.is_file():
            src = mesh_files[src.name]
        shutil.copyfile(src, assets_dir / src.name)
        return f'file="{src.name}"'

    xml_txt = re.sub(r'file="([^"]+\.(?:STL|stl|obj|OBJ))"', rewrite_file, xml_txt)
    if meshdir_m:
        xml_txt = re.sub(r'meshdir="[^"]+"', 'meshdir="assets"', xml_txt)
    else:
        xml_txt = xml_txt.replace("<compiler ", '<compiler meshdir="assets" ', 1)
    xml_path.write_text(xml_txt, encoding="utf-8")

    # Verify standalone XML loads cleanly with MuJoCo and matches physics parameters
    m_re = mujoco.MjModel.from_xml_path(str(xml_path))
    assert m_re.nq == model.nq and m_re.nv == model.nv and m_re.nu == model.nu
    assert abs(float(m_re.opt.timestep) - 0.005) < 1e-9

    joint_to_ctrl = np.full(29, -1, dtype=np.int64)
    for a_idx in range(m_re.nu):
        jid = int(m_re.actuator_trnid[a_idx, 0])
        jname = mujoco.mj_id2name(m_re, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jname in G1_JOINT_NAMES:
            joint_to_ctrl[G1_JOINT_NAMES.index(jname)] = a_idx

    act_scale = np.full(29, np.nan, dtype=np.float64)
    idx_list, _, val_list = resolve_matching_names_values(G1_ACTION_SCALE, list(G1_JOINT_NAMES))
    for i, v in zip(idx_list, val_list):
        act_scale[i] = float(v)

    if sorted(joint_to_ctrl) != list(range(29)) or not np.isfinite(act_scale).all():
        raise ValueError("Incomplete G1 actuator mapping or action scale")
    if tuple(m_re.joint(i).name for i in range(1, 30)) != tuple(G1_JOINT_NAMES):
        raise ValueError("Expected G1 MuJoCo joint order")
    return m_re, {
        "joint_to_ctrl": joint_to_ctrl.tolist(),
        "act_scale": act_scale.tolist(),
        "default_angles": DEFAULT_ANGLES.tolist(),
        "tracked_bodies": list(TRACKED_BODIES),
        "clips": {},
    }


def convert_clip(npz_path: Path, dest: Path):
    with np.load(npz_path) as d:
        if d["fps"].item() != 50 or tuple(d["joint_names"]) != tuple(G1_JOINT_NAMES):
            raise ValueError(f"{npz_path}: expected G1 joint order and 50 Hz")
        if not len(d["joint_pos"]):
            raise ValueError(f"{npz_path}: empty clip")
        bnames = [str(x) for x in d["body_names"]]
        p_idx = bnames.index("pelvis")
        t14_idx = [bnames.index(nm) for nm in TRACKED_BODIES]

        jp = d["joint_pos"].astype(np.float64)
        jv = d["joint_vel"].astype(np.float64)
        bp = d["body_pos_w"].astype(np.float64)
        bq = d["body_quat_w"].astype(np.float64)
        blv = d["body_lin_vel_w"].astype(np.float64)
        bav = d["body_ang_vel_w"].astype(np.float64)

    T = len(jp)
    rp = bp[:, p_idx]
    rq = bq[:, p_idx]
    rlv = blv[:, p_idx]
    rav = bav[:, p_idx]

    # Compute exact 68-dim SuperMimic goal_features using torch helpers
    with torch.no_grad():
        rq_t = torch.as_tensor(rq, dtype=torch.float32)
        rlv_t = torch.as_tensor(rlv, dtype=torch.float32)
        rav_t = torch.as_tensor(rav, dtype=torch.float32)
        jp_t = torch.as_tensor(jp, dtype=torch.float32)
        jv_t = torch.as_tensor(jv, dtype=torch.float32)
        q0_t = torch.as_tensor(DEFAULT_ANGLES, dtype=torch.float32)
        h_t = torch.as_tensor(rp[:, 2:3], dtype=torch.float32)

        grav = projected_gravity(rq_t)
        ang_b = quat_apply_inverse(rq_t, rav_t)
        lin_h = quat_apply_inverse(yaw_quat(rq_t), rlv_t)
        gf68 = torch.cat([jp_t - q0_t, jv_t, grav, ang_b, lin_h, h_t], dim=-1).cpu().numpy()

    np.savez_compressed(
        dest,
        T=T,
        joint_pos=jp,
        joint_vel=jv,
        root_pos=rp,
        root_quat=rq,
        root_lin_vel=rlv,
        root_ang_vel=rav,
        tracked14_pos=bp[:, t14_idx],
        goal_feat_68=gf68,
    )


def prepare(out_dir, clips, policy):
    model, meta = export_standalone_g1_xml(out_dir)
    data = mujoco.MjData(model)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir()
    pairs = []

    def infer(hist, goal):
        nonlocal frame
        # Sample the same t..t+9 window that drives the rollout.
        if frame % 20 == 0 and len(pairs) < 120:
            pairs.append((hist.copy(), goal.copy()))
        frame += 1
        return policy(torch.from_numpy(hist), torch.from_numpy(goal)).numpy()

    for source in clips:
        frame = 0
        if source.stem in meta["clips"]:
            raise ValueError(f"Duplicate clip name: {source.stem}")
        clip = clips_dir / f"{source.stem}.npz"
        convert_clip(source, clip)
        stats = summarize(run_closed_loop_clip(model, data, infer, clip, meta))
        meta["clips"][source.stem] = {k: stats[k] for k in ("mpjpe_mm", "passed")}
    (out_dir / "simulation.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8"
    )
    return pairs
