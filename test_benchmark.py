"""CPU tests. No checkpoint, accelerator or motion dataset is required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from benchmark import (
    build_session,
    compute_mpjpe_local_m,
    run_closed_loop_clip,
    summarize,
)


class BenchmarkTests(unittest.TestCase):
    def test_archived_metrics(self):
        report = json.loads(Path(__file__).with_name("results.json").read_text())
        tasks = report["simulation"]
        self.assertEqual(len({task["clip"] for task in tasks}), 19)
        self.assertEqual(sum(row["passed"] for row in tasks), 18)
        self.assertEqual(round(np.mean([row["mpjpe_mm"] for row in tasks]), 1), 66.0)
        board = report["k3"]
        best = min(
            (row for row in board["scaling_sweep"] if row["ep_short"] == "spacemit"),
            key=lambda row: row["p50_ms"],
        )
        self.assertEqual((best["threads"], best["p50_ms"]), (8, 2.1017))
        self.assertEqual(board["overall_6tasks"]["k3_succeeded"], 6)

    def test_mpjpe_removes_translation(self):
        gt = np.zeros((14, 3))
        pred = gt + [2, 1, 3]
        self.assertEqual(compute_mpjpe_local_m(pred, gt), 0)
        pred[1, 2] += 0.14
        self.assertAlmostEqual(compute_mpjpe_local_m(pred, gt), 0.01)

    def test_provider_fallback_is_not_a_k3_measurement(self):
        with patch("benchmark.ort.InferenceSession") as session:
            session.return_value.get_providers.return_value = ["CPUExecutionProvider"]
            with self.assertRaisesRegex(RuntimeError, "SpaceMIT"):
                build_session(Path("policy.onnx"), "spacemit", 8)

    def test_tiny_rollout(self):
        # A floating root with 29 independent hinges exercises the real MuJoCo loop.
        limbs = "".join(
            f'<body name="b{i}" pos="{i * 0.1} 0 0"><joint name="j{i}"/>'
            '<geom type="sphere" size=".02"/></body>'
            for i in range(29)
        )
        actuators = "".join(f'<position joint="j{i}"/>' for i in range(29))
        xml = (
            f'<mujoco><option gravity="0 0 0" timestep=".005"/><worldbody>'
            f'<body name="pelvis"><freejoint/><geom type="sphere" size=".02"/>{limbs}</body>'
            f"</worldbody><actuator>{actuators}</actuator></mujoco>"
        )
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        meta = {
            "default_angles": np.zeros(29),
            "act_scale": np.ones(29),
            "joint_to_ctrl": np.arange(29),
            "tracked_bodies": ["pelvis"] + [f"b{i}" for i in range(13)],
        }
        goals = np.zeros((3, 68))
        goals[:, 0] = [1, 2, 3]
        goals[:, 60] = -1
        windows = []

        def infer(obs, goal):
            self.assertEqual(obs.shape, (1, 930))
            windows.append(goal.reshape(10, 68)[:, 0].tolist())
            return np.zeros((1, 29))

        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.npz"
            np.savez(
                clip,
                T=3,
                joint_pos=np.zeros((3, 29)),
                joint_vel=np.zeros((3, 29)),
                root_pos=np.tile([0, 0, 1], (3, 1)),
                root_quat=np.tile([1.0, 0, 0, 0], (3, 1)),
                root_lin_vel=np.zeros((3, 3)),
                root_ang_vel=np.zeros((3, 3)),
                tracked14_pos=np.zeros((3, 14, 3)),
                goal_feat_68=goals,
            )
            result = run_closed_loop_clip(model, data, infer, clip, meta)
        self.assertEqual(windows[0], [1, 2] + [3] * 8)
        self.assertEqual(windows[-1], [3] * 10)
        self.assertAlmostEqual(data.time, 3 / 50)
        self.assertTrue(summarize(result)["passed"])
        self.assertEqual(result["qpos"].shape, (3, 36))


if __name__ == "__main__":
    unittest.main()
