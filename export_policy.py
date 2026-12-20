"""Export a G1 motion policy and reference pairs, optionally with MuJoCo rollouts."""

import argparse
from pathlib import Path, PurePosixPath

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn


def load_mlp(state, prefix):
    """Only the motion encoder and action decoder are needed at inference time."""
    layers = []
    for index in range(0, 9, 2):
        key = f"{prefix}.mlp.net.{index}"
        weight = state[f"{key}.weight"]
        linear = nn.Linear(weight.size(1), weight.size(0))
        linear.load_state_dict({"weight": weight, "bias": state[f"{key}.bias"]})
        if index:
            layers.append(nn.SiLU())
        layers.append(linear)
    return nn.Sequential(*layers)


class MotionPolicy(nn.Module):
    """Inference graph for the 10-frame, non-anchor SuperMimic checkpoint."""

    def __init__(self, state):
        super().__init__()
        self.register_buffer("obs_scale", state["decoder.scale"])
        self.register_buffer("goal_scale", state["encoders.motion.scale"])
        if self.obs_scale.shape != (930,) or self.goal_scale.shape != (680,):
            raise ValueError("Expected 930 observation and 680 motion features (anchor_obs=False)")
        self.encoder = load_mlp(state, "encoders.motion")
        self.decoder = load_mlp(state, "decoder")

    def forward(self, obs_hist, goal):
        z = torch.tanh(self.encoder(goal * self.goal_scale))
        return self.decoder(torch.cat([z, obs_hist * self.obs_scale], dim=-1))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("bundle"))
    parser.add_argument("--clips", type=Path, nargs="+", help="Converted G1 clips at 50 Hz")
    args = parser.parse_args()
    # Earlier Linux runs stored PosixPath metadata even in their policy-only files.
    with torch.serialization.safe_globals([(PurePosixPath, "pathlib.PosixPath")]):
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    policy = MotionPolicy(ckpt["policy"]).eval()
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "policy.onnx"
    torch.onnx.export(
        policy,
        (torch.zeros(1, 930), torch.zeros(1, 680)),
        str(path),
        input_names=["obs_hist", "goal"],
        output_names=["action"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    if args.clips:
        from prepare_sim import prepare

        pairs = prepare(args.out, args.clips, policy)
    else:
        rng = np.random.default_rng(42)
        pairs = [
            (
                rng.standard_normal((1, 930), dtype=np.float32),
                rng.standard_normal((1, 680), dtype=np.float32),
            )
            for _ in range(32)
        ]

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    reference = []
    max_error = 0.0
    for obs, goal in pairs:
        action = policy(torch.from_numpy(obs), torch.from_numpy(goal)).numpy()
        predicted = session.run(None, {"obs_hist": obs, "goal": goal})[0]
        if action.shape != (1, 29) or not np.isfinite(action).all():
            raise ValueError("Expected 29 finite actions")
        np.testing.assert_allclose(predicted, action, rtol=0, atol=1e-4, equal_nan=False)
        max_error = max(max_error, float(np.max(np.abs(predicted - action))))
        reference.append(action)
    np.savez_compressed(
        args.out / "parity_vectors.npz",
        obs_hist=np.concatenate([obs for obs, _ in pairs]),
        goal=np.concatenate([goal for _, goal in pairs]),
        pt_action=np.concatenate(reference),
    )
    print(f"{path} | {len(pairs)} reference pairs | max absolute error {max_error:.3g}")


if __name__ == "__main__":
    main()
