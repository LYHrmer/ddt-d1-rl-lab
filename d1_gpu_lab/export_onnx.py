"""Export a deterministic FP32 D1 deployment actor and verify 64 batch-of-one ORT calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from d1_gpu_lab.contract_spec import ACTION_SCALE_PER_LEG
from d1_gpu_lab.policy_io import SCHEMA, action_scale_from_metadata, checkpoint_actor, digest, split_actor_input, write_json


def cpp_verify(sdk, model, tests, expected):
    import subprocess
    from tempfile import TemporaryDirectory
    import numpy as np

    source = Path(__file__).parent/"tests/policy_ort_fixture.cpp"
    sdk = sdk.resolve()
    with TemporaryDirectory(prefix="d1-ort-check-") as tmp:
        binary = Path(tmp)/"verify"
        subprocess.run(["c++", "-std=c++17", "-O2", str(source), "-I", str(sdk/"include"),
                        "-L", str(sdk/"lib"), f"-Wl,-rpath,{sdk/'lib'}", "-lonnxruntime", "-o", str(binary)],
                       check=True)
        run = subprocess.run([str(binary), str(model)], input=tests.numpy().tobytes(), capture_output=True, check=True)
    pred = np.frombuffer(run.stdout, dtype=np.float32).reshape(expected.shape)
    if not np.isfinite(pred).all():
        raise FloatingPointError("C++ ORT produced nonfinite actions")
    runtime = run.stderr.decode().strip().splitlines()[-1]
    if runtime != "1.10.0":
        raise ValueError(f"The C++ probe loaded ORT {runtime}, expected 1.10.0")
    return {"sdk_version": runtime, "samples": len(tests),
            "max_abs_error": float(np.abs(pred-expected).max())}


def export(checkpoint: Path, output: Path, cpp_sdk: Path | None = None):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from tensordict import TensorDict

    reference, metadata = checkpoint_actor(checkpoint)
    mode = metadata.get("perception", "perceptive" if metadata["enable_perception"] else "blind")
    scale = action_scale_from_metadata(metadata.get("action_scale_per_leg", ACTION_SCALE_PER_LEG))

    class DeployedActor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = reference.as_onnx(verbose=False)

        def forward(self, actor_obs):
            inputs = split_actor_input(actor_obs, mode)
            return self.actor(*inputs.values()).clamp(-1.0, 1.0)

    width = metadata["actor_width"]
    output.parent.mkdir(parents=True, exist_ok=True)
    verification = output.with_suffix(".verification.json")
    if verification.exists():
        raise FileExistsError(verification)
    actor = DeployedActor().eval()
    # Static batch one matches the native servo-side ORT caller. No critic input, random op or external data.
    with output.open("xb") as stream:
        torch.onnx.export(actor, (torch.zeros(1, width),), stream, input_names=["actor_obs"],
                          output_names=["nn_output"], dynamo=False, opset_version=15)
    graph = onnx.load(output)
    if (len(graph.graph.input), len(graph.graph.output)) != (1, 1):
        raise ValueError("deployment graph must have one input and one output")
    if any(node.op_type.startswith("Random") for node in graph.graph.node):
        raise ValueError("stochastic operation in deterministic deployment graph")
    onnx.helper.set_model_props(graph, {
        "d1.contract_sha256": metadata["contract_sha256"], "d1.checkpoint_sha256": digest(checkpoint),
        "d1.proprio_contract_sha256": digest(SCHEMA), "d1.perception": mode,
        "d1.enable_perception": json.dumps(metadata["enable_perception"]),
        "d1.actor_width": str(width), "d1.actor_hidden_dims": json.dumps(metadata["actor_options"]["hidden_dims"]),
        "d1.action_order": "FL FR RL RR / hip thigh calf foot",
        "d1.action_scale_per_leg": json.dumps(scale),
        "d1.output": "clipped normalized action [-1,1]",
    })
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, output)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(output), options, providers=["CPUExecutionProvider"])
    obs, = session.get_inputs()
    act, = session.get_outputs()
    if (obs.name, obs.shape, act.name, act.shape) != ("actor_obs", [1, width], "nn_output", [1, 16]) or (
            obs.type, act.type) != ("tensor(float)", "tensor(float)"):
        raise ValueError("unexpected names or shapes in deployed graph")
    # Current actors consume the fixed-scale contract directly. For legacy actors,
    # sample around the saved statistics and still vary constant or rare channels.
    g = torch.Generator().manual_seed(31415926)
    tests = torch.randn((64, width), generator=g)
    if mode == "ame2_map":
        grid = split_actor_input(tests, mode)["actor_map"]
        observed = torch.rand(grid[:, 2].shape, generator=g) > .30
        observed[0] = False  # Also verify the exact deployment blackout input.
        grid[:, 0] = torch.where(observed, grid[:, 0].clamp(-1., 1.), 0.)
        grid[:, 1] = torch.where(observed, torch.rand(grid[:, 1].shape, generator=g), 1.)
        grid[:, 2] = observed
    if reference.obs_normalization:
        normalizer = reference.obs_normalizer
        tests = normalizer.mean + tests*normalizer.std.clamp_min(.1)
    prediction, expected = [], []
    with torch.inference_mode():
        for value in tests.split(1):
            inp = TensorDict(split_actor_input(value, mode), batch_size=[1])
            expected.append(reference(inp, stochastic_output=False).clamp(-1., 1.).numpy())
            prediction.append(session.run(["nn_output"], {"actor_obs": value.numpy()})[0])
    pred, truth = np.concatenate(prediction), np.concatenate(expected)
    if not np.isfinite(truth).all() or not np.isfinite(pred).all() or abs(pred).max() > 1.0:
        raise FloatingPointError("invalid ORT/PyTorch action")
    error = float(np.abs(pred-truth).max())
    cpp = cpp_verify(cpp_sdk, output, tests, truth) if cpp_sdk is not None else None
    passed = error < 1e-5 and (cpp is None or cpp["max_abs_error"] < 1e-5)
    result = {"status": "PASS" if passed else "FAIL", "checkpoint_sha256": digest(checkpoint),
              "onnx_sha256": digest(output), "contract_sha256": metadata["contract_sha256"], "seed": 31415926,
              "action_scale_per_leg": list(scale),
              "perception": mode, "python_ort_version": ort.__version__,
              "samples": len(tests), "batch_size": 1, "input_width": width, "output_width": 16,
              "actor_hidden_dims": metadata["actor_options"]["hidden_dims"],
              "graph_inputs": [obs.name], "graph_outputs": [act.name], "max_abs_error": error,
              "rms_error": float(np.sqrt(((pred-truth)**2).mean())), "strict_threshold": 1e-5,
              "onnx_opset": graph.opset_import[0].version, "onnx_ir": graph.ir_version, "cpp_ort": cpp}
    write_json(verification, result)
    if result["status"] != "PASS":
        raise ValueError(f"PyTorch vs. ONNX exceeds contract: Python {error:.8g}, C++ {cpp}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New .onnx file")
    p.add_argument("--cpp-sdk", type=Path, help="Also run the same 64 inputs through this native ONNX Runtime SDK")
    args = p.parse_args()
    print(json.dumps(export(args.checkpoint, args.output, args.cpp_sdk), indent=2))
