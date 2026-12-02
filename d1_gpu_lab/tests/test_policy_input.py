"""Cross-check raw hardware packets through independent C++ and Torch actor encoders."""
from pathlib import Path
import subprocess

import numpy as np
import torch

from d1_gpu_lab.contract import DeployIO, range_features


def test_cpp_history_sensor_latency_and_mode_reset(tmp_path):
    binary = tmp_path/"policy_input"
    fixture = Path(__file__).with_name("policy_input_fixture.cpp")
    subprocess.run(["c++", "-std=c++17", "-pedantic", "-Wall", "-Wextra", "-Werror", str(fixture),
                    "-o", str(binary)], check=True)
    torch.set_num_threads(1)
    for perception in (False, True):
        rng = torch.Generator().manual_seed(98172)
        deploy = DeployIO(1, "cpu", enable_perception=perception)
        inputs, gold = [], []
        for tick in range(19):
            reset = tick in (0, 14)
            if reset:
                deploy.reset(torch.tensor([0]))
            gyro, quat, cmd, q, dq, action = [torch.randn((1, n), generator=rng) for n in (3, 4, 3, 16, 16, 16)]
            if reset:
                action.zero_()
            if tick == 1:
                cmd[0] = torch.tensor([3., -.9, 2.])
            elif tick == 2:
                cmd[0] = torch.tensor([-2., .8, -2.])
            clipped = action.clamp(-1, 1)
            ranges = torch.rand((1, 4), generator=rng)*1.5
            ranges[0, tick % 4] = 1.5 if tick % 2 else -1.
            if tick % 5 == 0:
                ranges[0, (tick+1) % 4] = torch.nan
            heights, valid = range_features(ranges)
            actual = deploy.observe(gyro, quat, cmd, q, dq, clipped, heights, valid).numpy()
            gold.append(actual[0])
            raw = torch.cat((gyro, quat, cmd, q, dq, clipped, ranges), dim=1)
            inputs.append(bytes([reset])+raw.numpy().tobytes())
        result = subprocess.run([str(binary), "perceptive" if perception else "blind"], check=True,
                                input=b"".join(inputs), capture_output=True)
        reference = np.asarray(gold)
        values = np.frombuffer(result.stdout, dtype=np.float32).reshape(reference.shape)
        # Independent FP32 math for quaternion normalization/projection and ray projection can differ by ulps.
        # All other current/historical fields have exactly the same binary value.
        frame_values = values[:, :627].reshape(19, 11, 57)
        frame_reference = reference[:, :627].reshape(19, 11, 57)
        np.testing.assert_array_equal(frame_values[:, :, :3], frame_reference[:, :, :3])
        np.testing.assert_array_equal(frame_values[:, :, 6:], frame_reference[:, :, 6:])
        np.testing.assert_allclose(frame_values[:, :, 3:6], frame_reference[:, :, 3:6], atol=6e-7, rtol=0.)
        np.testing.assert_allclose(values[:, 627:], reference[:, 627:], atol=1e-7, rtol=0.)
