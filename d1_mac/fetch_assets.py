"""Fetch just the two verified XML inputs for this local simulator."""
from hashlib import sha256
from pathlib import Path
import os
from urllib.request import urlopen

from d1_gpu_lab.assets import ROBOT_SHA, SCENE_SHA

REV = "e7b32d9746df900680641ff2845ffb0b5ffe99ed"
BASE = f"https://raw.githubusercontent.com/DDTRobot/ddt_ros2_control/{REV}/urdfs/d1_description/mujoco/"


def main():
    dest = Path(os.environ.get("D1_MJCF_DIR", Path(__file__).resolve().parents[1] / ".d1-mjcf"))
    dest.mkdir(exist_ok=True, parents=True)
    for name, expected in [("robot.xml", ROBOT_SHA), ("scene.xml", SCENE_SHA)]:
        path = dest / name
        if path.exists():
            raw = path.read_bytes()
        else:
            with urlopen(BASE + name, timeout=45) as response:
                raw = response.read(1_000_000)
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"校验失败，未写入或覆盖 {path}。请检查模型版本和 D1_MJCF_DIR。")
        if not path.exists():
            with path.open("xb") as f:
                f.write(raw)
        print("校验通过", path)


if __name__ == "__main__":
    main()
