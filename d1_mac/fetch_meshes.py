"""Optional, local-only D1 visual meshes for MuJoCo replay."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
import os
from pathlib import Path
import struct
from time import sleep
from urllib.request import urlopen

from .fetch_assets import REV

# In this revision the vendor stores the shared visuals under d1h_description.
BASE = f"https://raw.githubusercontent.com/DDTRobot/ddt_ros2_control/{REV}/urdfs/d1h_description/meshes/"
# Filenames match robot.xml exactly, including "funtion". Values are byte counts and SHA-256.
MESHES = {
    "L_calf.STL": (731084, "e3389a611c0869b002c9ad6c92e5967367e585f31ce67887b47d95f85210599b"),
    "L_foot.STL": (1512884, "afc74ac83c9286f9d201d43dfc682195895a678464e5f8564763b071368d9eeb"),
    "L_hip.STL": (2066984, "6bd4d237b585fce86dc97d0d6f52b10811588f9b9fe2b2de8a74763c33f41d90"),
    "L_thigh.STL": (2605884, "c804473b99df48fe293a7d37e89096313c5421ffbeb1b0141130bfb0ceb4b2ee"),
    "R_calf.STL": (731184, "71c9d33c49b3fcf0ce6aecee4f8407dc9872a1d6f8340705ac43df7154f7966b"),
    "R_foot.STL": (1545084, "11f49126b3fec371ce1277556828a1517309347d777907b57567a50e807dba1f"),
    "R_hip.STL": (2073184, "91751fa14272761ce4176cfb50cefde6397e43cd639ed5a5dc94d64d3b6f69d1"),
    "R_thigh.STL": (2612484, "8d5e6772757f64cb691e8f595f914c5b3acf36295d59e3c1c72543f86302ce4b"),
    "base_link.STL": (4928784, "d13fd7d3a7924e988b957008617744c44de73fbb39b43f3483fbcda989efd92a"),
    "docking_Link.STL": (1834184, "afe9cfe3f8896ff3d53c8bb3b61e12727973705b21751b94c2e5148743072f2c"),
    "funtion_Link.STL": (278684, "ff81ab5dda97f86c083e0410b0a836cfe438df045d25177cc7ac0215fe76fc9b"),
}


def mesh_dir() -> Path:
    root = Path(__file__).resolve().parents[1]
    return Path(os.environ.get("D1_MJCF_DIR", root / ".d1-mjcf")) / "meshes"


def _check(name: str, raw: bytes) -> None:
    size, digest = MESHES[name]
    if raw.startswith(b"version https://git-lfs.github.com/spec/"):
        raise ValueError(f"{name} 是 Git LFS 指针，请提供完整的 STL 文件。")
    if len(raw) != size or 84 + 50 * struct.unpack_from("<I", raw, 80)[0] != size:
        raise ValueError(f"{name} 的 STL 大小或三角面数量不符，收到 {len(raw)} 字节，应为 {size} 字节。")
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"{name} 哈希校验失败，请检查模型版本。")


def _verify(path: Path) -> None:
    with path.open("rb") as source:
        _check(path.name, source.read(MESHES[path.name][0] + 1))


def verify_meshes() -> None:
    """Check all files locally without downloading, creating or modifying anything."""
    for name in MESHES:
        _verify(mesh_dir() / name)


def _fetch(name: str) -> None:
    path = mesh_dir() / name
    if path.exists():
        _verify(path)
        return

    for attempt in range(3):
        try:
            with urlopen(BASE + name, timeout=90) as response:
                raw = response.read(MESHES[name][0] + 1)
            _check(name, raw)
            break
        except (OSError, HTTPException, ValueError):
            if attempt == 2:
                raise
            sleep(2 ** attempt)
    # Do not overwrite vendor files supplied by the user.
    with path.open("xb") as dest:
        dest.write(raw)
    print("已下载并校验", name, flush=True)


def main() -> None:
    mesh_dir().mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(_fetch, MESHES))
    verify_meshes()
    print(f"已通过 {len(MESHES)} 份 STL 校验，网格目录为 {mesh_dir()}")


if __name__ == "__main__":
    main()
