"""Build the pinned g2o and bundled OpenSfM for the current virtual environment."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
G2O_REF = "b49aa65af6bdf3f938286dc31d4b533d53ba080f"


def run(*command, cwd=ROOT, env=None):
    subprocess.run(command, cwd=cwd, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        parser.error("Activate a Python 3.10–3.12 virtual environment first")
    if not (3, 10) <= sys.version_info[:2] < (3, 13):
        parser.error("Use Python 3.10–3.12 for the native mapping libraries")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    missing = [tool for tool in ("cmake", "git", "c++", "pkg-config") if not shutil.which(tool)]
    if missing:
        parser.error(f"Missing build tools: {', '.join(missing)}. See the native setup instructions in README.rst")
    run(sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements-mapping.txt"))
    source = ROOT / "outputs/native/g2opy"
    if not source.exists():
        run("git", "clone", "https://github.com/lukasbommes-forked-projects/g2opy.git", str(source))
    run("git", "checkout", G2O_REF, cwd=source)
    run(sys.executable, str(ROOT / "scripts/modernize_g2o_build.py"), str(source))
    import pybind11
    run("cmake", "-S", str(source), "-B", str(source / "build"),
        f"-DPYTHON_EXECUTABLE={sys.executable}", f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5")
    run("cmake", "--build", str(source / "build"), "--parallel", str(args.jobs))
    modules = list((source / "lib").glob("g2o*.so"))
    if len(modules) != 1:
        raise RuntimeError(f"Expected one g2o extension, found {modules}")
    shutil.copy2(modules[0], Path(sysconfig.get_path("platlib")) / modules[0].name)
    env = dict(os.environ, CMAKE_BUILD_PARALLEL_LEVEL=str(args.jobs))
    run(sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps",
        str(ROOT / "extractor/mapping/OpenSfM"), env=env)
    run(sys.executable, "-c", "import g2o; from opensfm import pygeometry, pyfeatures, pybundle; print('Native mapping dependencies ready')")


if __name__ == "__main__":
    main()
