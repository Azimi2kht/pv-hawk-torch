"""Keep the upstream optimizer, use current Python bindings at build time."""

from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
for path in root.rglob("CMakeLists.txt"):
    source = path.read_text()
    updated = re.sub(
        r"add_subdirectory\(([^)]*pybind11[^)]*)\)",
        "find_package(pybind11 CONFIG REQUIRED)",
        source,
        flags=re.I,
    )
    if updated != source:
        path.write_text(updated)
# The old fork unconditionally enables an x86 compiler flag, including on ARM.
import platform

if platform.machine().lower() in ("aarch64", "arm64"):
    for path in root.rglob("CMakeLists.txt"):
        source = path.read_text()
        path.write_text(source.replace("-msse4.2", ""))
setup = root / "setup.py"
source = setup.read_text()
source = re.sub(r"(?<![\w.])setup\(", "setup(packages=[], ", source, count=1)
setup.write_text(source)
