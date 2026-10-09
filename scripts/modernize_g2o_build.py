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
    # This fork imports the bundled tools directly rather than using add_subdirectory.
    updated = re.sub(r"(?im)^.*(?:LIST\(APPEND CMAKE_MODULE_PATH|include_directories\()[^\n]*EXTERNAL/pybind11[^\n]*\n", "", updated)
    updated = re.sub(r"include\(pybind11Tools\)", "find_package(pybind11 CONFIG REQUIRED)", updated)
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
if "setup(packages=[]" not in source:
    source = re.sub(r"(?<![\w.])setup\(", "setup(packages=[], ", source, count=1)
setup.write_text(source)

# pybind11 takes references to these constants, requiring definitions in C++11.
hyper_graph = root / "g2o/core/hyper_graph.cpp"
source = hyper_graph.read_text()
definitions = "  const int HyperGraph::UnassignedId;\n  const int HyperGraph::InvalidId;\n"
if "const int HyperGraph::UnassignedId;" not in source:
    source = source.replace("namespace g2o {", "namespace g2o {\n\n" + definitions, 1)
    hyper_graph.write_text(source)
