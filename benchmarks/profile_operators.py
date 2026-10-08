"""Diagnostic CPU operator profile, separate from benchmark timing runs."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from pvhawk_torch import PVMaskRCNN, read_thermal

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--image", required=True, type=Path)
p.add_argument("--weights", required=True, type=Path)
p.add_argument("--output", required=True, type=Path)
a = p.parse_args()
torch.set_num_threads(2)
model = PVMaskRCNN().load_weights(a.weights)
image = read_thermal(a.image)
model.detect([image])
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU],
    record_shapes=True,
    with_flops=True,
    profile_memory=True,
) as prof:
    result = model.detect([image])
a.output.mkdir(exist_ok=True, parents=True)
prof.export_chrome_trace(str(a.output / "trace.json"))
rows = [
    dict(
        operator=e.key,
        calls=e.count,
        self_cpu_ms=e.self_cpu_time_total / 1000,
        inclusive_cpu_ms=e.cpu_time_total / 1000,
        estimated_flops=e.flops,
        self_cpu_memory_bytes=e.self_cpu_memory_usage,
    )
    for e in prof.key_averages()
]
rows.sort(key=lambda r: r["self_cpu_ms"], reverse=True)
(a.output / "operators.json").write_text(json.dumps(rows, indent=2) + "\n")
(a.output / "operators.txt").write_text(
    prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30) + "\n"
)
print((a.output / "operators.txt").read_text())
