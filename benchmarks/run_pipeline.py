"""Measure the real main.py pipeline on CPU, without changing its task algorithms.

Example (inside the full container):
  python benchmarks/run_pipeline.py --workdir /data --output /data/benchmark.json
"""

import argparse
from collections import defaultdict
import functools
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import sys
import threading
import time

START = time.perf_counter()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def usage():
    entries = [
        resource.getrusage(k) for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    ]
    return {
        "cpu_user_s": sum(x.ru_utime for x in entries),
        "cpu_system_s": sum(x.ru_stime for x in entries),
        "block_read_bytes": sum(x.ru_inblock for x in entries) * 512,
        "block_written_bytes": sum(x.ru_oublock for x in entries) * 512,
    }


def process_tree_rss():
    """Sample sum of resident sets; shared pages can be counted more than once."""
    table = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = dict(
                line.split(":", 1)
                for line in (path / "status").read_text().splitlines()
                if ":" in line
            )
            table[int(path.name)] = (
                int(fields["PPid"]),
                int(fields.get("VmRSS", "0 kB").split()[0]) * 1024,
            )
        except (OSError, KeyError, ValueError):
            pass
    ids = {os.getpid()}
    while True:
        added = {pid for pid, (parent, _) in table.items() if parent in ids} - ids
        if not added:
            break
        ids |= added
    return sum(table.get(pid, (0, 0))[1] for pid in ids)


class Observer:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = []
        self.active = None
        self.components = defaultdict(list)
        self.events = []
        self.stop = threading.Event()
        self.peak_rss = 0
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()

    def sample(self):
        rss = process_tree_rss()
        self.peak_rss = max(self.peak_rss, rss)
        row = self.active
        if row is not None:
            row["sampled_peak_tree_rss_bytes"] = max(
                row["sampled_peak_tree_rss_bytes"], rss
            )
        return rss

    def monitor(self):
        while not self.stop.wait(0.05):
            self.sample()

    def call(self, name, function, *args, **kwargs):
        row = dict(
            stage=name,
            sampled_peak_tree_rss_bytes=0,
            start_offset_s=time.perf_counter() - START,
        )
        self.active = row
        row["entry_tree_rss_bytes"] = self.sample()
        before, start = usage(), time.perf_counter()
        try:
            result = function(*args, **kwargs)
            row["status"] = "ok"
            return result
        except BaseException as error:
            row["status"] = "failed"
            row["error"] = repr(error)
            raise
        finally:
            row["wall_s"] = time.perf_counter() - start
            self.sample()
            row.update({k: v - before[k] for k, v in usage().items()})
            row["average_cpu_cores"] = (row["cpu_user_s"] + row["cpu_system_s"]) / row[
                "wall_s"
            ]
            self.rows.append(row)
            self.active = None
            self.path.write_text(json.dumps({"stages": self.rows}, indent=2) + "\n")
            print("BENCHMARK " + json.dumps(row), flush=True)

    def wrap(self, owner, attribute, label):
        original = getattr(owner, attribute)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            if self.active is None or self.active["stage"] != "segment_pv_modules":
                return original(*args, **kwargs)
            start = time.perf_counter()
            try:
                result = original(*args, **kwargs)
                if label == "detect":
                    self.events.append(
                        {
                            "batch_images": len(result),
                            "detections": [len(r["scores"]) for r in result],
                        }
                    )
                return result
            finally:
                self.components[label].append(time.perf_counter() - start)

        setattr(owner, attribute, measured)


def configure(observer, args):
    import torch
    import cv2
    from pvhawk_torch import model, layers
    from extractor.segmentation import inference
    from extractor.common import Capture

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.opencv_threads)
    original_load = model.PVMaskRCNN.load_weights

    def load(self, path):
        result = original_load(self, path)
        self.config.head_chunk = args.head_chunk
        if args.memory_format == "channels-last":
            self.to(memory_format=torch.channels_last)
            # FPN receives the input after its device transfer. Convert once here.
            self.fpn.register_forward_pre_hook(
                lambda module, values: (
                    values[0].contiguous(memory_format=torch.channels_last),
                )
            )
        return result

    model.PVMaskRCNN.load_weights = load
    for owner, attr, label in (
        (model.PVMaskRCNN, "load_weights", "model_load"),
        (model.PVMaskRCNN, "detect", "detect"),
        (layers.FPN, "forward", "backbone_fpn"),
        (layers.RPN, "forward", "rpn"),
        (layers.Classifier, "forward", "classifier_head"),
        (layers.Mask, "forward", "mask_head"),
        (model, "mold", "mold"),
        (inference, "save", "save_outputs"),
        (Capture, "get_next_frame", "read_preprocess"),
    ):
        observer.wrap(owner, attr, label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--opencv-threads", type=int, default=1)
    parser.add_argument(
        "--memory-format", choices=["contiguous", "channels-last"], default="contiguous"
    )
    parser.add_argument("--head-chunk", type=int, default=64)
    args = parser.parse_args()
    if not Path("/proc/self/status").exists():
        parser.error("Run this resource benchmark in the Linux Docker image")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    observer = Observer(args.output)
    total_usage = usage()
    configure(observer, args)
    import main as pipeline
    import torch
    import cv2

    status = "ok"
    pipeline_start = time.perf_counter()
    try:
        pipeline.main(str(args.workdir), observer=observer)
    except BaseException:
        status = "failed"
        raise
    finally:
        finished = time.perf_counter()
        observer.stop.set()
        observer.thread.join()
        result = dict(
            status=status,
            stages=observer.rows,
            component_samples_s=dict(observer.components),
            batch_events=observer.events,
            wall_total_s=finished - START,
            pipeline_wall_s=finished - pipeline_start,
            startup_s=pipeline_start - START,
            unassigned_pipeline_s=finished
            - pipeline_start
            - sum(r["wall_s"] for r in observer.rows),
            sampled_peak_tree_rss_bytes=observer.peak_rss,
            resource_delta={k: v - total_usage[k] for k, v in usage().items()},
            settings={
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            environment=dict(
                platform=platform.platform(),
                machine=platform.machine(),
                python=sys.version,
                cpu_count=os.cpu_count(),
                torch=torch.__version__,
                torch_threads=torch.get_num_threads(),
                opencv_threads=cv2.getNumThreads(),
                packages={
                    n: importlib.metadata.version(n)
                    for n in [
                        "numpy",
                        "scipy",
                        "opencv-python",
                        "torchvision",
                        "scikit-image",
                    ]
                },
            ),
            measurement_notes=[
                "CPU times include waited-for subprocesses and all threads.",
                "RSS is a 50 ms sampled sum over the process tree; shared pages may be double-counted.",
                "Component timings are inclusive and nested; do not add detect to its child components.",
                "Block I/O counters exclude cache hits and are not logical application bytes.",
            ],
        )
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
