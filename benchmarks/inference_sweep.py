"""Repeatable CPU inference tuning; emits raw timings and prediction comparisons.

Uses four stratified frames, one warm-up per case, and three measured passes.
Times include mold/model/unmold, but exclude checkpoint load and TIFF reads.
"""

import argparse
import gc
import os
import resource
import subprocess
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from pvhawk_torch import PVMaskRCNN, read_thermal


def predict(model, images, batch):
    result = []
    for offset in range(0, len(images), batch):
        result.extend(model.detect(images[offset : offset + batch]))
    return result


def compare(actual, reference):
    metrics = dict(
        counts_equal=True,
        classes_equal=True,
        max_box_delta_px=0,
        max_score_delta=0.0,
        mask_disagreement_fraction=0.0,
    )
    for a, b in zip(actual, reference):
        if len(a["scores"]) != len(b["scores"]):
            metrics["counts_equal"] = False
            continue
        metrics["classes_equal"] &= bool(np.array_equal(a["class_ids"], b["class_ids"]))
        if len(a["scores"]):
            metrics["max_box_delta_px"] = max(
                metrics["max_box_delta_px"], int(np.abs(a["rois"] - b["rois"]).max())
            )
            metrics["max_score_delta"] = max(
                metrics["max_score_delta"],
                float(np.abs(a["scores"] - b["scores"]).max()),
            )
            metrics["mask_disagreement_fraction"] = max(
                metrics["mask_disagreement_fraction"],
                float(np.mean(a["masks"] != b["masks"])),
            )
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--worker-case")
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    paths = sorted(args.frames.glob("*.tiff"))
    ids = np.linspace(0, len(paths) - 1, 4, dtype=int).tolist()
    images = [read_thermal(paths[i]) for i in ids]
    if args.worker_case:
        threads, batch, layout, chunk = json.loads(args.worker_case)
        torch.set_num_threads(threads)
        with np.load(args.reference) as archive:
            reference = [
                {
                    key: archive[f"{i}_{key}"]
                    for key in ("rois", "scores", "class_ids", "masks")
                }
                for i in range(4)
            ]
        model = PVMaskRCNN().load_weights(args.weights)
        model.config.head_chunk = chunk
        if layout == "channels-last":
            model.to(memory_format=torch.channels_last)
            model.fpn.register_forward_pre_hook(
                lambda m, x: (x[0].contiguous(memory_format=torch.channels_last),)
            )
        elif layout == "nchw":
            model.fpn.register_forward_pre_hook(lambda m, x: (x[0].contiguous(),))
        predict(model, images, batch)
        samples, cpu = [], []
        for _ in range(args.repeats):
            start = time.perf_counter()
            cstart = time.process_time()
            actual = predict(model, images, batch)
            cpu.append(time.process_time() - cstart)
            samples.append(time.perf_counter() - start)
        row = dict(
            threads=threads,
            batch=batch,
            layout=layout,
            head_chunk=chunk,
            wall_samples_s=samples,
            cpu_samples_s=cpu,
            comparison=compare(actual, reference),
            detections=[len(r["scores"]) for r in actual],
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            environment={
                k: os.environ.get(k)
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            },
        )
        args.output.write_text(json.dumps(row, indent=2) + "\n")
        return
    cases = [
        (2, 2, "default", 64),
        (1, 1, "default", 64),
        (4, 1, "default", 64),
        (8, 1, "default", 64),
        (4, 2, "default", 64),
        (4, 4, "default", 64),
        (2, 2, "channels-last", 64),
        (4, 2, "channels-last", 64),
        (2, 2, "nchw", 64),
        (2, 2, "channels-last", 128),
        (4, 2, "channels-last", 128),
        (8, 2, "channels-last", 128),
        (8, 4, "channels-last", 128),
    ]
    torch.set_num_threads(2)
    model = PVMaskRCNN().load_weights(args.weights)
    reference = predict(model, images, 2)
    reference_path = args.output.with_suffix(".reference.npz")
    np.savez_compressed(
        reference_path,
        **{
            f"{i}_{key}": value
            for i, row in enumerate(reference)
            for key, value in row.items()
        },
    )
    del model, reference
    gc.collect()
    results = []
    order = np.random.default_rng(20261007).permutation(len(cases)).tolist()
    case_dir = args.output.with_suffix(".cases")
    case_dir.mkdir(exist_ok=True)
    for index in order:
        case = cases[index]
        env = dict(
            os.environ, OMP_NUM_THREADS=str(case[0]), MKL_NUM_THREADS=str(case[0])
        )
        output = case_dir / f"{index:02d}.json"
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--frames",
                str(args.frames),
                "--weights",
                str(args.weights),
                "--output",
                str(output),
                "--repeats",
                str(args.repeats),
                "--worker-case",
                json.dumps(case),
                "--reference",
                str(reference_path),
            ],
            env=env,
            check=True,
        )
        row = json.loads(output.read_text())
        results.append(row)
        payload = dict(
            frames=[paths[i].name for i in ids],
            repeats=args.repeats,
            torch=torch.__version__,
            order=order,
            results=results,
            notes=[
                "Every case uses a fresh subprocess with matching OMP/MKL thread limits, set before torch import.",
                "Per-case peak RSS includes held reference masks and is not the production pipeline peak.",
                "default uses contiguous weights with the existing channels-last-strided molded input.",
            ],
        )
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
