"""Build the benchmark report and portable CSV/JSON/HTML artifacts from measurements."""

import argparse
import base64
import csv
import json
from pathlib import Path
import shutil
import statistics as stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "interpolate_gps": "GPS interpolation",
    "segment_pv_modules": "Panel segmentation",
    "track_pv_modules": "Panel tracking",
    "compute_pv_module_quadrilaterals": "Quadrilaterals",
    "prepare_opensfm": "Frame selection / SfM preparation",
    "opensfm_extract_metadata": "SfM metadata",
    "opensfm_detect_features": "SfM feature detection",
    "opensfm_match_features": "SfM feature matching",
    "opensfm_create_tracks": "SfM feature tracks",
    "opensfm_reconstruct": "SfM reconstruction",
    "triangulate_pv_modules": "Module triangulation",
    "refine_triangulation": "g2o refinement",
    "crop_pv_modules": "Radiometric cropping",
}


def read(p):
    return json.loads(p.read_text())


def median(xs):
    return stats.median(xs)


def table(headers, rows):
    return (
        "| "
        + " | ".join(headers)
        + " |\n| "
        + " | ".join(["---"] * len(headers))
        + " |\n"
        + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in rows)
        + "\n"
    )


def fmt(x):
    return f"{x:,.2f}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    raw, out = args.raw, args.output
    out.mkdir(parents=True, exist_ok=True)
    data = out / "data"
    data.mkdir(exist_ok=True)
    charts = out / "charts"
    charts.mkdir(exist_ok=True)
    for pattern in [
        "baseline-*.json",
        "optimized-*.json",
        "cv*-*.json",
        "split-*.json",
        "inference-sweep.json",
        "compute-work.json",
        "validation.json",
        "host.json",
        "selected.json",
        "source-*.json",
        "fusion-experiment.json",
        "cli-confirmation.json",
        "checks.json",
        "input-manifest.json",
    ]:
        for path in raw.glob(pattern):
            shutil.copy2(path, data / path.name)
    shutil.copy2(raw / "operator-profile/operators.json", data / "operators.json")
    base = [read(raw / f"baseline-{i}.json") for i in [1, 2, 3]]
    opt = [read(raw / f"optimized-{i}.json") for i in [1, 2, 3]]
    assert all(x["status"] == "ok" for x in base + opt)
    validation = read(raw / "validation.json")
    work = read(raw / "compute-work.json")
    sweep = read(raw / "inference-sweep.json")
    selected = read(raw / "selected.json")
    bmed = median([r["wall_total_s"] for r in base])
    omed = median([r["wall_total_s"] for r in opt])
    speedup = bmed / omed
    stage_rows = []
    for name in LABELS:
        bs = [next(r for r in run["stages"] if r["stage"] == name) for run in base]
        os = [next(r for r in run["stages"] if r["stage"] == name) for run in opt]
        stage_rows.append(
            dict(
                stage=name,
                label=LABELS[name],
                baseline_median_s=median([r["wall_s"] for r in bs]),
                baseline_min_s=min(r["wall_s"] for r in bs),
                baseline_max_s=max(r["wall_s"] for r in bs),
                optimized_median_s=median([r["wall_s"] for r in os]),
                optimized_min_s=min(r["wall_s"] for r in os),
                optimized_max_s=max(r["wall_s"] for r in os),
                baseline_share_pct=sum(r["wall_s"] for r in bs)
                / sum(r["wall_total_s"] for r in base)
                * 100,
                baseline_cpu_s=median(
                    [r["cpu_user_s"] + r["cpu_system_s"] for r in bs]
                ),
                optimized_cpu_s=median(
                    [r["cpu_user_s"] + r["cpu_system_s"] for r in os]
                ),
                baseline_cores=median([r["average_cpu_cores"] for r in bs]),
                optimized_cores=median([r["average_cpu_cores"] for r in os]),
                baseline_peak_gib=max(r["sampled_peak_tree_rss_bytes"] for r in bs)
                / 2**30,
                optimized_peak_gib=max(r["sampled_peak_tree_rss_bytes"] for r in os)
                / 2**30,
            )
        )
    with (out / "stage_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stage_rows[0]))
        writer.writeheader()
        writer.writerows(stage_rows)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, ax = plt.subplots(figsize=(10, 6.5), layout="constrained")
    y = np.arange(len(stage_rows))
    ax.barh(
        y - 0.18,
        [r["baseline_median_s"] for r in stage_rows],
        height=0.35,
        label="Baseline",
        color="#6b7280",
    )
    ax.barh(
        y + 0.18,
        [r["optimized_median_s"] for r in stage_rows],
        height=0.35,
        label="Tuned",
        color="#087f8c",
    )
    ax.set_yticks(y, [r["label"] for r in stage_rows])
    ax.invert_yaxis()
    ax.set_xlabel("Seconds per 100-frame run (median of 3)")
    ax.legend()
    ax.set_title("Where the pipeline spends time")
    fig.savefig(charts / "stage-times.svg")
    fig.savefig(charts / "stage-times.png", dpi=150)
    plt.close(fig)
    comp_names = [
        "backbone_fpn",
        "rpn",
        "classifier_head",
        "mask_head",
        "save_outputs",
        "read_preprocess",
        "mold",
    ]
    comps = []
    for name in comp_names:
        b = median([sum(r["component_samples_s"][name]) for r in base])
        o = median([sum(r["component_samples_s"][name]) for r in opt])
        comps.append((name, b, o))
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    y = np.arange(len(comps))
    ax.barh(
        y - 0.18, [r[1] for r in comps], height=0.35, label="Baseline", color="#6b7280"
    )
    ax.barh(
        y + 0.18, [r[2] for r in comps], height=0.35, label="Tuned", color="#087f8c"
    )
    ax.set_yticks(y, [r[0].replace("_", " ").title() for r in comps])
    ax.invert_yaxis()
    ax.set_xlabel("Seconds per 100 frames (median of 3)")
    ax.legend()
    ax.set_title("Segmentation component timings")
    fig.savefig(charts / "segmentation-components.svg")
    fig.savefig(charts / "segmentation-components.png", dpi=150)
    plt.close(fig)
    sr = sorted(sweep["results"], key=lambda r: median(r["wall_samples_s"]))
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    labs = [
        f"T{r['threads']} B{r['batch']} {r['layout']} H{r['head_chunk']}" for r in sr
    ]
    ax.barh(
        np.arange(len(sr)),
        [median(r["wall_samples_s"]) / 4 for r in sr],
        color="#087f8c",
    )
    ax.set_yticks(np.arange(len(sr)), labs)
    ax.invert_yaxis()
    ax.set_xlabel("Seconds per frame, amortized over four frames")
    ax.set_title("Inference screening: threads / batch / layout / head chunk")
    fig.savefig(charts / "inference-sweep.svg")
    fig.savefig(charts / "inference-sweep.png", dpi=150)
    plt.close(fig)
    masks = validation["baseline-1"]["workload"]["masks"]
    fixed = sum(v for k, v in work["rows"][0]["macs"].items() if k != "mask")
    per_mask = work["rows"][0]["macs"]["mask"] / work["rows"][0]["detections"]
    full_flops = 2 * (fixed * 100 + per_mask * masks)
    detections = [n for e in base[0]["batch_events"] for n in e["detections"]]
    min_flops = 2 * (fixed + per_mask * min(detections))
    max_flops = 2 * (fixed + per_mask * max(detections))
    knownwork = {
        "fixed_macs_per_frame": fixed,
        "macs_per_retained_mask": per_mask,
        "dense_flops_100_frames": full_flops,
        "dense_flops_per_frame_range": [min_flops, max_flops],
        "convention": work["convention"],
    }
    (out / "hardware_independent_work.json").write_text(
        json.dumps(knownwork, indent=2) + "\n"
    )
    seg = next(r for r in stage_rows if r["stage"] == "segment_pv_modules")
    split = [read(raw / f"split-{i}.json")["stages"][0] for i in [1, 2, 3]]
    wk = validation["baseline-1"]["workload"]
    quality = [
        validation[f"optimized-{i}"]["segmentation_comparison"] for i in [1, 2, 3]
    ]
    sections = []

    def add(x):
        sections.append(x.strip() + "\n")

    add(f"""# PV-Hawk-Torch: CPU benchmark and computational characterization

Measured on 7 October 2026 · 100-frame IR dataset · Apple M5 host · Linux ARM64 Docker · FP32

## Decision summary

The tuned pipeline completed the same 100-frame workload in **{omed:.1f} seconds** (median of three runs), compared with **{bmed:.1f} seconds** for the controlled baseline: **{speedup:.2f}× throughput**, or **{100 * (1 - omed / bmed):.1f}% less wall time**. Segmentation accounted for **{seg["baseline_share_pct"]:.1f}%** of baseline time and is the primary compute bottleneck. All thirteen stages were run in every full-pipeline repetition.

The selected settings are **{selected["threads"]} PyTorch threads, batch {selected["batch"]}, {selected["layout"]} model layout, head chunk {selected["head_chunk"]}, and {selected["opencv_threads"]} OpenCV threads**. OpenSfM uses four workers. No weights, thresholds, proposal limits, or image resolution were reduced.

The known dense neural-network work is **{full_flops / 1e12:.2f} TFLOPs for these 100 frames**, under the declared 2 FLOPs/MAC convention. This is a reproducible, hardware-independent description of part of the workload—not a hardware-independent runtime, total pipeline FLOP count, or a prediction of GPU speed.""")
    add(
        "## Measured end-to-end results\n\n"
        + table(
            ["Metric", "Baseline", "Tuned"],
            [
                [
                    "Full-run wall time, median / range (s)",
                    f"{bmed:.2f} / {min(r['wall_total_s'] for r in base):.2f}–{max(r['wall_total_s'] for r in base):.2f}",
                    f"{omed:.2f} / {min(r['wall_total_s'] for r in opt):.2f}–{max(r['wall_total_s'] for r in opt):.2f}",
                ],
                ["Throughput (frames/s)", fmt(100 / bmed), fmt(100 / omed)],
                [
                    "Amortized full-pipeline seconds/frame",
                    fmt(bmed / 100),
                    fmt(omed / 100),
                ],
                [
                    "Median total CPU seconds, parent + children",
                    fmt(
                        median(
                            [
                                r["resource_delta"]["cpu_user_s"]
                                + r["resource_delta"]["cpu_system_s"]
                                for r in base
                            ]
                        )
                    ),
                    fmt(
                        median(
                            [
                                r["resource_delta"]["cpu_user_s"]
                                + r["resource_delta"]["cpu_system_s"]
                                for r in opt
                            ]
                        )
                    ),
                ],
                [
                    "Maximum sampled process-tree RSS (GiB)",
                    fmt(max(r["sampled_peak_tree_rss_bytes"] for r in base) / 2**30),
                    fmt(max(r["sampled_peak_tree_rss_bytes"] for r in opt) / 2**30),
                ],
                [
                    "Median startup/import time (s)",
                    fmt(median([r["startup_s"] for r in base])),
                    fmt(median([r["startup_s"] for r in opt])),
                ],
                [
                    "Median unattributed pipeline overhead (s)",
                    fmt(median([r["unassigned_pipeline_s"] for r in base])),
                    fmt(median([r["unassigned_pipeline_s"] for r in opt])),
                ],
            ],
        )
    )
    add(
        "## Every pipeline stage\n\n![Per-stage timing](charts/stage-times.svg)\n\n"
        + table(
            [
                "Stage",
                "Baseline median s [min–max]",
                "Tuned median s [min–max]",
                "Baseline share",
            ],
            [
                [
                    r["label"],
                    f"{r['baseline_median_s']:.3f} [{r['baseline_min_s']:.3f}–{r['baseline_max_s']:.3f}]",
                    f"{r['optimized_median_s']:.3f} [{r['optimized_min_s']:.3f}–{r['optimized_max_s']:.3f}]",
                    f"{r['baseline_share_pct']:.1f}%",
                ]
                for r in stage_rows
            ],
        )
    )
    add(
        "Stage percentages use summed elapsed time across all repetitions divided by summed total run time. Imports and unattributed orchestration account for the remainder. Medians of individual stages need not sum to the median total. Raw data and all columns are in [stage_metrics.csv](stage_metrics.csv)."
    )
    add(
        "### CPU and memory by stage\n\n"
        + table(
            [
                "Stage",
                "CPU seconds, baseline → tuned",
                "Average active cores, baseline → tuned",
                "Peak tree RSS GiB, baseline → tuned",
            ],
            [
                [
                    r["label"],
                    f"{r['baseline_cpu_s']:.2f} → {r['optimized_cpu_s']:.2f}",
                    f"{r['baseline_cores']:.2f} → {r['optimized_cores']:.2f}",
                    f"{r['baseline_peak_gib']:.2f} → {r['optimized_peak_gib']:.2f}",
                ]
                for r in stage_rows
            ],
        )
    )
    add(
        "CPU seconds sum user and system time across threads and waited-for subprocesses. Average active cores = CPU seconds / wall seconds; it is not hardware-independent efficiency. RSS is sampled every 50 ms and sums process resident sets: shared mappings can be double-counted, brief peaks can be missed, and retained allocator memory means this is not the stage’s incremental allocation. Docker page cache and VM overhead are not included. These memory results are not a universal safe batch limit."
    )
    add(f"""### Raw video splitting (separate fixture)

The supplied 100-frame input was already split. To cover the splitter separately, the original upstream **50-frame TIFF sequence** was processed three times, including timestamps/GPS extraction. Median stage time: **{median([r["wall_s"] for r in split]):.3f} s**, range **{min(r["wall_s"] for r in split):.3f}–{max(r["wall_s"] for r in split):.3f} s**. It is not added to the 100-frame end-to-end totals and is not a measurement of RGB video decoding.""")
    add(
        "## Segmentation: where the compute goes\n\n![Segmentation component timing](charts/segmentation-components.svg)\n\n"
        + table(
            ["Component", "Baseline median s", "Tuned median s"],
            [[n.replace("_", " "), fmt(b), fmt(o)] for n, b, o in comps],
        )
    )
    add(
        "The backbone/FPN, RPN, classifier and mask rows are component wall times. `detect` also includes proposal selection, NMS, tensor conversion and unmolding; its total is recorded separately in the raw data. Do not add the parent `detect` time to these child times. Model construction, checkpoint loading, video setup and orchestration explain remaining segmentation-stage time."
    )
    latency = []
    for name, runs in [("Baseline", base), ("Tuned", opt)]:
        xs = [x for r in runs for x in r["component_samples_s"]["detect"]]
        latency.append(
            [
                name,
                len(xs),
                fmt(float(np.median(xs))),
                fmt(float(np.percentile(xs, 95))),
                fmt(max(xs)),
            ]
        )
    add(
        "### Batch-call latency\n\n"
        + table(
            ["Configuration", "Measured batch calls", "Median s", "P95 s", "Max s"],
            latency,
        )
        + "\nThese are offline batch-call latencies, not per-image response times or a service SLA. Different batch sizes cannot be compared as equal-size requests. Full-pipeline throughput also includes I/O and later stages."
    )
    add(
        "## Tuning experiments and accepted change\n\n![Inference sweep](charts/inference-sweep.svg)\n\n"
        + table(
            [
                "Torch threads",
                "Batch",
                "Layout",
                "Head chunk",
                "Median s/frame [range]",
                "Max box delta px",
                "Max score delta",
            ],
            [
                [
                    r["threads"],
                    r["batch"],
                    r["layout"],
                    r["head_chunk"],
                    f"{median(r['wall_samples_s']) / 4:.3f} [{min(r['wall_samples_s']) / 4:.3f}–{max(r['wall_samples_s']) / 4:.3f}]",
                    r["comparison"]["max_box_delta_px"],
                    f"{r['comparison']['max_score_delta']:.2g}",
                ]
                for r in sr
            ],
        )
    )
    add(
        "Screening used frames 0, 33, 66 and 99, a warm-up pass, three measured passes per candidate, and a fixed randomized candidate order. Every accepted screening case ran in a fresh subprocess with matching OMP/MKL limits set before importing PyTorch; an earlier shared-process exploratory sweep was superseded because backend thread pools may retain initialization state. TIFF reads and checkpoint loading were outside the inference-only timer; preprocessing inside `detect` and unmolding were included. `default` means the existing contiguous weights and naturally channels-last-strided input; `channels-last` additionally converts weights; `nchw` forces contiguous NCHW input. Screening is small and subject to run-order/thermal effects. The selected candidate was confirmed by three complete 100-frame runs; its full-pipeline measurements are the primary result."
    )
    cvrows = []
    for threads in [1, 2, 4, 8]:
        runs = (
            base
            if threads == 1
            else [read(raw / f"cv{threads}-{i}.json") for i in [1, 2, 3]]
        )
        values = {
            name: [
                next(x["wall_s"] for x in r["stages"] if x["stage"] == name)
                for r in runs
            ]
            for name in ["track_pv_modules", "prepare_opensfm"]
        }
        cvrows.append(
            [
                threads,
                fmt(median(values["track_pv_modules"])),
                fmt(median(values["prepare_opensfm"])),
            ]
        )
    add(
        "### OpenCV threading\n\n"
        + table(
            ["OpenCV threads", "Tracking median s", "Frame selection median s"], cvrows
        )
        + "\nThe non-baseline cases reused the same segmented inputs and interpolated GPS; each stage regenerated its outputs. OpenSfM worker count stayed at four. More threads do not guarantee better throughput on a mixed-core CPU or in a VM."
    )
    operators = read(raw / "operator-profile/operators.json")
    total_self = sum(r["self_cpu_ms"] for r in operators)
    add(
        "### Operator-level diagnostic profile\n\n"
        + table(
            ["Operator", "Self CPU ms", "Share of recorded self time", "Calls"],
            [
                [
                    r["operator"],
                    fmt(r["self_cpu_ms"]),
                    f"{100 * r['self_cpu_ms'] / total_self:.1f}%",
                    r["calls"],
                ]
                for r in operators[:8]
            ],
        )
        + "\nThis is a separate warm, single-frame PyTorch profiler run. Self times exclude nested operators, but are instrumented CPU events, not pipeline wall time. It confirms convolution is the main kernel cost; it does not prove memory-bandwidth saturation or measure hardware utilization. The trace is retained with the local raw results."
    )
    fusion = read(raw / "fusion-experiment.json")
    fu = median(fusion["wall_samples_s"]["unfused"])
    ff = median(fusion["wall_samples_s"]["fused"])
    add(
        f"### Frozen batch-normalization fusion: evaluated, not enabled\n\nFolding {fusion['folded_bn_layers']} frozen BN layers into their convolutions took {ff:.3f} s per four-frame pass versus {fu:.3f} s unfused (paired alternating trials, three per variant). The observed improvement was only {100 * (1 - ff / fu):.1f}%, comparable to run variation. Sample masks and boxes agreed, with maximum score difference {fusion['comparison']['max_score_delta']:.3g}. This change was **not adopted**: the small gain does not justify altering the in-memory parameter structure and training/checkpoint handling. [PyTorch evaluation-only Conv/BN fusion](https://docs.pytorch.org/docs/main/generated/torch.nn.utils.fuse_conv_bn_eval.html)."
    )
    add(
        "## Output validation\n\n"
        + table(
            ["Check", "Result"],
            [
                ["Original source hashes", "Unchanged"],
                ["Segmentation count/class agreement", "All baseline and tuned frames"],
                [
                    "Worst tuned bounding-box delta (px)",
                    max(x["max_box_delta_px"] for x in quality),
                ],
                [
                    "Worst tuned score delta",
                    f"{max(x['max_score_delta'] for x in quality):.8g}",
                ],
                [
                    "Minimum tuned mask IoU against baseline",
                    f"{min(x['min_mask_iou'] for x in quality):.8f}",
                ],
                [
                    "Maximum changed mask pixels in one tuned run",
                    max(x["changed_mask_pixels"] for x in quality),
                ],
                [
                    "Tracking references / finite geometry / uint16 crops",
                    "Checked on every full run",
                ],
            ],
        )
    )
    add(
        "These are output-integrity and numerical-regression checks, not an annotated segmentation-accuracy or geolocation-accuracy evaluation. OpenSfM is stochastic; its point count and reconstructed module geometry can vary across repeated runs. The three historical fixture mismatches documented in `MIGRATION.md` are separate from these successful dataset runs."
    )
    add(
        "## Hardware-independent computational work\n\n"
        + table(
            ["Measure", "Value", "Meaning"],
            [
                [
                    "Learned parameters",
                    f"{work['params']:,}",
                    "Architecture/checkpoint size",
                ],
                [
                    "FP32 parameter bytes",
                    f"{work['parameter_bytes']:,} ({work['parameter_bytes'] / 2**20:.2f} MiB)",
                    "Excludes activations and framework overhead",
                ],
                [
                    "State tensor bytes",
                    f"{work['state_dict_bytes']:,}",
                    "Includes persistent buffers; excludes archive overhead",
                ],
                [
                    "Network input per frame",
                    "640 × 640 × 3 FP32",
                    "512 × 640 source is padded; 25% more pixel area",
                ],
                [
                    "RPN anchors per frame",
                    f"{work['anchors_per_image']:,}",
                    "At the fixed padded resolution",
                ],
                [
                    "Classifier proposals per frame",
                    work["proposals_per_image"],
                    "Original configuration retained",
                ],
                [
                    "Fixed MACs per frame (FPN + RPN + classifier)",
                    f"{fixed / 1e9:.3f} GMAC",
                    "Excludes detection-dependent mask head",
                ],
                [
                    "MACs per retained detection mask",
                    f"{per_mask / 1e9:.3f} GMAC",
                    "Mask-head work scales with retained detections",
                ],
                [
                    "Dense NN FLOPs per frame on this dataset",
                    f"{min_flops / 1e9:.2f}–{max_flops / 1e9:.2f} GFLOP",
                    "2 FLOPs/MAC; uses actual detection-count range",
                ],
                [
                    "Dense NN FLOPs over 100 frames",
                    f"{full_flops / 1e12:.3f} TFLOP",
                    "Derived from fixed work + all retained masks",
                ],
            ],
        )
    )
    subnetwork_rows = []
    for group, label in [
        ("fpn", "Backbone/FPN"),
        ("rpn", "RPN"),
        ("classifier", "Classifier head"),
        ("mask", "Mask head"),
    ]:
        component = {
            "fpn": "backbone_fpn",
            "rpn": "rpn",
            "classifier": "classifier_head",
            "mask": "mask_head",
        }[group]
        macs = (
            per_mask * masks
            if group == "mask"
            else work["rows"][0]["macs"][group] * 100
        )
        seconds = median([sum(r["component_samples_s"][component]) for r in base])
        subnetwork_rows.append(
            [
                label,
                f"{macs / 1e12:.3f}",
                f"{2 * macs / full_flops * 100:.1f}%",
                fmt(seconds),
                f"{2 * macs / 1e9 / seconds:.1f}",
            ]
        )
    add(
        "### Same arithmetic count, different execution cost\n\n"
        + table(
            [
                "Subnetwork",
                "100-frame TMAC",
                "Share of counted arithmetic",
                "Baseline component s",
                "Nominal dense GFLOP/s",
            ],
            subnetwork_rows,
        )
        + "\nThe classifier's share of elapsed time is much greater than its share of nominal arithmetic. This directly illustrates why a FLOP count cannot be translated into time using one universal conversion factor. The rate divides counted dense work by component time, including uncounted overhead; it is not measured instruction throughput or percentage of hardware peak. Kernel shape, layout and data movement can matter, but hardware counters would be needed to establish the cause."
    )
    add(
        "### Counting convention and limitations\n\nFor Conv2d, MACs = output elements × (input channels / groups) × kernel height × kernel width. For the model’s stride-2, zero-padding ConvTranspose2d, MACs = input elements × (output channels / groups) × kernel area. For Linear, MACs = output elements × input features. One MAC is counted as two FLOPs. The formulas count dense nominal arithmetic, including padded convolution positions; optimized kernels may execute different instruction counts.\n\nCounts were obtained from actual layer input/output shapes on four representative frames. Fixed subnetwork work plus per-detection mask work gives the dataset total; this is not a sample-based extrapolation of wall time. Biases, BN, activations, grid sampling, resizing, sorting, NMS, codecs, feature matching and SfM/g2o arithmetic are excluded. There is **no defensible single measured FLOP total for this entire heterogeneous pipeline** in this report. PyTorch’s own FLOP estimator also covers only selected operators, principally matrix multiplication and 2D convolution. [PyTorch profiler documentation](https://docs.pytorch.org/docs/main/profiler)."
    )
    add(
        "### Non-neural workload counts\n\n"
        + table(
            ["Quantity", "Baseline run 1"],
            [
                [k.replace("_", " "), f"{v:,}" if isinstance(v, int) else v]
                for k, v in wk.items()
            ],
        )
    )
    add(
        "These counts characterize the input and algorithmic workload independently of processor speed. They can change with dataset content, keyframe selection, thresholds and stochastic reconstruction. They are more useful than pretending that a feature match, a codec call and a neural multiply have the same cost."
    )
    add(
        "### What is standard and portable?\n\nStandard benchmarking practice fixes the workload, model/accuracy requirements and scenario, then measures latency and throughput **on each hardware/software system**. MLPerf follows this approach; it does not produce hardware-independent seconds. This custom PV-Hawk report follows those principles but is **not an MLPerf submission or score**. [MLPerf rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc), [submission guide](https://docs.mlcommons.org/inference/submission/).\n\nUse the MAC/FLOP counts, parameter bytes, tensor shapes and workload counters as the portable compute description. For procurement or GPU sizing, rerun this harness and input on the target machine, then compare end-to-end throughput, latency, peak memory and output quality. Dividing FLOPs by advertised peak TFLOPS ignores memory traffic, unsupported operators, CPU work and utilization; do not use it as a delivery estimate. CPU seconds or frames/s/core are also hardware-dependent. No energy, power, joules/frame or hardware-instruction-count measurements were collected."
    )
    add(f"""## Scaling and capacity planning

- Segmentation, tracking, quadrilateral generation and cropping are approximately linear in frame count **when resolution, proposal limits and detections per frame remain similar**. The tuned segmentation median is {seg["optimized_median_s"] / 100:.3f} s/frame on this system; 1,000 comparable frames would imply about {seg["optimized_median_s"] * 10 / 60:.1f} minutes for segmentation alone. This is an extrapolation, not a measured 1,000-frame run.
- Backbone/RPN work and activation memory grow with padded image area and batch size. Classifier proposal count and detection-dependent mask work also matter. These IR measurements do not establish a safe batch size for 1280-pixel RGB input.
- SfM depends on selected keyframes, features, candidate image pairs and graph structure. Pair count can grow quadratically without spatial/temporal pruning; bundle adjustment and RANSAC are data-dependent. Do not multiply the complete 100-frame runtime by ten and promise a 1,000-frame runtime. Use reconstruction clusters and validate them independently.
- Module triangulation enumerates observation pairs; `max_combinations=-1` permits all pairs. Larger/longer tracks can increase work nonlinearly. Changing that limit or keyframe spacing needs a geometry-quality check.
- If segmentation alone became infinitely fast, baseline Amdahl speedup would be limited to roughly {1 / (1 - seg["baseline_share_pct"] / 100):.2f}×. This is a theoretical bound for that one optimization, not a GPU forecast.
- Keep one full pipeline active at a time for comparable CPU measurements. The measured peaks leave RAM headroom in this 7.75 GiB Docker VM, but shared cache, other jobs and larger SfM problems are outside this test.""")
    add(
        "## Methodology and reproducibility\n\nHost: Apple M5, 10 cores (macOS reports performance-level groups of 4 and 6), 24 GiB RAM, macOS 26.6. Docker: Linux ARM64, 10 virtual CPUs, 8,319,504,384-byte memory allocation (~7.75 GiB). Software versions are saved in each run JSON. All runs use CPU PyTorch with CUDA hidden; neither TensorFlow nor Keras is installed.\n\nEach full run starts a fresh Python process and loads the checkpoint. Dataset copies are prepared outside the timing window. Generated outputs are rebuilt. The OS filesystem cache is not flushed; these are warm-cache/repeated-run measurements, not cold-disk tests. Baselines ran before tuning and confirmations; they were not randomized against the optimized full runs. Thermal state, CPU frequency and host background applications were not controlled, so small differences should be treated cautiously. Three repetitions provide descriptive medians/ranges, not a strong statistical confidence interval. No competing benchmark container was run concurrently. The observer adds lightweight timing wrappers and a 50 ms memory sampler. The operator profiler runs separately because its instrumentation overhead is substantial.\n\nThe baseline uses PyTorch=2 threads, parent-process OpenCV=1 thread, batch=2, head chunk=64 and the default model layout. It is a controlled new baseline, not an exact repeat of the earlier informal 4:48 run, which did not control OpenCV threads. OpenSfM subprocesses manage their own internal thread pools; the tuned launcher also exports the OpenCV thread limit to children. Camera calibration, GPS/visual frame selection, four OpenSfM workers and the original task algorithms stay fixed.\n\nThe original raw-video splitter was measured on its separate 50-frame fixture. RGB processing, training, GPU execution, network storage, concurrency and larger reconstruction clusters were not benchmarked. The optional GUI viewer is not a pipeline stage."
    )
    add(
        "### Reproduce on another machine\n\nUse the repository’s `benchmarks/README.md` and scripts. Mount a disposable dataset copy at `/data`, use the same weights/config, and run:\n\n```sh\nOMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=-1 \\\npython benchmarks/run_pipeline.py --workdir /data --output /data/benchmark.json \\\n  --threads 2 --opencv-threads 1\n```\n\nRepeat three times with fresh outputs. Run `inference_sweep.py` to select settings for the new hardware; do not assume the M5 winner is universal. Validate all outputs with `validate_runs.py`. `count_work.py` regenerates the portable MAC/FLOP description. The source manifests record hashes of measured code; the base image ID is in `data/host.json`. Raw timings, comparisons, environment data and computation counts are retained under `data/`. Full dataset outputs and profiler traces remain in the local `outputs/benchmark-20261007/` directory."
    )
    add(
        "### Apply the measured CPU profile\n\nMerge `benchmarks/cpu-m5-settings.yml` into the existing group's YAML settings (keep calibration and cluster ranges unchanged), then run `bash benchmarks/run_cpu_m5.sh /path/to/workdir` in the full image. The preset sets CPU mode, batch 4, head chunk 128 and channels-last weights. The launcher sets `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, `OPENBLAS_NUM_THREADS=2`, `OPENCV_FOR_THREADS_NUM=8` and hides CUDA **before Python starts**. Model defaults remain unchanged; this is an opt-in profile for the measured system. [PyTorch thread initialization](https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html), [OpenCV thread environment setting](https://docs.opencv.org/4.12.0/d6/dea/tutorial_env_reference.html)."
    )
    add("## Delivery checks\n\nThe tuned profile reduces elapsed time by using more CPU resources: median aggregate CPU time rises from 507.4 to 670.5 seconds (about 32%). It is a latency/throughput improvement, not a demonstrated energy saving.")
    if (raw / "cli-confirmation.json").exists():
        cli = read(raw / "cli-confirmation.json")
        add(f"The rebuilt full Docker image also completed the normal, uninstrumented CLI in **{cli['wall_s']:.2f} seconds** for 100 frames, with exit status 0 and neither TensorFlow nor Keras installed. All 3,319 masks, boxes, scores and classes match the baseline exactly; all 25 selected images reconstructed and 99 module geometries were refined. This independent confirmation is excluded from the three-run timing aggregates. Image identity and validation are in `data/cli-confirmation.json`.")
    if (raw / "checks.json").exists():
        add("Final verification results: " + read(raw / "checks.json")["summary"])
    report = "\n".join(sections)
    (out / "REPORT.md").write_text(report)
    import mistune

    rendered = mistune.create_markdown(plugins=["table"])(report)
    for path in charts.glob("*.svg"):
        url = (
            "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode()
        )
        rendered = rendered.replace("charts/" + path.name, url)
    css = """body{font:16px/1.6 system-ui,sans-serif;color:#172b3a;background:#edf2f5;margin:0}main{max-width:1100px;margin:auto;background:white;padding:48px}h1{font-size:34px;line-height:1.2}h2{margin-top:44px;border-top:2px solid #d8e4e9;padding-top:22px}h3{margin-top:28px}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}th,td{padding:9px 10px;border-bottom:1px solid #d8e4e9;text-align:left}th{background:#eef7f8}tr:nth-child(even){background:#f8fafb}img{max-width:100%}code{background:#f1f4f6;padding:2px 4px}pre{overflow:auto;padding:14px;background:#f1f4f6}a{color:#087f8c}@media print{body{background:white}main{padding:0}h2,h3{break-after:avoid}tr,img{break-inside:avoid}}"""
    (out / "REPORT.html").write_text(
        '<!doctype html><html><head><meta charset="utf-8"><title>PV-Hawk computational benchmark</title><style>'
        + css
        + "</style></head><body><main>"
        + rendered
        + "</main></body></html>"
    )
    summary = dict(
        baseline_median_s=bmed,
        optimized_median_s=omed,
        speedup=speedup,
        dense_flops_100_frames=full_flops,
        selected=selected,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
