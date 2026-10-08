# PV-Hawk CPU benchmark tools

These tools benchmark the **actual pipeline functions** through the optional `main(work_dir, observer=...)` observer. The normal CLI needs no observer. Separate OpenSfM subprocesses expose each native stage while preserving execution order and failure handling.

Use the full Linux Docker image, an isolated copy of the input dataset, and the same YAML and checkpoints on every system. Run one benchmark at a time; record the host, Docker resources, software versions and input hashes. Do not run these tools against a directory whose generated outputs you need to preserve: pipeline tasks replace their output directories.

- `run_pipeline.py`: per-stage wall time, aggregate CPU seconds (including completed subprocesses), 50 ms sampled process-tree RSS, and nested segmentation component times. `--memory-format contiguous` means the original contiguous **weights**; the existing molded inputs have channels-last strides. `channels-last` converts model weights too.
- `inference_sweep.py`: four stratified frames, one warm-up pass, three measured passes for each batch/thread/layout/head-chunk candidate, each in a fresh process with matching backend thread environment variables. The fixed randomized case order is recorded. Screening results need full-dataset confirmation.
- `count_work.py`: dense Conv2d, ConvTranspose2d and Linear MACs using actual tensor shapes, parameter bytes, anchors, and proposal counts. One MAC counts as two conventional FLOPs. It does not count the entire pipeline or predict runtime from advertised hardware FLOPS.
- `profile_operators.py`: a separate, instrumented PyTorch CPU trace. Its timings are diagnostic and must not be mixed with production benchmark timings.

Example inside the full container:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=-1 \
python benchmarks/run_pipeline.py --workdir /data --output /data/benchmark.json \
  --threads 2 --opencv-threads 1
```

Wall time and CPU seconds are hardware-dependent. FLOP/MAC counts and fixed workload counts characterize computational work, but omit memory movement, branches, sorting, irregular geometry and many operators. Standardized performance comparisons require rerunning the same workload and verifying output quality on each target system. This is a custom PV-Hawk benchmark, **not an MLPerf submission or score**.

References: [MLPerf inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc), [MLPerf submission guide](https://docs.mlcommons.org/inference/submission/), [PyTorch profiler FLOP coverage](https://docs.pytorch.org/docs/main/profiler).

## Measured M5 CPU profile

Merge `cpu-m5-settings.yml` into your existing group's `settings` in `config.yml`, preserving your camera calibration and cluster ranges. Then run the regular pipeline with `bash benchmarks/run_cpu_m5.sh /path/to/workdir`. The script exports thread limits **before Python starts**. It does not enable benchmark instrumentation or alter the input configuration.

The preset is CPU-only: `gpu_count: 0` and `CUDA_VISIBLE_DEVICES=-1`. CPU inference honors `images_per_gpu` as its batch size. `head_chunk` changes the number of ROIs evaluated together, not the number of proposals; `memory_format: channels_last` changes tensor layout, not model weights or architecture. Defaults remain 64 and `default` respectively. Retraining and checkpoint conversion are unaffected.

Use a fresh subprocess for each thread-count experiment. [PyTorch requires thread configuration before eager/JIT/autograd work](https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html); [backend environment variables](https://docs.pytorch.org/docs/stable/torch_environment_variables.html) must be set before their libraries initialize. [OpenCV's environment reference](https://docs.opencv.org/4.12.0/d6/dea/tutorial_env_reference.html) documents `OPENCV_FOR_THREADS_NUM`.

## Report and validation

The measured results are in [the full report](../reports/benchmark-2026-10-07/REPORT.md), with HTML, charts, stage CSV and portable workload JSON alongside it. `validate_runs.py ROOT` expects `baseline-1` through `baseline-3`, `optimized-1` through `optimized-3`, and `input-manifest.json` beneath ROOT. It checks output integrity, segmentation equality and unchanged original inputs. `make_report.py ROOT OUTPUT` regenerates the report from the recorded experiment files. Report generation additionally requires Matplotlib and Mistune; these are documentation tools and are not runtime pipeline dependencies.
