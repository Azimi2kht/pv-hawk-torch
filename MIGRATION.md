# Migration scope and validation

Base: [LukasBommes/PV-Hawk](https://github.com/LukasBommes/PV-Hawk), commit `12f58b419999a52af00ea35dacd79dae652be3f1`.

## What is preserved

The YAML task names, grouping, input-directory layout, camera calibration, preprocessing, tracking, quadrilateral estimation, triangulation, cropping, mapping algorithms and dataset version remain upstream's. Segmentation still writes `masks/<frame>/mask_<id>.png`, `rois/<frame>.csv` and `preview.avi`. The original integration data has not been replaced or regenerated.

The panel model is ResNet-101 + FPN with the original convolution biases, bottleneck strides, BN epsilon/statistics, nearest-neighbor pyramid upsampling, endpoint-aligned crop-and-resize, anchors, normalized coordinates, class-specific box deltas and mask threshold. The neural-network layers derive from [multimodallearning/pytorch-mask-rcnn](https://github.com/multimodallearning/pytorch-mask-rcnn), commit `809abba590db89779ac02c42286135f18ea08b53`, with its MIT license retained. Its old custom CUDA extensions are not used.

## What changed

- Removed the entire graph/session model package and all active imports of its frameworks. Conversion uses h5py, NumPy and PyTorch only.
- Added strict `.h5` to `.pth` conversion, IR/RGB inference, a weight downloader, and PyTorch fine-tuning with the five Mask R-CNN losses. Each IR/RGB/COCO source converts all 690 HDF5 tensors, with strict shape/name checks and lossless checkpoint reload.
- Replaced the training notebook. The original annotation format, frozen BN, SGD, heads/all training phases, evaluation metrics and class definitions remain available. Training RNG, rotation interpolation, optimizer trajectory and framework-specific callback APIs are not identical. A legacy Keras optimizer checkpoint is not resumable; fine-tuning starts from weights.
- Updated Python dependencies for 3.10–3.12. OpenCV/numerical-library changes can affect exact serialized output.
- Replaced the Docker base and CI. The full image retains upstream's g2o fork and bundled OpenSfM. Build-only compatibility changes use modern pybind11, disable x86-only vector flags on ARM, and repair setuptools discovery and iterator bindings. Reconstruction algorithms were not swapped for another SfM package. The g2o fork is pinned at `b49aa65af6bdf3f938286dc31d4b533d53ba080f`. Native verification also exposed two small upstream edge cases: empty triangulation arrays need shape `(0,3)`, and midpoint triangulation must select floating-point `abs`, not truncate determinants through the integer overload. Both are repaired; geometry formulas are unchanged.
- Resolved defaults and OpenSfM paths relative to the source tree. Mapping imports are lazy so other pipeline tasks do not require g2o installed. The CLI and native integration test now check subprocess exit codes; the test regenerates derived data instead of accepting stale copied reconstruction files.
- Eager inference handles the final partial batch directly. Positive `gpu_count` selects one CUDA device if available, otherwise CPU; this is not multi-GPU execution. MPS is not supported by torchvision NMS.
- `detect(images)` runs the backbone/RPN on the full image batch and evaluates proposal heads per image in memory-bounded chunks. ROI pooling explicitly routes every ROI to its batch image and preserves image/ROI order; ambiguous flat ROIs with multi-image features raise an error. Training uses per-image gradient accumulation for its optimizer batches.
- Docker uses CPU PyTorch wheels on ARM64 and CUDA-enabled wheels on x86-64. The ARM choice avoids an incompatible NVIDIA wheel selected by the default package index; dependency checks run during the build.
- The separate interactive Pangolin visualization script is retained; its optional GUI dependencies must be installed separately. It is not used by a pipeline task.

## Verified locally

All Python checks were run in a new isolated environment with **neither TensorFlow nor Keras installed**. `uv pip check` passes. A test scans project Python/notebook imports and checks both frameworks are absent.

- 40 unit/migration tests passed, including upstream Python unit tests, exact preprocessing rounding, crop sampling, multi-image ROI routing and batched inference equivalence, actual IR inference, and nonzero gradients for RPN, classification, box and mask losses.
- The original 50-frame segmentation integration test passed, including original expected mask-file counts, image dimensions and dtypes.
- Original tracking, quadrilateral, splitting and triangulation integration tests passed.
- The October 6 combined run of unit/migration tests and those five integration tests (including 50-frame segmentation) passed: **45 tests** in the TensorFlow/Keras-free environment, after the batching fix.
- `main.py` completed a YAML-driven one-frame segmentation run with its regular PNG/CSV/AVI outputs.
- The complete 13-stage pipeline from GPS interpolation through cropping passed on all 100 frames in the user's `splitted_reduced` PV-Hawk dataset, in the rebuilt ARM64 Docker image with PyTorch `2.14.1+cpu`, no TensorFlow/Keras, and inference batches of two. It produced 3,319 masks/tracked observations/quadrilaterals/crops, 105 distinct tracks, a reconstruction of all 25 selected images with 13,954 points, and 99 triangulated/refined modules. Checks verified mask/ROI correspondence, tracking references, finite 3D/GeoJSON coordinates, uint16 crops, complete 100-frame preview videos, and unchanged source hashes. This is execution/output-integrity validation, not an annotated accuracy evaluation. Video splitting was already complete in the supplied input. Local artifacts are in `outputs/pipeline-splitted-reduced-20261006/` (ignored by Git).
- One training epoch on a synthetic fixture completed, saved weights, and strictly reloaded them. This validates the training execution path, not learned model accuracy.
- Both IR and RGB checkpoints strictly loaded; RGB completed a blank-frame smoke test at the original 1280-pixel padded input size. No annotated RGB accuracy evaluation was available.
- The IR sample from the earlier conversion produced 36 panels at confidence >= 0.9 on CPU. Conversion of the upstream COCO checkpoint also passed.
- Full Docker image compiled g2o and OpenSfM on Linux ARM64 and passed native module imports and the no-legacy-framework assertion. On October 6, 20 native geometry tests and both OpenSfM reconstruction and g2o refinement integration tests passed. Reconstruction regenerated its derived data from scratch. NVIDIA/CUDA execution has not been tested on this Mac.
- Sphinx documentation builds without warnings. The added Python code passes Ruff's undefined-name/import checks.

Earlier operator-level comparisons against equivalent TF2 operations showed maximum errors of approximately 4.8e-5 for FPN features and 3.7e-6 for mask probabilities. That optional comparison script is deliberately not a dependency or part of this repository. End-to-end original-TF1 bitwise parity and equivalent retraining accuracy are not claimed.

## Inherited fixture discrepancies

A run of the original non-native regression subset produced **38 passes and three failures**, before adding the four new migration tests. The failing assertions are retained and disclosed rather than relabeling changed data as ground truth:

1. `test_interpolate_gps`: exact floating-point comparison differs by at most `7.16e-10` with the modern numerical environment.
2. `test_cropping`: TIFF byte comparisons differ; across 1,641 crops the decoded maximum difference was 8 radiometric counts, with mean absolute difference about `0.000196`. The crop algorithm is unchanged.
3. `test_prepare_opensfm`: the stored JPEG fixture was generated with undistortion enabled, whereas the current upstream source explicitly writes frames with `undistort=False`. For frame 000000, enabling undistortion reproduced the fixture exactly; the unmodified upstream behavior differs. The source behavior is preserved.

Two unit assertions were made portable: hull vertices compare modulo cyclic starting index, and the GPS round-trip property excludes the exact geographic poles where longitude is undefined. Deprecated NumPy type aliases in tests were replaced with their identical built-in types. CI explicitly runs the supported subset; it does not claim all historical fixture assertions pass.

## Original checkpoint hashes

SHA-256 of the upstream HDF5 sources (not the converted serialization):

| Checkpoint | SHA-256 |
|---|---|
| IR 0120 | `d8066735df02ca474f76cbf7836a42701cd5ffbf212e93c41442d6ab6dfbcd73` |
| RGB 0059 | `8b862618a58dbd8b8f961d31c7d5dd0230293a013559182c4512780f7166c7d3` |
| COCO | `ab8f779d74d790abe4fcf3f60ab368129df5ee866262c439c6bae5af13afaf56` |

The conversion sidecar records every tensor mapping. Model binaries, generated output, the virtual environment and conversion manifests are ignored by Git. See `release.md` for publishing under your own GitHub account.

## October 6 continuation review

The recent edits were in the sibling `pv-hawk-torch` inference prototype, not this full-repository migration. Comparing the model files showed explicit nearest-neighbor interpolation and formatting changes; the explicit interpolation mode was carried into this repository. The prototype does not contain this repository's RGB CLI, COCO initialization, training, pipeline integration, or exact NumPy preprocessing rounding fix, so its files were not copied wholesale. The original sample `frame_000174.tiff` was run again with this repository's CLI and converted IR weights: 36 detections at confidence 0.9 on CPU.

## CPU benchmark instrumentation and tuning

The optional `main(work_dir, observer=...)` hook measures the same pipeline calls as the normal CLI. OpenSfM commands are invoked individually in the same requested order, preserving subprocess failure checks. No observer is used by the regular CLI.

`segment_pv_modules` now accepts optional `head_chunk` (default 64) and `memory_format` (`default` or `channels_last`) settings. They alter batching/layout only, not proposal count, weights or thresholds. CPU mode (`gpu_count: 0`) honors `images_per_gpu` as its image batch size. The single-frame CLI exposes `--head-chunk` and `--channels-last`. The opt-in M5 CPU profile and benchmark report live under `benchmarks/` and `reports/benchmark-2026-10-07/`; model defaults remain unchanged. Frozen-BN fusion was evaluated but not adopted.

The controlled 100-frame CPU benchmark improved median end-to-end time from 282.29 to 139.80 seconds (2.02×), across three baseline and three tuned runs. All 3,319 segmentation masks, boxes, classes and scores matched exactly in every tuned run. The profile increases aggregate CPU time and sampled peak RSS; see the [complete benchmark report](reports/benchmark-2026-10-07/REPORT.md) for measurements, scope, raw data and hardware-independent workload counts.
