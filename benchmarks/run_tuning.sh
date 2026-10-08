#!/usr/bin/env bash
# Run inside the full image with /benchmark, /fixtures and weights mounted.
set -euo pipefail
model_checkpoint=/pvextractor/extractor/segmentation/weights/mask_rcnn_pv_modules_0120.pth
python benchmarks/inference_sweep.py \
  --frames /benchmark/baseline-1/splitted/radiometric \
  --weights "$model_checkpoint" --output /benchmark/inference-sweep.json \
  > /benchmark/inference-sweep.log 2>&1
for cv_threads in 8 2 4; do
  for repeat in 1 2 3; do
    run_name=cv${cv_threads}-${repeat}
    python benchmarks/run_pipeline.py --workdir /benchmark/"$run_name" \
      --output /benchmark/"$run_name".json --opencv-threads "$cv_threads" \
      > /benchmark/"$run_name".log 2>&1
  done
done
for repeat in 1 2 3; do
  python benchmarks/run_pipeline.py --workdir /benchmark/split-"$repeat" \
    --output /benchmark/split-"$repeat".json > /benchmark/split-"$repeat".log 2>&1
done
python benchmarks/count_work.py --frames /benchmark/baseline-1/splitted/radiometric \
  --weights "$model_checkpoint" --output /benchmark/compute-work.json \
  > /benchmark/compute-work.log 2>&1
python benchmarks/profile_operators.py --image /benchmark/baseline-1/splitted/radiometric/frame_000000.tiff \
  --weights "$model_checkpoint" --output /benchmark/operator-profile \
  > /benchmark/operator-profile.log 2>&1
