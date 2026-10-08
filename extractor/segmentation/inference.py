"""Performs Mask R-CNN inference to segment PV modules in IR video frames.

This module runs inference of Mask R-CNN on IR video frames to segment PV
modules. Configuration settings are defined in `configs.py`, e.g. the minimum
detection confidence and weights file. The Mask R-CNN model can be trained
with the `train.ipynb` Ipython notebook and a suitable training dataset.
"""

from pathlib import Path
import os
import glob
import csv
import logging
from tqdm import tqdm
import numpy as np
import cv2

import torch
from pvhawk_torch import PVMaskRCNN, PVConfig
from extractor.common import Capture, delete_output
from extractor.segmentation.configs import PVConfigIR, PVConfigRGB

logger = logging.getLogger(__name__)


def draw_masks(image, masks, alpha=0.6):
    if masks.shape[-1] > 0:
        for mask in np.split(masks, masks.shape[-1], axis=-1):
            image_masked = np.copy(image)
            mask = mask.squeeze()
            color = list(np.random.choice(range(256), size=3))
            for c in range(image.shape[-1]):
                image_masked[:, :, c] = np.where(
                    mask == 1, color[c], image[:, :, c])
            alpha = 0.6
            image = cv2.addWeighted(image, alpha, image_masked, 1.0-alpha, 0.0)
    return image


def save(frame, frame_name, result, output_dir, videowriter):
    # add frame to output video
    frame_preview = draw_masks(frame, result["masks"], alpha=0.6)
    videowriter.write(frame_preview)

    # write masks as PNG files
    mask_path_extended = os.path.join(output_dir, "masks", frame_name)
    os.makedirs(mask_path_extended, exist_ok=True)
    if result["masks"].shape[-1] > 0:
        for mask_id, mask in enumerate(
                np.split(result["masks"], result["masks"].shape[-1], axis=-1)):
            mask = mask.squeeze().astype(np.uint8)
            mask *= 255
            mask_file = os.path.join(
                mask_path_extended, "mask_{:06d}.png".format(mask_id))
            cv2.imwrite(mask_file, mask)

    # write rois, scores and class_ids in CSV file
    roi_file = os.path.join(output_dir, "rois", "{}.csv".format(frame_name))
    result_subset = {k: v
        for k, v in result.items()
        if k in ["rois", "class_ids", "scores"]}
    with open(roi_file, "w", newline='') as f:
        csvriter = csv.writer(f, delimiter=',')
        for roi, class_id, score in zip(
                result_subset["rois"],
                result_subset["class_ids"],
                result_subset["scores"]):
            csvriter.writerow([*roi, class_id, score])


def run(frames_root, output_dir, ir_or_rgb, gpu_count, images_per_gpu, 
    detection_min_confidence, weights_file_ir, weights_file_rgb, output_video_fps,
    head_chunk=64, memory_format="default"):

    if ir_or_rgb not in ("ir", "rgb"):
        raise ValueError("ir_or_rgb must be 'ir' or 'rgb'")
    if gpu_count < 0 or images_per_gpu < 1 or output_video_fps <= 0:
        raise ValueError("Invalid gpu_count, images_per_gpu or output_video_fps")
    if memory_format not in ("default", "channels_last"):
        raise ValueError("memory_format must be 'default' or 'channels_last'")
    if ir_or_rgb == "ir":
        inference_config = PVConfigIR()
    else:
        inference_config = PVConfigRGB()
    inference_config.GPU_COUNT = gpu_count
    inference_config.IMAGES_PER_GPU = images_per_gpu
    inference_config.DETECTION_MIN_CONFIDENCE = detection_min_confidence
    inference_config.__init__()  # recompute batch size

    # Preserve the pipeline API; image batches use one device.
    device = "cuda" if gpu_count > 0 and torch.cuda.is_available() else "cpu"
    model = PVMaskRCNN(PVConfig(
        min_dim=inference_config.IMAGE_MIN_DIM,
        max_dim=inference_config.IMAGE_MAX_DIM,
        mean=tuple(inference_config.MEAN_PIXEL),
        confidence=detection_min_confidence,
        max_instances=inference_config.DETECTION_MAX_INSTANCES,
        head_chunk=head_chunk,
    )).to(device)

    if ir_or_rgb == "ir":
        weights_file = weights_file_ir
        frame_files = sorted(glob.glob(os.path.join(frames_root, "radiometric", "*.tiff")))
    else:
        weights_file = weights_file_rgb
        frame_files = sorted(glob.glob(os.path.join(frames_root, "rgb", "*.jpg")))

    weights_file = Path(weights_file).expanduser()
    if not weights_file.is_absolute() and not weights_file.is_file():
        weights_file = Path(__file__).resolve().parents[2] / weights_file
    if not frame_files:
        raise FileNotFoundError(f"No {ir_or_rgb} frames found in {frames_root}")
    logger.info("Loading weights from {} on %s".format(weights_file), device)
    if not str(weights_file).endswith(".pth"):
        raise ValueError("PyTorch segmentation requires converted .pth weights; run pvhawk-convert first")
    model.load_weights(weights_file)
    if memory_format == "channels_last":
        # Layout changes only; checkpoint tensors and model arithmetic are retained.
        model.to(memory_format=torch.channels_last)

    cap = Capture(frame_files, ir_or_rgb, mask_files=None)
    # Validate the model and input before replacing previous outputs.
    delete_output(output_dir)
    for name in ("masks", "rois"):
        os.makedirs(os.path.join(output_dir, name), exist_ok=True)
    step_idx = 0

    # CPU runs still honor the configured image batch size.
    batch_size = max(1, gpu_count) * images_per_gpu
    frames_batch = []
    frame_names_batch = []

    # video writer
    video_shape = (cap.img_w, cap.img_h)
    video_path = os.path.join(output_dir, "preview.avi")
    fourcc = cv2.VideoWriter_fourcc(*"DIVX")
    videowriter = cv2.VideoWriter(video_path, fourcc, output_video_fps, video_shape)

    pbar = tqdm(total=len(frame_files))
    while True:
        frame, _, frame_name, _ = cap.get_next_frame(preprocess=True)
        if frame is None:
            break

        if ir_or_rgb == "ir":
            frame = np.stack((frame, frame, frame), axis=2)  # make 3-channel image
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # BGR -> RGB

        frames_batch.append(frame)
        frame_names_batch.append(frame_name)

        # Variable-sized final batch; no synthetic frames needed in eager mode.
        if step_idx == len(frame_files) - 1:
            results = model.detect(frames_batch, verbose=0)
            for frame, frame_name, result in zip(
                    frames_batch, frame_names_batch, results):
                if ir_or_rgb == "rgb":
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                save(frame, frame_name, result, output_dir, videowriter)
            pbar.update(1)
            break

        # run inference on a batch of frames
        if step_idx % batch_size == batch_size - 1:
            results = model.detect(frames_batch, verbose=0)
            for frame, frame_name, result in zip(
                    frames_batch, frame_names_batch, results):
                if ir_or_rgb == "rgb":
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                save(frame, frame_name, result, output_dir, videowriter)
            frames_batch = []
            frame_names_batch = []

        pbar.update(1)
        step_idx += 1

    pbar.close()
    videowriter.release()
