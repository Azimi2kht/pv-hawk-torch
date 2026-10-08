"""Inference port of PV-Hawk's Matterport ResNet101/FPN Mask R-CNN."""

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.ops import nms
from skimage.transform import resize
from .layers import ResNet, FPN, RPN, Classifier, Mask


@dataclass
class PVConfig:
    num_classes: int = 2
    min_dim: int = 512
    max_dim: int = 640
    mean: tuple = (129.4, 129.4, 129.4)
    confidence: float = 0.9
    max_instances: int = 200
    nms_threshold: float = 0.3
    proposal_count: int = 1000
    head_chunk: int = 64

    def __post_init__(self):
        if self.max_dim % 64 or self.min_dim <= 0 or self.min_dim > self.max_dim:
            raise ValueError("Require 0 < min_dim <= max_dim, max_dim divisible by 64")
        if not 0 <= self.confidence <= 1 or self.head_chunk < 1:
            raise ValueError("Invalid confidence or head_chunk")


def read_thermal(path):
    """PV-Hawk Capture preprocessing: min/max uint8, equalize, three channels."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim != 2:
        raise ValueError(
            f"Expected a single-channel radiometric TIFF, got {image.shape}"
        )
    if not np.isfinite(image).all():
        raise ValueError("Frame contains non-finite values")
    lo, hi = image.min(), image.max()
    image = (
        ((image - lo) / (hi - lo) * 255).astype(np.uint8)
        if hi > lo
        else np.zeros(image.shape, np.uint8)
    )
    return np.repeat(cv2.equalizeHist(image)[..., None], 3, axis=2)


def norm_boxes(boxes, shape):
    h, w = shape[:2]
    return (
        (np.asarray(boxes) - [0, 0, 1, 1]) / np.array([h - 1, w - 1, h - 1, w - 1])
    ).astype(np.float32)


def mold(image, config):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "detect() expects preprocessed HxWx3 uint8 images; use read_thermal() for raw TIFFs"
        )
    h, w = image.shape[:2]
    if min(h, w) < 2:
        raise ValueError("Image dimensions must be at least 2")
    scale = max(1, config.min_dim / min(h, w))
    if round(max(h, w) * scale) > config.max_dim:
        scale = config.max_dim / max(h, w)
    if scale != 1:
        image = resize(
            image,
            (round(h * scale), round(w * scale)),
            order=1,
            mode="constant",
            preserve_range=True,
            anti_aliasing=False,
        ).astype(image.dtype)
    h, w = image.shape[:2]
    top, left = (config.max_dim - h) // 2, (config.max_dim - w) // 2
    window = (top, left, top + h, left + w)
    image = np.pad(
        image,
        ((top, config.max_dim - h - top), (left, config.max_dim - w - left), (0, 0)),
    )
    # Matterport subtracts the NumPy float64 mean, then its input layer casts
    # to float32. Preserve that rounding order (not a float32 mean subtraction).
    return (image.astype(np.float32) - np.asarray(config.mean, np.float64)).astype(
        np.float32
    ), window


def anchors(size):
    all_boxes = []
    for scale, stride in zip((32, 64, 128, 256, 512), (4, 8, 16, 32, 64)):
        ratios = np.array([0.5, 1, 2])
        heights, widths = scale / np.sqrt(ratios), scale * np.sqrt(ratios)
        shifts = np.arange(int(np.ceil(size / stride))) * stride
        sx, sy = np.meshgrid(shifts, shifts)
        bw, cx = np.meshgrid(widths, sx)
        bh, cy = np.meshgrid(heights, sy)
        centers = np.stack([cy, cx], axis=2).reshape(-1, 2)
        sizes = np.stack([bh, bw], axis=2).reshape(-1, 2)
        all_boxes.append(
            np.concatenate([centers - 0.5 * sizes, centers + 0.5 * sizes], axis=1)
        )
    return torch.from_numpy(
        norm_boxes(np.concatenate(all_boxes), (size, size)).astype(np.float32)
    )


def apply_deltas(boxes, deltas):
    sizes = boxes[:, 2:] - boxes[:, :2]
    centers = boxes[:, :2] + 0.5 * sizes + deltas[:, :2] * sizes
    sizes = sizes * deltas[:, 2:].exp()
    return torch.cat([centers - 0.5 * sizes, centers + 0.5 * sizes], dim=1)


def clip_boxes(boxes, window):
    return torch.stack(
        [boxes[:, i].clamp(window[i % 2], window[2 + i % 2]) for i in range(4)], dim=1
    )


class PVMaskRCNN(nn.Module):
    """Two-class panel extractor. detect() returns Matterport-compatible dicts.

    Images share a batched backbone/RPN; proposal heads are evaluated per image.
    This port supports inference, not the legacy training API.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or PVConfig()
        self.fpn = FPN(*ResNet("resnet101", stage5=True).stages(), 256)
        self.rpn = RPN(3, 1, 256)
        shape = (self.config.max_dim, self.config.max_dim, 3)
        self.classifier = Classifier(256, 7, shape, self.config.num_classes)
        self.mask = Mask(256, 14, shape, self.config.num_classes)
        self.register_buffer("anchors", anchors(self.config.max_dim), persistent=False)
        self.eval()

    def load_weights(self, path):
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        self.load_state_dict(state, strict=True)
        return self

    def forward(self, image, window):
        """Return one (boxes, scores, masks) tuple per image in an NCHW batch."""
        if image.ndim != 4 or image.shape[0] < 1:
            raise ValueError("Expected a nonempty NCHW image batch")
        if window.ndim == 1:
            window = window[None]
        if window.shape != (image.shape[0], 4):
            raise ValueError("Expected one normalized window per image")
        features = self.fpn(image)
        outputs = [self.rpn(f) for f in features]
        scores = torch.cat([o[1] for o in outputs], dim=1)[:, :, 1]
        deltas = torch.cat([o[2] for o in outputs], dim=1)
        return [
            self._detect_features(
                [f[index : index + 1] for f in features],
                scores[index],
                deltas[index],
                window[index],
            )
            for index in range(image.shape[0])
        ]

    def _detect_features(self, features, scores, deltas, window):
        # Heads are chunked per image to bound ROI memory; the backbone is batched.
        std = scores.new_tensor([0.1, 0.1, 0.2, 0.2])
        order = scores.argsort(descending=True)[:6000]
        boxes = apply_deltas(self.anchors[order], deltas[order] * std).clamp(0, 1)
        keep = nms(boxes[:, [1, 0, 3, 2]], scores[order], 0.7)[
            : self.config.proposal_count
        ]
        rois = boxes[keep]
        rois = torch.nn.functional.pad(
            rois, (0, 0, 0, self.config.proposal_count - len(rois))
        )
        chunks = [
            self.classifier(features[:4], r) for r in rois.split(self.config.head_chunk)
        ]
        probs = torch.cat([c[1] for c in chunks])
        bbox = torch.cat([c[2] for c in chunks])
        classes = probs.argmax(1)
        ids = torch.arange(len(rois), device=scores.device)
        scores = probs[ids, classes]
        refined = clip_boxes(apply_deltas(rois, bbox[ids, classes] * std), window)
        keep = torch.where((classes > 0) & (scores >= self.config.confidence))[0]
        # One foreground class for PV-Hawk.
        keep = keep[
            nms(
                refined[keep][:, [1, 0, 3, 2]], scores[keep], self.config.nms_threshold
            )[: self.config.max_instances]
        ]
        boxes, scores = refined[keep], scores[keep]
        if len(keep):
            masks = torch.cat(
                [
                    self.mask(features[:4], r)[:, 1]
                    for r in boxes.split(self.config.head_chunk)
                ]
            )
        else:
            masks = scores.new_empty((0, 28, 28))
        return boxes, scores, masks

    @torch.inference_mode()
    def detect(self, images, verbose=0):
        if self.config.num_classes != 2:
            raise ValueError(
                "Panel inference requires a two-class PV checkpoint; COCO conversion is for training initialization"
            )
        self.eval()
        images = list(images)
        if not images:
            return []
        results = []
        device = next(self.parameters()).device
        molded_and_windows = [mold(image, self.config) for image in images]
        windows = np.stack(
            [
                norm_boxes(pixel_window, molded.shape)
                for molded, pixel_window in molded_and_windows
            ]
        )
        tensor = torch.from_numpy(
            np.stack([molded.transpose(2, 0, 1) for molded, _ in molded_and_windows])
        ).to(device)
        predictions = self(tensor, tensor.new_tensor(windows))
        for image, window, (boxes, scores, masks) in zip(images, windows, predictions):
            boxes, scores, masks = [x.cpu().numpy() for x in (boxes, scores, masks)]
            shift = np.array([window[0], window[1], window[0], window[1]])
            scale = np.tile(window[2:] - window[:2], 2)
            h, w = image.shape[:2]
            boxes = np.rint(
                (boxes - shift) / scale * [h - 1, w - 1, h - 1, w - 1] + [0, 0, 1, 1]
            ).astype(np.int32)
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, h)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, w)
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, scores, masks = boxes[valid], scores[valid], masks[valid]
            full = np.zeros((h, w, len(boxes)), dtype=bool)
            for i, (y1, x1, y2, x2) in enumerate(boxes):
                full[y1:y2, x1:x2, i] = (
                    resize(
                        masks[i],
                        (y2 - y1, x2 - x1),
                        order=1,
                        mode="constant",
                        preserve_range=True,
                        anti_aliasing=False,
                    )
                    >= 0.5
                )
            results.append(
                dict(
                    rois=boxes,
                    class_ids=np.ones(len(boxes), np.int32),
                    scores=scores,
                    masks=full,
                )
            )
        return results
