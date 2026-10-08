"""PyTorch fine-tuning for the original Grid Annotation Tool dataset format.

Uses the Matterport architecture and its five task losses. Training is not
bitwise equivalent to the historical graph/session optimizer or imgaug RNG.
"""

import argparse
import json
from pathlib import Path
import random
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou, nms
from .model import PVConfig, PVMaskRCNN, read_thermal, mold, norm_boxes, apply_deltas
from .layers import crop_and_resize


class PVDataset(torch.utils.data.Dataset):
    def __init__(self, root, mode="ir", use_truncated=False, augment=False):
        self.root, self.mode = Path(root), mode
        self.use_truncated, self.augment = use_truncated, augment
        self.annotations = sorted((self.root / "annotations").glob("*.json"))
        if not self.annotations:
            raise ValueError(f"No annotations found in {root}/annotations")

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        annotation = json.loads(self.annotations[index].read_text())
        stem = Path(annotation["image"]).stem
        path = (
            self.root
            / "images_radiometric"
            / (stem + (".tiff" if self.mode == "ir" else ".jpg"))
        )
        if self.mode == "ir":
            image = read_thermal(path)
        else:
            raw = cv2.imread(str(path))
            if raw is None:
                raise FileNotFoundError(path)
            image = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        masks = []
        for module in annotation.get("pv_modules", annotation.get("grid_cells", [])):
            if module.get("truncated", False) and not self.use_truncated:
                continue
            mask = np.zeros(image.shape[:2], np.uint8)
            corners = np.array(
                [(round(c["x"]), round(c["y"])) for c in module["corners"]], np.int32
            )
            cv2.fillConvexPoly(mask, corners, 1)
            if mask.any():
                masks.append(mask)
        masks = (
            np.stack(masks, axis=-1)
            if masks
            else np.zeros((*image.shape[:2], 0), np.uint8)
        )
        if self.augment:
            if random.random() < 0.5:
                image, masks = image[:, ::-1].copy(), masks[:, ::-1].copy()
            if random.random() < 0.5:
                # Fit the rotated image, then resize to the original canvas.
                h, w = image.shape[:2]
                matrix = cv2.getRotationMatrix2D(
                    (w / 2, h / 2), random.uniform(-10, 10), 1
                )
                cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
                nw, nh = (
                    int(np.ceil(h * sine + w * cosine)),
                    int(np.ceil(h * cosine + w * sine)),
                )
                matrix[:, 2] += [(nw - w) / 2, (nh - h) / 2]
                image = cv2.resize(cv2.warpAffine(image, matrix, (nw, nh)), (w, h))
                masks = (
                    np.stack(
                        [
                            cv2.resize(
                                cv2.warpAffine(
                                    masks[..., i],
                                    matrix,
                                    (nw, nh),
                                    flags=cv2.INTER_NEAREST,
                                ),
                                (w, h),
                                interpolation=cv2.INTER_NEAREST,
                            )
                            for i in range(masks.shape[-1])
                        ],
                        axis=-1,
                    )
                    if masks.shape[-1]
                    else masks
                )
        return image, masks


def prepare(image, masks, config, device):
    molded, window = mold(image, config)
    y1, x1, y2, x2 = window
    full = np.zeros((config.max_dim, config.max_dim, masks.shape[-1]), np.uint8)
    for i in range(masks.shape[-1]):
        full[y1:y2, x1:x2, i] = cv2.resize(
            masks[..., i], (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST
        )
    boxes = []
    keep = []
    for i in range(full.shape[-1]):
        ys, xs = np.where(full[..., i])
        if len(ys):
            boxes.append([ys.min(), xs.min(), ys.max() + 1, xs.max() + 1])
            keep.append(i)
    boxes = norm_boxes(np.array(boxes).reshape(-1, 4), (config.max_dim, config.max_dim))
    return (
        torch.from_numpy(molded.transpose(2, 0, 1).copy())[None].to(device),
        torch.from_numpy(boxes).to(device),
        torch.from_numpy(full[..., keep].transpose(2, 0, 1).copy()).float().to(device),
    )


def iou(a, b):
    return box_iou(a[:, [1, 0, 3, 2]], b[:, [1, 0, 3, 2]])


def box_deltas(boxes, gt):
    sizes = (boxes[:, 2:] - boxes[:, :2]).clamp(min=1e-6)
    gs = (gt[:, 2:] - gt[:, :2]).clamp(min=1e-6)
    center = boxes[:, :2] + 0.5 * sizes
    gc = gt[:, :2] + 0.5 * gs
    return torch.cat(
        [(gc - center) / sizes, torch.log(gs / sizes)], 1
    ) / boxes.new_tensor([0.1, 0.1, 0.2, 0.2])


def choose(ids, count):
    return ids[torch.randperm(len(ids), device=ids.device)[: max(0, count)]]


def training_losses(model, image, gt, gt_masks):
    """One-image loss computation; caller can accumulate into larger batches."""
    features = model.fpn(image)
    outputs = [model.rpn(f) for f in features]
    logits = torch.cat([o[0] for o in outputs], 1)[0]
    probabilities = torch.cat([o[1] for o in outputs], 1)[0, :, 1]
    deltas = torch.cat([o[2] for o in outputs], 1)[0]
    anchor = model.anchors
    # Original RPN targets are computed in pixel coordinates before normalization.
    scale = image.new_tensor([image.shape[2] - 1, image.shape[3] - 1] * 2)
    shift = image.new_tensor([0, 0, 1, 1])
    pixel_anchor, pixel_gt = anchor * scale + shift, gt * scale + shift
    labels = torch.full((len(anchor),), -1, dtype=torch.long, device=image.device)
    if len(gt):
        overlaps = iou(pixel_anchor, pixel_gt)
        maximum, assign = overlaps.max(1)
        labels[maximum < 0.3] = 0
        labels[maximum >= 0.7] = 1
        labels[torch.where(overlaps == overlaps.max(0).values)[0]] = 1
    else:
        assign = torch.zeros(len(anchor), dtype=torch.long, device=image.device)
        labels[:] = 0
    positive = choose(torch.where(labels == 1)[0], 128)
    negative = choose(torch.where(labels == 0)[0], 256 - len(positive))
    sampled = torch.cat([positive, negative])
    rpn_class = F.cross_entropy(logits[sampled], labels[sampled])
    rpn_bbox = (
        F.smooth_l1_loss(
            deltas[positive],
            box_deltas(pixel_anchor[positive], pixel_gt[assign[positive]]),
        )
        if len(positive)
        else deltas.sum() * 0
    )
    with torch.no_grad():
        order = probabilities.argsort(descending=True)[:6000]
        proposals = apply_deltas(
            anchor[order], deltas[order] * image.new_tensor([0.1, 0.1, 0.2, 0.2])
        ).clamp(0, 1)
        proposals = proposals[
            nms(proposals[:, [1, 0, 3, 2]], probabilities[order], 0.7)[:2000]
        ]
        proposals = proposals[
            (proposals[:, 2] > proposals[:, 0]) & (proposals[:, 3] > proposals[:, 1])
        ]
        if len(gt):
            overlap = iou(proposals, gt)
            maximum, assignment = overlap.max(1)
            pos = choose(torch.where(maximum >= 0.5)[0], int(200 * 0.33))
            neg = choose(torch.where(maximum < 0.5)[0], int(len(pos) / 0.33) - len(pos))
        else:
            assignment = torch.zeros(
                len(proposals), dtype=torch.long, device=image.device
            )
            pos = torch.empty(0, dtype=torch.long, device=image.device)
            neg = choose(torch.arange(len(proposals), device=image.device), 200)
        ids = torch.cat([pos, neg])
        rois = proposals[ids]
        target_class = torch.cat(
            [
                torch.ones(len(pos), device=image.device),
                torch.zeros(len(neg), device=image.device),
            ]
        ).long()
        # Matterport pads targets to TRAIN_ROIS_PER_IMAGE with background entries.
        rois = F.pad(rois, (0, 0, 0, 200 - len(rois)))
        target_class = F.pad(target_class, (0, 200 - len(target_class)))
        target_bbox = (
            box_deltas(rois[: len(pos)], gt[assignment[pos]])
            if len(pos)
            else gt.new_empty((0, 4))
        )
        target_masks = []
        for roi, target in zip(rois[: len(pos)], assignment[pos]):
            target_masks.append(
                crop_and_resize(gt_masks[target : target + 1, None], roi[None], 28)[
                    0, 0
                ].round()
            )
    chunks = [
        model.classifier(features[:4], r) for r in rois.split(model.config.head_chunk)
    ]
    class_logits = torch.cat([c[0] for c in chunks])
    bbox = torch.cat([c[2] for c in chunks])
    class_loss = F.cross_entropy(class_logits, target_class)
    if len(pos):
        box_loss = F.smooth_l1_loss(bbox[: len(pos), 1], target_bbox)
        prediction = torch.cat(
            [
                model.mask(features[:4], r)[:, 1]
                for r in rois[: len(pos)].split(model.config.head_chunk)
            ]
        )
        mask_loss = F.binary_cross_entropy(prediction, torch.stack(target_masks))
    else:
        box_loss = bbox.sum() * 0
        mask_loss = features[0].sum() * 0
    return dict(
        rpn_class=rpn_class,
        rpn_bbox=rpn_bbox,
        mrcnn_class=class_loss,
        mrcnn_bbox=box_loss,
        mrcnn_mask=mask_loss,
    )


def configure_trainable(model, layers):
    model.train()
    for name, p in model.named_parameters():
        p.requires_grad_(
            layers == "all"
            or not name.startswith(("fpn.C1", "fpn.C2", "fpn.C3", "fpn.C4", "fpn.C5"))
        )
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for p in module.parameters():
                p.requires_grad_(False)


def fit(
    model,
    train_dataset,
    val_dataset,
    output,
    epochs=30,
    learning_rate=0.001,
    layers="heads",
    batch_size=2,
    seed=42,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    configure_trainable(model, layers)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=learning_rate, momentum=0.9)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    history = []
    device = next(model.parameters()).device
    for epoch in range(1, epochs + 1):
        configure_trainable(model, layers)
        order = np.random.permutation(len(train_dataset))
        total = 0.0
        optimizer.zero_grad()
        for step, index in enumerate(order):
            image, masks = train_dataset[int(index)]
            losses = training_losses(
                model, *prepare(image, masks, model.config, device)
            )
            regularization = sum(p.square().mean() for p in parameters) * 0.0001
            loss = sum(losses.values()) + regularization
            # Match the average over the actual last batch, including partial batches.
            current_batch = min(
                batch_size, len(order) - (step // batch_size) * batch_size
            )
            (loss / current_batch).backward()
            total += float(loss.detach())
            if (step + 1) % batch_size == 0 or step + 1 == len(order):
                nn.utils.clip_grad_norm_(parameters, 5.0)
                optimizer.step()
                optimizer.zero_grad()
        validation = 0.0
        with torch.no_grad():
            for image, masks in val_dataset:
                validation += float(
                    sum(
                        training_losses(
                            model, *prepare(image, masks, model.config, device)
                        ).values()
                    )
                )
        row = dict(
            epoch=epoch,
            train_loss=total / len(train_dataset),
            val_loss=validation / len(val_dataset),
        )
        history.append(row)
        print(json.dumps(row), flush=True)
        torch.save(model.state_dict(), output / f"mask_rcnn_pv_modules_{epoch:04d}.pth")
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    model.eval()
    return history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=["ir", "rgb"], default="ir")
    p.add_argument("--layers", choices=["heads", "all"], default="heads")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--include-truncated", action="store_true")
    p.add_argument(
        "--coco",
        action="store_true",
        help="Initialize shared layers from a converted 81-class COCO checkpoint",
    )
    args = p.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        p.error("batch-size and epochs must be positive")
    from extractor.segmentation.configs import PVConfigIR, PVConfigRGB

    c = (PVConfigIR if args.mode == "ir" else PVConfigRGB)()
    config = PVConfig(
        min_dim=c.IMAGE_MIN_DIM, max_dim=c.IMAGE_MAX_DIM, mean=tuple(c.MEAN_PIXEL)
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = PVMaskRCNN(config)
    if args.coco:
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        excluded = (
            "classifier.linear_class.",
            "classifier.linear_bbox.",
            "mask.conv5.",
        )
        result = model.load_state_dict(
            {k: v for k, v in state.items() if not k.startswith(excluded)}, strict=False
        )
        if result.unexpected_keys or set(result.missing_keys) != {
            k for k in model.state_dict() if k.startswith(excluded)
        }:
            raise ValueError(f"Unexpected COCO checkpoint keys: {result}")
    else:
        model.load_weights(args.weights)
    model.to(args.device)
    fit(
        model,
        PVDataset(args.train, args.mode, args.include_truncated, True),
        PVDataset(args.val, args.mode, args.include_truncated),
        args.output,
        args.epochs,
        args.learning_rate,
        args.layers,
        args.batch_size,
        args.seed,
    )


if __name__ == "__main__":
    main()
