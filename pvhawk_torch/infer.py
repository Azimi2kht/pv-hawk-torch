"""Run the converted panel extractor on a radiometric TIFF."""

import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from .model import PVConfig, PVMaskRCNN, read_thermal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["ir", "rgb"], default="ir")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument("--confidence", type=float, default=0.9)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--head-chunk", type=int, default=64)
    parser.add_argument("--channels-last", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    if device == "mps":
        parser.error("Use CPU on macOS: torchvision NMS has no native MPS kernel")
    from extractor.segmentation.configs import PVConfigIR, PVConfigRGB

    config = (PVConfigIR if args.mode == "ir" else PVConfigRGB)()
    if args.mode == "ir":
        image = read_thermal(args.image)
    else:
        image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(args.image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    model = (
        PVMaskRCNN(
            PVConfig(
                min_dim=config.IMAGE_MIN_DIM,
                max_dim=config.IMAGE_MAX_DIM,
                mean=tuple(config.MEAN_PIXEL),
                confidence=args.confidence,
                head_chunk=args.head_chunk,
            )
        )
        .load_weights(args.weights)
        .to(device)
    )
    if args.channels_last:
        model.to(memory_format=torch.channels_last)
    start = time.perf_counter()
    result = model.detect([image])[0]
    elapsed = time.perf_counter() - start
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "detections.npz", **result)
    overlay = image.copy()
    rng = np.random.default_rng(42)
    for i, (box, score) in enumerate(zip(result["rois"], result["scores"])):
        color = rng.integers(40, 256, 3).astype(np.uint8)
        mask = result["masks"][..., i]
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * color).astype(np.uint8)
        y1, x1, y2, x2 = box
        cv2.rectangle(overlay, (x1, y1), (x2 - 1, y2 - 1), color.tolist(), 1)
        cv2.putText(
            overlay,
            f"{score:.2f}",
            (x1, max(10, y1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.3,
            color.tolist(),
            1,
        )
    cv2.imwrite(
        str(args.output / "overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    )
    cv2.imwrite(
        str(args.output / "preprocessed.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )
    summary = dict(
        image=str(args.image.resolve()),
        device=device,
        torch=torch.__version__,
        seconds=elapsed,
        confidence=args.confidence,
        instances=len(result["scores"]),
        rois=result["rois"].tolist(),
        scores=result["scores"].tolist(),
    )
    (args.output / "detections.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("rois", "scores")}, indent=2
        )
    )
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
