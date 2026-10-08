"""Paired frozen-BN folding experiment; no production model/checkpoint is modified."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from pvhawk_torch import PVMaskRCNN, read_thermal
from inference_sweep import predict, compare


def fuse(model):
    model = deepcopy(model).eval()
    count = 0
    for parent in list(model.modules()):
        if isinstance(parent, nn.Sequential):
            items = list(parent._modules.items())
            for (cname, conv), (bname, bn) in zip(items, items[1:]):
                if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                    setattr(parent, cname, fuse_conv_bn_eval(conv, bn))
                    setattr(parent, bname, nn.Identity())
                    count += 1
        for index in range(1, 5):
            conv = getattr(parent, f"conv{index}", None)
            bn = getattr(parent, f"bn{index}", None)
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                setattr(parent, f"conv{index}", fuse_conv_bn_eval(conv, bn))
                setattr(parent, f"bn{index}", nn.Identity())
                count += 1
    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    return model.eval(), count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    files = sorted(a.frames.glob("*.tiff"))
    images = [
        read_thermal(files[i]) for i in np.linspace(0, len(files) - 1, 4, dtype=int)
    ]
    original = PVMaskRCNN().load_weights(a.weights)
    original.config.head_chunk = 128
    original.to(memory_format=torch.channels_last)
    folded, count = fuse(original)
    ref = predict(original, images, 2)
    predict(folded, images, 2)
    timings = {"unfused": [], "fused": []}
    # Alternate order of paired trials, rather than always timing the candidate last.
    for repeat in range(3):
        for key, model in (
            [("unfused", original), ("fused", folded)]
            if repeat % 2 == 0
            else [("fused", folded), ("unfused", original)]
        ):
            start = time.perf_counter()
            actual = predict(model, images, 2)
            timings[key].append(time.perf_counter() - start)
            if key == "fused":
                comparison = compare(actual, ref)
                ious = []
                for x, y in zip(actual, ref):
                    if x["masks"].shape == y["masks"].shape:
                        for i in range(x["masks"].shape[-1]):
                            aa = x["masks"][..., i]
                            bb = y["masks"][..., i]
                            ious.append(
                                np.count_nonzero(aa & bb)
                                / max(1, np.count_nonzero(aa | bb))
                            )
                comparison["min_mask_iou"] = min(ious)
    payload = dict(
        folded_bn_layers=count,
        threads=2,
        batch=2,
        layout="channels-last",
        head_chunk=128,
        wall_samples_s=timings,
        comparison=comparison,
    )
    a.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
