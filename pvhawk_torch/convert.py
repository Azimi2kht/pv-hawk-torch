"""Strict, TensorFlow-free conversion of the supplied Matterport HDF5 weights."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import h5py
import numpy as np
import torch
from .model import PVMaskRCNN, PVConfig


def layer_map():
    mapping = {
        "conv1": "fpn.C1.0",
        "bn_conv1": "fpn.C1.1",
        "rpn_conv_shared": "rpn.conv_shared",
        "rpn_class_raw": "rpn.conv_class",
        "rpn_bbox_pred": "rpn.conv_bbox",
        "mrcnn_class_logits": "classifier.linear_class",
        "mrcnn_bbox_fc": "classifier.linear_bbox",
        "mrcnn_mask": "mask.conv5",
        "mrcnn_mask_deconv": "mask.deconv",
    }
    for stage, count in [(2, 3), (3, 4), (4, 23), (5, 3)]:
        for block in range(count):
            letter = chr(ord("a") + block)
            for branch, index in [("2a", 1), ("2b", 2), ("2c", 3)]:
                mapping[f"res{stage}{letter}_branch{branch}"] = (
                    f"fpn.C{stage}.{block}.conv{index}"
                )
                mapping[f"bn{stage}{letter}_branch{branch}"] = (
                    f"fpn.C{stage}.{block}.bn{index}"
                )
        mapping[f"res{stage}a_branch1"] = f"fpn.C{stage}.0.downsample.0"
        mapping[f"bn{stage}a_branch1"] = f"fpn.C{stage}.0.downsample.1"
    for level in range(2, 6):
        mapping[f"fpn_c{level}p{level}"] = f"fpn.P{level}_conv1"
        mapping[f"fpn_p{level}"] = f"fpn.P{level}_conv2.1"
    for source, dest, count in [
        ("mrcnn_class", "classifier", 2),
        ("mrcnn_mask", "mask", 4),
    ]:
        for index in range(1, count + 1):
            for kind in ("conv", "bn"):
                mapping[f"{source}_{kind}{index}"] = f"{dest}.{kind}{index}"
    return mapping


def convert(source, destination):
    class_counts = []
    with h5py.File(source, "r") as handle:

        def find_classes(name, item):
            if (
                isinstance(item, h5py.Dataset)
                and "mrcnn_class_logits" in name
                and name.endswith("bias:0")
            ):
                class_counts.append(item.shape[0])

        handle.visititems(find_classes)
    if len(class_counts) != 1:
        raise ValueError("Expected exactly one mrcnn_class_logits bias")
    model = PVMaskRCNN(PVConfig(num_classes=class_counts[0]))
    expected = model.state_dict()
    mapping = layer_map()
    suffixes = dict(
        kernel="weight",
        bias="bias",
        gamma="weight",
        beta="bias",
        moving_mean="running_mean",
        moving_variance="running_var",
    )
    state, records = {}, []

    def visit(path, dataset):
        if not isinstance(dataset, h5py.Dataset):
            return
        parts = path.split("/")
        candidates = [
            p if p in mapping else re.sub(r"_\d+$", "", p) for p in parts[:-1]
        ]
        names = {p for p in candidates if p in mapping}
        kind = parts[-1].split(":")[0]
        if len(names) != 1 or kind not in suffixes:
            raise ValueError(f"Unknown or ambiguous weight: {path}")
        layer = names.pop()
        key = mapping[layer] + "." + suffixes[kind]
        if key in state:
            raise ValueError(f"Duplicate mapping for {key}: {path}")
        array = dataset[()]
        if kind == "kernel":
            if array.ndim == 4:
                # Conv: HWIO -> OIHW; transpose conv: HWOI -> IOHW.
                array = array.transpose(3, 2, 0, 1)
            elif array.ndim == 2:
                array = array.T
            else:
                raise ValueError(f"Unexpected kernel rank: {path}")
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        if key not in expected or tensor.shape != expected[key].shape:
            raise ValueError(
                f"Shape/name mismatch: {path} -> {key} {tuple(tensor.shape)}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite weights: {path}")
        state[key] = tensor
        records.append(dict(source=path, target=key, shape=list(tensor.shape)))

    with h5py.File(source, "r") as handle:
        handle.visititems(visit)
    # PyTorch-only bookkeeping, not a learned parameter or running statistic.
    for key in expected:
        if key.endswith(".num_batches_tracked"):
            state[key] = torch.zeros_like(expected[key])
    missing, extra = set(expected) - set(state), set(state) - set(expected)
    if missing or extra:
        raise ValueError(
            f"Incomplete conversion: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    model.load_state_dict(state, strict=True)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, destination)
    loaded = torch.load(destination, map_location="cpu", weights_only=True)
    assert all(torch.equal(value, loaded[key]) for key, value in state.items())
    with open(source, "rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    report = dict(
        source=str(Path(source).resolve()),
        source_sha256=digest.hexdigest(),
        converted_tensors=len(records),
        state_dict_tensors=len(state),
        parameters=sum(p.numel() for p in model.parameters()),
        mapping=records,
    )
    destination.with_suffix(".conversion.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        f"Converted {len(records)} HDF5 tensors; strict load and lossless save/reload passed: {destination}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    convert(args.h5, args.output)


if __name__ == "__main__":
    main()
