"""Count dense learned-layer MACs, independent of CPU/GPU implementation.

One MAC = one multiplication plus one addition = two conventional FLOPs.
Excludes bias, BN, activations, interpolation, box logic, NMS and all non-NN stages.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from pvhawk_torch import PVMaskRCNN, read_thermal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    model = PVMaskRCNN().load_weights(args.weights)
    counts = defaultdict(int)
    calls = defaultdict(int)
    activation_outputs = defaultdict(int)

    def hook(name):
        def count(module, inputs, output):
            if isinstance(module, nn.Conv2d):
                macs = (
                    output.numel()
                    * (module.in_channels // module.groups)
                    * np.prod(module.kernel_size)
                )
            elif isinstance(module, nn.ConvTranspose2d):
                macs = (
                    inputs[0].numel()
                    * (module.out_channels // module.groups)
                    * np.prod(module.kernel_size)
                )
            else:
                macs = output.numel() * module.in_features
            group = name.split(".")[0]
            counts[group] += int(macs)
            calls[group] += 1
            activation_outputs[group] += output.numel() * output.element_size()

        return count

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            module.register_forward_hook(hook(name))
    paths = sorted(args.frames.glob("*.tiff"))
    ids = np.linspace(0, len(paths) - 1, 4, dtype=int).tolist()
    rows = []
    for index in ids:
        counts.clear()
        calls.clear()
        activation_outputs.clear()
        image = read_thermal(paths[index])
        result = model.detect([image])[0]
        rows.append(
            dict(
                frame=paths[index].name,
                input_shape=list(image.shape),
                padded_shape=[640, 640, 3],
                detections=len(result["scores"]),
                macs=dict(counts),
                dense_flops=2 * sum(counts.values()),
                learned_layer_calls=dict(calls),
                logical_layer_output_bytes=dict(activation_outputs),
            )
        )
    payload = dict(
        convention="1 MAC = 2 FLOPs; dense convolution/transpose-convolution/linear only",
        params=sum(p.numel() for p in model.parameters()),
        parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
        state_dict_bytes=sum(
            p.numel() * p.element_size() for p in model.state_dict().values()
        ),
        dtype="float32",
        proposals_per_image=model.config.proposal_count,
        anchors_per_image=len(model.anchors),
        rows=rows,
        notes=[
            "Logical layer output bytes sum allocations across calls; not peak memory or DRAM traffic.",
            "Masks depend on retained detections; other counted subnets have fixed work at this input size.",
            "No whole-pipeline FLOP total is claimed.",
        ],
    )
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
