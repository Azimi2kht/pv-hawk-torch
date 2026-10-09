"""Copy a contiguous frame window and matching metadata for quick pipeline runs."""

import argparse
import copy
import json
import shutil
from pathlib import Path

import yaml


def make_subset(source, destination, count=100, start=0):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if count < 1 or start < 0:
        raise ValueError("count must be positive and start must be nonnegative")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    config = copy.deepcopy(yaml.safe_load((source / "config.yml").read_text()))
    for group in config["groups"]:
        name = group.get("name", "")
        frames = source / name / "splitted"
        modalities = {}
        for mode, pattern in (("radiometric", "*.tiff"), ("rgb", "*.jpg")):
            files = sorted((frames / mode).glob(pattern))
            if files:
                modalities[mode] = files
        selected_mode = "radiometric" if group.get("ir_or_rgb", "ir") == "ir" else "rgb"
        files = modalities[selected_mode]
        end = min(start + count, len(files))
        if start >= end:
            raise ValueError("Requested window contains no frames")
        output = destination / name / "splitted"
        for mode, paths in modalities.items():
            if len(paths) != len(files):
                raise ValueError("IR and RGB frame counts must match")
            (output / mode).mkdir(parents=True, exist_ok=True)
            for index, path in enumerate(paths[start:end]):
                # Downstream cropping indexes frames using this numeric suffix.
                filename = f"frame_{index:06d}{path.suffix}"
                shutil.copy2(path, output / mode / filename)
        (output / "gps").mkdir(parents=True, exist_ok=True)
        for path in (frames / "gps").glob("*.json"):
            values = json.loads(path.read_text())
            if len(values) != len(files):
                raise ValueError(f"Frame count does not match {path}")
            (output / "gps" / path.name).write_text(json.dumps(values[start:end]))
        timestamps = frames / "timestamps.csv"
        if timestamps.exists():
            (output / timestamps.name).write_text("".join(timestamps.read_text().splitlines(keepends=True)[start:end]))
        group["clusters"] = [{"cluster_idx": 0, "frame_idx_start": 0, "frame_idx_end": end - start}]
        # A modest batch works on 16 GB GPUs and leaves room for proposal heads.
        group.setdefault("settings", {}).setdefault("segment_pv_modules", {})["images_per_gpu"] = 2
    config["tasks"] = [task for task in config["tasks"] if task != "split_sequences"]
    (destination / "config.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Created {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    make_subset(args.source, args.destination, args.count, args.start)
