"""Validate benchmark output integrity and compare segmentation against baseline."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import cv2
import numpy as np


def load_pickle(path):
    with path.open("rb") as f:
        return pickle.load(f)


def workload(root):
    frames = sorted((root / "splitted/radiometric").glob("*.tiff"))
    masks = list((root / "segmented/masks").glob("*/*.png"))
    with (root / "tracking/tracks.csv").open() as f:
        tracks = list(csv.reader(f))
    for frame, mask, _ in tracks:
        assert (root / "segmented/masks" / frame / (mask + ".png")).is_file()
    quads = load_pickle(root / "quadrilaterals/quadrilaterals.pkl")
    crops = list((root / "patches/radiometric").rglob("*.tiff"))
    assert len(crops) == len(quads) > 0
    for p in crops:
        x = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        assert x is not None and x.ndim == 2 and x.dtype == np.uint16 and x.size
    cluster = root / "mapping/cluster_000000"
    rec = json.loads((cluster / "reconstruction.json").read_text())
    assert rec
    assert all(
        np.isfinite(p["coordinates"]).all() for r in rec for p in r["points"].values()
    )
    modules = load_pickle(root / "mapping/modules.pkl")
    refined = load_pickle(root / "mapping/modules_refined.pkl")
    assert len(modules["corners"]) == len(refined["corners"]) > 0
    assert all(np.isfinite(v).all() for v in refined["corners"].values())
    reports = cluster / "reports"
    features = json.loads((reports / "features.json").read_text())
    matches = json.loads((reports / "matches.json").read_text())
    sfm_tracks = json.loads((reports / "tracks.json").read_text())
    image_names = {p.stem for p in frames}
    assert image_names == {p.name for p in (root / "segmented/masks").iterdir()}
    assert image_names == {p.stem for p in (root / "segmented/rois").glob("*.csv")}
    return dict(
        frames=len(frames),
        input_pixels=sum(cv2.imread(str(p), -1).size for p in frames),
        masks=len(masks),
        tracked_observations=len(tracks),
        distinct_tracks=len({r[2] for r in tracks}),
        quadrilaterals=len(quads),
        crops=len(crops),
        selected_images=len(list((cluster / "images").glob("*.jpg"))),
        reconstructed_images=sum(len(r["shots"]) for r in rec),
        points=sum(len(r["points"]) for r in rec),
        modules=len(modules["corners"]),
        modules_refined=len(refined["corners"]),
        sfm_features=sum(r["num_features"] for r in features["image_reports"]),
        matched_image_pairs=matches["num_pairs"],
        sfm_tracks=sfm_tracks["num_tracks"],
        generated_file_bytes=sum(
            p.stat().st_size
            for folder in [
                "segmented",
                "tracking",
                "quadrilaterals",
                "mapping",
                "patches",
            ]
            for p in (root / folder).rglob("*")
            if p.is_file()
        ),
    )


def compare(root, reference):
    max_box = 0
    max_score = 0.0
    different_pixels = 0
    all_pixels = 0
    min_iou = 1.0
    masks = 0
    for p in sorted((reference / "segmented/rois").glob("*.csv")):
        a = np.loadtxt(p, delimiter=",", ndmin=2)
        b = np.loadtxt(root / "segmented/rois" / p.name, delimiter=",", ndmin=2)
        assert a.shape == b.shape, (root, p.name, a.shape, b.shape)
        max_box = max(max_box, float(np.abs(a[:, :4] - b[:, :4]).max()))
        max_score = max(max_score, float(np.abs(a[:, 5] - b[:, 5]).max()))
        assert np.array_equal(a[:, 4], b[:, 4])
        for mask in sorted((reference / "segmented/masks" / p.stem).glob("*.png")):
            a = cv2.imread(str(mask), 0) > 0
            b = cv2.imread(str(root / "segmented/masks" / p.stem / mask.name), 0) > 0
            assert a.shape == b.shape
            union = np.count_nonzero(a | b)
            min_iou = min(min_iou, np.count_nonzero(a & b) / union if union else 1.0)
            different_pixels += np.count_nonzero(a != b)
            all_pixels += a.size
            masks += 1
    return dict(
        masks_compared=masks,
        max_box_delta_px=max_box,
        max_score_delta=max_score,
        min_mask_iou=min_iou,
        changed_mask_pixels=different_pixels,
        mask_disagreement_fraction=different_pixels / all_pixels,
        counts_and_classes_equal=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    runs = sorted(
        [
            p
            for pattern in ["baseline-[123]", "optimized-[123]"]
            for p in args.root.glob(pattern)
            if p.is_dir()
        ]
    )
    result = {
        p.name: dict(
            workload=workload(p),
            segmentation_comparison=compare(p, args.root / "baseline-1"),
        )
        for p in runs
    }
    manifest = json.loads((args.root / "input-manifest.json").read_text())
    source = Path(manifest["source"])
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest, name
    result["source_unchanged"] = True
    (args.root / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
