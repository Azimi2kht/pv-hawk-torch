"""Download upstream HDF5 checkpoints and convert them without a legacy runtime."""

import argparse
from pathlib import Path
import tempfile
from urllib.request import urlopen
import shutil
from .convert import convert

FILES = {
    "ir": "mask_rcnn_pv_modules_0120",
    "rgb": "mask_rcnn_pv_modules_rgb_0059",
    "coco": "mask_rcnn_coco",
}
BASE = "https://github.com/LukasBommes/PV-Hawk/releases/download/v1.0.0/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*FILES, "all"], default="ir")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "extractor/segmentation/weights",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("ir", "rgb") if args.model == "all" else (args.model,):
        stem = FILES[name]
        target = args.output_dir / (stem + ".pth")
        if target.exists():
            print(f"Already present: {target}")
            continue
        with tempfile.TemporaryDirectory(prefix="pvhawk-weights-") as tmp:
            source = Path(tmp) / (stem + ".h5")
            url = BASE + source.name
            print(f"Downloading {url}", flush=True)
            with urlopen(url, timeout=120) as response, source.open("wb") as output:
                shutil.copyfileobj(response, output)
            convert(source, target)


if __name__ == "__main__":
    main()
