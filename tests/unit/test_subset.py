import json
from pathlib import Path
import tempfile

import pytest
import yaml

from scripts.make_test_subset import make_subset


def test_subset_keeps_metadata_aligned_and_renumbers_frames():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source"
        frames = source / "sector/splitted"
        (frames / "radiometric").mkdir(parents=True)
        (frames / "gps").mkdir()
        for index in range(5):
            (frames / "radiometric" / f"frame_{index:06d}.tiff").write_bytes(bytes([index]))
        (frames / "gps/gps.json").write_text(json.dumps([[i, i] for i in range(5)]))
        (frames / "timestamps.csv").write_text("0\n1\n2\n3\n4\n")
        (source / "config.yml").write_text(yaml.safe_dump({
            "groups": [{"name": "sector", "ir_or_rgb": "ir"}],
            "tasks": ["split_sequences", "segment_pv_modules"],
        }))
        destination = root / "subset"
        make_subset(source, destination, count=2, start=2)
        output = destination / "sector/splitted"
        assert (output / "radiometric/frame_000000.tiff").read_bytes() == bytes([2])
        assert (output / "radiometric/frame_000001.tiff").read_bytes() == bytes([3])
        assert json.loads((output / "gps/gps.json").read_text()) == [[2, 2], [3, 3]]
        assert (output / "timestamps.csv").read_text() == "2\n3\n"
        config = yaml.safe_load((destination / "config.yml").read_text())
        assert config["groups"][0]["clusters"][0]["frame_idx_end"] == 2
        assert config["tasks"] == ["segment_pv_modules"]
        assert len(list((frames / "radiometric").glob("*.tiff"))) == 5
        with pytest.raises(FileExistsError):
            make_subset(source, destination)


@pytest.mark.parametrize("count,start", [(0, 0), (1, -1)])
def test_subset_rejects_invalid_window(tmp_path, count, start):
    with pytest.raises(ValueError):
        make_subset(tmp_path / "source", tmp_path / "destination", count, start)
