"""Migration regressions: no legacy runtime, real inference, and train gradients."""

import ast
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from pvhawk_torch import PVConfig, PVMaskRCNN, read_thermal
from pvhawk_torch.layers import crop_and_resize, pyramid_roi_align
from pvhawk_torch.training import prepare, training_losses, configure_trainable

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "extractor/segmentation/weights/mask_rcnn_pv_modules_0120.pth"


class TorchMigrationTests(unittest.TestCase):
    def test_no_legacy_runtime(self):
        self.assertIsNone(importlib.util.find_spec("tensorflow"))
        self.assertIsNone(importlib.util.find_spec("keras"))
        # All project code and notebook cells, including vendored packages.
        for path in ROOT.rglob("*"):
            if any(p.startswith(".") for p in path.relative_to(ROOT).parts):
                continue
            sources = []
            if path.suffix == ".py":
                sources = [path.read_text()]
            elif path.suffix == ".ipynb":
                sources = [
                    "".join(c["source"])
                    for c in json.loads(path.read_text()).get("cells", [])
                    if c["cell_type"] == "code"
                ]
            for source in sources:
                source = "\n".join(
                    line
                    for line in source.splitlines()
                    if not line.lstrip().startswith(("%", "!"))
                )
                try:
                    tree = ast.parse(source)
                except SyntaxError:
                    continue  # historical non-Python notebook magic
                for node in ast.walk(tree):
                    names = (
                        [n.name for n in node.names]
                        if isinstance(node, ast.Import)
                        else [node.module or ""]
                        if isinstance(node, ast.ImportFrom)
                        else []
                    )
                    self.assertFalse(
                        any(n.split(".")[0] in ("tensorflow", "keras") for n in names),
                        str(path),
                    )

    def test_molding_matches_original_numpy_order(self):
        from pvhawk_torch.model import mold
        from extractor.segmentation.utils import resize_image

        frame = np.arange(32 * 48 * 3, dtype=np.uint8).reshape(32, 48, 3)
        config = PVConfig(min_dim=64, max_dim=64)
        reference, window, *_ = resize_image(
            frame, min_dim=64, max_dim=64, mode="square"
        )
        reference = (reference.astype(np.float32) - np.asarray(config.mean)).astype(
            np.float32
        )
        actual, actual_window = mold(frame, config)
        np.testing.assert_array_equal(actual, reference)
        self.assertEqual(actual_window, window)

    def test_crop_sampling(self):
        feature = torch.arange(20, dtype=torch.float32).reshape(1, 1, 4, 5)
        boxes = torch.tensor([[0, 0, 1, 1], [0.25, 0.25, 0.75, 0.75], [-1, 0, -0.5, 1]])
        actual = crop_and_resize(feature, boxes, 3)[:, 0]
        np.testing.assert_allclose(
            actual[0], [[0, 2, 4], [7.5, 9.5, 11.5], [15, 17, 19]]
        )
        np.testing.assert_allclose(
            actual[1], [[4.75, 5.75, 6.75], [8.5, 9.5, 10.5], [12.25, 13.25, 14.25]]
        )
        self.assertEqual(actual[2].count_nonzero(), 0)

    def test_training_backward(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        model = PVMaskRCNN(PVConfig(min_dim=64, max_dim=64, head_chunk=32))
        configure_trainable(model, "heads")
        with torch.no_grad():
            model.rpn.conv_bbox.weight.zero_()
            model.rpn.conv_bbox.bias.zero_()
        image = np.full((64, 64, 3), 129, np.uint8)
        masks = np.ones((64, 64, 1), np.uint8)
        losses = training_losses(model, *prepare(image, masks, model.config, "cpu"))
        self.assertEqual(len(losses), 5)
        self.assertTrue(all(torch.isfinite(v) for v in losses.values()))
        sum(losses.values()).backward()
        for parameter in (
            model.rpn.conv_class.weight,
            model.classifier.linear_class.weight,
            model.classifier.linear_bbox.weight,
            model.mask.conv5.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_roi_batch_preserves_image_and_roi_order(self):
        features = [
            torch.stack(
                [
                    torch.full((1, 8, 8), float(level)),
                    torch.full((1, 8, 8), float(level + 100)),
                ]
            ).requires_grad_()
            for level in range(2, 6)
        ]
        boxes = torch.tensor(
            [
                [[0, 0, 0.0625, 0.0625], [0, 0, 0.25, 0.25]],
                [[0, 0, 0.25, 0.25], [0, 0, 0.0625, 0.0625]],
            ]
        )
        actual = pyramid_roi_align([boxes] + features, 3, (1024, 1024, 3))
        torch.testing.assert_close(
            actual[:, 0, 1, 1], torch.tensor([2.0, 4.0, 104.0, 102.0])
        )
        actual.sum().backward()
        for level in (0, 2):
            self.assertTrue((features[level].grad.sum((1, 2, 3)) > 0).all())
        with self.assertRaises(ValueError):
            pyramid_roi_align([boxes[0]] + features, 3, (1024, 1024, 3))

    @unittest.skipUnless(WEIGHTS.is_file(), "Download the IR weights first")
    def test_batched_inference_matches_each_image(self):
        torch.set_num_threads(2)
        frame = ROOT / "tests/integration/data/splitted/radiometric/frame_000000.tiff"
        original = read_thermal(frame)
        images = [original, original[:, ::-1].copy()]
        model = PVMaskRCNN().load_weights(WEIGHTS)
        backbone_batches = []
        hook = model.fpn.register_forward_pre_hook(
            lambda _module, args: backbone_batches.append(args[0].shape[0])
        )
        batched = model.detect(images)
        hook.remove()
        self.assertEqual(backbone_batches, [2])
        self.assertEqual(len(batched), 2)
        for image, actual in zip(images, batched):
            expected = model.detect([image])[0]
            self.assertGreater(len(actual["scores"]), 0)
            np.testing.assert_array_equal(actual["rois"], expected["rois"])
            np.testing.assert_array_equal(actual["class_ids"], expected["class_ids"])
            np.testing.assert_allclose(actual["scores"], expected["scores"], atol=1e-5)
            # Batched convolution may change rounding at a mask's 0.5 boundary.
            self.assertLess(np.mean(actual["masks"] != expected["masks"]), 0.001)
        self.assertEqual(model.detect([]), [])

    @unittest.skipUnless(
        WEIGHTS.is_file(), "Run python -m pvhawk_torch.download_weights --model ir"
    )
    def test_converted_inference(self):
        torch.set_num_threads(2)
        frame = ROOT / "tests/integration/data/splitted/radiometric/frame_000000.tiff"
        image = read_thermal(frame)
        model = PVMaskRCNN().load_weights(WEIGHTS)
        result = model.detect([image])[0]
        self.assertGreater(len(result["scores"]), 0)
        self.assertTrue((result["scores"] >= 0.9).all())
        self.assertEqual(
            result["masks"].shape, (*image.shape[:2], len(result["scores"]))
        )
        self.assertEqual(result["masks"].dtype, np.bool_)


if __name__ == "__main__":
    unittest.main()
