# Model files

Run `python -m pvhawk_torch.download_weights --model all` from the repository root.
This downloads the original IR/RGB checkpoint data and converts it using h5py and PyTorch.
Use `--model coco` only for training initialization. The GitHub repository intentionally does not track the large binaries.

Default filenames:
- `mask_rcnn_pv_modules_0120.pth` (IR)
- `mask_rcnn_pv_modules_rgb_0059.pth` (RGB)

See the root README and `MIGRATION.md` for source hashes and validation.
