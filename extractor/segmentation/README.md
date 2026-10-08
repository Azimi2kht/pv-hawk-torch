# PyTorch panel segmentation

The pipeline entry point is `inference.run(...)`; its parameters and PNG/CSV/video output layout are unchanged. Models, strict HDF5 conversion and training are in `pvhawk_torch/`.

Run `python -m pvhawk_torch.download_weights --model all` from the repository root. This obtains and converts upstream IR and RGB weights without the original framework. Set the corresponding `weights_file_ir` / `weights_file_rgb` in YAML when using custom checkpoints.

The old graph/session package and serving instructions have been removed. Use the Python eager model or command-line inference; no separate model server is needed. See the root README, migration notes, and `train.ipynb`.
