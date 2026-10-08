.. _installation:

Installation
============

PV-Hawk-Torch supports Python 3.10–3.12. Clone this repository, create an isolated
environment, and install the project from its root::

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -e .
    python -m pvhawk_torch.download_weights --model all

For NVIDIA acceleration, install matching PyTorch/torchvision CUDA builds for
your hardware. CPU operation is also supported. No legacy neural-network
framework is installed, including during weight conversion.

Run the unchanged YAML-driven pipeline with ``python main.py /path/to/workdir``.
The original :doc:`tutorial` describes the work-directory and data layout.
Default checkpoints are resolved from ``extractor/segmentation/weights``.

For OpenSfM reconstruction and g2o refinement, :doc:`built_docker_image` provides
the full native dependencies. Build locally; upstream's old prebuilt image is
not used by this fork.

Check the Python installation with::

    python -m pip install -r requirements-dev.txt
    python -m pytest tests/unit

See ``MIGRATION.md`` for the exact validation scope and fixture differences.
