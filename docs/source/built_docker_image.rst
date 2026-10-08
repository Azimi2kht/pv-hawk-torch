Build the Docker Image
======================

From the repository root::

    docker build --target full -t pv-hawk-torch:local .

The full target builds the bundled OpenSfM and upstream's g2o fork using modern
Python bindings. The algorithms remain upstream's. The ``core`` target omits
those two native dependencies for tasks that do not use reconstruction/refinement::

    docker build --target core -t pv-hawk-torch:core .

Download/convert weights on the host, then mount the weights and your data::

    docker run --rm -it --gpus all \
      -v /path/to/workdir:/data \
      -v "$PWD/extractor/segmentation/weights:/pvextractor/extractor/segmentation/weights" \
      pv-hawk-torch:local python main.py /data

Omit ``--gpus all`` on a CPU machine. Host NVIDIA drivers must support the
installed PyTorch CUDA build. Source mounts over all of ``/pvextractor`` also
hide built native extensions; use data/weights mounts as shown above.

The optional GUI in ``scripts/plot_reconstruction.py`` requires the upstream
``pypangolin`` viewer and an X11/OpenGL environment. It is not required by any
pipeline stage. Its source and instructions are retained; install the original
Pangolin fork separately if this viewer is needed.
