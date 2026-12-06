PV-Hawk-Torch — Automated Solar Panel Inspection with PyTorch
------------------------------

PV-Hawk-Torch is an open-source computer vision pipeline for automated photovoltaic (PV) module detection, segmentation, tracking, extraction, and geographic mapping from aerial infrared drone imagery.

It provides a modern PyTorch-based implementation of the original PV-Hawk framework, removing the dependency on TensorFlow and Keras while preserving the original processing pipeline.

**Key features**

- Automated photovoltaic module detection.
- Mask R-CNN instance segmentation.
- Solar panel tracking across video frames.
- Geographic mapping using Structure from Motion (SfM).
- Python 3.10–3.12 support.
- PyTorch-based deep learning.
- Converted pre-trained model weights.
- Compatibility with the original PV-Hawk pipeline.

Quick start (Python 3.10–3.12)
------------------------------

From this repository's root directory::

    bash scripts/setup.sh
    source .venv/bin/activate

This installs the system build packages using sudo, creates a supported virtual
environment, builds OpenSfM/g2o and downloads the converted weights. Install
Python 3.12 with venv support or ``uv`` first. Use ``--core`` for extraction
without mapping, ``--skip-system`` if the OS packages are already installed,
or ``--skip-weights`` if checkpoints are already present.

For manual setup, the equivalent steps are::

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -e .
    python -m pvhawk_torch.download_weights --model all

The complete mapping pipeline also needs native libraries; install them before
running the full example. On Ubuntu/Debian::

    sudo apt-get update
    sudo apt-get install -y build-essential cmake pkg-config git python3-dev \
      libeigen3-dev libgoogle-glog-dev libgflags-dev libopencv-dev \
      libsuitesparse-dev libceres-dev liblapack-dev libglew-dev \
      qtbase5-dev libqglviewer-dev-qt5
    python scripts/install_native.py --jobs 2

Use a Python 3.10, 3.11 or 3.12 executable matching the virtual environment.
On distributions whose default Python is newer, ``uv venv --python 3.12 --seed .venv``
can create a supported environment instead. Native builds install into the
virtual environment and do not need root. Administrator access is only needed
for the system packages above.

For the unpacked PV-Hawk example in ``data/``, start with an isolated 100-frame
copy. This preserves the full dataset and copies matching GPS and timestamps::

    python scripts/make_test_subset.py data outputs/test-100 --count 100
    python main.py outputs/test-100

To test extraction before installing OpenSfM/g2o::

    python main.py outputs/test-100 --tasks interpolate_gps segment_pv_modules \
      track_pv_modules compute_pv_module_quadrilaterals prepare_opensfm crop_pv_modules

``--tasks`` also lets you resume at reconstruction without rerunning segmentation.
For another contiguous window, add ``--start 500`` and choose a new destination.
The destination must not already exist. Full datasets use::

    python main.py /absolute/path/to/workdir

Install a matching CUDA-enabled torch/torchvision pair for your GPU before
installing this project if your platform requires a particular build.
``gpu_count: 0`` selects CPU; positive values select CUDA when available.
The default is two images per batch, suitable for the tested 16 GB RTX 4080.
Increase ``segment_pv_modules.images_per_gpu`` in your group settings only if
your GPU has enough free memory.
Images share a batched backbone and RPN on one device. Proposal heads are
processed per image in chunks to limit memory. Multi-GPU execution is not implemented.

The pure-Python installation covers preprocessing, segmentation, tracking,
quadrilaterals, cropping, training and triangulation. OpenSfM reconstruction and
g2o refinement require the native setup above or the full Docker build::

    docker build --target full -t pv-hawk-torch:local .
    docker run --rm --gpus all \
      -v "$PWD/outputs/test-100:/data" \
      -v "$PWD/extractor/segmentation/weights:/pvextractor/extractor/segmentation/weights" \
      pv-hawk-torch:local python main.py /data

Create the subset using the Python commands above before running this example.
The image excludes datasets, build artifacts and checkpoints; mount the weights
directory as shown. Docker needs permission to access its daemon and NVIDIA
Container Toolkit for ``--gpus all``. Verify GPU access before the pipeline::

    docker run --rm --gpus all pv-hawk-torch:local \
      python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"

Omit ``--gpus all`` for CPU execution. Build ``--target core`` if you do not need
OpenSfM/g2o. No prebuilt image is claimed or required. The optional interactive
Pangolin reconstruction viewer is separate from the extraction pipeline; see
``docs/source/built_docker_image.rst``.
ARM64 images install CPU PyTorch; x86-64 images install CUDA-enabled PyTorch.

Weights and a single-frame test
-------------------------------

The downloader fetches the original upstream IR/RGB ``.h5`` data and converts
it with h5py and PyTorch. Neither conversion nor execution imports the original
training framework. For an existing local checkpoint::

    python -m pvhawk_torch.convert --h5 /path/to/original.h5 \
      --output extractor/segmentation/weights/mask_rcnn_pv_modules_0120.pth

Test a bundled IR frame::

    python -m pvhawk_torch.infer \
      --weights extractor/segmentation/weights/mask_rcnn_pv_modules_0120.pth \
      --image tests/integration/data/splitted/radiometric/frame_000000.tiff \
      --output outputs/example --device cpu

Output includes ``overlay.png``, ``preprocessed.png``, ``detections.json`` and
``detections.npz``. The regular pipeline still writes exactly the original
per-frame masks and ROI CSV layout. Default weight paths are repository-relative;
absolute paths supplied in YAML remain supported.

Large checkpoints are deliberately ignored by Git. GitHub users can run the
downloader, or you can distribute converted weights as release assets. Do not
commit the ~255 MB model files to ordinary Git. Original licenses and credits
are preserved in ``LICENSE`` and ``pvhawk_torch/LICENSE``.

Training and validation
-----------------------

``extractor/segmentation/train.ipynb`` now runs PyTorch. The command-line
equivalent supports the same Grid Annotation Tool dataset::

    python -m pvhawk_torch.training --train /data/train --val /data/val \
      --weights extractor/segmentation/weights/mask_rcnn_pv_modules_0120.pth \
      --output outputs/training --layers heads --epochs 30 --device cuda

Use ``--layers all --learning-rate 0.0001`` for subsequent fine-tuning.
``--mode rgb`` selects the original RGB preprocessing settings.
``pvhawk-weights --model coco`` and training's ``--coco`` option support
initialization of shared layers from converted COCO weights. Training stochastic
behavior, optimizer history, and augmentation are not bitwise identical to the
historical implementation.

See ``MIGRATION.md`` for implementation details, test evidence, and known
cross-version differences. The source migration preserves upstream algorithms;
it does not claim bit-for-bit output equality across PyTorch/OpenCV/platforms.

Install developer dependencies and run the migration/unit tests::

    python -m pip install -r requirements-dev.txt
    python -m pytest tests/unit

Upstream project background
---------------------------

PV Hawk
=======

**Documentation**: https://lukasbommes.github.io/PV-Hawk/

**Code**: https://github.com/LukasBommes/PV-Hawk

**Summary Video**: https://youtu.be/xJDD46jmU3s

PV Hawk is a computer vision pipeline for the **automated inspection** of large-scale **photovoltaic (PV) plants** by means of **thermal infrared (IR) or visual RGB videos** acquired by a drone.

After recording an IR or RGB video of a PV plant, individual video frames and the corresponding coarse GPS position (latitude, longitude, and optionally altitude) of the drone are fed into PV Hawk. PV Hawk crops each PV module from each video frame and stores the resulting IR/RGB image patches. Geocoordinates of the PV module corners are obtained and faciltate visualization of analysis results on a map. You can use the `PV Hawk Viewer <https://github.com/LukasBommes/PV-Hawk-Viewer>`_ to browse the resulting map of your PV plant, annotate extracted IR/RGB images, and perform analyses, such as defect prediction.

.. raw:: html

    <embed>
      <object data="high_level_overview.png" type="image/png" style="width: 100%;">
        <img src="docs/source/images/high_level_overview.png">
      </object>
    </embed>

PV Hawk implements the method described briefly in `How PV Hawk Works <https://lukasbommes.github.io/PV-Hawk/method.html>`_. For more details see my `PhD thesis <https://nbn-resolving.org/urn:nbn:de:bvb:29-opus4-211816>`_ or the journal papers:

[1] L. Bommes, T. Pickel, C. Buerhop-Lutz, J. Hauch, C. Brabec, and I. Peters, “Georeferencing of photovoltaic modules from aerial infrared videos using structure-from-motion,” Progress in Photovoltaics: Research and Applications, vol. 30, no. 9, pp. 1122–1135, 2022. `DOI 10.1002/pip.3564 <https://doi.org/10.1002/pip.3564>`_. [`ArXiv 2204.02733 <https://arxiv.org/abs/2204.02733>`_]

[2] L. Bommes, T. Pickel, C. Buerhop-Lutz, J. Hauch, C. Brabec, and I. Peters, “Computer vision tool for detection, mapping, and fault classification of photovoltaics modules in aerial IR videos,” Progress in Photovoltaics: Research and Applications, vol. 29, no. 12, pp. 1236–1251, 2021. `DOI 10.1002/pip.3448 <https://doi.org/10.1002/pip.3448>`_. [`ArXiv 2106.07314 <https://arxiv.org/abs/2106.07314>`_]

You may also find our related work on PV module defect detection interesting, which uses a dataset created with PV Hawk:

[3] L. Bommes, M. Hoffmann, C. Buerhop-Lutz, T. Pickel, J. Hauch, C. Brabec, A. Maier, and I. Peters, “Anomaly detection in IR images of PV modules using supervised contrastive learning,” Progress in Photovoltaics: Research and Applications, vol. 30, no. 6, pp. 597–614, 2022. `DOI 10.1002/pip.3518 <https://doi.org/10.1002/pip.3518>`_. [`ArXiv 2112.02922 <https://arxiv.org/abs/2112.02922>`_]

PV Hawk is a command line tool written in Python. It is free of charge, open-source, and MIT licensed.

Examplary results
-----------------

Shown below is a map of a PV plant with 13640 modules created by PV Hawk from an IR video with 42272 frames. The top image shows the PV module outlines. The bottom image visualizes the maximum temperature of each module, which facilitates fast detection of anomalous PV modules.

Note that the scope of PV Hawk is the mapping of the plant and extraction of module images. The temperature map is obtained with the `PV Hawk Viewer <https://github.com/LukasBommes/PV-Hawk-Viewer>`_.

We used standard GPS (as opposed to accurate RTK-GPS) and ignored the altitude measurement. The drone trajectory of the recording has a length of 7612 meters.

.. raw:: html

    <embed>
      <object data="example_outputs/module_layout.png" type="image/png" style="width: 100%;">
        <img src="docs/source/images/example_outputs/module_layout.png">
      </object>
    </embed>

.. raw:: html

    <embed>
      <object data="example_outputs/mean_of_max_temps_corrected.png" type="image/png" style="width: 100%;">
        <img src="docs/source/images/example_outputs/mean_of_max_temps_corrected.png">
      </object>
    </embed>

The next image shows the 3D reconstruction of a PV plant created with PV Hawk. Red rectangles resemble PV modules and the black line corresponds to reconstructed camera positions. Coordinates of the reconstruction are `WGS84 geocoordinates <https://en.wikipedia.org/wiki/World_Geodetic_System>`_, i.e latitude, longitude, and altitude.

.. raw:: html

    <embed>
      <object data="example_outputs/reconstruction.png" type="image/png" style="width: 100%;">
        <img src="docs/source/images/example_outputs/reconstruction.png">
      </object>
    </embed>

How to use PV Hawk?
-------------------

Please follow the `Installation <https://lukasbommes.github.io/PV-Hawk/installation.html>`_ instructions to setup PV Hawk on your machine. Afterwards, follow the `Tutorial <https://lukasbommes.github.io/PV-Hawk/tutorial.html>`_ to get started with an exemplary video dataset. After you learned how to use PV Hawk, you can proceed to `Using Your Own Data <https://lukasbommes.github.io/PV-Hawk/using_own_data.html#using-own-data>`_ to learn how to record suitable IR or RGB videos of your own PV plant with your own camera and drone.

Why is PV Hawk needed?
----------------------

PV plants contain typically around 10 percent anomalous PV modules, which are potential fire hazards and cause significant power and yield losses. Thus, to enable safe and profitable operation PV plants should be regularly inspected. A popular inspection technique is drone-based thermal IR imaging, which detects anomalous PV modules in a contectless way based on heat dissipated in defective regions of the PV module. Thermal IR imaging has been applied sucessfully to small PV systems. However, when applied to large-scale PV plants with many thousands to millions of PV modules so much video data is produced that manual sighting is economically infeasible. This is where PV Hawk comes into play for the fully automated processing of the generated videos. For some inspections, such as estimation of soiling or detection of installation errors, visual RGB videos can be useful instead of thermal IR. PV Hawk can process such RGB videos as well.

Project status
--------------

PV Hawk is a research project built during my PhD. In its current state PV Hawk should be seen more as a proof-of-concept instead of a production-grade system. Please do not expect the pipeline to work smoothly and produce best results on the first attempt. Especially the OpenSfM-based reconstruction stage can be instable and may require multiple trials with different settings until you get a good result. When using your own IR or RGB videos it is important that you carefully follow the instructions in `Using Your Own Data <https://lukasbommes.github.io/PV-Hawk/using_own_data.html#using-own-data>`_. Furthermore, breaking changes to the configuration file specification and structure of the input and output files are possible.

Who are the target audiences?
-----------------------------

- Researchers who want to assemble large-scale IR/RGB image datasets of PV modules, for instance, to develop machine learning algorithms for defect detection, or power prediction.

- Companies or individuals who want to inspect their own PV plants or want to offer PV plant inspection as a service. 

What do you need to run PV Hawk?
--------------------------------

PV Hawk should be installed on a sufficiently powerful workstation with Ubuntu 18.04 or newer and CUDA-compatible GPU. We developed and tested PV Hawk on a machine with Ubuntu 20.04 LTS, Intel Core i9-9900K, 64GB of DDR4 RAM, an SSD and a GeForce RTX 2080 Ti. Furthermore, you need a drone and a thermal IR or visual RGB camera. Details on this are provided in `Hardware setup <https://lukasbommes.github.io/PV-Hawk/using_own_data.html#hardware-setup>`_.

CPU performance benchmark
-------------------------

The CPU benchmark and computational-work report is in
``reports/benchmark-2026-10-07/REPORT.html`` (also available as Markdown and CSV).
It includes every pipeline stage, repeated measurements, sampled memory,
neural-network MAC/FLOP counts, and output validation.

For the measured M5/10-vCPU Docker setup, merge
``benchmarks/cpu-m5-settings.yml`` into your group's settings, then run::

    bash benchmarks/run_cpu_m5.sh /absolute/path/to/workdir

This CPU-only profile uses batches of four and sets backend thread limits before
Python starts. Defaults are unchanged; retune on other hardware. See
``benchmarks/README.md`` for the reproducible measurement tools.
