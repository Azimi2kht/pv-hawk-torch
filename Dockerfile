# CUDA-enabled torch wheels bring their user-space CUDA dependencies on Linux
# run with --gpus all and a compatible host NVIDIA driver. ARM was tested on CPU.
FROM ubuntu:22.04 AS dependencies
ARG DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-dev python3-pip python3-tk git ca-certificates \
    build-essential cmake pkg-config libgl1 libglib2.0-0 \
    libeigen3-dev libgoogle-glog-dev libgflags-dev libopencv-dev \
    libsuitesparse-dev libceres-dev liblapack-dev libglew-dev \
    qtbase5-dev libqglviewer-dev-qt5 \
    && rm -rf /var/lib/apt/lists/*
RUN ln -s /usr/bin/python3 /usr/local/bin/python
WORKDIR /pvextractor
COPY requirements.txt requirements-mapping.txt ./
RUN python -m pip install --upgrade pip setuptools wheel \
    && if [ "$(dpkg --print-architecture)" = "arm64" ]; then \
         python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu; \
       else python -m pip install torch torchvision; fi \
    && python -m pip install -r requirements.txt -r requirements-mapping.txt
# Build native dependencies separately so application edits do not recompile them.
FROM dependencies AS native
COPY scripts/modernize_g2o_build.py /pvextractor/scripts/modernize_g2o_build.py
ARG G2O_REF=b49aa65af6bdf3f938286dc31d4b533d53ba080f
RUN git clone https://github.com/lukasbommes-forked-projects/g2opy.git /opt/g2opy \
    && cd /opt/g2opy && git checkout "$G2O_REF" \
    && python /pvextractor/scripts/modernize_g2o_build.py /opt/g2opy \
    && cmake -S /opt/g2opy -B /opt/g2opy/build \
       -DPYTHON_EXECUTABLE=/usr/bin/python3 \
       -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
       -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    && cmake --build /opt/g2opy/build -j2 \
    && cmake --install /opt/g2opy/build \
    && cd /opt/g2opy && python setup.py install && ldconfig
COPY extractor/mapping/OpenSfM /pvextractor/extractor/mapping/OpenSfM
RUN cd /pvextractor/extractor/mapping/OpenSfM \
    && python setup.py build_ext --inplace
ENV PYTHONPATH=/pvextractor:/pvextractor/extractor/mapping/OpenSfM
RUN python -c "import g2o; from opensfm import pygeometry, pybundle; import importlib.util; assert importlib.util.find_spec('tensorflow') is None; assert importlib.util.find_spec('keras') is None"
# Core image omits native mapping dependencies.
FROM dependencies AS core
COPY . .
RUN python -m pip install --no-deps -e . && python -m pip check
CMD ["bash"]

# Default full image preserves the original processing stages.
FROM native AS full
COPY . .
RUN python -m pip install --no-deps -e . && python -m pip check
CMD ["bash"]
