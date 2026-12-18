# Reproducing the reference environment

The following versions were verified in the reference `daformer` environment.
This is a *tested reference stack*, not a claim that the same CUDA wheel or
compiled geometry library works on every GPU and operating system.

| Component | Reference version |
| --- | --- |
| Python | 3.10.20 |
| pip / setuptools / wheel | 24.3.1 / 69.5.1 / 0.47.0 |
| PyTorch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |
| PyTorch CUDA runtime | 12.8 |
| MMCV | 1.3.16 |
| NumPy / SciPy | 1.26.4 / 1.15.3 |
| OpenCV (`cv2`) | 4.11.0 |
| Reference host | Ubuntu 24.04, glibc 2.39, GCC 13.3.0 (`g++`, `make`) |
| Reference GPU / driver | NVIDIA RTX PRO 4500 Blackwell / 580.159.04 |

`environment.yml` establishes the Python 3.10 base and `pip`, while
`requirements.txt` pins the direct Python dependencies used by this repository.
PyTorch is installed separately because its wheel depends on the target
machine's CUDA/CPU platform.

## Fresh Linux / CUDA 12.8 installation

Make sure `make` and a C++11 compiler (`g++`, e.g. `build-essential` on
Ubuntu/Debian) are installed, then run the following commands from the
repository root:

```bash
conda env create -f environment.yml
conda activate daformer
python -m pip install pip==24.3.1 setuptools==69.5.1 wheel==0.47.0
python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
make -C spatial_extractor
```

### Why `pip`, `setuptools`, and `wheel` are pinned first

Modern Conda installs `pip>=25.3` and `setuptools>=82` (which removed
`pkg_resources`). Because `mmcv==1.3.16` is distributed as a legacy `setup.py`
source archive that imports `pkg_resources` during build, pinning
`pip==24.3.1 setuptools==69.5.1 wheel==0.47.0` before installing
`requirements.txt` avoids PEP 517 build-isolation failures and matches the
verified reference environment.

### Platform notes

- The PyTorch/torchvision pair and CUDA 12.8 index follow the
  [official PyTorch previous-version installation table](https://pytorch.org/get-started/previous-versions/).
  For another CUDA runtime or a CPU-only machine, choose the matching official
  PyTorch wheel first; keep `mmcv==1.3.16` and the other tested package pins
  unless you are deliberately validating a different environment. MMCV 2.x is
  not compatible with this MMCV 1.x codebase.
- The native C++ descriptor libraries (`libgeometry_descriptor_area50_512.so`
  and `libgeometry_descriptor_area50_1024.so`) must be compiled locally on the
  machine where training runs. Do not copy `.so` binaries across hosts with
  different `libstdc++` / `GLIBCXX` ABIs. Run `make -C spatial_extractor clean`
  to remove compiled shared libraries.
- Datasets, depth maps, and pretrained weights are distributed separately; see
  [`README.md`](README.md) and [`pretrained/README.md`](pretrained/README.md).

## Verification checks

```bash
python -c "import torch, torchvision, mmcv, cv2; print(torch.__version__, torchvision.__version__, mmcv.__version__, cv2.__version__)"
python -m pip check
```

Copyright (c) 2026 Wuhan University, Binglin Hao. Apache-2.0 for this
environment documentation; upstream components retain their own licenses.
