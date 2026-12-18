## Unsupervised Domain Adaptation for Semantic Segmentation Based on Instance Spatial Geometry

**by Binglin Hao and Huajun Liu** *(School of Computer Science, Wuhan University)*

**[[NeurIPS 2026 Paper]](https://openreview.net/pdf?id=N19qO7k1Lr)**

## Overview

Unsupervised domain adaptation (UDA) for semantic segmentation transfers knowledge from labeled synthetic scenes (e.g., GTA, Synthia) to unlabeled real-world scenes (e.g., Cityscapes). Existing depth-aware methods rely mainly on pixel-wise depth cues and overlook stable inter-instance spatial relations, while standard self-training weights pseudo-labels solely by prediction confidence.

Our main contributions are summarized as follows:

1. **Instance Spatial Geometry Representation**: We quantify the spatial geometric distribution of semantic instances—capturing dominant direction and directional concentration—rather than relying directly on pixel-wise depth, yielding a clearer and more robust representation for cross-domain transfer.
2. **Segmentation-Geometry Association Loss**: Within a multi-task framework, we explicitly model the relationship between semantic segmentation and the auxiliary spatial-geometry task, leveraging pseudo-geometric cues on the target domain to regularize and enhance training.
3. **Geometry-Guided Pseudo-Label Reweighting**: We propose a pixel-wise pseudo-label reweighting strategy for self-training that uses semantic agreement between direction- and concentration-based auxiliary networks as a geometric criterion to refine pseudo-label weights, without adding inference overhead.

Integrated with DAFormer, HRDA, and MIC, our method achieves **+1.8, +1.4, and +1.3 mIoU** on GTA→Cityscapes (reaching **77.2 mIoU**) and **+1.6, +1.9, and +1.1 mIoU** on Synthia→Cityscapes (reaching **68.4 mIoU**).

![Demo](resources/demo.gif)
![Color Palette](resources/color_palette.png)

If you find this project useful in your research, please consider citing:

```bibtex
@inproceedings{hao2026instancespatialgeometry,
  title={Unsupervised Domain Adaptation for Semantic Segmentation Based on Instance Spatial Geometry},
  author={Hao, Binglin and Liu, Huajun},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

## Comparison with State-of-the-Art UDA

Results are reported in mIoU (%) on the Cityscapes validation set (19 classes for GTA→Cityscapes; 16 common classes for Synthia→Cityscapes).

| Method | Venue | Depth | GTA→CS (Val.) | Synthia→CS (Val., 16 cls) |
| :--- | :---: | :---: | :---: | :---: |
| CorDA | ICCV 2021 | ✓ | 56.6 | 55.0 |
| CoPT | ECCV 2024 | - | 76.1 | 67.4 |
| DAFormer | CVPR 2022 | - | 68.3 | 60.9 |
| **DAFormer w/ Spatial** | Ours | ✓ | **70.1** (+1.8) | **62.5** (+1.6) |
| HRDA | ECCV 2022 | - | 73.8 | 65.8 |
| **HRDA w/ Spatial** | Ours | ✓ | **75.2** (+1.4) | **67.7** (+1.9) |
| MIC | CVPR 2023 | - | 75.9 | 67.3 |
| **MIC w/ Spatial** | Ours | ✓ | **77.2** (+1.3) | **68.4** (+1.1) |

## Environment Setup

This project uses Python 3.10.20, PyTorch 2.11.0+cu128, and MMCV 1.3.16 (documented in [`ENVIRONMENT.md`](ENVIRONMENT.md)). The original DAFormer/HRDA/MIC environment also works; newer versions are used here simply to support newer GPUs. On Linux with CUDA 12.8 (`g++` and `make` required), create and install the environment from the repository root:

```shell
conda env create -f environment.yml
conda activate spatial
python -m pip install pip==24.3.1 setuptools==69.5.1 wheel==0.47.0
python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

Choose the matching official PyTorch wheel for a different CUDA/CPU platform. This codebase requires MMCV 1.x (`mmcv==1.3.16`).

### Compile the Native C++ Geometry Extractor

Compile the descriptor libraries locally on the machine where training runs (to avoid `GLIBCXX` ABI mismatches across hosts):

```shell
make -C spatial_extractor
```

This builds `libgeometry_descriptor_area50_512.so` (for 512×512 DAFormer and auxiliary crops) and `libgeometry_descriptor_area50_1024.so` (for 1024×1024 HRDA/MIC crops).

## Dataset Setup

Configs read datasets relative to `data/` from the repository root (for example, `ln -s /path/to/datasets data`).

- **Cityscapes:** Download `leftImg8bit_trainvaltest.zip` and `gt_trainvaltest.zip` from [here](https://www.cityscapes-dataset.com/downloads/) and extract them to `data/cityscapes`.
- **GTA:** Download all image and label packages from [here](https://download.visinf.tu-darmstadt.de/data/from_games/) and extract them to `data/gta`.
- **Synthia:** Download `SYNTHIA-RAND-CITYSCAPES` from [here](http://synthia-dataset.net/downloads/) and extract it to `data/synthia`.
- **Depth Maps (Depth Anything V2):** Download our pre-generated depth archive `depth_any.zip` from [Google Drive](https://drive.google.com/file/d/1NOOp1ag3u0GPk5-1t9yO2KMLfVcNuXMz/view?usp=drive_link) and extract it directly into `data/`:

```shell
unzip depth_any.zip -d data/
```

The final folder structure should look like this:

```none
InstanceSpatialGeometry
├── ...
├── data
│   ├── cityscapes
│   │   ├── leftImg8bit/{train,val}       # <city>/<name>_leftImg8bit.png
│   │   ├── gtFine/{train,val}            # <city>/<name>_gtFine_labelTrainIds.png
│   │   └── depth_any/{train,val}         # <city>/<name>_depth.png
│   ├── gta
│   │   ├── images                        # 00001.png, ...
│   │   ├── labels                        # 00001_labelTrainIds.png, ...
│   │   ├── depth_any                     # 00001_depth.png, ...
│   │   ├── sample_class_stats.json
│   │   └── samples_with_class.json
│   └── synthia
│       ├── RGB                           # 0000000.png, ...
│       ├── GT/LABELS                     # 0000000_labelTrainIds.png, ...
│       ├── depth_any                     # 0000000_depth.png, ...
│       ├── sample_class_stats.json
│       └── samples_with_class.json
├── pretrained
│   ├── mit_b5.pth
│   ├── gta_concentration_aux_512.pth
│   └── gta_direction_aux_512.pth
├── ...
```

**Data Preprocessing:** Convert label IDs to Cityscapes train IDs and generate rare-class sampling (RCS) statistics:

```shell
python tools/convert_datasets/gta.py data/gta --nproc 8
python tools/convert_datasets/cityscapes.py data/cityscapes --nproc 8
python tools/convert_datasets/synthia.py data/synthia --nproc 8
```

## Checkpoints

### Pretrained Backbone & GTA Auxiliary Weights

Download the pretrained backbone and the **two GTA-trained auxiliary segmentation models** from Google Drive and place them in `pretrained/` (see [`pretrained/README.md`](pretrained/README.md)):

- [`pretrained/mit_b5.pth`](https://drive.google.com/file/d/11gfmr9L5benizv9e3d9DH6B5RASpscuN/view?usp=drive_link): ImageNet-pretrained SegFormer MiT-B5 backbone.
- [`pretrained/gta_concentration_aux_512.pth`](https://drive.google.com/file/d/1mrPrQ3JE_b0RhS84mVB_sO6hgLwabz01/view?usp=drive_link): Frozen 1-channel concentration auxiliary network trained on GTA.
- [`pretrained/gta_direction_aux_512.pth`](https://drive.google.com/file/d/1NWMv7cl9PcFrfHJUtseSpM7zVn97v0jz/view?usp=drive_link): Frozen 3-channel direction auxiliary network trained on GTA.

### Trained Segmentation Checkpoints

Below we provide trained **MIC + Spatial** checkpoints on Google Drive (inference-only weights containing only the main segmentation network):

- [MIC + Spatial for GTA→Cityscapes (`gta2cs_mic_spatial.pth`)](https://drive.google.com/file/d/1j4f_yhgTFrGOeO1DJqNRkTQhEdgl6rN8/view?usp=drive_link)
- [MIC + Spatial for Synthia→Cityscapes (`synthia2cs_mic_spatial.pth`)](https://drive.google.com/file/d/19gu7vekWS9ACfHSBpEscmr9OyAKFzgFk/view?usp=drive_link)

## Testing & Predictions

Evaluate the provided **MIC + Spatial** checkpoints on the Cityscapes validation set using:

```shell
# GTA -> Cityscapes (19 classes)
GPU_ID=0 ./test.sh configs/spatial/gta2cs_mic.py \
  /path/to/gta2cs_mic_spatial.pth

# Synthia -> Cityscapes (16 classes; see conversion note below)
GPU_ID=0 ./test.sh configs/spatial/synthia2cs_mic.py \
  /path/to/synthia2cs_mic_spatial.pth
```

Pass an optional third argument to `./test.sh` (e.g., `work_dirs/gta2cs_mic_spatial/preds`) to save painted segmentation predictions. Evaluation builds only the segmentation network and skips training-only geometry output heads and auxiliary models. If CPU memory is constrained, you can enable disk-backed evaluation with:

```shell
python tools/test.py <CONFIG> <CHECKPOINT> --eval mIoU --eval-options efficient_test=True
```

When evaluating a model trained on **Synthia→Cityscapes**, the evaluation script computes the mIoU across all 19 Cityscapes classes. Because Synthia contains only 16 of these classes (the 3 missing classes have 0 IoU), convert to the 16-class mIoU using:

```text
mIoU16 = mIoU19 * 19 / 16
```

## Training

### Main UDA Configurations

| Framework | GTA→Cityscapes | Synthia→Cityscapes |
| :--- | :--- | :--- |
| DAFormer | `configs/{baseline,spatial}/gta2cs_daformer.py` | `configs/{baseline,spatial}/synthia2cs_daformer.py` |
| HRDA | `configs/{baseline,spatial}/gta2cs_hrda.py` | `configs/{baseline,spatial}/synthia2cs_hrda.py` |
| MIC | `configs/{baseline,spatial}/gta2cs_mic.py` | `configs/{baseline,spatial}/synthia2cs_mic.py` |

Launch a single-GPU training run from the repository root:

```shell
CUDA_VISIBLE_DEVICES=0 python tools/train.py \
  configs/spatial/gta2cs_daformer.py --gpus 1 \
  --work-dir work_dirs/gta2cs_daformer_spatial
```

### Runtime & Memory Benchmarking

```shell
CUDA_VISIBLE_DEVICES=0 python tools/benchmark_runtime.py \
  configs/spatial/gta2cs_daformer.py --mode train --start-iter 36000

CUDA_VISIBLE_DEVICES=0 python tools/benchmark_runtime.py \
  configs/spatial/gta2cs_daformer.py --mode infer
```

## Acknowledgements & Licenses

This codebase is built upon the following open-source projects. We thank their authors for making their code publicly available:

- [MIC](https://github.com/lhoyer/MIC)
- [HRDA](https://github.com/lhoyer/HRDA)
- [DAFormer](https://github.com/lhoyer/DAFormer)
- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation)
- [SegFormer](https://github.com/NVlabs/SegFormer)
- [DACS](https://github.com/vikolss/DACS)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)

Original Spatial contributions and release-specific changes are copyright (c) 2026 Wuhan University, Binglin Hao, and licensed under Apache-2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Inherited third-party components retain their respective license terms; see [`LICENSES.md`](LICENSES.md) and `resources/` for details.
