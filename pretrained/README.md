# Pretrained Weights

This repository does not bundle model checkpoints. Download the pretrained
weights from Google Drive and place them in this directory with the following
filenames:

- [`mit_b5.pth`](https://drive.google.com/file/d/11gfmr9L5benizv9e3d9DH6B5RASpscuN/view?usp=drive_link): ImageNet-pretrained SegFormer MiT-B5 backbone.
- [`gta_concentration_aux_512.pth`](https://drive.google.com/file/d/1mrPrQ3JE_b0RhS84mVB_sO6hgLwabz01/view?usp=drive_link): Frozen 1-channel concentration auxiliary network trained on GTA.
- [`gta_direction_aux_512.pth`](https://drive.google.com/file/d/1NWMv7cl9PcFrfHJUtseSpM7zVn97v0jz/view?usp=drive_link): Frozen 3-channel direction auxiliary network trained on GTA.

```text
pretrained/
├── mit_b5.pth
├── gta_concentration_aux_512.pth
└── gta_direction_aux_512.pth
```

## Notes

- **Baseline UDA training** (`configs/baseline/`) requires `mit_b5.pth`.
- **Spatial UDA training** (`configs/spatial/`) requires `mit_b5.pth` plus the
  two GTA geometry auxiliary models (`gta_concentration_aux_512.pth` and
  `gta_direction_aux_512.pth`).
- **Evaluation (`test.sh` / `tools/test.py`)** requires only the trained
  segmentation checkpoint.
