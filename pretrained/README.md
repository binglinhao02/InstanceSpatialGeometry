# Pretrained Weights

This code-only repository does not bundle model checkpoints. Download the
pretrained weights from Google Drive (`<GOOGLE_DRIVE_PRETRAINED_LINK>`) and
place them in this directory with the following exact filenames:

```text
pretrained/
├── mit_b5.pth                     # ImageNet-pretrained SegFormer MiT-B5 backbone
├── gta_concentration_aux_512.pth  # Frozen 1-channel concentration auxiliary (GTA)
└── gta_direction_aux_512.pth      # Frozen 3-channel direction auxiliary (GTA)
```

## Notes

- **Baseline UDA training** (`configs/baseline/`) requires only `mit_b5.pth`.
- **Spatial UDA training** (`configs/spatial/`) requires `mit_b5.pth` plus the
  two frozen geometry auxiliary checkpoints. This release currently provides
  only the **two GTA-trained auxiliary models** (`gta_concentration_aux_512.pth`
  and `gta_direction_aux_512.pth`); SYNTHIA Spatial configs inherit them as
  defaults unless overridden via `uda.concentration_auxiliary_checkpoint` and
  `uda.direction_auxiliary_checkpoint`.
- **Evaluation (`test.sh` / `tools/test.py`)** requires only the trained
  segmentation checkpoint; auxiliary models are training-only and are never
  invoked at inference time.
- To train the two GTA geometry auxiliary models from scratch, see
  `configs/auxiliary/` (`gta_concentration.py` and `gta_direction.py`) and the
  root [`README.md`](../README.md).
