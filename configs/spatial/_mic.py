"""MIC masking on top of the identical Spatial-HRDA segmentation network."""

_base_ = ['_hrda.py']

uda = dict(
    mask_mode='separatetrgaug',
    mask_alpha='same',
    mask_pseudo_threshold='same',
    mask_lambda=1,
    mask_generator=dict(type='block', mask_ratio=0.7,
                        mask_block_size=64))
