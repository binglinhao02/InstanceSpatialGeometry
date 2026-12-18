# Copyright (c) 2026 Wuhan University, Binglin Hao. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Train the GTA three-channel direction auxiliary."""

_base_ = ['./gta_concentration.py']

model = dict(backbone=dict(in_chans=3))

# The source processing is identical; only the descriptor channels differ.
data = dict(train=dict(dataset=dict(pipeline=[
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='LoadDepth'),
    dict(type='Resize', img_scale=(1024, 512)),
    dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
    dict(type='GeometryAuxiliaryInput', channels='direction',
         crop_size=(512, 512),
         library_path='spatial_extractor/libgeometry_descriptor_area50_512.so',
         min_component_area=50),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg']),
])))
