# Copyright (c) 2026 Wuhan University, Binglin Hao. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Train the GTA concentration auxiliary on GT-derived geometry."""

_base_ = ['./_base.py']

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    train=dict(
        type='RareClassDataset',
        min_pixels=3000, class_temp=0.01, min_crop_ratio=0.5,
        dataset=dict(
            type='GTADataset', data_root='data/gta',
            img_dir='images', ann_dir='labels', depth_dir='depth_any',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='LoadAnnotations'),
                dict(type='LoadDepth'),
                dict(type='Resize', img_scale=(1024, 512)),
                dict(type='RandomCrop', crop_size=(512, 512),
                     cat_max_ratio=0.75),
                dict(type='RandomFlip', prob=0.5),
                dict(type='Pad', size=(512, 512), pad_val=0,
                     seg_pad_val=255),
                dict(type='GeometryAuxiliaryInput',
                     channels='concentration', crop_size=(512, 512),
                     library_path='spatial_extractor/libgeometry_descriptor_area50_512.so',
                     min_component_area=50),
                dict(type='DefaultFormatBundle'),
                dict(type='Collect', keys=['img', 'gt_semantic_seg']),
            ])))
