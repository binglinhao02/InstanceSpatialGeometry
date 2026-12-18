# Copyright (c) 2026 Wuhan University, Binglin Hao. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared source-supervised geometry auxiliary training (20k iterations)."""

_base_ = [
    '../_base_/default_runtime.py',
    '../_base_/schedules/adamw.py',
    '../_base_/schedules/poly10warm.py',
]

# The RGB MiT-B5 stem is averaged over its input channels for concentration.
# The three-channel direction encoder receives its RGB stem unchanged.
auxiliary_training = dict(pretrained_backbone='pretrained/mit_b5.pth')

model = dict(
    type='AuxiliaryEncoderDecoder',
    pretrained=None,
    backbone=dict(type='mit_b5', style='pytorch', in_chans=1),
    decode_head=dict(
        type='DAFormerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=256,
        dropout_ratio=0.1,
        num_classes=19,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        decoder_params=dict(
            embed_dims=256,
            embed_cfg=dict(type='mlp', act_cfg=None, norm_cfg=None),
            embed_neck_cfg=dict(type='mlp', act_cfg=None, norm_cfg=None),
            fusion_cfg=dict(
                type='aspp', sep=True, dilations=(1, 6, 12, 18),
                pool=False, act_cfg=dict(type='ReLU'),
                norm_cfg=dict(type='BN', requires_grad=True))),
        loss_decode=[dict(type='CrossEntropyLoss', use_sigmoid=False,
                          loss_weight=1.0)]),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
)

optimizer = dict(paramwise_cfg=dict(custom_keys=dict(
    head=dict(lr_mult=10.0),
    pos_block=dict(decay_mult=0.0),
    norm=dict(decay_mult=0.0))))
# Run 20,000 zero-based updates (runner.iter 0..19999) on labeled source data
# only, saving the final 1-based checkpoint file iter_20000.pth.
runner = dict(type='IterBasedRunner', max_iters=20000)
checkpoint_config = dict(by_epoch=False, interval=20000, max_keep_ckpts=1)
