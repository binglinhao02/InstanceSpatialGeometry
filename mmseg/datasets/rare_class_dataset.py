# Copyright (c) 2026 Wuhan University, Binglin Hao. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rare-class sampling for source-only auxiliary segmentation training."""

import json
from pathlib import Path

import numpy as np
import torch

from .builder import DATASETS, build_dataset
from .uda_dataset import get_rcs_class_probs


@DATASETS.register_module()
class RareClassDataset:
    """Apply DAFormer's RCS selection and crop retries to one source dataset.

    The wrapped dataset still performs the geometric augmentation and builds
    the auxiliary descriptor. Only the choice of source image changes here.
    """

    def __init__(self, dataset, min_pixels=3000, class_temp=0.01,
                 min_crop_ratio=0.5, max_crop_tries=10):
        if min_pixels <= 0 or class_temp <= 0 or min_crop_ratio < 0:
            raise ValueError('RCS thresholds and temperature must be positive')
        if max_crop_tries < 1:
            raise ValueError('max_crop_tries must be at least one')

        self.dataset = build_dataset(dataset)
        self.CLASSES = self.dataset.CLASSES
        self.PALETTE = self.dataset.PALETTE
        self.ignore_index = self.dataset.ignore_index
        self.min_crop_pixels = min_pixels * min_crop_ratio
        self.max_crop_tries = max_crop_tries
        self.classes, self.class_probs = get_rcs_class_probs(
            self.dataset.data_root, class_temp)

        file_to_index = {
            Path(info['ann']['seg_map']).name: index
            for index, info in enumerate(self.dataset.img_infos)
        }
        stats_path = Path(self.dataset.data_root) / 'samples_with_class.json'
        with stats_path.open(encoding='utf-8') as stream:
            samples_with_class = json.load(stream)

        self.indices_by_class = {}
        for class_id in self.classes:
            candidates = [
                file_to_index[Path(filename).name]
                for filename, pixels in samples_with_class[str(class_id)]
                if pixels > min_pixels and Path(filename).name in file_to_index
            ]
            if not candidates:
                raise ValueError(
                    f'RCS class {class_id} has no eligible source images '
                    f'in {stats_path}')
            self.indices_by_class[class_id] = candidates

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # The index is deliberately ignored: RCS draws a class and image.
        del index
        class_id = int(np.random.choice(self.classes, p=self.class_probs))
        source_index = int(np.random.choice(self.indices_by_class[class_id]))
        for _ in range(self.max_crop_tries):
            sample = self.dataset[source_index]
            class_pixels = torch.count_nonzero(
                sample['gt_semantic_seg'].data == class_id)
            if self.min_crop_pixels == 0 or class_pixels >= self.min_crop_pixels:
                return sample
        return sample
