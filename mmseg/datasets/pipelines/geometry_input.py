# Copyright (c) 2026 Wuhan University, Binglin Hao. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Create auxiliary-network inputs from aligned source labels and depth."""

import numpy as np
import torch

from spatial_extractor.geometry_descriptor import GeometryDescriptorExtractor
from ..builder import PIPELINES


@PIPELINES.register_module()
class GeometryAuxiliaryInput:
    """Replace the RGB image with one or three channels of geometry.

    This transform belongs after geometric augmentation and padding. Each
    worker owns its extractor and its native buffers; no CUDA work is needed.
    """

    def __init__(self, channels, crop_size, library_path,
                 min_component_area=50):
        if channels not in ('concentration', 'direction'):
            raise ValueError('channels must be concentration or direction')
        self.channels = channels
        self.extractor = GeometryDescriptorExtractor(crop_size, library_path)
        if (min_component_area is not None and
                self.extractor.min_component_area != int(min_component_area)):
            raise ValueError(
                'Native geometry area threshold does not match config: '
                f'{self.extractor.min_component_area} != '
                f'{min_component_area}')

    def __call__(self, results):
        if 'gt_semantic_seg' not in results or 'depth' not in results:
            raise KeyError('Geometry auxiliary training requires labels and depth')
        labels = torch.from_numpy(np.ascontiguousarray(results['gt_semantic_seg']))
        depth = torch.from_numpy(np.ascontiguousarray(results['depth']))
        geometry = self.extractor.compute_geometry_map(labels, depth).numpy()
        geometry = geometry[:1] if self.channels == 'concentration' else geometry[1:4]
        results['img'] = np.ascontiguousarray(geometry.transpose(1, 2, 0))
        results['img_shape'] = results['img'].shape
        results['pad_shape'] = results['img'].shape
        channel_count = results['img'].shape[2]
        results['img_norm_cfg'] = dict(
            mean=np.zeros(channel_count, dtype=np.float32),
            std=np.ones(channel_count, dtype=np.float32), to_rgb=False)
        del results['depth']
        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}(channels={self.channels!r}, '
                f'crop_size={(self.extractor.height, self.extractor.width)!r})')
