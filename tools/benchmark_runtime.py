# Copyright (c) 2026 Wuhan University, Binglin Hao. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure one-GPU model-only training and inference costs.

The input batch is loaded once, then reused. Timing therefore includes model
forward/backward, optimizer, UDA mixing, and geometry extraction, but excludes
dataset decoding and dataloader startup. Run each configuration in a fresh
process so CUDA peak-memory statistics are independent.
"""

import argparse
import json
import logging
import os
import statistics
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

warnings.simplefilter('ignore')
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import build_optimizer

from mmseg.datasets import build_dataloader, build_dataset
from mmseg.models import build_segmentor
from mmseg.models.builder import build_train_model
from tools.train import load_frozen_auxiliary, load_trusted_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--mode', choices=('train', 'infer'), required=True)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--start-iter', type=int, default=36000,
                        help='Zero-based DACS iteration for training timing')
    parser.add_argument('--checkpoint', default=None,
                        help='Optional inference checkpoint')
    parser.add_argument('--output', default=None,
                        help='Optional JSON result path')
    args = parser.parse_args()
    if args.warmup < 0 or args.steps < 1:
        parser.error('warmup must be nonnegative and steps must be positive')
    return args


def make_batch(cfg, training):
    dataset_cfg = cfg.data.train if training else cfg.data.test
    dataset = build_dataset(dataset_cfg)
    batch_size = cfg.data.samples_per_gpu if training else 1
    loader = build_dataloader(
        dataset, samples_per_gpu=batch_size, workers_per_gpu=0,
        num_gpus=1, dist=False, shuffle=False,
        persistent_workers=False)
    return next(iter(loader)), batch_size


def build_model(cfg, args):
    if args.mode == 'train':
        cfg.model.train_cfg.work_dir = os.path.abspath('work_dirs/runtime_benchmark')
        cfg.model.train_cfg.log_config = cfg.log_config
        model = build_train_model(cfg)
        model.init_weights()
        if cfg.uda.get('use_dual_auxiliary_weight', False):
            model.concentration_auxiliary = load_frozen_auxiliary(
                cfg.concentration_auxiliary,
                model.concentration_auxiliary_checkpoint)
            model.direction_auxiliary = load_frozen_auxiliary(
                cfg.direction_auxiliary,
                model.direction_auxiliary_checkpoint)
        model.local_iter = args.start_iter
        model.train()
    else:
        cfg.model.train_cfg = None
        model = build_segmentor(cfg.model)
        if args.checkpoint:
            checkpoint = load_trusted_checkpoint(args.checkpoint)
            state = checkpoint.get('state_dict', checkpoint)
            normalized = {key[7:] if key.startswith('module.') else key: value
                          for key, value in state.items()}
            student = {key[6:] if key.startswith('model.') else key: value
                       for key, value in normalized.items()
                       if key.startswith('model.')}
            if not student:
                student = normalized
            model.load_state_dict(student, strict=True)
            del checkpoint, state, normalized, student
        else:
            model.init_weights()
        model.eval()
    return MMDataParallel(model.cuda(), device_ids=[0])


def main():
    args = parse_args()
    logging.disable(logging.INFO)
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    cfg = Config.fromfile(args.config)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.backends.cudnn.benchmark = bool(cfg.get('cudnn_benchmark', False))
    training = args.mode == 'train'
    batch, batch_size = make_batch(cfg, training)
    model = build_model(cfg, args)
    optimizer = build_optimizer(model, cfg.optimizer) if training else None

    def iteration():
        if training:
            model.train_step(batch, optimizer)
        else:
            with torch.no_grad():
                model(return_loss=False, rescale=True, **batch)

    for step in range(args.warmup):
        iteration()
        torch.cuda.synchronize()
    print(f'warmup complete: {args.warmup} iterations', flush=True)

    torch.cuda.reset_peak_memory_stats()
    durations = []
    for step in range(args.steps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        iteration()
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
        if (step + 1) % 10 == 0 or step + 1 == args.steps:
            print(f'measured {step + 1}/{args.steps}', flush=True)

    result = dict(
        config=os.path.abspath(args.config), mode=args.mode,
        gpu=torch.cuda.get_device_name(0), batch_size=batch_size,
        warmup=args.warmup, steps=args.steps,
        start_iter=args.start_iter if training else None,
        checkpoint=args.checkpoint,
        mean_step_seconds=statistics.mean(durations),
        median_step_seconds=statistics.median(durations),
        throughput_per_second=(
            (1 if training else batch_size) / statistics.mean(durations)),
        throughput_unit='batch/s' if training else 'img/s',
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
        timings_seconds=durations)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as output:
            json.dump(result, output, indent=2)
    print(json.dumps({key: value for key, value in result.items()
                      if key != 'timings_seconds'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
