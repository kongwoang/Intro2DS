#!/usr/bin/env python3
"""A2.35 strictly load a trusted pinned HypSeek checkpoint; no scoring/inference.

Explicit --load-only required. No frozen source modification. Designed to be run
with CUDA_VISIBLE_DEVICES=0, HF_HUB_OFFLINE=1 and pinned GPU venv.
Not a memory upper bound for actual inference; this records model-loading VRAM only.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
import time
from pathlib import Path

from a235_smoke_preflight import CKPT, RUNTIME, inspect
from a235_strict_smoke_candidate import build_cli, validate_args

REPORT_DIR = Path('/kaggle/working/a235_load_only_reports')


def _available_ram_gib() -> float:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 1024**2
    raise RuntimeError('MemAvailable missing')


def load_only() -> dict:
    if sys.version_info[:3] != (3, 11, 8):
        raise RuntimeError('Pinned Python 3.11.8 required')
    required_env = {'CUDA_VISIBLE_DEVICES': '0', 'HF_HUB_OFFLINE': '1',
                    'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    for key, expected in required_env.items():
        if os.environ.get(key) != expected:
            raise RuntimeError(f'Required {key}={expected}')
    if Path.cwd() != RUNTIME:
        raise RuntimeError('Working directory must be a234_runtime (FASTA relative path)')
    if _available_ram_gib() < 18:
        raise RuntimeError('Less than 18 GiB available CPU RAM; refusing checkpoint load')
    if shutil.disk_usage('/kaggle/working').free < 2 * 1024**3:
        raise RuntimeError('Less than 2 GiB disk free')
    path_report = inspect(checkpoint_hash=True)  # 1.55 GB streaming SHA256

    import torch
    if torch.__version__ != '2.7.0+cu118' or torch.version.cuda != '11.8':
        raise RuntimeError('Unexpected PyTorch/CUDA runtime version')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected exactly one visible CUDA device')
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    props = torch.cuda.get_device_properties(0)
    free_before, total_before = torch.cuda.mem_get_info(0)
    if props.total_memory < 14 * 1024**3 or free_before < 12 * 1024**3:
        raise RuntimeError('Insufficient T4 starting VRAM (need 12 GiB free)')
    # A guard for the PyTorch caching allocator, not a full GPU/OOM guarantee.
    torch.cuda.set_per_process_memory_fraction(0.80, 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.manual_seed(1)

    # Do not import unimol before parse: --user-dir must register it exactly once.
    from unicore import checkpoint_utils, options, tasks
    from a235_strict_state_guard import strict_apply_to_constructed_model

    parser = options.get_validation_parser()
    parser.add_argument('--test-task', default='DUDE', type=str,
                        choices=['DUDE', 'PCBA', 'CASF', 'PDB', 'FEP', 'BDB', 'DEKOIS', 'ALL', 'DEMO'])
    options.add_model_args(parser)
    # This output directory is only a CLI placeholder; no files are written there.
    unused_output = Path('/kaggle/working/a235_unused_output_for_cli')
    args = options.parse_args_and_arch(parser, input_args=build_cli(unused_output))
    args_report = validate_args(args)

    started = time.monotonic()
    # Trusted, previously SHA-verified author-shared pickle; weights_only=False in Uni-Core.
    checkpoint = checkpoint_utils.load_checkpoint_to_cpu(str(CKPT))
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model'), dict):
        raise RuntimeError('Unrecognized checkpoint model state')
    task = tasks.setup_task(args)
    model = task.build_model(args)  # Frozen constructor allocates one CUDA parameter.
    constructed_mib = round(torch.cuda.memory_allocated(0) / (1024**2), 2)
    strict_report = strict_apply_to_constructed_model(
        model, checkpoint['model'], expected_key_count=619)
    if strict_report['status'] != 'PASS_STRICT_COMPATIBILITY_ONLY':
        raise RuntimeError('Strict state loading not verified')
    # Match frozen evaluator's FP16->CUDA sequence; do not run a forward pass.
    model.half()
    model.cuda()
    model.eval()
    torch.cuda.synchronize(0)
    free_after, _ = torch.cuda.mem_get_info(0)

    return {
        'status': 'STRICT_MODEL_LOAD_ONLY_PASS',
        'note': 'No task.test_dude, no forward, no scores; not reproduction and not peak inference VRAM',
        'checkpoint_sha256_verified': path_report['checkpoint_sha256_checked'],
        'cli_effective': args_report,
        'strict_compatibility': strict_report,
        'gpu_name': props.name,
        'gpu_total_mib': round(total_before / (1024**2), 1),
        'gpu_free_before_mib': round(free_before / (1024**2), 1),
        'gpu_free_after_mib': round(free_after / (1024**2), 1),
        'cuda_allocated_after_construction_mib': constructed_mib,
        'cuda_allocated_after_model_to_gpu_mib': round(torch.cuda.memory_allocated(0) / (1024**2), 1),
        'peak_cuda_allocated_mib': round(torch.cuda.max_memory_allocated(0) / (1024**2), 1),
        'peak_cuda_reserved_mib': round(torch.cuda.max_memory_reserved(0) / (1024**2), 1),
        'load_only_elapsed_s': round(time.monotonic() - started, 2),
        'model_constructed': True,
        'strict_loading_executed': True,
        'inference_executed': False,
        'target_scored': False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--load-only', action='store_true', help='Explicitly authorize one GPU model construction/strict load; never scores targets')
    args = parser.parse_args()
    if not args.load_only:
        print(json.dumps({'status': 'REVIEW_ONLY', 'gpu_model_constructed': False,
                          'inference_executed': False,
                          'message': 'Pass --load-only to measure model-loading VRAM; do not use --execute from the smoke runner'}, indent=2))
        return 0
    report = load_only()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dst = REPORT_DIR / f'a235_strict_load_only_{ts}.json'
    with dst.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps(report, indent=2))
    print('REPORT_PATH:', str(dst))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
