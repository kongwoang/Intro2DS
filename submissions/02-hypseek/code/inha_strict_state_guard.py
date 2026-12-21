#!/usr/bin/env python3
"""G8 reusable strict state_dict adapter; never runs HypSeek or checkpoint loading.

Pure Python. Does not import torch, touch CUDA/network or deserialize checkpoints.
Designed for FUTURE inclusion in a separately reviewed and authorized runner.
Passing unit tests does not prove runtime compatibility or grant G9 approval.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class StateCompatibilityError(RuntimeError):
    """No attempt to mutate the model was made when raised by pre-load checks."""


def _signature(value: Any) -> dict[str, Any]:
    """Conservatively require tensor-like state values with shape and dtype.

    A non-tensor extra-state entry must be reviewed explicitly, not silently
    coerced or skipped to make key totals match.
    """
    if not hasattr(value, 'shape') or not hasattr(value, 'dtype'):
        raise TypeError('State value lacks tensor shape/dtype; human review required')
    shape = tuple(value.shape)
    if not all(isinstance(d, int) and d >= 0 for d in shape):
        raise TypeError('State tensor shape contains non-integer/negative dimensions')
    dtype = str(value.dtype)
    if not dtype:
        raise TypeError('State tensor dtype is missing')
    return {'shape': list(shape), 'dtype': dtype}


def compare_state_dicts(model_state: Mapping, checkpoint_state: Mapping,
                        *, expected_key_count: int = 619,
                        max_details: int = 20) -> dict[str, Any]:
    """Compare exact names, shape, dtype before any attempted weight assignment."""
    if not isinstance(model_state, Mapping) or not isinstance(checkpoint_state, Mapping):
        raise TypeError('Both arguments must be mappings')
    if expected_key_count <= 0:
        raise ValueError('expected_key_count must be >0')
    if max_details <= 0:
        raise ValueError('max_details must be >0')
    expected = set(model_state.keys())
    found = set(checkpoint_state.keys())
    if not all(isinstance(k, str) for k in expected | found):
        raise TypeError('Non-string state_dict key; manual review required')
    missing = sorted(expected - found)
    unexpected = sorted(found - expected)
    shape_errors: list[dict[str, Any]] = []
    dtype_errors: list[dict[str, Any]] = []
    invalid: list[dict[str, str]] = []
    for k in sorted(expected & found):
        try:
            a = _signature(model_state[k])
            b = _signature(checkpoint_state[k])
        except (TypeError, ValueError) as exc:
            invalid.append({'key': k, 'error': str(exc)})
            continue
        if a['shape'] != b['shape']:
            shape_errors.append({'key': k, 'model': a['shape'], 'checkpoint': b['shape']})
        if a['dtype'] != b['dtype']:
            dtype_errors.append({'key': k, 'model': a['dtype'], 'checkpoint': b['dtype']})
    counts = {'model_keys':len(expected), 'checkpoint_keys':len(found), 'shared_keys':len(expected & found),
              'missing':len(missing), 'unexpected':len(unexpected),
              'shape_mismatches':len(shape_errors), 'dtype_mismatches':len(dtype_errors),
              'invalid_values':len(invalid)}
    ok = (len(expected)==len(found)==expected_key_count and
          all(counts[k] == 0 for k in ('missing','unexpected','shape_mismatches',
                                       'dtype_mismatches','invalid_values')))
    return {'status':'PASS_STRICT_COMPATIBILITY_ONLY' if ok else 'BLOCKED_STATE_MISMATCH',
            'expected_key_count':expected_key_count,
            'counts':counts,
            'details_truncated': any(len(v)>max_details for v in (missing, unexpected, shape_errors,dtype_errors,invalid)),
            'missing_keys':missing[:max_details], 'unexpected_keys':unexpected[:max_details],
            'shape_mismatches':shape_errors[:max_details],
            'dtype_mismatches':dtype_errors[:max_details], 'invalid_values':invalid[:max_details],
            'not_a_gpu_or_inference_pass':True}


def strict_apply_to_constructed_model(model: Any, checkpoint_state: Mapping,
                                      *, expected_key_count: int = 619) -> dict[str, Any]:
    """For approved future runner ONLY: precheck then strict=True load.

    This helper does not construct a model or deserialize anything. The caller
    must establish checkpoint trust, correct model constructor, GPU authorization
    and warm-start suppression BEFORE using it. It must run BEFORE model.half()/cuda().
    """
    if not callable(getattr(model,'state_dict',None)) or not callable(getattr(model,'load_state_dict',None)):
        raise TypeError('model lacks state_dict/load_state_dict')
    report = compare_state_dicts(model.state_dict(), checkpoint_state,
                                 expected_key_count=expected_key_count)
    if report['status'] != 'PASS_STRICT_COMPATIBILITY_ONLY':
        raise StateCompatibilityError('Strict pre-load checks FAILED: ' + repr(report))
    # Pytorch strict load can still fail for non-structural reasons; propagate error.
    loaded = model.load_state_dict(checkpoint_state, strict=True)
    # Do not trust even an unusual overridden load_state_dict reporting incompatible keys.
    if loaded is None:
        raise StateCompatibilityError('load_state_dict returned None; outcome cannot be audited')
    missing = getattr(loaded,'missing_keys', None)
    unexpected = getattr(loaded,'unexpected_keys', None)
    if missing is None or unexpected is None or missing or unexpected:
        raise StateCompatibilityError('load_state_dict returned missing/unexpected or unverifiable result')
    return report
