#!/usr/bin/env python
"""兼容垫片：算法本体在 `singeval/eval_hfdiag.py`，这里只做转发。

合并前 `hfdiag-validation/hfdiag.py` 自带一份 371 行的算法副本，靠提取脚本
手工保持同步（三副本漂移风险）。合并后不再有副本——所有验证脚本 import 的
`hfdiag` 都指向同一个实现。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from singeval.eval_hfdiag import (  # noqa: E402,F401
    FIELDS,
    LAG_DEADZONE_MS,
    MAX_FRAME_DB,
    NON_NUMERIC_FIELDS,
    PSR_MIN,
    estimate_lag,
    frame_mask,
    hfdiag_one,
    params_str,
    shift_align,
    stft_mag,
)
