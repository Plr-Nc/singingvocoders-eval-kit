#!/usr/bin/env python
"""兼容垫片：原 `hfdiag-validation/common.py` 的 API 由 `singeval/common.py` 提供。

验证脚本按扁平布局 `from common import ...` 导入，这里转发到包内实现，
避免再维护一份副本。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from singeval.common import (  # noqa: E402,F401
    AUDIO_EXTS,
    Progress,
    die,
    info,
    load_audio,
    ok,
    pair_files,
    resample,
    to_int16,
    warn,
    write_csv,
    write_summary,
)
