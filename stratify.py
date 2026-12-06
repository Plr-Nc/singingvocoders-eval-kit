#!/usr/bin/env python
"""兼容入口：`python stratify.py ...`（真实实现见 singeval/stratify.py）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from singeval.stratify import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
