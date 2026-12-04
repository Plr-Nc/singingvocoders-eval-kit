#!/usr/bin/env python
"""兼容入口：`python selftest_hfdiag.py`（真实实现见 singeval/selftest_hfdiag.py）"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "singeval"))

runpy.run_path(str(HERE / "singeval" / "selftest_hfdiag.py"), run_name="__main__")
