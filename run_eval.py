#!/usr/bin/env python
"""兼容入口：`python run_eval.py ...`

真实实现在 singeval/run_eval.py。保留这个薄壳是为了让"解压即用"的用法不变，
同时 pip 安装时不会在 site-packages 顶层落下 common 这类通用名模块。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from singeval.run_eval import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
