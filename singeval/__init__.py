"""singeval —— 四指标语音评测工具包（MCD / LSD / PESQ / HFDiag）。

以包形式安装，避免 common / eval_* 这类通用名污染 site-packages 顶层。
命令行入口：singeval
"""

__version__ = "1.1.0"

__all__ = ["run_eval", "common", "eval_mcd", "eval_lsd", "eval_pesq", "eval_hfdiag"]
