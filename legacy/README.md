# `legacy/` —— 归档实验脚本与历史独立包装

本目录存放**已移出主力包 `singeval/` 与 `validation/` 但保留可运行性**的历史脚本，避免干扰日常评测入口。

| 文件 / 目录 | 归档原因 | 现行替代方案 |
|---|---|---|
| `eval_alias.py` | 真实人声上的峰间填隙代理，无法剥离气声/齿音 | `singeval/eval_ahr_probe.py`（黑盒真·AHR 探针） |
| `eval_smooth.py` | 探索性过平滑指标，未纳入 `run_eval.py` | `eval_hfdiag.py` + `eval_mrstft.py` |
| `eval_timbre.py` | 无模型 LTAS 音色代理，不能替代 SPK-SIM | `eval_lsd.py` + `eval_hfcurve.py` |
| `hfdiag_standalone/` | 原 `hfdiag-validation` 独立包装（`analyze.py`、`report.py`、兼容垫片及旧指南） | `run_eval.py --only hfdiag`（核心实现在 `singeval/eval_hfdiag.py`） |

所有脚本已同步更新 `sys.path`，仍可在仓库根目录直接执行（如 `python legacy/eval_alias.py --help`、`python legacy/hfdiag_standalone/analyze.py --help`）。
