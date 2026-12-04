# 验证子目录

这里是从 `hfdiag-validation` 合并过来的 HFDiag 验证工具。

| 文件 | 作用 |
|---|---|
| `analyze.py` | HFDiag 专用入口：`--validate` 自检、`--plot` 出图、写 detail/summary |
| `report.py` | matplotlib 出图（可选依赖） |
| `validate.py` | 仪器刻度验证：注入已知值读回、时移特异性、增益线性 |
| `validate_edge.py` | 边界输入 / 参数边界 / 确定性 / 增益线性 |
| `validate_real.py` | 真实音频验证（需 `HFDIAG_REF_DIR`，无素材时跳过） |
| `TOOL-GUIDE.md` | 原仓库的工具使用指南 |

```bash
python validation/analyze.py --ref 参考目录 --deg 待测目录 -o out/
python validation/validate.py
python validation/validate_edge.py
python validation/validate_real.py          # 无真实音频时跳过
```

## 为什么这里有两个 `.py` 是垫片

`hfdiag.py` 和 `common.py` **不含实现**，只把 `singeval/eval_hfdiag.py` 与
`singeval/common.py` 的符号转发出来。

合并前 `hfdiag-validation` 自带一份 371 行的算法副本，加上小组项目里那份，
同一份 HFDiag 有三个副本、靠手工提取保持同步。合并后**只剩 `singeval/` 一份**，
验证脚本 import 的 `hfdiag` 全部指向它——改算法不会再漏同步。

垫片的作用是让原来那几个验证脚本的 `from hfdiag import ...` 写法继续可用，
不用改它们的源码。

## 素材

本仓库不附带音频。需要真实音频的验证（`validate_real.py`、`analyze.py` 的实跑）
要自备素材并设 `HFDIAG_REF_DIR`，或直接用 `--ref/--deg` 指到自己的目录。
`validate.py` 与 `validate_edge.py` 自己合成测试信号，零素材也能跑。
