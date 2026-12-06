# 验证子目录（`validation/`）

本目录只保留直接测试主包 `singeval/eval_hfdiag.py` 的三个验证脚本（不再保留重复的垫片或独立包装；原 `analyze.py`、`report.py`、垫片及旧指南已归档至 `../legacy/hfdiag_standalone/`）：

| 文件 | 作用 |
|---|---|
| `validate.py` | 仪器刻度验证：注入已知值读回（±0.10 dB）、正交性、时移特异性、增益线性 |
| `validate_edge.py` | 边界输入 / 参数边界 / 聚合一致性（`summarize_rows`） / 确定性 / 增益线性 |
| `validate_real.py` | 真实音频 STFT/ISTFT 注入效度检验（需 `HFDIAG_REF_DIR` 或 `examples/ref`，无素材时自动跳过） |

```bash
python validation/validate.py
python validation/validate_edge.py
python validation/validate_real.py          # 无真实音频时跳过
```

`validate.py` 与 `validate_edge.py` 内部自带合成信号，零音频素材也能在 CI 中直接运行。
