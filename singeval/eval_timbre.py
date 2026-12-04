#!/usr/bin/env python
"""音色代理：长时平均谱（LTAS）距离与谱包络相关。

⚠ v1.1 未纳入 run_eval
----------------------
裁定为"不进论文正文"：它本来就不是 SPK-SIM（无模型代理量），而且在 4 条示例上
**没有信号**（LTAS 距离 0.94 dB、相关 0.9983）。要报歌手相似度必须用
在歌声上验证过的说话人嵌入模型，本脚本不能替代。保留仅供探索。

⚠ 这不是 SPK-SIM
-----------------
真正的歌手相似度要用**在歌声上验证过的说话人嵌入模型**（如 ResNet/ECAPA
类），需要 torch + 预训练权重，本工具包不引入。本脚本给的是**无模型的代理量**：
比较两条音频的长时平均谱形状。它能测"共振峰分布/整体音色倾斜"是否被改变，
但**不能**替代 SPK-SIM，也检测不出音色细节的改变。论文里若要报歌手相似度，
必须另外用嵌入模型。

为什么仍然有用
--------------
· 零依赖、纯 numpy/scipy，任何环境都能跑
· 能抓到"声码器把整体频谱倾斜改了"这类粗粒度问题
· `ltas_corr` 对电平不敏感（先扣了各带均值），适合跨批次比

三列怎么读
----------
· `ltas_dist_db`：扣掉电平后，各带 LTAS 差值的 RMS（dB）。越小越像。
· `ltas_corr`：全带 LTAS 的皮尔逊相关。接近 1 = 频谱倾斜一致。
· `env_corr_300_3400`：只看 300–3400 Hz（共振峰区）的相关。
  这个区间的差异更接近"音色/咬字"变化，频带外的高频差异更像"音质"变化。

用法
----
    python singeval/eval_timbre.py --ref 参考目录 --deg 待测目录 -o timbre.csv
    python singeval/eval_timbre.py --ref X --deg X -o self.csv   # dist=0, corr=1
"""
from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

try:
    from .common import Progress, die, ok, pair_files, warn, write_csv, write_summary
    from .eval_hfdiag import stft_mag
    from .hf_common import add_args, hann, load_pair
except ImportError:
    from common import Progress, die, ok, pair_files, warn, write_csv, write_summary
    from eval_hfdiag import stft_mag
    from hf_common import add_args, hann, load_pair

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass

FIELDS = ["file", "ltas_dist_db", "ltas_corr", "env_corr_300_3400", "level_db",
          "n_bands", "lag_ms", "lag_status", "params"]
NON_NUMERIC_FIELDS = ("file", "lag_status", "params")


def ltas_bands(x, a):
    """对数等距频带的 LTAS（dB），返回 (中心频率, dB)。"""
    mag = stft_mag(x, a.n_fft, a.hop, hann(a.n_fft))
    freqs = np.fft.rfftfreq(a.n_fft, 1.0 / a.sr)
    edges = np.geomspace(a.band_lo, a.band_hi, a.n_bands + 1)
    centers, vals = [], []
    for i in range(a.n_bands):
        i0 = int(np.searchsorted(freqs, edges[i]))
        i1 = int(np.searchsorted(freqs, edges[i + 1]))
        if i1 <= i0:
            continue
        centers.append(float(np.sqrt(edges[i] * edges[i + 1])))
        vals.append(10 * np.log10(np.mean(np.sum(mag[i0:i1] ** 2, axis=0)) + 1e-20))
    return np.asarray(centers), np.asarray(vals)


def _corr(u, v):
    if u.size < 3:
        return float("nan")
    u0, v0 = u - u.mean(), v - v.mean()
    d = np.sqrt(np.sum(u0 ** 2) * np.sum(v0 ** 2))
    return float(np.sum(u0 * v0) / d) if d > 0 else float("nan")


def timbre_one(ref_path, deg_path, a):
    ref, deg, lag = load_pair(ref_path, deg_path, a, truncate=True)
    fc, lr = ltas_bands(ref, a)
    _, ld = ltas_bands(deg, a)
    if lr.size < 4:
        raise RuntimeError("有效频带不足")
    level = float(np.mean(ld) - np.mean(lr))
    # 扣掉电平：音色比较不应该被整体增益影响
    d = (ld - ld.mean()) - (lr - lr.mean())
    sel = (fc >= 300.0) & (fc <= 3400.0)
    return dict(file=Path(deg_path).name,
                ltas_dist_db=round(float(np.sqrt(np.mean(d ** 2))), 4),
                ltas_corr=round(_corr(lr, ld), 4),
                env_corr_300_3400=round(_corr(lr[sel], ld[sel]), 4) if sel.sum() >= 3 else float("nan"),
                level_db=round(level, 4), n_bands=int(lr.size),
                lag_ms=lag["lag_ms"], lag_status=lag["lag_status"],
                params=(f"{a.band_lo:g}-{a.band_hi:g}Hz bands={a.n_bands} "
                        f"nfft={a.n_fft} hop={a.hop} align={a.align}"))


def main():
    ap = argparse.ArgumentParser(description="音色代理：LTAS 距离与谱包络相关（非 SPK-SIM）")
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", help="明细 CSV 路径")
    ap.add_argument("--n-bands", type=int, default=40, help="对数等距频带数，默认 40")
    add_args(ap, max_dur=False)
    ap.set_defaults(band_lo=100.0, band_hi=8000.0)
    ap.add_argument("--max-dur", type=float, default=0.0,
                    help="截断时长（秒），0=不截断（默认）。长音频建议设 60")
    a = ap.parse_args()

    pairs = pair_files(a.ref, a.deg, limit=a.limit)
    rows = []
    with Progress(len(pairs)) as prog:
        for i, (r, d) in enumerate(pairs, 1):
            try:
                rows.append(timbre_one(r, d, a))
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {Path(d).name}: {e}")
            prog.update(i)
    if not rows:
        die("没有文件计算成功")

    out = Path(a.out) if a.out else Path("timbre.csv")
    write_csv(out, rows, FIELDS)
    vals = [r["ltas_dist_db"] for r in rows]
    with redirect_stdout(StringIO()):
        write_summary(out.with_name(out.stem + "_summary.csv"), "ltas_dist_dB", vals,
                      extra={"metric": "ltas_dist_dB", "n": len(vals),
                             "params": rows[0]["params"],
                             "note": "无模型代理量，不是 SPK-SIM；不能替代歌手相似度"})
    dist = float(np.median(vals))
    corr = float(np.median([r["ltas_corr"] for r in rows]))
    print(f"\n{'='*56}")
    print(f"  LTAS 距离（中位）  : {dist:.2f} dB")
    print(f"  LTAS 相关（中位）  : {corr:.4f}")
    print("  ⚠ 无模型代理量，不能替代 SPK-SIM（需说话人嵌入模型）")
    print(f"{'='*56}")
    ok(f"处理完成：{len(rows)}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
