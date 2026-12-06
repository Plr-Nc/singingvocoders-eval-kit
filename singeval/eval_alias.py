#!/usr/bin/env python
"""超奈奎斯特带混叠代理（高频带空隙填充量）。

⚠ v1.1 未纳入 run_eval
----------------------
裁定为"不进论文正文"：它是代理量（不是 AHR），且与 eval_hfcurve.py 的高带档位
信息重叠。脚本保留、仍可直接运行（`python singeval/eval_alias.py ...`），
只是不再注册进 run_eval 的 --only 列表。后续若要报混叠，请先用真实语料标定，
并考虑直接实现 AHR（需要测试信号）。

背景
----
HFDiag 默认只看 3–5 kHz。上采样声码器的混叠会散落在整个上半带，
只看一个频段会漏掉"混叠主要落在 5 kHz 以上"的情况。本脚本把同一套
谐波带/空隙分解搬到更高的频段（默认 5–11 kHz），并给出与 3–5 kHz 的对比。

⚠ 这不是 AHR（aliasing-to-harmonic ratio）。AHR 在文献里是用正弦/锯齿/三角
测试信号定义的，真实歌声上没有公认定义。本脚本给的是**代理量**：
"高频带里参考没有谐波结构的地方，被待测填了多少能量"。

怎么读
------
· `alias_gap_db` 大而 `alias_harm_db` 小 → 高频带空隙被填充，典型的宽带噪声/混叠
· `alias_contrast_db` = Δgap(高带) − Δgap(3-5k) → 伪影是否随频率升高而加剧
· 高带内参考本身可能几乎没有能量（录音带宽有限），此时 Δgap 会虚高；
  先看 `hi_frames_used`，低于 30 帧的行不要引用。

用法
----
    python singeval/eval_alias.py --ref 参考目录 --deg 待测目录 -o alias.csv
    python singeval/eval_alias.py --ref X --deg X -o self.csv    # 自检应全 0
"""
from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

try:
    from .common import Progress, die, fix_stdio, ok, pair_files, warn, write_csv, write_summary
    from .hf_common import add_args, frame_deltas_from_stft, hann, load_pair, params_str, stft_mag
except ImportError:
    from common import Progress, die, fix_stdio, ok, pair_files, warn, write_csv, write_summary
    from hf_common import add_args, frame_deltas_from_stft, hann, load_pair, params_str, stft_mag

fix_stdio()

FIELDS = ["file", "alias_gap_db", "alias_harm_db", "alias_hrr_db", "alias_contrast_db",
          "hi_frames_used", "lo_frames_used", "hi_band", "lag_ms", "lag_status", "params"]
NON_NUMERIC_FIELDS = ("file", "lag_status", "hi_band", "params")


def _med(v):
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def alias_one(ref_path, deg_path, a):
    ref, deg, lag = load_pair(ref_path, deg_path, a)
    win = hann(a.n_fft)
    mr = stft_mag(ref, a.n_fft, a.hop, win)
    md = stft_mag(deg, a.n_fft, a.hop, win)
    dh_hi, dg_hi, _, _ = frame_deltas_from_stft(mr, md, a, a.hi_lo, a.hi_hi)
    dh_lo, dg_lo, _, _ = frame_deltas_from_stft(mr, md, a, a.band_lo, a.band_hi)
    nu_hi = int(np.sum(np.isfinite(dh_hi) & np.isfinite(dg_hi)))
    nu_lo = int(np.sum(np.isfinite(dh_lo) & np.isfinite(dg_lo)))
    gap_hi, harm_hi = _med(dg_hi), _med(dh_hi)
    gap_lo = _med(dg_lo)
    # ΔHRR 必须逐帧相减再取中位：两个中位数相减不等于中位数之差
    # （eval_hfdiag 的文档明确要求前者）
    hrr_hi = _med(dh_hi - dg_hi)
    return dict(file=Path(deg_path).name,
                alias_gap_db=gap_hi, alias_harm_db=harm_hi,
                alias_hrr_db=hrr_hi,
                alias_contrast_db=(gap_hi - gap_lo) if np.isfinite(gap_hi) and np.isfinite(gap_lo) else float("nan"),
                hi_frames_used=nu_hi, lo_frames_used=nu_lo,
                hi_band=f"{a.hi_lo:g}-{a.hi_hi:g}Hz",
                lag_ms=lag["lag_ms"], lag_status=lag["lag_status"],
                params=params_str(a, lo=f"{a.band_lo:g}-{a.band_hi:g}Hz",
                                  hi=f"{a.hi_lo:g}-{a.hi_hi:g}Hz", alpha=a.alpha))


def main():
    ap = argparse.ArgumentParser(description="超奈奎斯特带混叠代理（高频带空隙填充量）")
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", help="明细 CSV 路径")
    ap.add_argument("--hi-lo", type=float, default=5000.0, help="高带下限 Hz，默认 5000")
    ap.add_argument("--hi-hi", type=float, default=11000.0, help="高带上限 Hz，默认 11000")
    add_args(ap)
    a = ap.parse_args()

    pairs = pair_files(a.ref, a.deg, limit=a.limit)
    rows = []
    with Progress(len(pairs)) as prog:
        for i, (r, d) in enumerate(pairs, 1):
            try:
                rows.append(alias_one(r, d, a))
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {Path(d).name}: {e}")
            prog.update(i)
    if not rows:
        die("没有文件计算成功")

    out = Path(a.out) if a.out else Path("alias.csv")
    write_csv(out, rows, FIELDS)
    vals = [r["alias_gap_db"] for r in rows]
    with redirect_stdout(StringIO()):
        write_summary(out.with_name(out.stem + "_summary.csv"), "alias_gap_dB", vals,
                      extra={"metric": "alias_gap_dB", "n": len(vals),
                             "hi_band": rows[0]["hi_band"], "params": rows[0]["params"],
                             "note": "混叠代理量，非 AHR；hi_frames_used<30 的行不要引用"})
    usable = [r for r in rows if r["hi_frames_used"] >= 30]
    print(f"\n{'='*54}")
    print(f"  高带 {a.hi_lo:g}-{a.hi_hi:g} Hz：{len(usable)}/{len(rows)} 个文件帧数够用")
    if usable:
        g = float(np.median([r["alias_gap_db"] for r in usable]))
        c = float(np.nanmedian([r["alias_contrast_db"] for r in usable]))
        print(f"  高带空隙填充中位 {g:+.2f} dB；相对 3-5 kHz 的加剧量 {c:+.2f} dB")
    print("  ⚠ 代理量，不是 AHR；参考在高带可能本就无能量，Δgap 会虚高")
    print(f"{'='*54}")
    ok(f"处理完成：{len(rows)}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
