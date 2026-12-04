#!/usr/bin/env python
"""频段扫描：把 HFDiag 从"一个聚合数"变成"一条随频率变化的曲线"。

为什么需要
----------
HFDiag 固定看 3–5 kHz，docstring 自己写着"换架构必须重新标定"——这是方法学上的
软肋：换一个声码器架构，伪影可能整体挪到别的频段，固定频段就测不到了。
本脚本把同一套谐波带/空隙分解按 1 kHz 一档铺开（默认 1–8 kHz），
输出 Δharm(f) / Δgap(f) 曲线，于是可以写"伪影集中在 4–5 kHz"这种定位性结论。

产出两份 CSV
------------
· `<out>`         宽表（每文件一行），给 run_eval 的 merge 用
· `<out>_bands.csv` 长表（每文件每频段一行），给画图/统计用

怎么读
------
· 找 Δgap 最大的频段 = 伪影最集中的地方
· Δharm 随频率单调下降 = 高频谐波被系统性压低（常见于激励带宽不足）
· 某频段 `frames_used` 很低 = 参考在该频段没有稳定谐波结构，该档不可信

用法
----
    python singeval/eval_hfcurve.py --ref 参考目录 --deg 待测目录 -o hfcurve.csv
    python singeval/eval_hfcurve.py --ref X --deg X -o self.csv     # 自检应全 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    from .common import Progress, die, ok, pair_files, warn, write_csv
    from .hf_common import add_args, frame_deltas, load_pair
except ImportError:
    from common import Progress, die, ok, pair_files, warn, write_csv
    from hf_common import add_args, frame_deltas, load_pair

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass


def band_edges(a):
    """按 --step-hz 铺开频段。"""
    out = []
    lo = a.scan_lo
    while lo < a.scan_hi - 1e-9:
        hi = min(lo + a.step_hz, a.scan_hi)
        out.append((lo, hi))
        lo = hi
    return out


def _med(v):
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def curve_one(ref_path, deg_path, a, bands):
    ref, deg, lag = load_pair(ref_path, deg_path, a)
    name = Path(deg_path).name
    wide = {"file": name, "lag_ms": lag["lag_ms"], "lag_status": lag["lag_status"]}
    long_rows = []
    for lo, hi in bands:
        dh, dg, _, _ = frame_deltas(ref, deg, a, lo, hi)
        nu = int(np.sum(np.isfinite(dh) & np.isfinite(dg)))
        h, g = _med(dh), _med(dg)
        # ΔHRR 逐帧相减再取中位（不是两个中位数相减）
        hrr = _med(dh - dg)
        tag = f"b{int(round(lo))}_{int(round(hi))}"
        wide[f"{tag}_dharm"] = h
        wide[f"{tag}_dgap"] = g
        wide[f"{tag}_frames"] = nu
        long_rows.append(dict(file=name, band_lo=lo, band_hi=hi,
                              delta_harm_db=h, delta_gap_db=g,
                              delta_hrr_db=hrr,
                              frames_used=nu, lag_status=lag["lag_status"]))
    wide["params"] = (f"scan={a.scan_lo:g}-{a.scan_hi:g}Hz step={a.step_hz:g}Hz "
                      f"nfft={a.n_fft} hop={a.hop} alpha={a.alpha} "
                      f"maxdur={a.max_dur:g} align={a.align}")
    return wide, long_rows


def main():
    ap = argparse.ArgumentParser(description="HFDiag 频段扫描：Δharm(f) / Δgap(f) 曲线")
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", help="明细 CSV 路径（宽表）")
    ap.add_argument("--scan-lo", type=float, default=1000.0, help="扫描下限 Hz，默认 1000")
    ap.add_argument("--scan-hi", type=float, default=8000.0, help="扫描上限 Hz，默认 8000")
    ap.add_argument("--step-hz", type=float, default=1000.0, help="频段宽 Hz，默认 1000")
    add_args(ap)
    a = ap.parse_args()

    bands = band_edges(a)
    if not bands:
        die("--scan-lo 必须小于 --scan-hi")
    pairs = pair_files(a.ref, a.deg, limit=a.limit)
    wide_rows, long_rows = [], []
    with Progress(len(pairs)) as prog:
        for i, (r, d) in enumerate(pairs, 1):
            try:
                w, l = curve_one(r, d, a, bands)
                wide_rows.append(w)
                long_rows.extend(l)
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {Path(d).name}: {e}")
            prog.update(i)
    if not wide_rows:
        die("没有文件计算成功")

    out = Path(a.out) if a.out else Path("hfcurve.csv")
    write_csv(out, wide_rows, list(wide_rows[0].keys()))
    write_csv(out.with_name(out.stem + "_bands.csv"), long_rows,
              ["file", "band_lo", "band_hi", "delta_harm_db", "delta_gap_db",
               "delta_hrr_db", "frames_used", "lag_status"])

    print(f"\n{'='*60}")
    print(f"  频段扫描 {a.scan_lo:g}-{a.scan_hi:g} Hz，步长 {a.step_hz:g} Hz（{len(bands)} 档）")
    print(f"  {'频段':<14}{'Δharm 中位':>11}{'Δgap 中位':>11}{'可用文件':>9}")
    for lo, hi in bands:
        sub = [r for r in long_rows
               if r["band_lo"] == lo and r["frames_used"] >= 30
               and np.isfinite(r["delta_harm_db"])]
        if not sub:
            print(f"  {lo:>5.0f}-{hi:<8.0f}{'—':>11}{'—':>11}{0:>9}")
            continue
        print(f"  {lo:>5.0f}-{hi:<8.0f}"
              f"{float(np.median([r['delta_harm_db'] for r in sub])):>+11.3f}"
              f"{float(np.median([r['delta_gap_db'] for r in sub])):>+11.3f}"
              f"{len(sub):>9}")
    print("  ⚠ frames_used<30 的档位不可信；长表见 <out>_bands.csv")
    print(f"{'='*60}")
    ok(f"处理完成：{len(wide_rows)}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
