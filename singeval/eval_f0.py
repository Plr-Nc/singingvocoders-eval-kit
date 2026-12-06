#!/usr/bin/env python
"""F0 / 音高评测（歌唱声码器论文的必备项）。

为什么必须有
------------
声码器如果把音高弄偏了，高频再干净也没有意义。当前工具包只有 MCD/LSD/PESQ/HFDiag
四类**频谱/感知**指标，**完全没有音高维度**——这是最大的缺口。2026 年的歌唱声码器
benchmark（如 zen-vocoder）都报这一组。

指标定义（照文献惯例，写清设置以便复现）
----------------------------------------
· 提取器：pyworld `harvest`（默认，慢而准）或 `dio`（快）；帧移 5 ms；
  两边各自提取，再按帧对齐比较
· `f0_rmse_cent`：只在**两边都是有声**的帧上算，音分域 RMSE
      sqrt( mean( (1200·log2(f_deg/f_ref))² ) )
· `f0_corr`：共同有声帧上 log-F0 的皮尔逊相关
      ⚠ 相关性**检测不出恒定音高偏移**（两边同向平移时相关仍接近 1），
        必须与 `f0_bias_cent` 一起看；零方差时无定义
· `f0_bias_cent`：共同有声帧上 1200·log2(f_deg/f_ref) 的**中位数**
· `vuv_error_pct`：清浊音判定不一致的帧占比（全帧）
· `f0_gross_error_pct`：共同有声帧里 |偏差| > 100 音分的占比（八度错误/严重跑调）
· `f0_rmse_over_100cent`：本文件 RMSE 是否超过 100 音分（1/0），
  用于统计"有多少片段整体跑调"

已知局限
--------
· 未做八度错误纠正：八度错会直接进 gross error，这是有意的（它就是缺陷）
· harvest 在气声/弱音上可能把清音判成有声，`vuv_error_pct` 会偏高
· pyworld 不可用时**不整体失败**：写 `backend=unavailable` + NaN，其余指标照跑

用法
----
    python singeval/eval_f0.py --ref 参考目录 --deg 待测目录 -o f0.csv
    python singeval/eval_f0.py --ref X --deg X -o self.csv    # 应全 0
    python singeval/eval_f0.py ... --f0-method dio            # 快但略糙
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
    from .hf_common import add_args, load_pair, params_str
except ImportError:
    from common import Progress, die, fix_stdio, ok, pair_files, warn, write_csv, write_summary
    from hf_common import add_args, load_pair, params_str

fix_stdio()

FIELDS = ["file", "backend", "ref_f0_median_hz", "deg_f0_median_hz",
          "f0_rmse_cent", "f0_corr", "f0_bias_cent",
          "vuv_error_pct", "f0_gross_error_pct", "f0_rmse_over_100cent",
          "common_voiced_frames", "total_frames",
          "lag_ms", "lag_status", "params"]
NON_NUMERIC_FIELDS = ("file", "backend", "lag_status", "params")

FRAME_PERIOD_MS = 5.0
GROSS_ERR_CENT = 100.0

try:
    import pyworld as _pw
    _HAVE_PW = True
except Exception:  # noqa: BLE001
    _pw = None
    _HAVE_PW = False


def _extract(x, sr, method, f0_min=65.0, f0_max=1100.0):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if method == "dio":
        f0, t = _pw.dio(x, sr, f0_floor=f0_min, f0_ceil=f0_max, frame_period=FRAME_PERIOD_MS)
        return _pw.stonemask(x, f0, t, sr)
    # 与 SingingVocoders/utils/wav2F0.py 一致：harvest 直接用歌声 f0 范围，不叠 stonemask
    f0, _ = _pw.harvest(x, sr, f0_floor=f0_min, f0_ceil=f0_max, frame_period=FRAME_PERIOD_MS)
    return f0


def _f0_params(a):
    return params_str(a, method=a.f0_method, f0=f"{a.f0_min:g}-{a.f0_max:g}Hz",
                      frame=f"{FRAME_PERIOD_MS:g}ms", gross=f"{GROSS_ERR_CENT:g}cent")


def _unavailable_row(name, a, lag, backend="unavailable", ncv=0, n=0):
    return dict(file=name, backend=backend,
                ref_f0_median_hz=float("nan"), deg_f0_median_hz=float("nan"),
                f0_rmse_cent=float("nan"),
                f0_corr=float("nan"), f0_bias_cent=float("nan"),
                vuv_error_pct=float("nan"), f0_gross_error_pct=float("nan"),
                f0_rmse_over_100cent=float("nan"),
                common_voiced_frames=ncv, total_frames=n,
                lag_ms=lag["lag_ms"], lag_status=lag["lag_status"],
                params=_f0_params(a))


def f0_one(ref_path, deg_path, a):
    ref, deg, lag = load_pair(ref_path, deg_path, a, truncate=True)
    name = Path(deg_path).name
    if not _HAVE_PW:
        return _unavailable_row(name, a, lag)
    fr = _extract(ref, a.sr, a.f0_method, a.f0_min, a.f0_max)
    fd = _extract(deg, a.sr, a.f0_method, a.f0_min, a.f0_max)
    n = min(fr.size, fd.size)
    if n < 10:
        warn(f"{name}: 音频太短（{n} 帧），f0 记为 NaN")
        return _unavailable_row(name, a, lag, backend=f"pyworld-{a.f0_method}", ncv=0, n=int(n))
    fr, fd = fr[:n], fd[:n]
    vr, vd = fr > 0, fd > 0
    common = vr & vd
    ncv = int(common.sum())
    if ncv < 10:
        warn(f"{name}: 共同有声帧不足（{ncv}），f0 记为 NaN")
        return _unavailable_row(name, a, lag, backend=f"pyworld-{a.f0_method}", ncv=ncv, n=int(n))
    cents = 1200.0 * np.log2(fd[common] / fr[common])
    rmse = float(np.sqrt(np.mean(cents ** 2)))
    lr, ld = np.log(fr[common]), np.log(fd[common])
    if np.std(lr) > 0 and np.std(ld) > 0:
        corr = float(np.corrcoef(lr, ld)[0, 1])
    else:
        corr = float("nan")
    return dict(file=name, backend=f"pyworld-{a.f0_method}",
                ref_f0_median_hz=round(float(np.median(fr[common])), 2),
                deg_f0_median_hz=round(float(np.median(fd[common])), 2),
                f0_rmse_cent=round(rmse, 4), f0_corr=round(corr, 4),
                f0_bias_cent=round(float(np.median(cents)), 4),
                vuv_error_pct=round(float(np.mean(vr != vd) * 100), 4),
                f0_gross_error_pct=round(float(np.mean(np.abs(cents) > GROSS_ERR_CENT) * 100), 4),
                f0_rmse_over_100cent=int(rmse > GROSS_ERR_CENT),
                common_voiced_frames=ncv, total_frames=int(n),
                lag_ms=lag["lag_ms"], lag_status=lag["lag_status"],
                params=_f0_params(a))


def main():
    ap = argparse.ArgumentParser(description="F0 / 音高评测（pyworld）")
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", help="明细 CSV 路径")
    ap.add_argument("--f0-method", choices=["harvest", "dio"], default="harvest",
                    help="harvest=准（默认）；dio=快但略糙")
    ap.add_argument("--f0-min", type=float, default=65.0, help="基频下限 Hz（默认 65，对齐 PC-NSF）")
    ap.add_argument("--f0-max", type=float, default=1100.0, help="基频上限 Hz（默认 1100，对齐 PC-NSF）")
    add_args(ap, max_dur=False)
    # harvest 在长音频上很慢（全文件 5 分钟可能几分钟），--max-dur 可封顶
    ap.add_argument("--max-dur", type=float, default=0.0,
                    help="截断时长（秒），0=不截断（默认）。harvest 慢，长音频建议设 60")
    a = ap.parse_args()

    pairs = pair_files(a.ref, a.deg, limit=a.limit)
    rows = []
    with Progress(len(pairs)) as prog:
        for i, (r, d) in enumerate(pairs, 1):
            try:
                rows.append(f0_one(r, d, a))
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {Path(d).name}: {e}")
            prog.update(i)
    if not rows:
        die("没有文件计算成功")

    out = Path(a.out) if a.out else Path("f0.csv")
    write_csv(out, rows, FIELDS)
    usable = [r for r in rows if r["backend"] != "unavailable" and np.isfinite(r["f0_rmse_cent"])]
    med = lambda k: round(float(np.nanmedian([r[k] for r in usable])), 4) if usable else float("nan")
    with redirect_stdout(StringIO()):
        write_summary(out.with_name(out.stem + "_summary.csv"),
                      "f0_rmse_cent", [r["f0_rmse_cent"] for r in usable],
                      extra={"metric": "f0_rmse_cent", "n": len(usable),
                             "f0_rmse_median": med("f0_rmse_cent"),
                             "f0_bias_median": med("f0_bias_cent"),
                             "f0_corr_median": med("f0_corr"),
                             "vuv_error_median": med("vuv_error_pct"),
                             "f0_gross_error_median": med("f0_gross_error_pct"),
                             "backend": rows[0]["backend"], "params": rows[0]["params"],
                             "note": "只在共同有声帧上算；f0_corr 检测不出恒定偏移，"
                                     "必须与 f0_bias_cent 一起看"})

    if not any(r["backend"] != "unavailable" for r in rows):
        print(f"\n{'='*56}")
        print("  pyworld 未安装 → F0 指标全部标 backend=unavailable")
        print("  Python <= 3.13: pip install -e \".[mcd]\"   （pyworld 与 MCD 共用）")
        print("  其余指标不受影响")
        print(f"{'='*56}")
        ok(f"处理完成：{len(rows)}/{len(pairs)}（全部降级）")
        return 0
    if not usable:
        die("全部文件都无足够共同有声帧")

    rmse = float(np.median([r["f0_rmse_cent"] for r in usable]))
    bias = float(np.median([r["f0_bias_cent"] for r in usable]))
    vuv = float(np.median([r["vuv_error_pct"] for r in usable]))
    n_bad = sum(r["f0_rmse_over_100cent"] for r in usable)
    print(f"\n{'='*56}")
    print(f"  F0 RMSE（中位）  : {rmse:.2f} 音分")
    print(f"  F0 偏置（中位）  : {bias:+.2f} 音分"
          + ("（系统性偏移，相关性看不出）" if abs(bias) > 5 else ""))
    print(f"  清浊音错误（中位）: {vuv:.2f}%")
    print(f"  整体跑调（RMSE>100 音分）: {n_bad}/{len(usable)} 个文件")
    print(f"{'='*56}")
    ok(f"处理完成：{len(usable)}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
