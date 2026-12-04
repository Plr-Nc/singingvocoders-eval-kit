#!/usr/bin/env python
"""绝对量：安静帧电平 + 带内 HNR（谐波噪声比）。

为什么需要
----------
HFDiag 的 Δharm/Δgap 都是**相对参考**的量。参考本身带底噪/混响时，相对量会
把"参考的底噪"和"声码器灌进来的噪声"混在一起。本脚本给两个绝对量：

1. 安静帧电平（dBFS）：参考几乎无声的帧里，待测有多响。
   → 待测比参考高很多 = 声码器在无声处灌了噪声（可闻的"嘶"声）
2. 带内 HNR（dB）：由归一化自相关峰值算出的谐波噪声比，不依赖参考。
   → `hnr_bias_db` 为负 = 待测的谐波结构被噪声/伪影稀释

HNR 定义
--------
每帧（40 ms 窗、10 ms 移）算归一化自相关 r(τ)，τ 取 60–1000 Hz 对应的延迟，
取峰值 r_max，HNR = 10·log10(r_max / (1 − r_max))。这是语音处理里最常用的
自相关 HNR，不依赖 F0 提取器，因此不需要 pyworld。

怎么读
------
· `quiet_diff_db` > 6 dB 且 `quiet_deg_dbfs` > −60 → 安静处有可闻噪声
· `hnr_bias_db` 明显为负 → 谐波被稀释；`hnr_dev_db` 大 → HNR 波动大（不稳）
· 能量过低的帧不计入（`frames_used` 太少时不要引用）

用法
----
    python singeval/eval_abslevel.py --ref 参考目录 --deg 待测目录 -o abs.csv
    python singeval/eval_abslevel.py --ref X --deg X -o self.csv   # 差值应全 0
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
    from .hf_common import add_args, load_pair
except ImportError:
    from common import Progress, die, ok, pair_files, warn, write_csv, write_summary
    from hf_common import add_args, load_pair

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass

FIELDS = ["file", "quiet_ref_dbfs", "quiet_deg_dbfs", "quiet_diff_db", "quiet_valid",
          "quiet_frames", "hnr_ref_db", "hnr_deg_db", "hnr_bias_db", "hnr_dev_db",
          "hnr_frames", "lag_ms", "lag_status", "params"]
NON_NUMERIC_FIELDS = ("file", "lag_status", "params")

FRAME_MS = 40.0
HOP_MS = 10.0
F0_LO, F0_HI = 60.0, 1000.0


def frames_of(x, sr):
    n = int(round(FRAME_MS / 1000.0 * sr))
    h = int(round(HOP_MS / 1000.0 * sr))
    if x.size < n:
        return np.zeros((0, n))
    idx = np.arange(0, x.size - n + 1, h)
    return np.stack([x[i:i + n] for i in idx])


def hnr_per_frame(fr, sr):
    """归一化自相关 HNR（dB）。返回 (hnr, 帧 RMS 电平 dBFS)。"""
    if fr.shape[0] == 0:
        return np.zeros(0), np.zeros(0)
    # 报告用的电平必须是**未加窗**的真实 RMS dBFS = 10·log10(mean(x²))。
    # 早先误用 sum(xw²)/n²（加窗且多除了一个 n），读数比真值低约 10·log10(n)≈43 dB，
    # 会让 --quiet-floor-dbfs 门限失去意义。
    e_db = 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-20)
    w = np.hanning(fr.shape[1])
    xw = fr * w
    nfft = 1 << int(np.ceil(np.log2(2 * xw.shape[1])))
    spec = np.fft.rfft(xw, nfft, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, nfft, axis=1)[:, :xw.shape[1]]
    r0 = ac[:, 0] + 1e-20
    lo = max(1, int(sr / F0_HI))
    hi = min(xw.shape[1] - 1, int(sr / F0_LO))
    if hi <= lo:
        return np.full(fr.shape[0], np.nan), e_db
    r = ac[:, lo:hi] / r0[:, None]
    rmax = np.clip(np.max(r, axis=1), 1e-6, 1 - 1e-6)
    return 10 * np.log10(rmax / (1 - rmax)), e_db


def abslevel_one(ref_path, deg_path, a):
    ref, deg, lag = load_pair(ref_path, deg_path, a, truncate=True)
    fr_r, fr_d = frames_of(ref, a.sr), frames_of(deg, a.sr)
    nf = min(fr_r.shape[0], fr_d.shape[0])
    if nf < 10:
        raise RuntimeError(f"音频太短（{nf} 帧）")
    fr_r, fr_d = fr_r[:nf], fr_d[:nf]

    hnr_r, e_r = hnr_per_frame(fr_r, a.sr)
    hnr_d, e_d = hnr_per_frame(fr_d, a.sr)

    # 安静帧：参考帧能量低于其 10 分位
    thr = np.percentile(e_r, a.quiet_pct)
    quiet = e_r <= thr
    if quiet.sum() < 3:
        raise RuntimeError("安静帧不足")
    q_ref = float(np.median(e_r[quiet]))
    q_deg = float(np.median(e_d[quiet]))
    # 参考的安静帧本身低于门限（数字静音）时，差值没有可闻意义，不报数
    q_valid = int(q_ref >= a.quiet_floor_dbfs)
    q_diff = round(q_deg - q_ref, 4) if q_valid else float("nan")

    # HNR 只在两边都有足够能量的帧上比
    voiced = (e_r > thr) & (e_d > thr) & np.isfinite(hnr_r) & np.isfinite(hnr_d)
    if voiced.sum() < 10:
        raise RuntimeError(f"可比帧不足（{int(voiced.sum())}）")
    d = hnr_d[voiced] - hnr_r[voiced]

    return dict(file=Path(deg_path).name,
                quiet_ref_dbfs=round(q_ref, 4), quiet_deg_dbfs=round(q_deg, 4),
                quiet_diff_db=q_diff, quiet_valid=q_valid,
                quiet_frames=int(quiet.sum()),
                hnr_ref_db=round(float(np.median(hnr_r[voiced])), 4),
                hnr_deg_db=round(float(np.median(hnr_d[voiced])), 4),
                hnr_bias_db=round(float(np.median(d)), 4),
                hnr_dev_db=round(float(np.std(d, ddof=1)) if d.size > 1 else 0.0, 4),
                hnr_frames=int(voiced.sum()),
                lag_ms=lag["lag_ms"], lag_status=lag["lag_status"],
                params=(f"frame={FRAME_MS:g}ms hop={HOP_MS:g}ms f0={F0_LO:g}-{F0_HI:g}Hz "
                        f"quietpct={a.quiet_pct:g} floor={a.quiet_floor_dbfs:g}dBFS "
                        f"maxdur={a.max_dur:g} align={a.align}"))


def main():
    ap = argparse.ArgumentParser(description="绝对量：安静帧电平 + 带内 HNR")
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", help="明细 CSV 路径")
    ap.add_argument("--quiet-pct", type=float, default=10.0,
                    help="安静帧取参考能量的第几百分位，默认 10")
    ap.add_argument("--quiet-floor-dbfs", type=float, default=-90.0,
                    help="参考安静帧低于此电平（dBFS）时不报差值，默认 -90")
    add_args(ap, max_dur=False)
    # 默认全文件（安静帧与 HNR 都要足够多的帧才稳）；长音频的逐帧数组约
    # 0.42 GB / 5 分钟，用 --max-dur 封顶（0 = 不截断，默认）。
    ap.add_argument("--max-dur", type=float, default=0.0,
                    help="截断时长（秒），0=不截断（默认）。长音频建议设 60")
    a = ap.parse_args()

    pairs = pair_files(a.ref, a.deg, limit=a.limit)
    rows = []
    with Progress(len(pairs)) as prog:
        for i, (r, d) in enumerate(pairs, 1):
            try:
                rows.append(abslevel_one(r, d, a))
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {Path(d).name}: {e}")
            prog.update(i)
    if not rows:
        die("没有文件计算成功")

    out = Path(a.out) if a.out else Path("abslevel.csv")
    write_csv(out, rows, FIELDS)
    vals = [r["hnr_bias_db"] for r in rows]
    with redirect_stdout(StringIO()):
        write_summary(out.with_name(out.stem + "_summary.csv"), "hnr_bias_dB", vals,
                      extra={"metric": "hnr_bias_dB", "n": len(vals),
                             "params": rows[0]["params"],
                             "note": "hnr_bias_db 负=谐波被稀释；quiet_diff_db 大=安静处灌噪声"})
    qv = [r["quiet_diff_db"] for r in rows if r["quiet_valid"]]
    n_invalid = len(rows) - len(qv)
    hb = float(np.median(vals))
    print(f"\n{'='*56}")
    if qv:
        qd = float(np.median(qv))
        print(f"  安静帧电平差（中位）: {qd:+.2f} dB  "
              + ("→ 安静处有噪声" if qd > 6 else "→ 安静处干净")
              + (f"（{n_invalid} 个文件参考安静帧低于门限，未计入）" if n_invalid else ""))
    else:
        print(f"  安静帧电平差：全部 {len(rows)} 个文件的参考安静帧都低于 "
              f"{a.quiet_floor_dbfs:g} dBFS（数字静音），不评估")
    print(f"  HNR 偏置（中位）    : {hb:+.2f} dB  "
          + ("→ 谐波被稀释" if hb < -1 else "→ 谐波结构保持"))
    print(f"{'='*56}")
    ok(f"处理完成：{len(rows)}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
