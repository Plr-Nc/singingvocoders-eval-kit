#!/usr/bin/env python
"""LSD（Log-Spectral Distance，对数谱距离）—— 逐文件计算，输出 CSV + 汇总。

定义（固定，写进文档）
----------------------
1) 对参考和待测音频做同样的 STFT：n_fft=2048、hop=512、Hann 窗、两端零填充
2) 幅度谱取 log10(dB)：L = 20*log10(max(|X|, eps))，eps=1e-8
3) 单帧 LSD = sqrt( mean_bin( (L_ref - L_deg)^2 ) )     [dB]
4) 文件 LSD = 所有"有效帧"的均值

有效帧：参考帧能量不低于全曲峰值帧的 --silence-db（默认 -60 dB）。
静音帧两边都接近 eps，会把均值拉低、掩盖真实差异，故默认跳过（跳过数会打印）。

用法
----
    python singeval/eval_lsd.py --ref 参考目录 --deg 待测目录 -o out.csv
    python singeval/eval_lsd.py --ref A --deg B --fmax 16000 --limit 20
    python singeval/eval_lsd.py --ref A --deg B --hop 256 --n-fft 1024

只依赖 numpy / scipy / soundfile。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:  # 包内导入（pip 安装后 / python -m singeval.eval_lsd）
    from .common import (
        Progress,
        info,
        load_audio,
        ok,
        pair_files,
        warn,
        write_csv,
        write_summary,
    )
except ImportError:  # 直接以脚本运行（python singeval/eval_lsd.py）
    from common import (
        Progress,
        info,
        load_audio,
        ok,
        pair_files,
        warn,
        write_csv,
        write_summary,
    )


def stft_mag(x: np.ndarray, n_fft: int, hop: int, win: np.ndarray, block: int = 512) -> np.ndarray:
    """返回幅度谱 (bins, frames)。预分配分块做 FFT，长音频不翻倍占内存。"""
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop]
    nb = n_fft // 2 + 1
    out = np.empty((nb, frames.shape[0]), dtype=np.float64)
    for i in range(0, frames.shape[0], block):
        z = np.abs(np.fft.rfft(frames[i : i + block] * win, axis=1))
        out[:, i : i + z.shape[0]] = z.T
    return out


def lsd_one(
    ref_path: Path,
    deg_path: Path,
    n_fft: int,
    hop: int,
    eps: float,
    fmax: float | None,
    silence_db: float,
    rel_floor_db: float | None,
    floor_ref: str = "band",
) -> dict:
    ref, sr = load_audio(ref_path)          # 保持原始采样率，不重采样
    deg, sr2 = load_audio(deg_path)
    if sr != sr2:
        warn(f"采样率不同（{sr} vs {sr2}），按 {sr} 重采样待测音频")
        from common import resample

        deg = resample(deg, sr2, sr)
        sr2 = sr

    win = np.hanning(n_fft + 1)[:-1]        # 周期 Hann
    m1 = stft_mag(ref, n_fft, hop, win)
    m2 = stft_mag(deg, n_fft, hop, win)

    n_frames = min(m1.shape[1], m2.shape[1])
    m1, m2 = m1[:, :n_frames], m2[:, :n_frames]

    full_peak = m1.max(axis=0)
    full_energy = np.sum(m1**2, axis=0)

    if fmax is not None:
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        keep = freqs <= fmax
        m1, m2 = m1[keep], m2[keep]

    # dB 下限：默认取"当前频段内该帧参考峰值 -60 dB"（与原基线一致）；
    # 传入 --floor-ref full 时固定使用全带峰值，避免高频子带因带内峰值过低发生符号反转。
    if rel_floor_db is not None:
        frame_peak = full_peak if floor_ref == "full" else m1.max(axis=0)
        floor = np.maximum(eps, frame_peak * (10.0 ** (rel_floor_db / 20.0)))
        floor = floor[None, :]                          # 广播到 (bins, frames)
    else:
        floor = eps

    l1 = 20.0 * np.log10(np.maximum(m1, floor))
    l2 = 20.0 * np.log10(np.maximum(m2, floor))
    per_frame = np.sqrt(np.mean((l1 - l2) ** 2, axis=0))   # (frames,) 单位 dB

    # 只保留参考端"有声"的帧
    energy = full_energy if floor_ref == "full" else np.sum(m1**2, axis=0)
    peak = energy.max() if energy.size else 0.0
    if peak > 0:
        thr = peak * (10.0 ** (silence_db / 10.0))
        keep_frames = energy >= thr
    else:
        keep_frames = np.ones_like(energy, dtype=bool)

    used = int(keep_frames.sum())
    value = float(per_frame[keep_frames].mean()) if used else float("nan")

    return {
        "file": deg_path.name,
        "lsd_db": value,
        "frames_used": used,
        "frames_total": int(n_frames),
        "sr": sr,
    }

def main() -> None:
    ap = argparse.ArgumentParser(
        description="LSD 对数谱距离（逐文件）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", default=None, help="明细 CSV 路径")
    ap.add_argument("--n-fft", type=int, default=2048)
    ap.add_argument("--hop", type=int, default=512)
    ap.add_argument("--eps", type=float, default=1e-8, help="幅度下限，防 log(0)")
    ap.add_argument("--fmax", type=float, default=None, help="只统计到该频率（Hz），默认全带")
    ap.add_argument("--silence-db", type=float, default=-60.0, help="低于峰值该 dB 的帧跳过")
    ap.add_argument(
        "--rel-floor-db",
        type=float,
        default=-60.0,
        help="dB 下限（相对该帧参考峰值），默认 -60。"
        "实测: -80/ -60/ -40 会让同一段劣化音频的 LSD 变成 7.1/1.6/0.5 dB，"
        "所以同一批实验必须用同一值",
    )
    ap.add_argument(
        "--floor-ref",
        choices=["band", "full"],
        default="band",
        help="rel-floor-db 的参考峰值口径：band=截断后带内峰值（默认，与基线一致）；"
        "full=全带峰值（--fmax 分带时防地板过低导致符号反转）",
    )
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 对（冒烟测试用）")
    args = ap.parse_args()

    pairs = pair_files(args.ref, args.deg, limit=args.limit)
    info(
        f"参数: n_fft={args.n_fft} hop={args.hop} fmax={args.fmax} "
        f"silence_db={args.silence_db} rel_floor_db={args.rel_floor_db} floor_ref={args.floor_ref}"
    )

    rows: list[dict] = []
    values: list[float] = []
    with Progress(len(pairs)) as prog:
        for i, (ref, deg) in enumerate(pairs, 1):
            try:
                r = lsd_one(
                    ref, deg, args.n_fft, args.hop, args.eps,
                    args.fmax, args.silence_db, args.rel_floor_db, args.floor_ref,
                )
                rows.append(r)
                if np.isfinite(r["lsd_db"]):
                    values.append(r["lsd_db"])
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {deg.name}: {e}")
            prog.update(i)

    if not rows:
        from common import die

        die("没有任何文件计算成功")

    if args.out:
        write_csv(args.out, rows, list(rows[0].keys()))
        summary_path = Path(args.out).with_name(Path(args.out).stem + "_summary.csv")
    else:
        summary_path = "lsd_summary.csv"

    write_summary(
        summary_path,
        "LSD_dB",
        values,
        extra={
            "n_fft": args.n_fft,
            "hop": args.hop,
            "fmax": args.fmax,
            "silence_db": args.silence_db,
            "rel_floor_db": args.rel_floor_db,
            "floor_ref": args.floor_ref,
            "note": "越小越好；完全相同音频应为 0；数值对 rel_floor_db 很敏感",
        },
    )
    ok(f"处理完成：{len(values)}/{len(pairs)} 个文件有效")


if __name__ == "__main__":
    main()
