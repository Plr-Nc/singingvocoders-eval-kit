#!/usr/bin/env python
"""MCD（Mel-Cepstral Distortion，梅尔倒谱失真）—— 逐文件计算，输出 CSV + 汇总。

定义（固定，写进文档）
----------------------
    MCD = (10/ln10) * mean_t [ sqrt( 2 * sum_{d=1..D} (c_ref[d] - c_deg[d])^2 ) ]
- 倒谱系数取第 1..D 阶，**跳过 c0**（c0 是能量/增益，会让距离失真）
- c0 的跳过是硬编码的（标准做法，Kubichek 1993）

两套后端（自动选择，可用 --backend 指定）
-----------------------------------------
1) pysptk（首选，与文献一致）
   16 kHz -> pyworld 谱包络 -> SPTK mcep(order=24, alpha=0.42, itype=3)
   需要 pip install pysptk（无 wheel，需编译；Python 3.12 不一定能过）
2) mfcc（降级，零新依赖）
   16 kHz -> pyworld 谱包络 -> 梅尔滤波器组(80) -> log -> DCT-II(取 25 个，去 c0)
   即"基于 MFCC 的 MCD"，在 SVC 论文里也常见，但**数值不能和 SPTK 版直接比**

用法
----
    python tools/eval/eval_mcd.py --ref 参考目录 --deg 待测目录 -o out.csv
    python tools/eval/eval_mcd.py --ref A --deg B --dtw            # 长度不等时用
    python tools/eval/eval_mcd.py --ref A --deg B --backend mfcc --order 24
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:  # 包内导入（pip 安装后 / python -m singeval.eval_mcd）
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
except ImportError:  # 直接以脚本运行（python singeval/eval_mcd.py）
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

LOG_SPEC_DB = 10.0 / np.log(10.0) * np.sqrt(2.0)   # ≈ 6.14185


# --------------------------------------------------------------------------- #
# 谱包络 -> 倒谱系数
# --------------------------------------------------------------------------- #
def cheaptrick_power_spec(x: np.ndarray, sr: int, frame_period: float) -> np.ndarray:
    """pyworld 给出谱包络（功率谱），(frames, bins)。"""
    import pyworld as pw

    x = np.ascontiguousarray(x, dtype=np.float64)
    _, sp, _ = pw.wav2world(x, sr, frame_period=frame_period)
    return np.asarray(sp, dtype=np.float64)


def floor_power(sp: np.ndarray, floor_db: float | None) -> np.ndarray:
    """给功率谱加"相对帧峰值"的下限。

    必要性：WORLD 的谱包络在低能量区能到 1e-12 量级，直接取 log 会产生
    -27 这种极端值，把倒谱系数（尤其高阶）撑大几个数量级，MCD 会虚高到几十 dB。
    加 -60 dB（相对峰值）下限后，数值回到文献常见区间。
    """
    if floor_db is None:
        return sp
    peak = sp.max(axis=1, keepdims=True)
    thr = np.maximum(peak * (10.0 ** (floor_db / 10.0)), 1e-30)
    return np.maximum(sp, thr)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 80, fmin: float = 0.0) -> np.ndarray:
    """HTK 风格三角滤波器组，(n_mels, bins)。"""
    fmax = sr / 2.0

    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)

    n_bins = n_fft // 2 + 1
    bins = np.floor((n_fft + 1) * mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)) / sr).astype(int)
    bins = np.clip(bins, 0, n_bins - 1)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        if c <= l:
            c = l + 1
        if r <= c:
            r = c + 1
        if c < n_bins:
            fb[m - 1, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        if r <= n_bins:
            fb[m - 1, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    return fb


def mcep_pysptk(sp: np.ndarray, sr: int, order: int, alpha: float, maxiter: int) -> np.ndarray:
    import pysptk

    return np.asarray(
        pysptk.sptk.mcep(
            sp,
            order=order,
            alpha=alpha,
            maxiter=maxiter,
            etype=1,
            eps=1.0e-8,
            min_det=0.0,
            itype=3,
        ),
        dtype=np.float64,
    )


def mcep_mfcc(sp: np.ndarray, sr: int, n_ceps: int, n_mels: int = 80) -> np.ndarray:
    """把功率谱包络当"帧谱"算 MFCC：mel -> log -> DCT-II。返回 (frames, n_ceps)。

    缩放说明（关键，决定数值量级）：
        用 scipy 的 DCT-II **不加 norm** 再除以 n_mels，即 c = DCT(log_mel) / n_mels，
        等价于倒谱定义 c_n = (2/N)·Σ log|X|·cos(...)。
        若用 norm="ortho"，系数会被放大 √N 倍（实测 MCD 从 3.7 虚高到 23），
        完全无法与文献数值对照。
    """
    from scipy.fft import dct

    n_bins = sp.shape[1]
    n_fft = 2 * (n_bins - 1)
    fb = _mel_filterbank(sr, n_fft, n_mels=n_mels)
    mel_pow = np.maximum(sp @ fb.T, 1e-10)          # (frames, n_mels)
    log_mel = np.log(mel_pow)
    ceps = dct(log_mel, type=2, norm=None, axis=1) / n_mels
    return ceps[:, :n_ceps]


# --------------------------------------------------------------------------- #
# 距离
# --------------------------------------------------------------------------- #
def align_dtw(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """简单 DTW（numpy 实现，避免 librosa/numba 首次调用的长时间 JIT）。

    a: (T1, D), b: (T2, D)，返回对齐后的 (a', b')。
    """
    t1, t2 = a.shape[0], b.shape[0]
    # 局部代价 sqrt(sum((a_i - b_j)^2))
    diff = a[:, None, :] - b[None, :, :]
    local = np.sqrt(np.sum(diff**2, axis=2))

    inf = np.inf
    acc = np.full((t1 + 1, t2 + 1), inf)
    acc[0, 0] = 0.0
    for i in range(1, t1 + 1):
        ai = acc[i]
        ap = acc[i - 1]
        li = local[i - 1]
        for j in range(1, t2 + 1):
            ai[j] = li[j - 1] + min(ap[j], ai[j - 1], ap[j - 1])

    # 回溯
    i, j = t1, t2
    pi, pj = [], []
    while i > 0 and j > 0:
        pi.append(i - 1)
        pj.append(j - 1)
        best = min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
        if best == acc[i - 1, j - 1]:
            i, j = i - 1, j - 1
        elif best == acc[i - 1, j]:
            i -= 1
        else:
            j -= 1
    return a[np.array(pi[::-1])], b[np.array(pj[::-1])]


def mcd_value(c_ref: np.ndarray, c_deg: np.ndarray, use_dtw: bool) -> tuple[float, int]:
    """输入 (T, order+1)，返回 (MCD_dB, 使用帧数)。自动跳过 c0。"""
    a, b = c_ref[:, 1:], c_deg[:, 1:]        # 跳过 c0
    if use_dtw:
        a, b = align_dtw(a, b)
    else:
        t = min(a.shape[0], b.shape[0])
        a, b = a[:t], b[:t]
    if a.shape[0] == 0:
        return float("nan"), 0
    per_frame = np.sqrt(np.sum((a - b) ** 2, axis=1))
    return float(LOG_SPEC_DB * per_frame.mean()), int(a.shape[0])


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def mcd_one(ref_path: Path, deg_path: Path, args) -> dict:
    ref, sr = load_audio(ref_path, target_sr=args.sr)
    deg, _ = load_audio(deg_path, target_sr=args.sr)

    sp_ref = floor_power(cheaptrick_power_spec(ref, args.sr, args.frame_period), args.spec_floor_db)
    sp_deg = floor_power(cheaptrick_power_spec(deg, args.sr, args.frame_period), args.spec_floor_db)

    if args.backend_resolved == "pysptk":
        c_ref = mcep_pysptk(sp_ref, args.sr, args.order, args.alpha, args.maxiter)
        c_deg = mcep_pysptk(sp_deg, args.sr, args.order, args.alpha, args.maxiter)
        dim = args.order + 1
    else:
        dim = args.order + 1
        c_ref = mcep_mfcc(sp_ref, args.sr, n_ceps=dim)
        c_deg = mcep_mfcc(sp_deg, args.sr, n_ceps=dim)

    mcd, frames = mcd_value(c_ref, c_deg, args.dtw)
    return {
        "file": deg_path.name,
        "mcd_db": mcd,
        "frames_used": frames,
        "dim": dim - 1,
        "backend": args.backend_resolved,
        "sr": args.sr,
        "dtw": int(args.dtw),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="MCD 梅尔倒谱失真（逐文件）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", default=None, help="明细 CSV 路径")
    ap.add_argument("--sr", type=int, default=16000, help="MCD 分析采样率（文献标配 16k）")
    ap.add_argument("--order", type=int, default=24, help="倒谱阶数（不含 c0）")
    ap.add_argument("--alpha", type=float, default=0.42, help="mel 频率弯折系数（16k 用 0.42）")
    ap.add_argument("--frame-period", type=float, default=5.0, help="帧移 ms（pyworld）")
    ap.add_argument("--maxiter", type=int, default=0, help="SPTK mcep 迭代次数（0 与 pymcd 一致）")
    ap.add_argument(
        "--spec-floor-db",
        type=float,
        default=-60.0,
        help="功率谱下限（相对帧峰值，dB）。默认 -60 让数值落在文献常见区间",
    )
    ap.add_argument("--backend", choices=["auto", "pysptk", "mfcc"], default="auto")
    ap.add_argument(
        "--dtw",
        action="store_true",
        help="用 DTW 做【全序列】对齐。声码器输出与参考长度相同 -> 不要开；"
        "两边是时间伸缩关系时开。若是'截断'关系（一个是另一个的子串）开了反而变大",
    )
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 对")
    args = ap.parse_args()

    # 后端选择
    if args.backend in ("auto", "pysptk"):
        try:
            import pysptk  # noqa: F401

            args.backend_resolved = "pysptk"
        except Exception:
            if args.backend == "pysptk":
                from common import die

                die("指定了 --backend pysptk 但装不上。请先 pip install pysptk，或改用 --backend mfcc")
            args.backend_resolved = "mfcc"
            warn("没装 pysptk，降级到 mfcc 后端（数值与 SPTK 版不可直接比较）")
    else:
        args.backend_resolved = "mfcc"

    info(
        f"后端={args.backend_resolved} sr={args.sr} order={args.order} "
        f"alpha={args.alpha} dtw={args.dtw} maxiter={args.maxiter} "
        f"spec_floor_db={args.spec_floor_db}"
    )
    info("提示：完全相同音频的 MCD 应为 0（可用作回归测试）")

    pairs = pair_files(args.ref, args.deg, limit=args.limit)

    # ── 依赖降级：pyworld 缺失不算"指标失败" ───────────────────────────────
    # 两个后端（pysptk / mfcc）都要先由 pyworld 求谱包络，所以缺它 MCD 无法计算。
    # 此时写出 mcd_db=NaN / backend=unavailable 的明细与空 summary 并正常退出，
    # 让上层据此把该指标标为"跳过"而不是"失败"——避免一个可选依赖把整批评测判死。
    try:
        import pyworld  # noqa: F401
        pyworld_ok = True
    except Exception:
        pyworld_ok = False

    if not pyworld_ok:
        warn("没装 pyworld —— MCD 无法计算，本次输出 mcd_db=NaN / backend=unavailable")
        warn("安装方式：pip install pyworld（部分 Python 版本无预编译 wheel，需编译器）")
        rows = [{
            "file": deg.name, "mcd_db": float("nan"), "frames_used": 0,
            "dim": args.order, "backend": "unavailable", "sr": args.sr,
            "dtw": int(args.dtw),
        } for _, deg in pairs]
        if args.out:
            write_csv(args.out, rows, list(rows[0].keys()))
            summary_path = Path(args.out).with_name(Path(args.out).stem + "_summary.csv")
        else:
            summary_path = "mcd_summary.csv"
        write_summary(
            summary_path, "MCD_dB", [],
            extra={
                "backend": "unavailable", "sr": args.sr, "order": args.order,
                "alpha": args.alpha, "dtw": int(args.dtw),
                "note": "pyworld 缺失，MCD 未计算；安装后重跑即可",
            },
        )
        return

    rows: list[dict] = []
    values: list[float] = []
    with Progress(len(pairs)) as prog:
        for i, (ref, deg) in enumerate(pairs, 1):
            try:
                r = mcd_one(ref, deg, args)
                rows.append(r)
                if np.isfinite(r["mcd_db"]):
                    values.append(r["mcd_db"])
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
        summary_path = "mcd_summary.csv"

    write_summary(
        summary_path,
        "MCD_dB",
        values,
        extra={
            "backend": args.backend_resolved,
            "sr": args.sr,
            "order": args.order,
            "alpha": args.alpha,
            "dtw": int(args.dtw),
            "note": "越小越好；pysptk 后端才与文献数值可比",
        },
    )
    ok(f"处理完成：{len(values)}/{len(pairs)} 个文件有效")


if __name__ == "__main__":
    main()
