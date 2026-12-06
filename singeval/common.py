"""评测脚本共用的工具：读音频、重采样、配对文件、写 CSV。

设计原则
- 不依赖 torch（启动 0.3 秒，纯 CPU 即可，不需要 GPU）
- 只依赖 numpy / scipy / soundfile（这三个你环境里都已经有了）
- 三个评测脚本共用本文件，任何一个都能单独运行，只要同目录有 common.py
- 输出全部 ASCII 标记（[OK]/[!]/[错误]），避免 Windows 控制台乱码
"""
from __future__ import annotations

import csv
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# libsndfile 1.2.2 实测支持：wav / flac / ogg(vorbis) / mp3；m4a(MP4) 不支持
# 这是配对扫描的唯一来源，run_eval.py 直接引用，避免两处列表不一致导致
# "前置检查说 N 对、实际只评测 M 对"（N>M）而违背"不静默丢数据"的承诺
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")


def fix_stdio() -> None:
    """避免 Windows GBK 终端打印 Unicode 符号（✓/Δ/−/▶）时直接崩溃。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass


fix_stdio()

# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def die(msg: str, code: int = 1) -> None:
    print(f"[错误] {msg}", file=sys.stderr)
    raise SystemExit(code)


def info(msg: str) -> None:
    print(f"[信息] {msg}")


def warn(msg: str) -> None:
    print(f"[警告] {msg}")


def ok(msg: str) -> None:
    print(f"[完成] {msg}")


# --------------------------------------------------------------------------- #
# 音频
# --------------------------------------------------------------------------- #
def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """多相重采样，比 scipy.signal.resample 质量更好、也比 librosa 快得多。"""
    if sr_in == sr_out:
        return x
    frac = Fraction(int(sr_out), int(sr_in)).limit_denominator(1000)
    return resample_poly(x, frac.numerator, frac.denominator)


def load_audio(path: Path | str, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """读成单声道 float64，必要时重采样。返回 (x, sr)。"""
    path = Path(path)
    try:
        x, sr = sf.read(str(path), dtype="float64", always_2d=False)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"读不了 {path.name}: {e}") from e
    if isinstance(x, np.ndarray) and x.ndim > 1:
        x = x.mean(axis=1)
    if target_sr is not None and sr != target_sr:
        x = resample(x, sr, target_sr)
        sr = target_sr
    return np.ascontiguousarray(x, dtype=np.float64), int(sr)


def to_int16(x: np.ndarray) -> np.ndarray:
    """转 int16 PCM（PESQ 的参考实现按 16bit 定点处理，用 float 会算错电平）。"""
    x = np.clip(x, -1.0, 1.0)
    return np.round(x * 32767.0).astype(np.int16)


# --------------------------------------------------------------------------- #
# 文件配对
# --------------------------------------------------------------------------- #
def pair_files(
    ref_dir: Path | str,
    deg_dir: Path | str,
    limit: int | None = None,
) -> list[tuple[Path, Path]]:
    """按"同文件名（不含扩展名）"配对 ref 和 deg 目录里的音频。"""
    ref_dir, deg_dir = Path(ref_dir), Path(deg_dir)
    if not ref_dir.is_dir():
        die(f"参考目录不存在: {ref_dir}")
    if not deg_dir.is_dir():
        die(f"待测目录不存在: {deg_dir}")

    ref_map: dict[str, Path] = {}
    for p in sorted(ref_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            ref_map[p.stem] = p

    # 大小写不敏感的回退索引（Windows/macOS 文件系统本就不区分大小写，
    # 不同工具导出的文件名大小写常不一致）
    ref_map_ci: dict[str, Path] = {}
    ci_conflict: list[str] = []
    for stem, path in ref_map.items():
        low = stem.lower()
        if low in ref_map_ci:
            ci_conflict.append(stem)
        else:
            ref_map_ci[low] = path

    pairs: list[tuple[Path, Path]] = []
    missing: list[str] = []
    ci_matched: list[str] = []
    for p in sorted(deg_dir.iterdir()):
        if not (p.is_file() and p.suffix.lower() in AUDIO_EXTS):
            continue
        ref = ref_map.get(p.stem)
        if ref is None:
            ref = ref_map_ci.get(p.stem.lower())
            if ref is not None and ref.stem != p.stem:
                ci_matched.append(f"{p.name} ↔ {ref.name}")
        if ref is None:
            missing.append(p.name)
        else:
            pairs.append((ref, p))

    if ci_matched:
        warn(f"{len(ci_matched)} 对仅大小写不同（已按同一文件处理），例如: {ci_matched[:3]}")
    if ci_conflict:
        warn(f"参考目录里有仅大小写不同的重名文件，只取了其一: {ci_conflict[:3]}")

    used = {d.stem for _, d in pairs}
    ref_only = [n for n in ref_map if n not in used]

    info(f"参考文件 {len(ref_map)} 个，待测文件 {len(pairs) + len(missing)} 个，成功配对 {len(pairs)} 对")
    if missing:
        warn(f"待测目录里有 {len(missing)} 个文件找不到同名参考（已跳过），例如: {missing[:3]}")
    if ref_only:
        info(f"参考目录里有 {len(ref_only)} 个文件没有对应待测文件（已忽略）")
    if not pairs:
        die("没有任何可配对的文件：请确认两边文件名（不含扩展名）一致")
    if limit:
        pairs = pairs[:limit]
        info(f"--limit {limit}：只处理前 {len(pairs)} 对")
    return pairs


# --------------------------------------------------------------------------- #
# 结果输出
# --------------------------------------------------------------------------- #
class Progress:
    """极简进度条：每 10% 打一行，重定向到日志文件时也不会刷屏。"""

    def __init__(self, total: int, every_pct: int = 10):
        self.total = max(total, 1)
        self.step = max(1, int(self.total * every_pct / 100))
        self.t0 = None

    def __enter__(self):
        import time

        self.t0 = time.time()
        return self

    def update(self, i: int) -> None:
        if i % self.step == 0 or i == self.total:
            pct = 100.0 * i / self.total
            print(f"      进度 {i}/{self.total} ({pct:5.1f}%)", flush=True)

    def __exit__(self, *exc):
        import time

        if self.t0 is not None:
            info(f"耗时 {time.time() - self.t0:.1f} 秒")


def write_csv(path: Path | str, rows: list[dict], fieldnames: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: Excel 打开中文不乱码
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    ok(f"明细已写入 {path}")


def write_summary(
    path: Path | str,
    metric: str,
    values: list[float],
    extra: dict | None = None,
) -> dict:
    """算 mean/std/min/max，写一份 summary CSV，并在终端打印。"""
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    summary = {
        "metric": metric,
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()) if arr.size else float("nan"),
        "max": float(arr.max()) if arr.size else float("nan"),
    }
    if extra:
        summary.update(extra)

    print()
    print(f"===== {metric} 汇总 =====")
    print(f"  样本数 : {summary['n']}")
    print(f"  均值   : {summary['mean']:.4f}")
    print(f"  标准差 : {summary['std']:.4f}")
    print(f"  最小/最大: {summary['min']:.4f} / {summary['max']:.4f}")
    if extra:
        for k, v in extra.items():
            print(f"  {k}: {v}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)
    ok(f"汇总已写入 {path}")
    return summary
