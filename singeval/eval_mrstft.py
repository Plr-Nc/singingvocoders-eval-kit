#!/usr/bin/env python
"""MR-STFT（多分辨率短时傅里叶谱失真）+ 全频段分段偏差（覆盖 16–22.05 kHz 盲区）。

为什么需要
----------
1. HFDiag 专注 3–5 kHz（谐波/空隙结构拆解），但 4.5 kHz 以上谐波结构趋于消失；
2. 现有 LSD 若按子带切片后再算地板（band-relative），6 kHz 以上会因地板高度差出现
   符号反转（见《论文草稿》§1.2）；
3. 改进声码器（AMP / MRD / MS-SB-CQT）直接作用于 5.5–22.05 kHz，需要一套全带通用
   谱指标与物理对齐的分段统计，且显式使用**全带帧峰值**作参考地板。

指标说明
--------
· `mrstft_sc`：多分辨率（默认 n_fft=512/1024/2048）谱收敛度（Spectral Convergence）均值
· `mrstft_mag_l1`：多分辨率对数幅度谱 L1 距离均值（自然对数，固定全带帧峰值 -80 dB 地板）
· 四段物理分区（n_fft=2048，hop=512，固定全带帧峰值 -60 dB 地板，单位 dB）：
    - `0–2756 Hz`：MiniNSF 激励奈奎斯特以下
    - `2756–5500 Hz`：激励奈奎斯特以上第一倍频程（HFDiag 核心区）
    - `5500–16000 Hz`：输入 mel 覆盖的高频段
    - `16000–22050 Hz`：输入 mel 截止（16 kHz）之后的**输入盲区**（仅损失 mel 可见）
  每段均输出 `*_lsd_db`（无符号谱距离）与 `*_energy_db`（带符号总能量偏差，正=比参考更响）。

用法
----
    python singeval/eval_mrstft.py --ref 参考目录 --deg 待测目录 -o mrstft.csv
    python singeval/eval_mrstft.py --ref X --deg X -o self.csv   # 自检应全 0.000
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
    from .hf_common import add_args, hann, load_pair, params_str, stft_mag
except ImportError:
    from common import Progress, die, fix_stdio, ok, pair_files, warn, write_csv, write_summary
    from hf_common import add_args, hann, load_pair, params_str, stft_mag

fix_stdio()

RESOLUTIONS = ((512, 128), (1024, 256), (2048, 512))
SUBBANDS = (
    ("0_2756", 0.0, 2756.0),
    ("2756_5500", 2756.0, 5500.0),
    ("5500_16000", 5500.0, 16000.0),
    ("16000_22050", 16000.0, 22050.0),
)

FIELDS = [
    "file",
    "mrstft_sc",
    "mrstft_mag_l1",
    "subband_0_2756_lsd_db",
    "subband_2756_5500_lsd_db",
    "subband_5500_16000_lsd_db",
    "subband_16000_22050_lsd_db",
    "subband_0_2756_energy_db",
    "subband_2756_5500_energy_db",
    "subband_5500_16000_energy_db",
    "subband_16000_22050_energy_db",
    "level_db",
    "frames_used",
    "frames_total",
    "lag_ms",
    "lag_status",
    "params",
]
NON_NUMERIC_FIELDS = ("file", "lag_status", "params")


def _active_frames(mr: np.ndarray, silence_db: float) -> np.ndarray:
    energy = np.sum(mr ** 2, axis=0)
    peak = float(np.max(energy)) if energy.size else 0.0
    if peak <= 0.0:
        return np.zeros(energy.shape, dtype=bool)
    thr = peak * (10.0 ** (silence_db / 10.0))
    return energy >= thr


def mrstft_one(ref_path, deg_path, a) -> dict:
    ref, deg, lag = load_pair(ref_path, deg_path, a, truncate=True)
    name = Path(deg_path).name
    rms_r = float(np.sqrt(np.mean(ref ** 2))) if ref.size else 0.0
    rms_d = float(np.sqrt(np.mean(deg ** 2))) if deg.size else 0.0
    level = 20.0 * np.log10(rms_d / rms_r) if rms_r > 0 and rms_d > 0 else float("nan")

    sc_list: list[float] = []
    l1_list: list[float] = []
    sub_lsd = {tag: float("nan") for tag, _, _ in SUBBANDS}
    sub_eng = {tag: float("nan") for tag, _, _ in SUBBANDS}
    frames_used = 0
    frames_total = 0

    for n_fft, hop in RESOLUTIONS:
        win = hann(n_fft)
        mr = stft_mag(ref, n_fft, hop, win)
        md = stft_mag(deg, n_fft, hop, win)
        nf = min(mr.shape[1], md.shape[1])
        mr, md = mr[:, :nf], md[:, :nf]
        keep = _active_frames(mr, a.silence_db)
        if not np.any(keep):
            continue
        mr_a = mr[:, keep]
        md_a = md[:, keep]
        norm_r = float(np.linalg.norm(mr_a))
        if norm_r > 0:
            sc_list.append(float(np.linalg.norm(mr_a - md_a) / norm_r))
        # 全带帧峰值地板：保证各频率段比较采用统一物理下限，不随子带能量坍塌
        full_peak = mr_a.max(axis=0)
        floor_mr = np.maximum(1e-8, full_peak * (10.0 ** (a.mr_floor_db / 20.0)))[None, :]
        l1_list.append(float(np.mean(np.abs(np.log(np.maximum(mr_a, floor_mr)) - np.log(np.maximum(md_a, floor_mr))))))

        if n_fft == 2048:
            frames_used = int(keep.sum())
            frames_total = int(nf)
            freqs = np.fft.rfftfreq(n_fft, 1.0 / a.sr)
            floor_sub = np.maximum(1e-8, full_peak * (10.0 ** (a.subband_floor_db / 20.0)))[None, :]
            lr_full = 20.0 * np.log10(np.maximum(mr_a, floor_sub))
            ld_full = 20.0 * np.log10(np.maximum(md_a, floor_sub))
            for tag, lo, hi in SUBBANDS:
                if lo >= a.sr / 2.0:
                    continue
                if hi >= a.sr / 2.0:
                    sel = (freqs >= lo) & (freqs <= a.sr / 2.0)
                else:
                    sel = (freqs >= lo) & (freqs < hi)
                if not np.any(sel):
                    continue
                per_frame = np.sqrt(np.mean((lr_full[sel] - ld_full[sel]) ** 2, axis=0))
                sub_lsd[tag] = float(np.mean(per_frame))
                er_b = float(np.sum(mr_a[sel] ** 2))
                ed_b = float(np.sum(md_a[sel] ** 2))
                if er_b > 0 and ed_b > 0:
                    sub_eng[tag] = float(10.0 * np.log10(ed_b / er_b))

    p_str = params_str(
        a,
        res="512-1024-2048",
        sil=f"{a.silence_db:g}dB",
        mrfloor=f"{a.mr_floor_db:g}dB",
        subfloor=f"{a.subband_floor_db:g}dB",
    )
    if not sc_list:
        warn(f"{name}: 整段静音或无有效帧，MR-STFT 记为 NaN")
    return {
        "file": name,
        "mrstft_sc": round(float(np.mean(sc_list)), 6) if sc_list else float("nan"),
        "mrstft_mag_l1": round(float(np.mean(l1_list)), 6) if l1_list else float("nan"),
        "subband_0_2756_lsd_db": round(sub_lsd["0_2756"], 4) if np.isfinite(sub_lsd["0_2756"]) else float("nan"),
        "subband_2756_5500_lsd_db": round(sub_lsd["2756_5500"], 4) if np.isfinite(sub_lsd["2756_5500"]) else float("nan"),
        "subband_5500_16000_lsd_db": round(sub_lsd["5500_16000"], 4) if np.isfinite(sub_lsd["5500_16000"]) else float("nan"),
        "subband_16000_22050_lsd_db": round(sub_lsd["16000_22050"], 4) if np.isfinite(sub_lsd["16000_22050"]) else float("nan"),
        "subband_0_2756_energy_db": round(sub_eng["0_2756"], 4) if np.isfinite(sub_eng["0_2756"]) else float("nan"),
        "subband_2756_5500_energy_db": round(sub_eng["2756_5500"], 4) if np.isfinite(sub_eng["2756_5500"]) else float("nan"),
        "subband_5500_16000_energy_db": round(sub_eng["5500_16000"], 4) if np.isfinite(sub_eng["5500_16000"]) else float("nan"),
        "subband_16000_22050_energy_db": round(sub_eng["16000_22050"], 4) if np.isfinite(sub_eng["16000_22050"]) else float("nan"),
        "level_db": round(level, 4) if np.isfinite(level) else float("nan"),
        "frames_used": frames_used,
        "frames_total": frames_total,
        "lag_ms": lag["lag_ms"],
        "lag_status": lag["lag_status"],
        "params": p_str,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="MR-STFT 多分辨率谱失真与 0–22.05 kHz 分段偏差")
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", help="明细 CSV 路径")
    ap.add_argument("--silence-db", type=float, default=-60.0, help="有效帧门限（相对参考峰值 dB），默认 -60")
    ap.add_argument("--mr-floor-db", type=float, default=-80.0, help="MR-STFT 全带帧峰值地板 dB，默认 -80")
    ap.add_argument("--subband-floor-db", type=float, default=-60.0, help="分段 LSD 全带帧峰值地板 dB，默认 -60")
    add_args(ap, max_dur=False)
    ap.add_argument("--max-dur", type=float, default=0.0, help="截断时长（秒），0=全曲（默认）")
    a = ap.parse_args()

    pairs = pair_files(a.ref, a.deg, limit=a.limit)
    rows: list[dict] = []
    with Progress(len(pairs)) as prog:
        for i, (r, d) in enumerate(pairs, 1):
            try:
                rows.append(mrstft_one(r, d, a))
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {Path(d).name}: {e}")
            prog.update(i)
    if not rows:
        die("没有文件计算成功")

    out = Path(a.out) if a.out else Path("mrstft.csv")
    write_csv(out, rows, FIELDS)

    def _med(col: str) -> float:
        vals = [r[col] for r in rows if np.isfinite(r[col])]
        return round(float(np.median(vals)), 6) if vals else float("nan")

    valid_l1 = [r["mrstft_mag_l1"] for r in rows if np.isfinite(r["mrstft_mag_l1"])]
    extra = {
        "metric": "mrstft_mag_l1",
        "n": len(valid_l1),
        "mrstft_sc_median": _med("mrstft_sc"),
        "mrstft_mag_l1_median": _med("mrstft_mag_l1"),
        "subband_0_2756_lsd_median": _med("subband_0_2756_lsd_db"),
        "subband_2756_5500_lsd_median": _med("subband_2756_5500_lsd_db"),
        "subband_5500_16000_lsd_median": _med("subband_5500_16000_lsd_db"),
        "subband_16000_22050_lsd_median": _med("subband_16000_22050_lsd_db"),
        "subband_0_2756_energy_median": _med("subband_0_2756_energy_db"),
        "subband_2756_5500_energy_median": _med("subband_2756_5500_energy_db"),
        "subband_5500_16000_energy_median": _med("subband_5500_16000_energy_db"),
        "subband_16000_22050_energy_median": _med("subband_16000_22050_energy_db"),
        "params": rows[0]["params"],
        "note": "全带帧峰值固定地板；sc/l1/lsd 越小越好，energy_db 带符号(正=比参考亮/填得多)",
    }
    with redirect_stdout(StringIO()):
        write_summary(out.with_name(out.stem + "_summary.csv"), "mrstft_mag_l1", valid_l1, extra=extra)

    print(f"\n{'='*64}")
    print(f"  MR-STFT（中位）: SC={extra['mrstft_sc_median']:.4f}   Mag-L1={extra['mrstft_mag_l1_median']:.4f}")
    print("  分段偏差（全带固定地板，中位）：")
    for tag, lo, hi in SUBBANDS:
        lsd_v = extra[f"subband_{tag}_lsd_median"]
        eng_v = extra[f"subband_{tag}_energy_median"]
        lsd_s = f"{lsd_v:6.3f} dB" if np.isfinite(lsd_v) else "      —"
        eng_s = f"{eng_v:+7.3f} dB" if np.isfinite(eng_v) else "       —"
        print(f"    {lo:>5.0f}-{hi:<5.0f} Hz : LSD={lsd_s}   能量差={eng_s}")
    print(f"{'='*64}")
    ok(f"处理完成：{len(valid_l1)}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
