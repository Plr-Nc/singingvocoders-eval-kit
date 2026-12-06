#!/usr/bin/env python
"""时间结构：伪影在什么时候出现。

为什么需要
----------
HFDiag 只给文件级中位数 + 滑窗 p25，说不出"伪影集中在起音"还是"集中在长音"。
这两者对改进模型的指向完全不同：起音伪影通常是瞬态/激励问题，长音伪影通常是
稳态频谱建模问题。本脚本把逐帧 ΔHRR 序列拿出来做两件事：

1. 定位最差 50 ms：报数值、时刻、以及该时刻是否落在起音上
2. 起音 vs 稳态：分别求 ΔHRR 均值，给出 `onset_minus_sustain_db`

起音判据
--------
默认用**参考的全带能量**（可用 `--onset-band band` 切回 3–5 kHz），短时能量比
--rise-ms（默认 40 ms）之前上升超过 --rise-db（默认 6 dB）。用参考全带能量可避免
3–5 kHz 有效帧太少（仅 4–7 帧）导致起音均值剧烈抖动，也不受待测伪影干扰。

怎么读
------
· `worst_50ms_db` 远低于 `onset_mean_db`/`sustain_mean_db` → 伪影是局部的，
  值得去看那个时刻的频谱
· `onset_minus_sustain_db` 明显为负 → 伪影集中在起音（瞬态问题）
· 明显为正 → 伪影集中在长音（稳态频谱问题）
· 两者都接近 0 → 伪影是均匀的，时间结构不提供额外信息

用法
----
    python singeval/eval_hftime.py --ref 参考目录 --deg 待测目录 -o hftime.csv
    python singeval/eval_hftime.py --ref X --deg X -o self.csv   # 自检应全 0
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
    from .hf_common import (
        add_args,
        frame_deltas_from_stft,
        frame_time,
        hann,
        load_pair,
        onset_mask,
        params_str,
        stft_mag,
    )
except ImportError:
    from common import Progress, die, fix_stdio, ok, pair_files, warn, write_csv, write_summary
    from hf_common import (
        add_args,
        frame_deltas_from_stft,
        frame_time,
        hann,
        load_pair,
        onset_mask,
        params_str,
        stft_mag,
    )

fix_stdio()

FIELDS = ["file", "worst_50ms_db", "worst_50ms_at_s", "worst_50ms_is_onset",
          "onset_mean_db", "sustain_mean_db", "onset_minus_sustain_db",
          "onset_frames", "sustain_frames", "frames_used",
          "lag_ms", "lag_status", "params"]
NON_NUMERIC_FIELDS = ("file", "lag_status", "params")


def _mean(v):
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else float("nan")


def hftime_one(ref_path, deg_path, a):
    ref, deg, lag = load_pair(ref_path, deg_path, a)
    win = hann(a.n_fft)
    mr = stft_mag(ref, a.n_fft, a.hop, win)
    md = stft_mag(deg, a.n_fft, a.hop, win)
    nf = min(mr.shape[1], md.shape[1])
    mr, md = mr[:, :nf], md[:, :nf]
    dh, dg, _, er_band = frame_deltas_from_stft(mr, md, a)
    dhrr = dh - dg
    valid = np.isfinite(dhrr)
    nu = int(valid.sum())
    p_str = params_str(a, band=f"{a.band_lo:g}-{a.band_hi:g}Hz",
                       win=f"{a.win_ms:g}ms", rise=f"{a.rise_db:g}dB/{a.rise_ms:g}ms",
                       onsetband=a.onset_band)
    if nu < 5:
        warn(f"{Path(deg_path).name}: 有效帧不足（{nu}），记为 NaN")
        return dict(file=Path(deg_path).name,
                    worst_50ms_db=float("nan"), worst_50ms_at_s=float("nan"),
                    worst_50ms_is_onset=0,
                    onset_mean_db=float("nan"), sustain_mean_db=float("nan"),
                    onset_minus_sustain_db=float("nan"),
                    onset_frames=0, sustain_frames=0,
                    frames_used=nu, lag_ms=lag["lag_ms"], lag_status=lag["lag_status"],
                    params=p_str)
    t = frame_time(dhrr.size, a.hop, a.sr)
    er_onset = np.sum(mr ** 2, axis=0) if a.onset_band == "full" else er_band
    raw_on = onset_mask(er_onset, a.hop, a.sr, a.rise_db, a.rise_ms)
    on = raw_on & valid
    sus = (~raw_on) & valid

    wf = max(1, int(round(a.win_ms / 1000.0 * a.sr / a.hop)))
    worst, worst_at, worst_on = float("nan"), float("nan"), 0
    if dhrr.size >= wf:
        best = None
        for t0 in range(0, dhrr.size - wf + 1):
            seg = dhrr[t0:t0 + wf]
            g = np.isfinite(seg)
            if g.sum() < max(2, wf // 2):
                continue
            v = float(np.median(seg[g]))
            if best is None or v < best[0]:
                best = (v, t0)
        if best is not None:
            worst, t0 = best
            worst_at = float(t[t0])
            worst_on = int(bool(np.any(on[t0:t0 + wf])))

    om, sm = _mean(dhrr[on]), _mean(dhrr[sus])
    return dict(file=Path(deg_path).name,
                worst_50ms_db=worst, worst_50ms_at_s=round(worst_at, 4),
                worst_50ms_is_onset=worst_on,
                onset_mean_db=om, sustain_mean_db=sm,
                onset_minus_sustain_db=(om - sm) if np.isfinite(om) and np.isfinite(sm) else float("nan"),
                onset_frames=int(on.sum()), sustain_frames=int(sus.sum()),
                frames_used=nu, lag_ms=lag["lag_ms"], lag_status=lag["lag_status"],
                params=p_str)


def main():
    ap = argparse.ArgumentParser(description="HFDiag 时间结构：最差 50 ms 定位 + 起音/稳态对比")
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", help="明细 CSV 路径")
    ap.add_argument("--win-ms", type=float, default=50.0, help="定位窗长（毫秒），默认 50")
    ap.add_argument("--rise-db", type=float, default=6.0, help="起音判定的能量上升阈值 dB")
    ap.add_argument("--rise-ms", type=float, default=40.0, help="起音判定的回看时长 ms（默认 40）")
    ap.add_argument("--onset-band", choices=["full", "band"], default="full",
                    help="起音能量检测频段：full=全带（默认，稳定）；band=仅分析带内")
    add_args(ap)
    a = ap.parse_args()

    pairs = pair_files(a.ref, a.deg, limit=a.limit)
    rows = []
    with Progress(len(pairs)) as prog:
        for i, (r, d) in enumerate(pairs, 1):
            try:
                rows.append(hftime_one(r, d, a))
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {Path(d).name}: {e}")
            prog.update(i)
    if not rows:
        die("没有文件计算成功")

    out = Path(a.out) if a.out else Path("hftime.csv")
    write_csv(out, rows, FIELDS)
    worst_vals = [r["worst_50ms_db"] for r in rows if np.isfinite(r["worst_50ms_db"])]
    vals = [r["onset_minus_sustain_db"] for r in rows]
    fin = [v for v in vals if np.isfinite(v)]
    med = lambda k: round(float(np.nanmedian([r[k] for r in rows])), 4) if any(np.isfinite(r[k]) for r in rows) else float("nan")
    with redirect_stdout(StringIO()):
        write_summary(out.with_name(out.stem + "_summary.csv"),
                      "worst_50ms_dB", worst_vals,
                      extra={"metric": "worst_50ms_dB", "n": len(worst_vals),
                             "worst_50ms_median": round(float(np.median(worst_vals)), 4) if worst_vals else float("nan"),
                             "onset_mean_median": med("onset_mean_db"),
                             "sustain_mean_median": med("sustain_mean_db"),
                             "onset_minus_sustain_median": round(float(np.median(fin)), 4) if fin else float("nan"),
                             "params": rows[0]["params"],
                             "note": "onset_minus_sustain_db 负=集中起音；正=集中长音"})

    print(f"\n{'='*60}")
    print(f"  {'文件':<26}{'最差50ms':>10}{'时刻':>8}{'起音?':>6}{'起-稳':>9}")
    for r in rows:
        print(f"  {r['file'][:24]:<26}{r['worst_50ms_db']:>+10.3f}"
              f"{r['worst_50ms_at_s']:>7.2f}s{('是' if r['worst_50ms_is_onset'] else '否'):>6}"
              f"{r['onset_minus_sustain_db']:>+9.3f}")
    if not fin:
        print("\n  起音 − 稳态：全部文件都没有可比帧（起音或稳态帧数为 0），无法判断")
    else:
        d = float(np.median(fin))
        print(f"\n  起音 − 稳态 中位 {d:+.3f} dB（{len(fin)}/{len(rows)} 个文件可比）")
        if len(fin) < 8:
            print(f"  ⚠ 只有 {len(fin)} 个文件，中位数不稳：结论请看上面逐文件那一列，"
                  f"不要用这个中位下判断")
        else:
            print("  " + ("伪影集中在起音（瞬态问题）" if d < -0.3 else
                           "伪影集中在长音（稳态频谱问题）" if d > 0.3 else
                           "时间分布均匀，时间结构不提供额外信息"))
    print(f"{'='*60}")
    ok(f"处理完成：{len(rows)}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
