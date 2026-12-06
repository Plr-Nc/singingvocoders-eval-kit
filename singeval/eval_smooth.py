#!/usr/bin/env python
"""频谱过平滑：与高频伪影正交的另一个失效模式。

⚠ v1.1 未纳入 run_eval
----------------------
裁定为"不进论文正文"：在 4 条示例上**没有信号**（动态范围比 −0.09 dB、
调制深度比 −0.06 dB，都接近 0）。这可能是这批声码器确实不过平滑，也可能是
指标不够灵敏——4 条样本分辨不了。脚本保留、仍可直接运行，等有更多数据
（尤其是不同架构的声码器）再评估是否值得报。

为什么需要
----------
一个声码器可以高频很干净（Δgap≈0）却整体发闷——它把频谱的时域起伏抹平了。
HFDiag 测不到这个维度。本脚本测两件事，都是"待测相对参考还剩多少起伏"：

1. `var_ratio_db`：各频带对数能量在时间上的方差之比（dB）。
   < 0 = 待测的动态范围被压缩 = 过平滑。
2. `mod_ratio_db`：各频带相邻帧对数能量变化量（调制深度）之比（dB）。
   < 0 = 细节的快速起伏被抹掉。

两者区别：方差看"整体起伏还剩多少"，调制深度看"快速变化还剩多少"。
一个只做了时间平滑的模型，`mod_ratio_db` 会比 `var_ratio_db` 更负。

怎么读
------
· `var_ratio_db` ≈ 0 且 `mod_ratio_db` ≈ 0 → 没有过平滑
· `var_ratio_db` 明显为负 → 动态被压缩（发闷、缺少表现力）
· 只看某频段可加 --band-lo/--band-hi（默认 100–8000 Hz）

局限
----
· 方差对电平整体缩放不敏感（先扣了各带均值），但对**静音段长度**敏感：
  参考里有长静音、待测里没有时，方差会不可比。先看 `frames_used`。
· 这是统计量，不定位具体时刻。

用法
----
    python singeval/eval_smooth.py --ref 参考目录 --deg 待测目录 -o smooth.csv
    python singeval/eval_smooth.py --ref X --deg X -o self.csv   # 应全 0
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
    from .eval_hfdiag import stft_mag
    from .hf_common import add_args, hann, load_pair, params_str
except ImportError:
    from common import Progress, die, fix_stdio, ok, pair_files, warn, write_csv, write_summary
    from eval_hfdiag import stft_mag
    from hf_common import add_args, hann, load_pair, params_str

fix_stdio()

FIELDS = ["file", "var_ratio_db", "mod_ratio_db", "var_ref_db", "var_deg_db",
          "mod_ref_db", "mod_deg_db", "frames_used", "n_bands",
          "lag_ms", "lag_status", "params"]
NON_NUMERIC_FIELDS = ("file", "lag_status", "params")


def band_edges(lo, hi, n):
    """对数等距的 n 个频带边界。"""
    return np.geomspace(lo, hi, n + 1)


def band_db(x, a):
    """(bands, frames) 各带对数能量 dB，及全带帧总能量。"""
    mag = stft_mag(x, a.n_fft, a.hop, hann(a.n_fft))
    freqs = np.fft.rfftfreq(a.n_fft, 1.0 / a.sr)
    edges = band_edges(a.band_lo, a.band_hi, a.n_bands)
    out = []
    for i in range(a.n_bands):
        i0 = int(np.searchsorted(freqs, edges[i]))
        i1 = int(np.searchsorted(freqs, edges[i + 1]))
        if i1 <= i0:
            out.append(np.full(mag.shape[1], np.nan))
            continue
        out.append(10 * np.log10(np.sum(mag[i0:i1] ** 2, axis=0) + 1e-20))
    return np.asarray(out), np.sum(mag ** 2, axis=0)


def _ratio(db_r, db_d):
    """逐带求 var / 调制深度之比（dB），返回中位。"""
    ok_b = np.isfinite(db_r).all(axis=1) & np.isfinite(db_d).all(axis=1)
    if ok_b.sum() < 3 or db_r.shape[1] < 2:
        return float("nan"), float("nan"), float("nan")
    vr = np.var(db_r[ok_b], axis=1)
    vd = np.var(db_d[ok_b], axis=1)
    mr = np.std(np.diff(db_r[ok_b], axis=1), axis=1)
    md = np.std(np.diff(db_d[ok_b], axis=1), axis=1)
    # vr/vd 是方差(dB^2 -> 10*log10)，而 mr/md 是标准差(dB -> 20*log10 才同量纲)
    return (float(np.median(10 * np.log10((vd + 1e-12) / (vr + 1e-12)))),
            float(np.median(20 * np.log10((md + 1e-12) / (mr + 1e-12)))),
            float(np.median(vr)), float(np.median(vd)),
            float(np.median(mr)), float(np.median(md)))


def smooth_one(ref_path, deg_path, a):
    ref, deg, lag = load_pair(ref_path, deg_path, a, truncate=True)
    br, er = band_db(ref, a)
    bd, _ = band_db(deg, a)
    nf = min(br.shape[1], bd.shape[1])
    br, bd, er = br[:, :nf], bd[:, :nf], er[:nf]
    # 过滤静音帧（<-40 dB 相对峰值），防止静音-发声 100+ dB 跳变淹没有声段平滑细节
    peak = float(np.max(er)) if er.size else 0.0
    if peak > 0:
        active = er >= peak * 1e-4
        br, bd = br[:, active], bd[:, active]
    n_active = br.shape[1]
    if n_active < 20:
        raise RuntimeError(f"有效有声帧不足（{n_active} 帧）")
    res = _ratio(br, bd)
    if len(res) == 3:
        raise RuntimeError("有效频带不足")
    var_ratio, mod_ratio, vr, vd, mr, md = res
    return dict(file=Path(deg_path).name,
                var_ratio_db=round(var_ratio, 4), mod_ratio_db=round(mod_ratio, 4),
                var_ref_db=round(vr, 4), var_deg_db=round(vd, 4),
                mod_ref_db=round(mr, 4), mod_deg_db=round(md, 4),
                frames_used=int(n_active), n_bands=int(a.n_bands),
                lag_ms=lag["lag_ms"], lag_status=lag["lag_status"],
                params=params_str(a, band=f"{a.band_lo:g}-{a.band_hi:g}Hz", bands=a.n_bands))


def main():
    ap = argparse.ArgumentParser(description="频谱过平滑：动态范围与调制深度之比")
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
                rows.append(smooth_one(r, d, a))
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {Path(d).name}: {e}")
            prog.update(i)
    if not rows:
        die("没有文件计算成功")

    out = Path(a.out) if a.out else Path("smooth.csv")
    write_csv(out, rows, FIELDS)
    vals = [r["var_ratio_db"] for r in rows]
    with redirect_stdout(StringIO()):
        write_summary(out.with_name(out.stem + "_summary.csv"), "var_ratio_dB", vals,
                      extra={"metric": "var_ratio_dB", "n": len(vals),
                             "params": rows[0]["params"],
                             "note": "负=过平滑；两列都接近 0 表示无过平滑"})
    v = float(np.median(vals))
    m = float(np.median([r["mod_ratio_db"] for r in rows]))
    print(f"\n{'='*56}")
    print(f"  动态范围比（中位）: {v:+.2f} dB  "
          + ("→ 过平滑" if v < -1.5 else "→ 动态保持"))
    print(f"  调制深度比（中位）: {m:+.2f} dB  "
          + ("→ 快速细节被抹掉" if m < -1.5 else "→ 细节保持"))
    print(f"{'='*56}")
    ok(f"处理完成：{len(rows)}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
