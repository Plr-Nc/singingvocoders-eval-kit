#!/usr/bin/env python
"""固定频率窄带伪影检测（LTAS 里持续存在的尖锐窄峰）。

背景
----
上采样声码器的高频伪影有两条独立的架构级来源：
  1) 非线性激活把谐波折叠回半采样率以下 → 宽带混叠噪声
  2) ConvTranspose 把低频内容镜像进高频带，并可能叠加固定频率的窄带音
HFDiag 的 Δharm/Δgap 是能量比，两条来源都只读成"空隙被填充"，无法归因。
本脚本专门找"频率固定、时间持续、ref 里没有"的窄带音。

⚠ 它能检出这类伪影，但**不能唯一归因到 ConvTranspose**。真实 40 对实测：
同一首歌在两个不同声码器系统（local4000 / pretrained）上检出的频率几乎
完全一致（美若黎明 4091.31 Hz 两边相同、你的爱 11617.16 Hz 两边相同），
说明这些窄带音更可能来自两个系统**共有的上游环节**（特征/分析管线），
而非某个解码器架构专有。要归因到具体模块，仍需对照不同架构的对照实验。

判据（为什么不会把正常谐波误判成振铃音）
----------------------------------------
正常谐波虽然也是窄带持续音，但**频率随音高移动**——不同音符的谐波在长时
平均谱（LTAS）里会互相平均掉，只留下平滑包络。固定频率的振铃音则会在 LTAS
里留成一个尖锐窄峰。所以：
  · 在 deg 的 LTAS 上找"相对局部中位数超出最多"的窄峰（半高宽 ≤ --max-width-bin）
  · 要求该峰在时间上稳定：出现过它的 1 秒块占比 ≥ --min-stability
  · 用 ref 的同一 bin 做对照，输出 deg 相对 ref 的超出量
三条同时满足才报 `ring_found=1`。

局限
----
· 只能检出**频率固定**的伪影；宽带混叠见 eval_alias.py。
· 幅度接近噪声底时不稳定，`ring_excess_db` 低于 3 dB 的行不要引用。
· 门限已在真实 40 对（ref vs local4000 / pretrained 各 20）上标定。
  选峰改为「先筛窄峰再取最大」后：`ring_excess_db` 中位 7.43 dB，
  6/7/8/10 dB 分别检出 **33 / 24 / 17 / 6 每 40**。
  所有检出峰的 `ring_ref_excess_db` ≤ +1.02（ref 该处没有峰）。
· **excess 高不等于能归因**：40 对里 15 首两个系统都检出，其中只有 6 首
  检出频率相差 <200 Hz（4091.3 / 6018.5 / 13576.7 Hz 等）——
  跨系统频率一致才是真伪影的强证据。报数前建议用两个系统交叉确认。
· 判据不能区分"哪个模块引入"，只能告诉你"这里有固定频率的新增窄带音"。

用法
----
    python singeval/eval_ring.py --ref 参考目录 --deg 待测目录 -o ring.csv
    python singeval/eval_ring.py --ref X --deg X -o self.csv      # 自检应全 0
"""
from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

try:
    from .common import Progress, die, fix_stdio, ok, pair_files, warn, write_csv, write_summary
    from .hf_common import add_args, hann, load_pair, params_str, stft_mag
except ImportError:
    from common import Progress, die, fix_stdio, ok, pair_files, warn, write_csv, write_summary
    from hf_common import add_args, hann, load_pair, params_str, stft_mag

fix_stdio()

FIELDS = ["file", "ring_found", "ring_freq_hz", "ring_excess_db", "ring_stability",
          "ring_width_bin", "ring_ref_excess_db", "ring_deg_excess_db",
          "frames_total", "lag_ms", "lag_status", "params"]
NON_NUMERIC_FIELDS = ("file", "lag_status", "params")


def ltas(x, n_fft, hop, sr):
    """长时平均功率谱（线性），返回 (freqs, power, mag)。"""
    win = hann(n_fft)
    mag = stft_mag(x, n_fft, hop, win)
    return np.fft.rfftfreq(n_fft, 1.0 / sr), np.mean(mag ** 2, axis=1), mag


def local_excess(power, half):
    """每个 bin 相对其局部中位数（±half 个 bin）的超出量，dB。"""
    p_db = 10 * np.log10(power + 1e-20)
    pad = np.pad(p_db, (half, half), mode="edge")
    med = np.array([np.median(pad[i:i + 2 * half + 1]) for i in range(p_db.size)])
    return p_db - med


def peak_width(excess, idx):
    """峰在 -3 dB 处的全宽（bin）。"""
    thr = excess[idx] - 3.0
    lo = idx
    while lo > 0 and excess[lo - 1] >= thr:
        lo -= 1
    hi = idx
    while hi < excess.size - 1 and excess[hi + 1] >= thr:
        hi += 1
    return hi - lo + 1


def block_stability(mag_r, mag_d, sr, hop, k, half, block_s=1.0, min_block_excess_db=3.0):
    """该频率的窄带突出度在多少比例的 1 秒块里持续出现。

    旧版曾用 `blocks > median(band) * 2` 比较同一 bin 的块均值与帧中位数，
    导致“幅值恒定”的真实振铃音（均值≈中位数）稳定度算成 0.0 被漏报，
    而普通起伏人声（均值>2×中位数）反而不筛选。
    现改为在每个 1 秒块内算 bin k 相对自身局部谱中位数的突出度，并与 ref 同块比对。
    """
    nf = min(mag_r.shape[1], mag_d.shape[1])
    if nf == 0:
        return 0.0
    per_block = max(1, int(round(block_s * sr / hop)))
    nb = nf // per_block
    blocks = [(0, nf)] if nb == 0 else [(b * per_block, (b + 1) * per_block) for b in range(nb)]
    lo = max(0, k - half)
    hi = min(mag_d.shape[0], k + half + 1)
    kk = k - lo
    min_deg = min_block_excess_db * 0.5
    hits = []
    for b0, b1 in blocks:
        pd_b = np.mean(mag_d[lo:hi, b0:b1] ** 2, axis=1)
        pr_b = np.mean(mag_r[lo:hi, b0:b1] ** 2, axis=1)
        ex_d = 10 * np.log10(pd_b[kk] + 1e-20) - float(np.median(10 * np.log10(pd_b + 1e-20)))
        ex_r = 10 * np.log10(pr_b[kk] + 1e-20) - float(np.median(10 * np.log10(pr_b + 1e-20)))
        hits.append(((ex_d - ex_r) >= min_block_excess_db) and (ex_d >= min_deg))
    return float(np.mean(hits))


def ring_one(ref_path, deg_path, a):
    ref, deg, lag = load_pair(ref_path, deg_path, a, truncate=True)
    fr, pr, mag_r = ltas(ref, a.n_fft, a.hop, a.sr)
    _, pd, mag_d = ltas(deg, a.n_fft, a.hop, a.sr)
    n_frames = int(min(mag_r.shape[1], mag_d.shape[1]))
    i0 = int(np.searchsorted(fr, a.search_lo))
    i1 = int(np.searchsorted(fr, a.search_hi))
    half = max(4, int(round(a.local_hz / (a.sr / a.n_fft))))
    block_thr = min(3.0, 0.5 * a.min_excess_db)
    min_deg_ex = getattr(a, "min_deg_excess_db", 3.0)

    ex_d = local_excess(pd, half)
    ex_r = local_excess(pr, half)
    seg = np.nan_to_num(ex_d[i0:i1], nan=-np.inf)
    if seg.size < 8 or not np.any(np.isfinite(seg)):
        return None

    # 先筛窄峰、再取最大 —— 原先是 argmax 之后再筛，会导致
    # "5.5 dB 的宽包络隆起"挡住"4.5 dB / 100% 稳定的窄振铃音"，
    # 宽峰把真正的窄峰掩护掉。判据一条没松，只是换了筛选顺序。
    idxs, _ = find_peaks(seg)
    if idxs.size == 0:
        idxs = np.array([int(np.argmax(seg))])
    cands = []
    for ii in idxs:
        k = int(ii) + i0
        ex = float(ex_d[k] - ex_r[k])
        w = peak_width(ex_d, k)
        if ex >= a.min_excess_db and ex_d[k] >= min_deg_ex and w <= a.max_width_bin:
            cands.append((k, ex, w))
    cands.sort(key=lambda t: -t[1])
    best = None
    for k, ex, w in cands[:8]:
        st = block_stability(mag_r, mag_d, a.sr, a.hop, k, half, min_block_excess_db=block_thr)
        if st >= a.min_stability and (best is None or ex > best[1]):
            best = (k, ex, w, st)

    if best is not None:
        k, excess, width, stab = best
        found = 1
    else:
        # 没检出时也报一个诊断用的最强原始峰（它可能是宽包络，不能算振铃音）
        k = int(np.argmax(seg)) + i0
        excess = float(ex_d[k] - ex_r[k])
        width = peak_width(ex_d, k)
        stab = block_stability(mag_r, mag_d, a.sr, a.hop, k, half, min_block_excess_db=block_thr)
        found = 0
    return dict(file=Path(deg_path).name, ring_found=found,
                ring_freq_hz=round(float(fr[k]), 2), ring_excess_db=round(excess, 4),
                ring_stability=round(stab, 4), ring_width_bin=int(width),
                ring_ref_excess_db=round(float(ex_r[k]), 4),
                ring_deg_excess_db=round(float(ex_d[k]), 4),
                frames_total=n_frames, lag_ms=lag["lag_ms"],
                lag_status=lag["lag_status"],
                params=params_str(a, search=f"{a.search_lo:g}-{a.search_hi:g}Hz",
                                  local=f"{a.local_hz:g}Hz", minexcess=f"{a.min_excess_db:g}dB",
                                  mindeg=f"{min_deg_ex:g}dB", maxwidth=a.max_width_bin,
                                  minstab=f"{a.min_stability:g}"))


def main():
    ap = argparse.ArgumentParser(description="固定频率振铃音检测（ConvTranspose 伪影指纹）")
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", help="明细 CSV 路径")
    ap.add_argument("--search-lo", type=float, default=2000.0, help="搜索下限 Hz，默认 2000")
    ap.add_argument("--search-hi", type=float, default=16000.0, help="搜索上限 Hz，默认 16000")
    ap.add_argument("--local-hz", type=float, default=200.0,
                    help="局部中位数窗口半宽（Hz），默认 200")
    ap.add_argument("--min-excess-db", type=float, default=6.0,
                    help="判定为振铃音的最小超出量（相对 ref），默认 6 dB")
    ap.add_argument("--min-deg-excess-db", type=float, default=3.0,
                    help="deg 自身局部突出度下限，防止 ref 凹陷造成虚高，默认 3 dB")
    ap.add_argument("--max-width-bin", type=int, default=4,
                    help="窄峰 -3 dB 全宽上限（bin），默认 4")
    ap.add_argument("--min-stability", type=float, default=0.5,
                    help="峰在 1 秒块中出现的最小占比，默认 0.5")
    add_args(ap, max_dur=False)
    # 本脚本要全文件做 LTAS 平均（截断会削弱"固定频率"的统计意义），
    # 所以默认不截断；但全文件 STFT 在 5 分钟音频上约 0.85 GB，
    # 长音频请用 --max-dur 封顶（0 = 不截断，默认）。
    ap.add_argument("--max-dur", type=float, default=0.0,
                    help="截断时长（秒），0=不截断（默认）。长音频建议设 60")
    a = ap.parse_args()

    pairs = pair_files(a.ref, a.deg, limit=a.limit)
    rows = []
    with Progress(len(pairs)) as prog:
        for i, (r, d) in enumerate(pairs, 1):
            try:
                row = ring_one(r, d, a)
                if row:
                    rows.append(row)
                else:
                    warn(f"跳过 {Path(d).name}: 搜索频段内无有效谱（--search-lo/--search-hi 太窄？）")
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {Path(d).name}: {e}")
            prog.update(i)
    if not rows:
        die("没有文件计算成功")

    out = Path(a.out) if a.out else Path("ring.csv")
    write_csv(out, rows, FIELDS)
    ex = [r["ring_excess_db"] for r in rows]
    found_ex = [r["ring_excess_db"] for r in rows if r["ring_found"]]
    with redirect_stdout(StringIO()):
        write_summary(out.with_name(out.stem + "_summary.csv"),
                      "ring_excess_dB", ex,
                      extra={"metric": "ring_excess_dB", "n": len(ex),
                             "ring_found": sum(r["ring_found"] for r in rows),
                             "ring_excess_median": round(float(np.median(ex)), 4),
                             "ring_excess_found_median": round(float(np.median(found_ex)), 4) if found_ex else float("nan"),
                             "params": rows[0]["params"],
                             "note": "ring_found=1 才算检出固定频率振铃音；"
                                     "ring_excess_db<3dB 的行不要引用"})
    n_found = sum(r["ring_found"] for r in rows)
    print(f"\n{'='*54}")
    print(f"  检出固定频率振铃音：{n_found}/{len(rows)} 个文件")
    if n_found:
        hit = [r for r in rows if r["ring_found"]]
        top = max(hit, key=lambda r: r["ring_excess_db"])
        print(f"  最强：{top['file']}  {top['ring_freq_hz']:.1f} Hz  "
              f"+{top['ring_excess_db']:.2f} dB  稳定度 {top['ring_stability']:.2f}")
    print("  ⚠ 门限按真实 40 对标定：6 dB→33/40，8 dB→17/40，10 dB→6/40；跨系统频率一致才是强证据")
    print(f"{'='*54}")
    ok(f"处理完成：{len(rows)}/{len(pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
