#!/usr/bin/env python
"""HFDiag（高频伪影量化与诊断）—— 逐文件计算，输出 CSV + 汇总。

定义（固定，写进文档）
----------------------
把分析频段拆成【谐波带】与【频谱空隙】，分别比对参考（正=生成比参考大）：

    Δharm = 10*log10( E_谐波带_deg / E_谐波带_ref )   [dB]
    Δgap  = 10*log10( E_空隙_deg   / E_空隙_ref   )   [dB]
    ΔHRR  = Δharm - Δgap                              [dB]  逐帧严格恒等

1) 掩码取自【参考信号】（每帧找峰 ±alpha×峰间距）；不取自待测，否则伪影会带偏峰检测
2) 由此指标不对称：--ref 必须是真值；且 Δharm 不抗增益（整体 -1 dB 会读回 -1 dB）
3) 逐帧四值齐备才成对入列；文件级取中位数；ΔHRR 用 median(Δharm-Δgap)，非两个中位数相减
4) hf_p25 = 滑窗逐窗算 ΔHRR 中位，再取 --pct 百分位（定位局部最差）
5) 频段默认 3-5 kHz（激励奈奎斯特 2756 Hz）；噪声底 -50~-30 dBFS 时刻度误差 <0.05 dB

输出：终端三行结论；CSV 看 *_median 列，主指标 delta_harm_median
（0=一致，负=谐波被压低；<0.3 基本一致 / 1-2 中 / >2 明显）。

⚠️ 偏离 ≠ 质量：参考含底噪/混响，复现它们会让距离变大但听感未必更差。
  全域等效 SNR 46-52 dB，可闻阈值约 30-35 dB，判可闻性须另做 ABX/MOS（本文未做）。
  相位：Δharm 对相位不敏感（±0.7 dB 内），但 Δgap 对相位随机化敏感（+8 dB）
  ——它不是相位质量指标，只在"相位乱到把谐波摊平"时才响。

用法
----
    python singeval/eval_hfdiag.py --ref 参考目录 --deg 待测目录 -o out.csv
    python singeval/eval_hfdiag.py --ref X --deg X -o self.csv   # 自检，应全 0.000
    python singeval/eval_hfdiag.py --show-advanced               # 看全部参数

依赖 numpy / scipy / soundfile + 同目录 common.py（与另外三个脚本一致）。
"""
from __future__ import annotations

import argparse
import csv
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

try:  # 包内导入（pip 安装后 / python -m singeval.eval_hfdiag）
    from .common import (
        Progress,
        die,
        info,
        load_audio,
        ok,
        pair_files,
        warn,
        write_csv,
        write_summary,
    )
except ImportError:  # 直接以脚本运行（python singeval/eval_hfdiag.py）
    from common import (
        Progress,
        die,
        info,
        load_audio,
        ok,
        pair_files,
        warn,
        write_csv,
        write_summary,
    )

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass

import warnings  # noqa: E402
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")

MAX_FRAME_DB = 60.0  # 单帧偏差物理上限，超出视为无效帧
# 单窗时延估计的峰值旁瓣比门限：真实声码器输出 20 对 max=113(p95=91)，
# 精确整体平移 min=1610（3 秒窗实测），取 400 两侧各留 3.5 倍余量。
PSR_MIN = 400.0
# 时延死区：小于 1 ms 的估计不做补偿。
# 依据（真实 20 对实测）：落在 0.2~1 ms 区间的 6 条全部是噪声级读数
# （0.227/0.351/0.533/0.556/0.567/0.680/0.896 ms），其中唯一靠"多窗一致"过审的
# 0.227 ms 那条，平移后 Δgap 变了 0.054 dB——纠正收益为零、代价却不可忽略。
# 而真正整体平移的信号最小也有 10 ms（10/20/30/50/120 ms 注入均能精确识别），
# 因此 1 ms 死区既能挡住噪声级误动，又不会漏掉任何真实错位。
LAG_DEADZONE_MS = 1.0

FIELDS = ["file", "delta_harm_db", "delta_harm_adj", "delta_gap_db", "delta_hrr_db", "hf_p25_db",
          "level_db", "frames_used", "frames_total", "frames_pct", "mask_coverage",
          "outlier_frames_pct",
          "lag_ms", "lag_status", "lag_reliable", "lag_psr", "params"]

# FIELDS 里的非数值列。调用方做 np.isfinite / 数值比较时必须跳过，
# 否则会拿字符串去算 isfinite。仓库侧脚本依赖这个名字，改动请同步。
NON_NUMERIC_FIELDS = ("file", "lag_status", "params")


# --------------------------------------------------------------------------- #
def stft_mag(x, n_fft, hop, win, block=512):
    """幅度谱 (bins, frames)。分块 FFT，长音频不爆内存。"""
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    xp = np.pad(x, (n_fft // 2, n_fft // 2))
    fr = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop]
    # 预分配逐块填充：避免 concatenate 产生整段拷贝（长音频内存翻倍）
    nb = np.fft.rfft(np.zeros(n_fft)).size
    out = np.empty((nb, fr.shape[0]), dtype=np.float64)
    for i in range(0, fr.shape[0], block):
        z = np.abs(np.fft.rfft(fr[i:i+block] * win, axis=1))
        out[:, i:i+z.shape[0]] = z.T
    return out


def params_str(a):
    """口径串：让 ALL.csv 每一行自带频段/窗长/对齐设置，避免跨批次误比。

    必须覆盖每一个"会改数"的旋钮。早期版本漏了 sr / max_dur / max_lag_ms，
    导致 `--max-dur 10 --sr 16000` 与默认配置生成的 params 串逐字相同，
    两批数字混在一张表里却看不出口径不同。
    getattr 带默认值：自测脚本与仓库侧 analyze.py 构造的命名空间不全，
    缺的键按默认口径记。
    """
    return (f"{a.band_lo:g}-{a.band_hi:g}Hz sr={getattr(a, 'sr', 44100)} "
            f"nfft={a.n_fft} hop={a.hop} alpha={a.alpha} win={a.win} "
            f"maxdur={getattr(a, 'max_dur', 3.0):g} mode={a.window_mode} "
            f"align={getattr(a, 'align', 'auto')} "
            f"maxlag={getattr(a, 'max_lag_ms', 200.0):g}ms")


def frame_mask(col, peak_db, min_dist, alpha):
    """单帧 dB 谱找峰 → 谐波掩码；峰不足 3 个返回 None。"""
    pk, _ = find_peaks(col, height=np.median(col) + peak_db, distance=min_dist)
    if len(pk) < 3:
        return None
    half = max(1, int(round(alpha * float(np.median(np.diff(pk))))))
    m = np.zeros(col.size, dtype=bool)
    for p in pk:
        m[max(0, p-half):min(m.size, p+half+1)] = True
    return m


def _gcc_phat(a, b, sr, max_lag_s):
    """单窗 GCC-PHAT：返回 (lag, 峰值旁瓣比 PSR)。lag>0 表示 b 落后于 a。"""
    n = int(min(a.size, b.size))
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(a[:n], nfft)
    D = np.fft.rfft(b[:n], nfft)
    cc = D * np.conj(F)
    mag = np.abs(cc)
    if not np.any(mag > 1e-12):
        return 0, 0.0
    # 相位变换：幅度归一化，峰值只由相位一致性决定，对音色/增益不敏感
    cc = np.divide(cc, mag, out=np.zeros_like(cc), where=mag > 1e-12)
    corr = np.fft.irfft(cc, nfft)

    max_lag = max(1, min(int(round(max_lag_s * sr)), n - 1))
    head = corr[:max_lag + 1]
    tail = corr[nfft - max_lag:]
    window = np.concatenate([tail, head])      # lag 从 -max_lag 到 +max_lag
    idx = int(np.argmax(window))
    psr = float(window[idx] / (np.median(np.abs(window)) + 1e-12))
    return idx - max_lag, psr


def _lag_result(lag=0, reliable=False, spread_ms=float("nan"), n_windows=0,
                psr=float("nan"), median_ms=float("nan"),
                at_boundary=False, reason=""):
    """estimate_lag 的唯一返回构造器。

    集中定义键集合，避免"某条早退分支少一个键"让下游 KeyError
    （v1.0.5 开发中就因为 n<1024 的早退少了 at_boundary 而崩过）。
    """
    return dict(lag=lag, reliable=bool(reliable), spread_ms=float(spread_ms),
                n_windows=int(n_windows), psr=float(psr), median_ms=float(median_ms),
                at_boundary=bool(at_boundary), reason=reason)


def estimate_lag(ref, deg, sr, max_ms=200.0, win_s=3.0, max_windows=8, tol_ms=1.0):
    """多窗 GCC-PHAT 共识时延估计。

    返回 dict(lag, reliable, spread_ms, n_windows, psr)。

    为什么需要多窗共识：声码器重建相位，波形级时延常常没有确定值。
    实测（examples 三条真实歌声）单窗估计在不同位置给出 144/81/5/75/65 样本，
    互相矛盾；而对"真正整体平移过"的信号，各窗给出完全一致的精确值
    （0/5/20/50/120 ms 分别读出 0/220/882/2205/5292 样本）。
    因此用"各窗是否一致"判断时延是否可信——不一致就拒绝平移，
    避免按噪声峰值把已经对齐的音频推开。
    """
    n = int(min(ref.size, deg.size))
    if n < 1024 or sr <= 0:
        return _lag_result(reason="音频过短")
    max_lag_s = max_ms / 1000.0
    win = min(n, int(round(win_s * sr)))
    # 短切片（2–6 s）自适应缩窗，避免强退单窗后只能靠 PSR≥400：
    # 声码器重建相位，真实整体平移 30 ms 的 PSR 实测只有 22，
    # 3–5 s 单句切片因此几乎必然 unreliable、放弃对齐。
    # 缩窗后继续走多窗交叉验证，PSR 门限与多窗判据一条都不松。
    min_win = max(1024, int(round(1.0 * sr)))
    if win > 0 and n < 2 * win and n >= 2 * min_win:
        win = max(min_win, n // 2)
    k = max(1, n // win) if win > 0 else 1
    k = min(k, max_windows)
    # 均匀铺开窗口，覆盖整段
    if k == 1:
        starts = [0]
    else:
        span = n - win
        starts = [int(round(i * span / (k - 1))) for i in range(k)]

    lags, psrs = [], []
    for st in starts:
        seg_r = ref[st:st + win]
        seg_d = deg[st:st + win]
        lag, psr = _gcc_phat(seg_r, seg_d, sr, max_lag_s)
        lags.append(lag)
        psrs.append(psr)

    med = float(np.median(lags))
    spread_ms = (max(lags) - min(lags)) / sr * 1000.0
    med_ms = abs(med) / sr * 1000.0
    psr_med = float(np.median(psrs))
    max_lag_abs = max(1, min(int(round(max_lag_s * sr)), n - 1))
    # 边界解：峰值贴在搜索边界，真实时延可能超出 max_ms，此时数值不可信
    at_boundary = any(abs(L) >= max_lag_abs for L in lags)

    # 可信判据分两条路，因为"有多窗"和"只有一窗"能拿到的证据不同：
    #
    # 多窗（k>=2）：靠交叉验证。判据是"漂移必须远小于要纠正的量"——
    #   · 真实声码器输出（未平移）：各窗读数 144/81/5/75/65，中位仅 ~2 ms 却漂 1.8 ms
    #     → 漂移与要纠正的量同量级 → 拒绝，绝不按噪声峰值把已对齐的音频推开。
    #   · 故意平移 30 ms：各窗读数 27.6~33.3 ms（漂 1.8 ms）、中位 32 ms
    #     → 漂移只占中位 8% → 采信，残差远小于纠正量。
    #
    # 单窗（k==1，片段短于 2×win_s 时出现）：没有第二窗可对照，只能看峰有多尖。
    #   原先写 `reliable = (len(lags)==1) or ...` —— 单窗无条件通过，等于给短片段开了
    #   一个后门：Alto-1 取全段判"不可信"报 Δgap −0.088，取前 3 秒却判"可信"、平移
    #   3.27 ms 报 −0.193，同一文件两种切片翻倍，而输出里没有任何一列说明该信哪个。
    #   现在单窗必须同时满足 PSR 门限与非边界，否则拒绝。
    #   PSR 门限 400 由数据标定（3 秒窗）：真实声码器输出 20 对 max=113（p95=91），
    #   精确平移 min=1610，两侧各留 3.5 倍余量。
    if med_ms < LAG_DEADZONE_MS:
        # 死区优先于窗数判据：估出来就没有值得纠正的量。
        # 此时不要求 PSR、也不看各窗是否一致——都不影响结论（不动波形）。
        reliable = True
        reason = f"无显著时延(<{LAG_DEADZONE_MS:g}ms)"
    elif len(lags) >= 2:
        tol = max(tol_ms, 0.25 * med_ms)
        # ⚠ 这里刻意不要求 PSR。曾试过加 `and (psr_med >= PSR_MIN)`，结果是错的：
        # 负样本 shift30ms（把声码器输出整体延后 30 ms）PSR 只有 22——因为声码器
        # 重建相位，波形级相关峰天生是平的——但多窗一致读出 32.37 ms，平移后
        # Δgap 从 +2.1431 降到 −0.2264，是真实有效的纠正。加上 PSR 门限会把它
        # 判成不可信，等于把"同一内容的整体平移"这个本工具唯一该处理的场景拒掉。
        # 所以 PSR 只用于单窗（没有第二窗可对照时），多窗一律靠交叉验证。
        #
        # 已知边界：真实时延超出 --max-lag-ms 时，各窗可能"一致地错"
        # （实测注入 240 ms、上限 200 ms：两窗同读 162 ms，误差 77.6 ms 仍判可信）。
        # 这类数据本身是管线故障而非声码器性质，不值得为它牺牲上面那个正常场景；
        # 贴边的解由 lag_status=applied_boundary 标出，提示加大 --max-lag-ms 复核。
        reliable = (spread_ms <= tol)
        reason = "多窗一致" if reliable else "多窗不一致"
    else:
        reliable = (psr_med >= PSR_MIN) and (not at_boundary)
        if at_boundary:
            reason = "单窗边界解"
        elif psr_med < PSR_MIN:
            reason = f"单窗峰不尖(PSR {psr_med:.0f}<{PSR_MIN:.0f})"
        else:
            reason = "单窗峰尖锐"
    # 死区已在上面优先拦截（median_ms < LAG_DEADZONE_MS 时根本不平移），
    # 所以这里不需要再判一次"小到可忽略"——原先的 0.2 ms 字面量是死代码。
    lag_out = int(round(med))
    return _lag_result(lag=lag_out, reliable=reliable, spread_ms=spread_ms,
                       n_windows=len(lags), psr=psr_med, median_ms=med_ms,
                       at_boundary=at_boundary, reason=reason)


def shift_align(ref, deg, lag):
    """按 lag 对齐：丢弃不重叠部分，返回等长的 (ref', deg')。

    lag > 0：deg 落后，去掉 deg 开头 lag 个样本与 ref 结尾 lag 个样本；
    lag < 0：deg 提前，去掉 deg 结尾 |lag| 个样本与 ref 开头 |lag| 个样本。
    """
    n = int(min(ref.size, deg.size))
    if lag == 0 or n <= abs(lag):
        return ref[:n], deg[:n]
    if lag > 0:
        return ref[:n - lag], deg[lag:n]
    k = -lag
    return ref[k:n], deg[:n - k]


# --------------------------------------------------------------------------- #
def hfdiag_one(ref_path, deg_path, a) -> dict:
    ref, sr_r = load_audio(ref_path, target_sr=a.sr)
    deg, sr_d = load_audio(deg_path, target_sr=a.sr)
    if sr_r != a.sr or sr_d != a.sr:
        die(f"重采样失败：期望 {a.sr}，实际 ref={sr_r} deg={sr_d}")

    # 长度一致性必须在对齐之前判：shift_align 会把两段裁成等长，
    # 放在它之后这个告警就永远消失了（实测 ref 7.66 s / deg 6.00 s 差 1660 ms
    # 加上 30 ms 错位，本该报"⚠ 差异较大"，对齐后却一声不吭）。
    if ref.size != deg.size:
        d_ms = abs(ref.size - deg.size) / a.sr * 1000
        warn(f"{deg_path.name}: 长度不一致 {d_ms:.1f} ms，按较短对齐"
             f"（{'可忽略' if d_ms < 20 else '建议核查' if d_ms < 200 else '⚠ 差异较大'}）")

    # ── 时延估计与对齐（GCC-PHAT，多窗共识）──────────────────────────────
    # 为什么必须对齐：只把 deg 平移而不补偿，20 ms 就足以让 Δgap 走 +0.5 dB、
    # 30 ms 让 Δharm 走 −1.5 dB，量级超过三条示例的真实差异——不对齐等于在测
    # 对齐误差而不是测声码器。
    # 为什么用多窗共识：声码器重建相位，波形级时延常常无确定值（实测同一文件
    # 不同位置读出 144/81/5/75/65 样本）；各窗不一致时拒绝平移，避免按噪声峰值
    # 把本来已对齐的音频推开。
    # 注意在 max_dur 截断之前估计——用更长的时间跨度才有统计意义。
    lag_ms = 0.0
    lag_status = "disabled"
    lag_reliable = float("nan")
    lag_psr = float("nan")
    align_mode = getattr(a, "align", "auto")
    max_lag_ms = getattr(a, "max_lag_ms", 200.0)
    if align_mode != "none":
        est = estimate_lag(ref, deg, a.sr, max_lag_ms)
        lag_psr = est["psr"]
        # lag_reliable 读作"对齐决策可信"，不是"时延估计可信"：
        # 死区内 estimate_lag 直接返回 reliable=True（不动波形，结论不受峰形影响），
        # 此时 lag_psr 可以很低甚至无意义（完全相同的信号分母趋 0）。
        # 要区分"时延小到不必管"与"时延估计可信"，看 lag_status（zero / unreliable）。
        lag_reliable = 1.0 if est["reliable"] else 0.0
        if not est["reliable"]:
            # 不可信 → 不平移，但把理由写进 CSV，而不是只留在日志里
            lag_ms = float("nan")
            lag_status = "unreliable_boundary" if est["at_boundary"] else "unreliable"
            warn(f"{deg_path.name}: 时延不可信（{est['reason']}，"
                 f"{est['n_windows']} 窗，中位 {est['median_ms']:.2f} ms，"
                 f"漂 {est['spread_ms']:.2f} ms），本次不做对齐")
        elif est["median_ms"] < LAG_DEADZONE_MS:
            # 死区内：估出来就没有可纠正的量
            lag_ms = 0.0
            lag_status = "zero"
        elif est["lag"] != 0:
            lag_ms = est["lag"] / a.sr * 1000.0
            # 解贴在搜索边界上 → 真实时延可能超出 --max-lag-ms，必须让 CSV 看得出来
            lag_status = "applied_boundary" if est["at_boundary"] else "applied"
            ref, deg = shift_align(ref, deg, est["lag"])
            info(f"{deg_path.name}: 对齐 {lag_ms:+.2f} ms（{est['lag']:+d} 样本，"
                 f"{est['n_windows']} 窗，{est['reason']}，PSR {est['psr']:.0f}）")
            if est["at_boundary"]:
                warn(f"{deg_path.name}: 时延解贴在搜索边界 ±{max_lag_ms:g} ms 上，"
                     f"真实时延可能超出该上限——加大 --max-lag-ms 可核实")
        else:
            lag_ms = 0.0
            lag_status = "zero"
    else:
        lag_ms = float("nan")
        lag_status = "disabled"

    if a.max_dur > 0:
        n_max = int(round(a.max_dur * a.sr))
        if ref.size > n_max and a.window_mode == "energy":
            step = max(1, int(round(0.1 * a.sr)))
            bs, be = 0, -1.0
            for st in range(0, ref.size - n_max + 1, step):
                e = float(np.sum(ref[st:st+n_max] ** 2))
                if e > be:
                    be, bs = e, st
            ref, deg = ref[bs:bs+n_max], deg[bs:bs+n_max]
        else:
            ref, deg = ref[:n_max], deg[:n_max]

    n = min(ref.size, deg.size)
    ref, deg = ref[:n], deg[:n]

    rms_r, rms_d = float(np.sqrt(np.mean(ref**2))), float(np.sqrt(np.mean(deg**2)))
    # rms 是幅度量 → 转 dB 用 20log10（10log10 会得到一半，导致 adj 扣不干净）
    level = 20 * np.log10(rms_d / rms_r) if rms_r > 0 and rms_d > 0 else float("nan")

    win = np.hanning(a.n_fft + 1)[:-1]
    mr = stft_mag(ref, a.n_fft, a.hop, win)
    md = stft_mag(deg, a.n_fft, a.hop, win)
    nf = min(mr.shape[1], md.shape[1])
    mr, md = mr[:, :nf], md[:, :nf]

    freqs = np.fft.rfftfreq(a.n_fft, 1.0 / a.sr)
    lo, hi = int(np.searchsorted(freqs, a.band_lo)), int(np.searchsorted(freqs, a.band_hi))
    if hi - lo < 8:
        die(f"频段 {a.band_lo:g}-{a.band_hi:g} Hz 太窄（{hi-lo} bin）")

    # 只对频段内做 dB 转换（全频段 log10 有 90% 是白算的；结果逐位相同）
    br, bd = mr[lo:hi], md[lo:hi]
    db = 20 * np.log10(br + 1e-10)
    er = np.sum(br**2, axis=0)
    keep = er > np.percentile(er, a.frame_pct)

    dh = np.full(nf, np.nan)
    dg = np.full(nf, np.nan)
    cov = np.full(nf, np.nan)
    cand = np.flatnonzero(keep)
    outlier_frames = 0
    for j in cand:
        m = frame_mask(db[:, j], a.peak_db, a.min_dist, a.alpha)
        if m is None:
            continue
        rin, rout = float(np.sum(br[m, j]**2)), float(np.sum(br[~m, j]**2))
        din, dout = float(np.sum(bd[m, j]**2)), float(np.sum(bd[~m, j]**2))
        if min(rin, rout, din, dout) <= 0:
            continue
        vh, vg = 10*np.log10(din/rin), 10*np.log10(dout/rout)
        # 物理范围保护：单帧偏差超过 ±60 dB 说明能量比失真（DC、近静音、异常文件），该帧不可信。
        # 但"静默丢弃"会让劣质声码器的大面积塌陷变成幸存者偏差——留下来的中位数反而体面。
        # 所以计数并落盘 outlier_frames_pct，把防御性丢弃变成可见的失效信号。
        if abs(vh) > MAX_FRAME_DB or abs(vg) > MAX_FRAME_DB:
            outlier_frames += 1
            continue
        dh[j], dg[j] = vh, vg
        cov[j] = m.mean()

    # 分母用候选帧（过能量门限的帧），不是总帧数——只有候选帧才谈得上"被超界丢掉"
    outlier_pct = round(outlier_frames / max(cand.size, 1), 4)

    valid = np.isfinite(dh) & np.isfinite(dg)
    nu = int(valid.sum())
    # 注意：所有 FIELDS 都必须在这里给默认值，否则跳过分支会让下游 KeyError
    empty = dict(file=deg_path.name, delta_harm_db=np.nan, delta_harm_adj=np.nan,
                 delta_gap_db=np.nan, delta_hrr_db=np.nan, hf_p25_db=np.nan,
                 level_db=level, frames_used=nu, frames_total=nf,
                 frames_pct=round(nu/max(nf,1),4), mask_coverage=np.nan,
                 outlier_frames_pct=outlier_pct,
                 lag_ms=lag_ms, lag_status=lag_status, lag_reliable=lag_reliable,
                 lag_psr=lag_psr, params=params_str(a))
    if nu < 5:
        why = ("音频太短" if nf < 20 else "整段静音" if np.max(er) <= 0
               else f"该频段无稳定谐波结构（有效帧 {nu}/{nf}）")
        warn(f"{deg_path.name}: 跳过 — {why}")
        return empty
    if nu / max(nf, 1) < 0.15:
        warn(f"{deg_path.name}: 有效帧仅 {nu}/{nf}（{nu/max(nf,1)*100:.0f}%），"
             f"估计可能不稳——常见于 f0 > 800 Hz 或长静音")

    dhrr = dh - dg  # 逐帧恒等
    # 逐文件扣电平（一阶增益补偿）；必须逐文件扣再取中位，不能两中位相减
    adj = dh[valid] - level if np.isfinite(level) else dh[valid]

    wf = max(1, int(round(a.win * a.sr / a.hop)))
    stp = max(1, int(round(a.step * a.sr / a.hop)))
    deltas = []
    for t0 in range(0, nf - wf + 1, stp):
        v, e = dhrr[t0:t0+wf], er[t0:t0+wf]
        good = np.isfinite(v)
        if good.sum() >= 4:
            sel = good & (e > np.percentile(e[good], a.frame_pct))
            if sel.sum() >= 3:
                deltas.append(float(np.median(v[sel])))
    p25 = float(np.percentile(deltas, a.pct)) if len(deltas) >= 5 else np.nan

    empty.update(lag_ms=float(lag_ms), lag_status=lag_status,
                 lag_reliable=lag_reliable, lag_psr=lag_psr,
                 delta_harm_db=float(np.median(dh[valid])),
                 delta_harm_adj=float(np.median(adj)),
                 delta_gap_db=float(np.median(dg[valid])),
                 delta_hrr_db=float(np.median(dhrr[valid])),
                 hf_p25_db=p25, mask_coverage=float(np.nanmedian(cov)))
    return empty


# --------------------------------------------------------------------------- #
ADVANCED = """高级参数（一般不需要动）
  --band-lo/hi F  频段 Hz，默认 3000/5000。换架构必须重新标定
  --sr I          采样率，默认 44100      --n-fft I    STFT 点数，默认 4096
  --hop I         帧移，默认 256          --alpha F    谐波带半宽，默认 0.35
  --peak-db F     找峰阈值，默认 10       --min-dist I 峰间距，默认 8 bin
  --frame-pct F   有声帧门限，默认 40     --win/step F 滑窗长/步长，默认 0.15/0.075
  --pct F         滑窗百分位，默认 25     --max-dur F  截断时长，默认 3.0
  --window-mode   head（默认，与 MCD/PESQ 对齐）| energy（参考能量最大，不可混比）
"""


def summarize_rows(rows, a):
    """由逐文件明细 rows 构造与 *_summary.csv 完全一致的汇总字典。"""
    col = lambda k: [r[k] for r in rows if np.isfinite(r[k])]
    if not col("delta_harm_db"):
        die("全部文件都无有效帧。检查：是否静音/纯噪声/过短？"
            "是否需要扩大 --band-lo/--band-hi？源文件采样率是否正常？")
    med = lambda k: round(float(np.median(col(k))), 4)
    summary = {
        "metric": "delta_harm_dB", "n": len(col("delta_harm_db")),
        "delta_harm_median": med("delta_harm_db"),
        "delta_harm_adj_median": med("delta_harm_adj"),
        "delta_gap_median": med("delta_gap_db"),
        "delta_hrr_median": med("delta_hrr_db"),
        "hf_p25_median": med("hf_p25_db"),
        "level_db_median": med("level_db"),
        "mask_coverage_median": med("mask_coverage"),
        "outlier_frames_pct_median": med("outlier_frames_pct"),
        "frames_pct_median": med("frames_pct"),
        "mask_coverage_range": (f'{min(col("mask_coverage")):.2f}-{max(col("mask_coverage")):.2f}'
                                if col("mask_coverage") else "nan"),
        "params": params_str(a),
        "note": "报 *_db 中位数；正=生成比参考大；偏离≠质量",
    }
    return summary, med, col


def main():
    ap = argparse.ArgumentParser(description="HFDiag：高频伪影量化与诊断",
                                 epilog="高级参数见 --show-advanced。")
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", help="明细 CSV 路径")
    ap.add_argument("--limit", type=int, help="只处理前 N 对")
    ap.add_argument("--align", choices=["auto", "none"], default="auto",
                    help="auto=用 GCC-PHAT 估计并补偿整体时延（默认）；none=不对齐")
    ap.add_argument("--max-lag-ms", type=float, default=200.0,
                    help="时延搜索上限（毫秒），默认 200")
    ap.add_argument("--show-advanced", action="store_true", help="显示高级参数")
    H = argparse.SUPPRESS
    for name, typ, default in [
        ("band-lo", float, 3000.), ("band-hi", float, 5000.), ("sr", int, 44100),
        ("n-fft", int, 4096), ("hop", int, 256), ("alpha", float, .35),
        ("peak-db", float, 10.), ("min-dist", int, 8), ("frame-pct", float, 40.),
        ("win", float, .15), ("step", float, .075), ("pct", float, 25.),
        ("max-dur", float, 3.)]:
        ap.add_argument("--" + name, type=typ, default=default, help=H)
    ap.add_argument("--window-mode", choices=["head", "energy"], default="head", help=H)

    if "--show-advanced" in sys.argv:
        ap.print_help(); print(ADVANCED); return
    a = ap.parse_args()

    defaults = dict(sr=44100, n_fft=4096, hop=256, band_lo=3000., band_hi=5000.,
                    alpha=.35, peak_db=10., min_dist=8, frame_pct=40.,
                    win=.15, step=.075, pct=25., max_dur=3.,
                    window_mode="head", align="auto", max_lag_ms=200.)
    changed = [f"{k}={getattr(a, k):g}" if not isinstance(getattr(a, k), str) else f"{k}={getattr(a, k)}"
               for k, v in defaults.items() if getattr(a, k) != v]
    info(f"频段 {a.band_lo:g}-{a.band_hi:g} Hz"
         + (f"（非默认: {', '.join(changed)}）" if changed else ""))

    pairs = pair_files(a.ref, a.deg, limit=a.limit)
    rows = []
    with Progress(len(pairs)) as prog:
        for i, (r, d) in enumerate(pairs, 1):
            try:
                rows.append(hfdiag_one(r, d, a))
            except Exception as e:  # noqa: BLE001
                warn(f"跳过 {d.name}: {e}")
            prog.update(i)
    if not rows:
        die("没有文件计算成功")

    summary, med, col = summarize_rows(rows, a)

    out = Path(a.out) if a.out else Path("hfdiag.csv")
    write_csv(out, rows, FIELDS)
    sp = out.with_name(out.stem + "_summary.csv")
    # 用 common 的写 CSV 逻辑，但吞掉它的终端打印（不复制实现）
    with redirect_stdout(StringIO()):
        write_summary(sp, "delta_harm_dB", col("delta_harm_db"), extra=summary)

    dh, dg = med("delta_harm_db"), med("delta_gap_db")
    p25, lv = med("hf_p25_db"), med("level_db")
    morph = (f"谐波带能量比参考低 {abs(dh):.2f} dB" if dh < -0.3 else
             f"谐波带能量比参考高 {dh:.2f} dB" if dh > 0.3 else
             "谐波带能量与参考基本一致（差 < 0.3 dB）")
    gap = (f"空隙也更干净 {abs(dg):.2f} dB" if dg < -0.25 else
           f"空隙被填充 {dg:.2f} dB" if dg > 0.25 else "空隙基本不变")
    print(f"\n{'='*54}\n结论（看这两行就够）\n{'='*54}")
    print(f"  高频偏离 : {morph}，{gap}")
    print(f"  局部最差 : hf_p25={p25:+.2f} dB   电平差 : {lv:+.2f} dB（仅诊断）")
    out = summary["outlier_frames_pct_median"]
    if np.isfinite(out) and out > 0.05:
        print(f"  ⚠ 超界帧占比中位 {out*100:.1f}% —— 这些帧因 |偏差|>60 dB 被丢弃，"
              f"留下来的中位数可能偏乐观；先看 outlier_frames_pct 再引用")
    print(f"  ⚠ 偏离 ≠ 质量。判可闻性需另做 ABX / MOS。\n{'='*54}")
    n_skip = len(pairs) - len(col("delta_harm_db"))
    (warn if n_skip else ok)(f"处理完成：{len(col('delta_harm_db'))}/{len(pairs)} 个文件有效")


if __name__ == "__main__":
    main()
