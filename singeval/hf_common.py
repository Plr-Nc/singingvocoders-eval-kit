#!/usr/bin/env python
"""新指标共用的小工具：对齐、逐帧谐波/空隙分解、频带切片。

为什么不直接改 eval_hfdiag：新指标要复用它的 STFT / 找峰 / 对齐语义，
但不该让已验证过的 hfdiag_one 承担额外风险。这里只做**只读复用**，
对齐逻辑与 hfdiag_one 保持同语义（含 1 ms 死区、applied_boundary 标记）。
"""
from __future__ import annotations

import argparse

import numpy as np

try:  # 包内导入
    from .common import fix_stdio, info, load_audio, warn
    from .eval_hfdiag import (
        LAG_DEADZONE_MS,
        MAX_FRAME_DB,
        estimate_lag,
        frame_mask,
        params_str as _hfdiag_params_str,
        shift_align,
        stft_mag,
    )
except ImportError:  # 直接以脚本运行
    from common import fix_stdio, info, load_audio, warn
    from eval_hfdiag import (
        LAG_DEADZONE_MS,
        MAX_FRAME_DB,
        estimate_lag,
        frame_mask,
        params_str as _hfdiag_params_str,
        shift_align,
        stft_mag,
    )

fix_stdio()

# 与 eval_hfdiag 的默认值保持一致：口径不同会让两个脚本的数不可比
DEFAULTS = dict(sr=44100, n_fft=4096, hop=256, band_lo=3000., band_hi=5000.,
                alpha=.35, peak_db=10., min_dist=8, frame_pct=40.,
                max_dur=3.0, window_mode="head", align="auto", max_lag_ms=200.)

H = argparse.SUPPRESS


def add_args(ap, max_dur=True):
    """挂上与 HFDiag 同名的参数，保证口径一致。"""
    ap.add_argument("--limit", type=int, help="只处理前 N 对")
    ap.add_argument("--align", choices=["auto", "none"], default="auto",
                    help="auto=GCC-PHAT 估计并补偿整体时延（默认）；none=不对齐")
    ap.add_argument("--max-lag-ms", type=float, default=200.0,
                    help="时延搜索上限（毫秒），默认 200")
    for name, typ, key in [("band-lo", float, "band_lo"), ("band-hi", float, "band_hi"),
                           ("sr", int, "sr"), ("n-fft", int, "n_fft"), ("hop", int, "hop"),
                           ("alpha", float, "alpha"), ("peak-db", float, "peak_db"),
                           ("min-dist", int, "min_dist"), ("frame-pct", float, "frame_pct")]:
        ap.add_argument("--" + name, type=typ, default=DEFAULTS[key], help=H)
    if max_dur:
        ap.add_argument("--max-dur", type=float, default=DEFAULTS["max_dur"], help=H)
    ap.add_argument("--window-mode", choices=["head", "energy"],
                    default=DEFAULTS["window_mode"], help=H)
    return ap


def align_pair(ref, deg, sr, max_lag_ms=200.0, mode="auto"):
    """按 HFDiag 同一套判据对齐。返回 (ref', deg', lag_info)。"""
    lag = dict(lag_ms=float("nan"), lag_status="disabled",
               lag_reliable=float("nan"), lag_psr=float("nan"))
    if mode == "none":
        n = min(ref.size, deg.size)
        return ref[:n], deg[:n], lag

    est = estimate_lag(ref, deg, sr, max_lag_ms)
    lag["lag_psr"] = est["psr"]
    lag["lag_reliable"] = 1.0 if est["reliable"] else 0.0
    if not est["reliable"]:
        lag["lag_status"] = "unreliable_boundary" if est["at_boundary"] else "unreliable"
        warn(f"时延不可信（{est['reason']}，{est['n_windows']} 窗，"
             f"中位 {est['median_ms']:.2f} ms，漂 {est['spread_ms']:.2f} ms），本次不做对齐")
    elif est["median_ms"] < LAG_DEADZONE_MS:
        lag["lag_ms"], lag["lag_status"] = 0.0, "zero"
    elif est["lag"] != 0:
        lag["lag_ms"] = est["lag"] / sr * 1000.0
        lag["lag_status"] = "applied_boundary" if est["at_boundary"] else "applied"
        ref, deg = shift_align(ref, deg, est["lag"])
        info(f"对齐 {lag['lag_ms']:+.2f} ms（{est['n_windows']} 窗，"
             f"{est['reason']}，PSR {est['psr']:.0f}）")
    else:
        lag["lag_ms"], lag["lag_status"] = 0.0, "zero"
    n = min(ref.size, deg.size)
    return ref[:n], deg[:n], lag


def truncate_pair(ref, deg, max_dur, window_mode, sr):
    """与 `eval_hfdiag.py` 同语义的时长截断。

    `window_mode="energy"` 时在 ref 上滑窗找能量最高的 `max_dur` 段；
    `"head"` 时从头取。eval_hfdiag 里这段是内联的（不动已验证的仪器本体），
    这里保持一致——**改任一侧都要同步另一侧**。

    之前 `load_pair` 只有 head 截断，导致新指标传 `--window-mode energy`
    时参数被静默忽略（HFDiag 换了窗、hftime/hfcurve 却还在看开头 3 秒）。
    """
    if max_dur <= 0:
        n = min(ref.size, deg.size)
        return ref[:n], deg[:n]
    n_max = int(round(max_dur * sr))
    if ref.size > n_max and window_mode == "energy":
        step = max(1, int(round(0.1 * sr)))
        bs, be = 0, -1.0
        for st in range(0, ref.size - n_max + 1, step):
            e = float(np.sum(ref[st:st + n_max] ** 2))
            if e > be:
                be, bs = e, st
        ref, deg = ref[bs:bs + n_max], deg[bs:bs + n_max]
    else:
        ref, deg = ref[:n_max], deg[:n_max]
    n = min(ref.size, deg.size)
    return ref[:n], deg[:n]


def load_pair(ref_path, deg_path, a, truncate=True):
    """读入 + 对齐 + （可选）按 max_dur 截断。返回 (ref, deg, lag_info)。"""
    ref, sr_r = load_audio(ref_path, target_sr=a.sr)
    deg, sr_d = load_audio(deg_path, target_sr=a.sr)
    if sr_r != a.sr or sr_d != a.sr:
        raise RuntimeError(f"重采样失败：期望 {a.sr}，实际 ref={sr_r} deg={sr_d}")
    if ref.size != deg.size:
        d_ms = abs(ref.size - deg.size) / a.sr * 1000
        warn(f"{getattr(deg_path, 'name', deg_path)}: 长度不一致 {d_ms:.1f} ms，按较短对齐")
    ref, deg, lag = align_pair(ref, deg, a.sr,
                               getattr(a, "max_lag_ms", 200.0),
                               getattr(a, "align", "auto"))
    if truncate:
        ref, deg = truncate_pair(ref, deg, getattr(a, "max_dur", 0),
                                 getattr(a, "window_mode", "head"), a.sr)
    return ref, deg, lag


def hann(n_fft):
    """与 HFDiag 相同的周期 Hann 窗。"""
    return np.hanning(n_fft + 1)[:-1]


def band_slice(n_fft, sr, lo, hi):
    """频段对应的 bin 区间 [i0, i1)。"""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return int(np.searchsorted(freqs, lo)), int(np.searchsorted(freqs, hi))


def params_str(a, **extra):
    """统一口径串：复用 eval_hfdiag 口径规范，覆盖 sr/max_dur/window_mode/align/max_lag_ms。"""
    base = (
        f"sr={getattr(a, 'sr', 44100)} "
        f"nfft={getattr(a, 'n_fft', DEFAULTS['n_fft'])} "
        f"hop={getattr(a, 'hop', DEFAULTS['hop'])} "
        f"maxdur={getattr(a, 'max_dur', 0.0):g} "
        f"mode={getattr(a, 'window_mode', 'head')} "
        f"align={getattr(a, 'align', 'auto')} "
        f"maxlag={getattr(a, 'max_lag_ms', 200.0):g}ms"
    )
    if extra:
        extras = " ".join(f"{k}={v}" for k, v in extra.items())
        return f"{extras} {base}"
    return _hfdiag_params_str(a)


def frame_deltas_from_stft(mr, md, a, lo=None, hi=None):
    """复用已算好的 STFT 幅度谱做逐帧谐波/空隙分解，避免多频段扫描时重复算 STFT。"""
    lo = a.band_lo if lo is None else lo
    hi = a.band_hi if hi is None else hi
    nf = min(mr.shape[1], md.shape[1])
    mr, md = mr[:, :nf], md[:, :nf]
    i0, i1 = band_slice(a.n_fft, a.sr, lo, hi)
    br, bd = mr[i0:i1], md[i0:i1]
    db = 20 * np.log10(br + 1e-10)
    er = np.sum(br ** 2, axis=0)
    keep = er > np.percentile(er, a.frame_pct)

    dh = np.full(nf, np.nan)
    dg = np.full(nf, np.nan)
    cov = np.full(nf, np.nan)
    for j in np.flatnonzero(keep):
        m = frame_mask(db[:, j], a.peak_db, a.min_dist, a.alpha)
        if m is None:
            continue
        rin, rout = float(np.sum(br[m, j] ** 2)), float(np.sum(br[~m, j] ** 2))
        din, dout = float(np.sum(bd[m, j] ** 2)), float(np.sum(bd[~m, j] ** 2))
        if min(rin, rout, din, dout) <= 0:
            continue
        vh, vg = 10 * np.log10(din / rin), 10 * np.log10(dout / rout)
        if abs(vh) > MAX_FRAME_DB or abs(vg) > MAX_FRAME_DB:
            continue
        dh[j], dg[j], cov[j] = vh, vg, m.mean()
    return dh, dg, cov, er


def frame_deltas(ref, deg, a, lo=None, hi=None):
    """逐帧分解：返回 (Δharm, Δgap, 掩码覆盖率, ref 带能量)。

    与 hfdiag_one 的逐帧循环同逻辑（同一套找峰、同一套 ±60 dB 保护），
    区别只是把中间序列返回出来，供时间结构/可闻性/频段扫描复用。
    """
    win = hann(a.n_fft)
    mr = stft_mag(ref, a.n_fft, a.hop, win)
    md = stft_mag(deg, a.n_fft, a.hop, win)
    return frame_deltas_from_stft(mr, md, a, lo=lo, hi=hi)


def frame_time(n_frames, hop, sr):
    """帧序号 → 帧中心时刻（秒）。stft_mag 两端各补 n_fft//2，第 0 帧中心在 0.0 s。"""
    return np.arange(n_frames, dtype=np.float64) * hop / sr


def onset_mask(er, hop, sr, rise_db=6.0, win_ms=40.0, floor_rel=1e-5):
    """起音帧：短时能量比 win_ms 之前上升超过 rise_db。

    用 ref 的能量判定（不依赖待测信号，避免把伪影当起音），并加相对峰值地板
    防止数字静音里的微弱底噪跳变误触发。
    """
    w = max(1, int(round(win_ms / 1000.0 * sr / hop)))
    peak = float(np.max(er)) if er.size else 0.0
    e_safe = np.maximum(er, peak * floor_rel) if peak > 0 else er
    e_db = 10 * np.log10(e_safe + 1e-12)
    out = np.zeros(er.size, dtype=bool)
    if e_db.size <= w:
        return out
    out[w:] = (e_db[w:] - e_db[:-w]) > rise_db
    return out
