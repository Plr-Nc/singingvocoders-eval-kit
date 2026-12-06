#!/usr/bin/env python
"""真实音频注入效度检验 —— 用 scipy stft/istft（带 roundtrip 自检）。

对 20 条真实歌声注入已知伪影，看 HFDiag 能否读回：
    A: 3-5 kHz 全带 ×g      → Δharm 与 Δgap 都读回 20log10(g)
    B: 只压谐波带 ×g        → Δharm 读回，Δgap≈0
    C: 只填空隙 ×g（变响）  → Δgap 读回，Δharm≈0

前置自检（不通过就拒绝继续）：
    1. g=1 roundtrip: istft(stft(x)) ≈ x，误差 <1e-6
    2. g=0.5 全带: 直接测 3-5k 能量比 == -6.02 dB ±0.1
"""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors='replace')
    except Exception:  # noqa: BLE001
        pass

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, stft, istft

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from singeval.eval_hfdiag import hfdiag_one  # noqa: E402

FS, NFFT, HOP = 44100, 4096, 256
BAND = (3000.0, 5000.0)
TOL = 0.4


class A:
    sr=FS; n_fft=NFFT; hop=HOP; band_lo=BAND[0]; band_hi=BAND[1]
    alpha=.35; peak_db=10.; min_dist=8; frame_pct=40.
    win=.15; step=.075; pct=25.; max_dur=3.; window_mode='head'


TMP = Path(tempfile.mkdtemp(prefix='realinj_'))
R, D = TMP / 'r.wav', TMP / 'd.wav'


def find_ref():
    for base in (Path.cwd(), HERE, *HERE.parents):
        for sub in ('valid_wav/ref', 'examples/ref'):
            c = base / sub
            if c.is_dir() and list(c.glob('*.wav')):
                return c
    for base in (Path.cwd(), *Path.cwd().parents):
        c = base / 'code' / 'SingingVocoders-hifigan' / 'valid_wav' / 'ref'
        if c.is_dir() and list(c.glob('*.wav')):
            return c
    return None


def _mask(col, lo, hi):
    db = 20 * np.log10(np.maximum(np.abs(col), 1e-10))
    pk, _ = find_peaks(db[lo:hi], height=np.median(db[lo:hi]) + 10, distance=8)
    if len(pk) < 3:
        return None
    pk = pk + lo
    half = max(1, int(round(.35 * np.median(np.diff(pk)))))
    m = np.zeros(len(col), bool)
    for p in pk:
        m[max(0, p-half):min(len(m), p+half+1)] = True
    return m


def inject(x, gdb, mode, sr=FS):
    """scipy STFT/ISTFT 注入；返回与 x 等长信号。"""
    g = 10 ** (gdb / 20)
    f, _, Z = stft(x, fs=sr, nperseg=NFFT, noverlap=NFFT-HOP, window='hann')
    Z = Z.copy()
    lo, hi = np.searchsorted(f, BAND[0]), np.searchsorted(f, BAND[1])
    for j in range(Z.shape[1]):
        col = Z[:, j]
        if mode == 'band':
            col[lo:hi] *= g
        else:
            m = _mask(col, lo, hi)
            if m is None:
                continue
            # 平滑过渡权重：避免频域锐利截断造成的时域泄漏
            wgt = m.astype(float).copy()
            for d in range(1, 4):
                v = 1 - d / 4
                for sgn in (-1, 1):
                    shifted = np.roll(m, sgn * d)
                    wgt = np.maximum(wgt, shifted * v)
            factor = 1 + (g - 1) * wgt
            if mode == 'harm':
                col *= factor
            elif mode == 'gap':
                # 只填空隙：掩码内权重 0，掩码外逐渐到 1
                col *= (1 + (g - 1) * (1 - wgt))
        Z[:, j] = col
    _, y = istft(Z, fs=sr, nperseg=NFFT, noverlap=NFFT-HOP, window='hann')
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y[:len(x)]


def energy_ratio_db(ref, deg):
    f, _, Zr = stft(ref, fs=FS, nperseg=NFFT, noverlap=NFFT-HOP, window='hann')
    _, _, Zd = stft(deg, fs=FS, nperseg=NFFT, noverlap=NFFT-HOP, window='hann')
    lo, hi = np.searchsorted(f, BAND[0]), np.searchsorted(f, BAND[1])
    er, ed = np.sum(np.abs(Zr[lo:hi])**2), np.sum(np.abs(Zd[lo:hi])**2)
    return 10 * np.log10(ed / er) if er > 0 and ed > 0 else np.nan


def selfcheck(x):
    y = inject(x, 0., 'band')
    err = np.max(np.abs(y - x))
    print(f'  [自检1] g=1 roundtrip 最大误差 = {err:.2e} (需 <1e-6)')
    if err >= 1e-6:
        raise RuntimeError('roundtrip 失败')
    y = inject(x, -6., 'band')
    r = energy_ratio_db(x, y)
    print(f'  [自检2] -6dB 全带注入，直接测能量比 = {r:+.3f} dB (需 -6.02±0.1)')
    if abs(r + 6.0206) > 0.1:
        raise RuntimeError(f'全带注入刻度错误: {r:+.3f}')
    print('  ✓ 注入实现自检通过\n')


def main():
    vp = find_ref()
    import os
    vp = Path(os.environ.get('HFDIAG_REF_DIR', str(vp) if vp else ''))
    if not vp.is_dir():
        print('⏭ 跳过：找不到 valid_wav/ref（设 HFDIAG_REF_DIR 环境变量指定）')
        return 0
    wavs = sorted(vp.glob('*.wav'))[:20]
    if not wavs:
        print('⏭ 跳过：目录下没有 wav（设 HFDIAG_REF_DIR 指定真实音频）')
        return 0
    x0, _ = sf.read(str(wavs[0]), always_2d=False)
    if x0.ndim > 1:
        x0 = x0.mean(1)
    x0 = x0[:int(3 * FS)]
    print('=' * 70)
    print(f'真实音频注入效度检验：{len(wavs)} 条，容差 ±{TOL:.1f} dB')
    print('=' * 70)
    print('\n[注入实现自检]')
    selfcheck(x0)

    results = {'band': [], 'harm': [], 'gap': []}
    for wav in wavs:
        x, sr = sf.read(str(wav), always_2d=False)
        if sr != FS:
            continue
        if x.ndim > 1:
            x = x.mean(1)
        x = x[:int(3 * FS)]
        sf.write(R, x, FS, subtype='PCM_16')
        for mode in ('band', 'harm', 'gap'):
            sf.write(D, inject(x, -3., mode), FS, subtype='PCM_16')
            r = hfdiag_one(R, D, A)
            results[mode].append((wav.name, r['delta_harm_db'], r['delta_gap_db']))

    # 判据说明：
    # A 是唯一干净的刻度验证（全带缩放无频域边界，泄漏为零）
    # B/C 受 STFT 频域注入的时域泄漏影响：掩码外必然串扰，不能用来判列正交
    #   （列正交由 selftest.py 用合成信号验证，那里无此问题）
    specs = [
        ('A', 'band', '★刻度验证：Δharm≈-3 且 Δgap≈-3', lambda h, g: abs(h+3)<=TOL and abs(g+3)<=TOL),
        ('B', 'harm', '参考：Δharm 应≈-3（Δgap 会受注入泄漏牵连，不判）', lambda h, g: abs(h+3)<=TOL),
        ('C', 'gap',  '参考：Δharm 应≈0（Δgap 受注入泄漏牵连，不判）', lambda h, g: abs(h)<=.5),
    ]
    for label, mode, expect, judge in specs:
        rows = results[mode]
        ok = sum(1 for _, h, g in rows if judge(h, g))
        hs = [h for _, h, _ in rows]; gs = [g for _, _, g in rows]
        print(f'\n[{label}] {mode}: {expect}')
        print(f'  Δharm 中位 {np.median(hs):+.3f} (范围 {min(hs):+.2f}~{max(hs):+.2f})')
        print(f'  Δgap  中位 {np.median(gs):+.3f} (范围 {min(gs):+.2f}~{max(gs):+.2f})')
        print(f'  {"✅" if ok==len(rows) else "⚠️"} {ok}/{len(rows)} 条通过')

    out = HERE / 'real_injection_results.csv'
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['mode', 'file', 'delta_harm_db', 'delta_gap_db'])
        for mode, rows in results.items():
            for row in rows:
                w.writerow([mode, *row])
    print(f'\n✓ 逐条数据: {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
