#!/usr/bin/env python
"""HFDiag 仪器验证 —— 刻度 / 正交 / 恒等式 / 自检 / 增益 / 特异性 / 边界。

    python validate.py              # 全部断言（退出码 0 = 全过）
    python validate.py --sweep      # 额外跑噪声底 × f0 扫描（出曲线表）

算法来自 hfdiag.py，本脚本只做合成信号注入与断言。
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors='replace')
    except Exception:  # noqa: BLE001
        pass

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from singeval.eval_hfdiag import hfdiag_one  # noqa: E402

FS, DUR, TOL = 44100, 3.0, 0.10
T = np.arange(int(DUR * FS)) / FS
ARGS = NS(sr=FS, n_fft=4096, hop=256, band_lo=3000., band_hi=5000., alpha=.35,
          peak_db=10., min_dist=8, frame_pct=40., win=.15, step=.075,
          pct=25., max_dur=3.0, window_mode='head')

TMP = Path(tempfile.mkdtemp(prefix='hfval_'))
R, D = TMP / 'r.wav', TMP / 'd.wav'
FAILED = []


def harm(f0, g):
    """合成谐波串；3-5 kHz 谐波乘 g，其余不动。"""
    x = np.zeros_like(T)
    for k in range(1, int(18000 // f0)):
        a = 1.0 / k ** 1.1
        if 3000 <= k * f0 < 5000:
            a *= g
        x += a * np.sin(2 * np.pi * k * f0 * T + 0.3 * k)
    return x


def write_pair(hr, hd, noise_dbfs=-50):
    """ref/deg 共用同一噪声实现与归一化 —— 关键，否则增益差混入。"""
    peak = float(np.max(np.abs(hr)))
    noise = (peak * 10 ** (noise_dbfs / 20)) * np.random.default_rng(0).standard_normal(T.size)
    ref, deg = hr + noise, hd + noise
    norm = 0.5 / float(np.max(np.abs(ref)))
    sf.write(R, norm * ref, FS, subtype='PCM_16')
    sf.write(D, norm * deg, FS, subtype='PCM_16')


def check(name, cond, detail):
    print(f'  [{"✓" if cond else "✗"}] {name:36s} {detail}')
    if not cond:
        FAILED.append(name)


def inject(f0, gdb, noise=-50):
    write_pair(harm(f0, 1.0), harm(f0, 10 ** (gdb / 20)), noise)
    r = hfdiag_one(R, D, ARGS)
    return r['delta_harm_db'], r['delta_gap_db'], r


def find_real_ref():
    """优先用包内 examples/ref，其次向上找 examples/ref 或 valid_wav/ref；都没有返回 None。"""
    here = Path(__file__).resolve().parent
    for base in [Path.cwd(), here, here.parent]:
        for sub in ('examples/ref', 'valid_wav/ref'):
            c = base / sub
            if c.is_dir() and list(c.glob('*.wav')):
                return c
    for base in [Path.cwd(), here, *here.parents]:
        for sub in ('examples/ref', 'valid_wav/ref'):
            c = base / sub
            if c.is_dir() and list(c.glob('*.wav')):
                return c
    for base in [Path.cwd(), *Path.cwd().parents]:
        c = base / 'code' / 'SingingVocoders-hifigan' / 'valid_wav' / 'ref'
        if c.is_dir() and list(c.glob('*.wav')):
            return c
    return None


def main():
    ap = argparse.ArgumentParser(description='HFDiag 仪器验证')
    ap.add_argument('--sweep', action='store_true', help='附噪声底 × f0 扫描')
    args = ap.parse_args()

    print('=' * 70)
    print(f'HFDiag 验证：注入已知值 → 断言读回 ±{TOL:.2f} dB')
    print('=' * 70)

    print('\n[1] 刻度：注入 X dB → 读回 X dB')
    for f0 in (110, 220, 440):
        for gdb in (-1, -3, -6, -12):
            dh, _, _ = inject(f0, gdb)
            e = abs(dh - gdb)
            check(f'f0={f0:>3} 注入 {gdb:>3} dB', e <= TOL, f'读回 {dh:+.3f}，误差 {e:.3f}')

    print('\n[2] 正交：只压谐波 → Δgap ≈ 0（噪声 -50 dBFS）')
    for f0 in (220, 440):
        _, dg, _ = inject(f0, -3)
        check(f'f0={f0:>3} Δgap', abs(dg) <= 0.05, f'{dg:+.4f} dB')

    print('\n[3] 恒等式 ΔHRR = Δharm − Δgap')
    _, _, r = inject(440, -3)
    resid = r['delta_hrr_db'] - (r['delta_harm_db'] - r['delta_gap_db'])
    check('逐帧作差一致性', abs(resid) < 0.01, f'残差 {resid:.2e} dB')

    print('\n[4] 自检 ref vs ref → 全 0')
    sf.write(D, sf.read(R)[0], FS, subtype='PCM_16')
    r = hfdiag_one(R, R, ARGS)
    for k in ('delta_harm_db', 'delta_gap_db', 'delta_hrr_db', 'hf_p25_db', 'level_db'):
        check(f'self {k}', abs(r[k]) < 1e-9, f'{r[k]:+.6f}')

    print('\n[5] 已知行为：整体 -1 dB → 读回 -1 dB（不抗增益）')
    write_pair(harm(220, 1.0), 0.891250938 * harm(220, 1.0))
    r = hfdiag_one(R, D, ARGS)
    check('整体增益 -1 dB → Δharm', abs(r['delta_harm_db'] + 1) <= TOL,
          f'{r["delta_harm_db"]:+.3f} dB')
    check('整体增益 -1 dB → level', abs(r['level_db'] + 1) <= TOL,
          f'{r["level_db"]:+.3f} dB')
    check('整体增益 -1 dB → adj 扣平', abs(r['delta_harm_adj']) <= TOL,
          f'{r["delta_harm_adj"]:+.3f} dB')

    print('\n[6] 特异性：时移不误报（真实音频）')
    vp = find_real_ref()
    if vp:
        wavs = sorted(vp.glob('*.wav'))
        ref, _ = sf.read(str(wavs[0]), always_2d=False)
        ref = ref[:int(3 * FS)]
        if ref.ndim > 1:
            ref = ref.mean(1)
        sf.write(R, ref, FS, subtype='PCM_16')
        # 只测 1~10 个样本（0.02~0.23 ms）证明不了什么：实测把 deg 整体平移 30 ms
        # 而不补偿，Δgap 会从 -0.09 走到 +2.14 dB，量级超过真实声码器差异。
        # 因此这里测 10 / 20 / 50 ms，并要求对齐后残差足够小。
        print('  对齐开启：10 / 20 / 50 ms 平移应被补偿')
        for ms in (10, 20, 50):
            n_sh = int(round(ms * FS / 1000))
            sf.write(D, np.roll(ref, n_sh), FS, subtype='PCM_16')
            r = hfdiag_one(R, D, ARGS)
            check(f'{ms:>2} ms 时移 → Δharm', abs(r['delta_harm_db']) < 0.3,
                  f'{r["delta_harm_db"]:+.4f} dB（阈值 0.3）')
            check(f'{ms:>2} ms 时移 → Δgap', abs(r['delta_gap_db']) < 0.5,
                  f'{r["delta_gap_db"]:+.4f} dB（阈值 0.5）')
            print(f'       lag 估计 {r["lag_ms"]:+.3f} ms  status={r["lag_status"]}')

        # 反向断言：关掉对齐，50 ms 错位必须被检出（把失效模式钉进测试）
        n_sh = int(round(50 * FS / 1000))
        sf.write(D, np.roll(ref, n_sh), FS, subtype='PCM_16')
        r0 = hfdiag_one(R, D, NS(**{**vars(ARGS), 'align': 'none', 'max_lag_ms': 200.0}))
        check('50 ms 时移 + 不对齐 → Δharm 应显著', abs(r0['delta_harm_db']) > 1.0,
              f'{r0["delta_harm_db"]:+.4f} dB（阈值 >1.0）')
    else:
        print('  [—] 跳过（找不到 examples/ref 或 valid_wav/ref）')

    if args.sweep:
        print('\n[7] 噪声底 × f0 扫描（注入 -3 dB，看 Δharm 是否稳）')
        print(f'  {"f0":>5}{"噪声dBFS":>10}{"Δharm":>9}{"Δgap":>9}')
        print('  ' + '-' * 34)
        for f0 in (110, 220, 440):
            for ndb in (-60, -50, -40, -30, -20):
                dh, dg, _ = inject(f0, -3, noise=ndb)
                print(f'  {f0:>5}{ndb:>10}{dh:>9.2f}{dg:>9.3f}')
        print('  → 噪声 ≥ -40 dBFS 时 Δgap≈0；> -30 dBFS 时 Δharm 开始失真')

    print('\n' + '=' * 70)
    if FAILED:
        print(f'❌ {len(FAILED)} 项失败：{", ".join(FAILED)}')
        return 1
    print('✅ 全部通过：仪器刻度可信，可交付')
    print('=' * 70)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
