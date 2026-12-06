#!/usr/bin/env python
"""HFDiag 边界与不变量自检（纯 CPU，不占 GPU）。

专找正常数据测不出的 bug：
    1. 聚合一致性：detail.csv 的中位 == summary.csv 的 *_median
    2. 逐行恒等式：delta_hrr == delta_harm - delta_gap
    3. 字段范围：frames_pct / mask_coverage 必须在 [0,1]
    4. 边界输入：静音 / 极短 / 纯噪声 / 48k / 立体声 / NaN 输入
    5. 参数边界：band 太窄 / max_dur=0 / energy 窗口
    6. 确定性：同样输入跑两次，结果逐位相同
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from singeval.eval_hfdiag import (  # noqa: E402
    FIELDS,
    NON_NUMERIC_FIELDS,
    hfdiag_one,
    summarize_rows as summarize,
)

FS = 44100
T = np.arange(int(3 * FS)) / FS
R = Path(tempfile.mkdtemp(prefix='edge_')) / 'r.wav'
D = R.with_name('d.wav')
FAILED = []


def args(**kw):
    a = type('A', (), dict(sr=FS, n_fft=4096, hop=256, band_lo=3000., band_hi=5000.,
                           alpha=.35, peak_db=10., min_dist=8, frame_pct=40.,
                           win=.15, step=.075, pct=25., max_dur=3.,
                           window_mode='head'))()
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def tone(f0=440, dur=3.0, sr=FS):
    t = np.arange(int(dur * sr)) / sr
    return sum(np.sin(2*np.pi*k*f0*t)/k for k in range(1, 30) if k*f0 < 8000)


def check(name, cond, detail=''):
    print(f'  [{"✓" if cond else "✗"}] {name:42s} {detail}')
    if not cond:
        FAILED.append(name)


def run(ref, deg, a=None):
    sf.write(R, ref, a.sr if a else FS, subtype='PCM_16')
    sf.write(D, deg, a.sr if a else FS, subtype='PCM_16')
    return hfdiag_one(R, D, a or args())


def main():
    print('=' * 74)
    print('HFDiag 边界与不变量自检（CPU only）')
    print('=' * 74)

    x = tone()
    y = x * 0.8

    # ── 1. 逐行恒等式 ─────────────────────────────────────────
    print('\n[1] 逐文件恒等式 ΔHRR = Δharm − Δgap')
    r = run(x, y)
    resid = r['delta_hrr_db'] - (r['delta_harm_db'] - r['delta_gap_db'])
    check('恒等式残差 < 0.01', abs(resid) < 0.01, f'{resid:.2e} dB（三列各取中位的舍入）')

    # ── 2. 聚合一致性 ─────────────────────────────────────────
    print('\n[2] 聚合一致性（detail 中位 == summary *_median）')
    rows = [run(x * (1 + i*0.01), y * (1 - i*0.01)) for i in range(5)]
    sm, med, col = summarize(rows, args())
    name_map = {'delta_harm_db':'delta_harm_median', 'delta_gap_db':'delta_gap_median',
                'delta_hrr_db':'delta_hrr_median', 'hf_p25_db':'hf_p25_median'}
    for k, sk in name_map.items():
        expect = round(float(np.median([r[k] for r in rows if np.isfinite(r[k])])), 4)
        got = sm[sk]
        check(f'summary {sk}', abs(expect - got) < 1e-9, f'{got}')

    # ── 3. 字段范围 ───────────────────────────────────────────
    print('\n[3] 字段范围合法性')
    check('frames_pct ∈ [0,1]', all(0 <= r['frames_pct'] <= 1 for r in rows))
    cov = [r['mask_coverage'] for r in rows if np.isfinite(r['mask_coverage'])]
    check('mask_coverage ∈ [0,1]', all(0 <= c <= 1 for c in cov),
          f'min={min(cov):.3f} max={max(cov):.3f}')

    # ── 4. 边界输入 ───────────────────────────────────────────
    print('\n[4] 边界输入（不能崩，且结果合理）')
    cases = [
        ('静音', np.zeros(FS), np.zeros(FS)),
        ('极短 0.05s', tone(440, .05), tone(440, .05) * .8),
        ('纯噪声', np.random.default_rng(0).normal(0, .1, 3*FS),
                 np.random.default_rng(1).normal(0, .08, 3*FS)),
        ('NaN 输入', np.full(3*FS, np.nan), x),
        ('常数 DC', np.ones(3*FS)*.1, np.ones(3*FS)*.08),
    ]
    for name, rr, dd in cases:
        try:
            o = run(rr, dd)
            finite = all(np.isfinite(o[k]) for k in FIELDS if k not in NON_NUMERIC_FIELDS)
            check(f'{name}: 不崩', True, f'有效帧={o["frames_used"]}/{o["frames_total"]}')
            if name == 'NaN 输入':
                check(f'{name}: 无 NaN 污染输出', finite or o['frames_used'] == 0,
                      f'finite={finite}')
        except Exception as e:
            check(f'{name}: 不崩', False, f'{type(e).__name__}: {e}')

    # ── 5. 采样率/声道 ────────────────────────────────────────
    print('\n[5] 采样率与声道')
    try:
        r48 = run(tone(440, 3, 48000), tone(440, 3, 48000)*.8, args(sr=48000))
        check('48k 输入正常', True, f'有效帧={r48["frames_used"]}')
    except Exception as e:
        check('48k 输入正常', False, str(e)[:60])
    try:
        stereo = np.stack([x, x*.5], axis=1)
        rst = run(stereo, stereo*.8)
        check('立体声输入正常', True, f'有效帧={rst["frames_used"]}')
    except Exception as e:
        check('立体声输入正常', False, str(e)[:60])

    # ── 6. 参数边界 ───────────────────────────────────────────
    print('\n[6] 参数边界')
    try:
        rn = run(x, y, args(band_lo=1000, band_hi=1100))
        check('窄频段被拒绝/安全', True, f'有效帧={rn["frames_used"]}')
    except SystemExit as e:
        check('窄频段被拒绝/安全', '太窄' in str(e), str(e)[:60])
    except Exception as e:
        check('窄频段被拒绝/安全', False, f'{type(e).__name__}: {e}')
    r0 = run(x, y, args(max_dur=0.))
    r1s = run(x, y, args(max_dur=1.))
    check('max_dur=0 不截断', r0['frames_total'] > r1s['frames_total'] * 2,
          f'0s={r0["frames_total"]}帧 vs 1s={r1s["frames_total"]}帧')
    re_ = run(x, y, args(window_mode='energy'))
    check('energy 模式可用', np.isfinite(re_['delta_harm_db']))

    # ── 7. 确定性 ─────────────────────────────────────────────
    print('\n[7] 确定性（同输入两次逐位相同）')
    r1 = run(x, y); r2 = run(x, y)

    def _eq(u, v):
        # NaN 与 NaN 视为相同（lag_ms 在"未对齐"时就是 NaN）
        if isinstance(u, float) and isinstance(v, float):
            return (np.isnan(u) and np.isnan(v)) or u == v
        return u == v

    same = all(_eq(r1[k], r2[k]) for k in FIELDS if k != 'file')
    check('两次结果逐位相同', same)

    # ── 8. 增益线性 ───────────────────────────────────────────
    print('\n[8] 增益线性（整体缩放读回）')
    for gdb in (-2., 1.5):
        g = 10 ** (gdb / 20)
        # ★ 归一化防 PCM_16 削波（否则缩放信息被毁）
        norm = 0.5 / max(np.max(np.abs(x)), np.max(np.abs(x * g)))
        o = run(x * norm, x * g * norm)
        check(f'整体 {gdb:+.1f}dB → Δharm', abs(o['delta_harm_db'] - gdb) < .1,
              f'{o["delta_harm_db"]:+.3f}')
        check(f'整体 {gdb:+.1f}dB → Δgap', abs(o['delta_gap_db'] - gdb) < .1,
              f'{o["delta_gap_db"]:+.3f}')
        check(f'整体 {gdb:+.1f}dB → level', abs(o['level_db'] - gdb) < .1,
              f'{o["level_db"]:+.3f}')
        check(f'整体 {gdb:+.1f}dB → adj 扣平', abs(o['delta_harm_adj']) < .1,
              f'{o["delta_harm_adj"]:+.3f}')

    print('\n' + '=' * 74)
    if FAILED:
        print(f'❌ {len(FAILED)} 项失败: {", ".join(FAILED)}')
        return 1
    print('✅ 全部通过')
    print('=' * 74)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
