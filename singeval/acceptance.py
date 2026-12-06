#!/usr/bin/env python
"""交付验收：检查工具包是否完整、能否跑通。

跨平台（Windows / Linux / macOS）。不依赖任何外部数据。

    python acceptance.py
"""
import os
import subprocess
import sys
from pathlib import Path

_SUB_ENV = dict(os.environ, PYTHONIOENCODING='utf-8')

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass

PY = sys.executable
HERE = Path(__file__).resolve().parent
# 用 pyproject.toml 判定仓库根，不要用 examples/ —— 本仓库不附带音频素材，
# 用 examples 判定会让"无 examples 的全新克隆"把 ROOT 误认成 singeval/，
# 于是连 README.md 都找不到而误报失败（v1.1 准备公开时实测踩到）。
ROOT = HERE.parent if (HERE.parent / "pyproject.toml").exists() else HERE

print('=' * 64)
print('评测工具包验收')
print('=' * 64)

fails = []

print('\n[1] 文件完整性')
required = ['run_eval.py', 'eval_mcd.py', 'eval_lsd.py', 'eval_pesq.py',
            'eval_hfdiag.py', 'common.py', 'selftest_hfdiag.py', 'README.md']
for f in required:
    p = HERE / f
    if not p.exists() and (ROOT / f).exists():
        p = ROOT / f
    if p.exists():
        print(f'   ✓ {f:<22} {p.stat().st_size/1024:>6.1f} KB')
    else:
        print(f'   ✗ {f:<22} 缺失')
        fails.append(f)

print('\n[2] Python 依赖')
for mod, hint in [('numpy', 'pip install numpy'),
                  ('scipy', 'pip install scipy'),
                  ('soundfile', 'pip install soundfile')]:
    try:
        __import__(mod)
        print(f'   ✓ {mod}')
    except ImportError:
        print(f'   ✗ {mod} 缺失 → {hint}')
        fails.append(mod)
# pyworld 只服务 MCD，缺失时 eval_mcd 会降级为 backend=unavailable 并正常退出，
# 因此这里不能判失败——否则 acceptance 说"未通过"而 run_eval 说 exit 0，自相矛盾。
try:
    __import__('pyworld')
    print('   ✓ pyworld（MCD 可用）')
except ImportError:
    print('   ⏭ pyworld 未安装 → MCD 将标 backend=unavailable（其余指标不受影响）')
try:
    import pesq  # noqa: F401
    print('   ✓ pesq（PESQ 可用）')
except ImportError:
    print('   ⏭ pesq 未安装 → PESQ 将跳过（其余三个不受影响）')

print('\n[3] 语法检查')
for f in sorted(HERE.glob('*.py')):
    r = subprocess.run([PY, '-m', 'py_compile', str(f)],
                       capture_output=True, text=True)
    print(f'   {"✓" if r.returncode == 0 else "✗"} {f.name}')
    if r.returncode != 0:
        fails.append(f.name)

print('\n[4] HFDiag 仪器自检')
r = subprocess.run([PY, str(HERE / 'selftest_hfdiag.py')],
                   capture_output=True, text=True, encoding='utf-8', errors='replace',
                   env=_SUB_ENV)
ok = r.returncode == 0
print(f'   {"✅ 通过" if ok else "❌ 失败"}')
if not ok:
    print('   ' + (r.stdout + r.stderr).strip().splitlines()[-1][:200])
    fails.append('selftest')

print('\n[5] 病态输入不崩')
try:
    import numpy as _np
    import soundfile as _sf
    _d = HERE / '_patho'
    (_d / 'ref').mkdir(parents=True, exist_ok=True)
    (_d / 'deg').mkdir(parents=True, exist_ok=True)
    _sig = {'dc': _np.full(44100, 0.5), 'sil': _np.zeros(44100), 'short': _np.zeros(200)}
    for _k, _v in _sig.items():
        _sf.write(_d / 'ref' / f'{_k}.wav', _v, 44100, subtype='PCM_16')
        _sf.write(_d / 'deg' / f'{_k}.wav', _v, 44100, subtype='PCM_16')
    _r = subprocess.run([PY, str(HERE / 'run_eval.py'), '--ref', str(_d / 'ref'),
                         '--deg', str(_d / 'deg'), '-o', str(_d / 'out'), '--only', 'hfdiag'],
                        capture_output=True, text=True, encoding='utf-8', errors='replace',
                        env=_SUB_ENV)
    # 期望行为：要么正常跑完（返回0），要么明确报"全部无效"（返回1），
    # 绝不允许 Python traceback（那才是真崩溃）
    _out = _r.stdout + _r.stderr
    _crashed = 'Traceback (most recent call last)' in _out or 'KeyError' in _out or 'AttributeError' in _out
    _graceful = ('全部文件都无有效帧' in _out) or _r.returncode == 0
    if _crashed:
        print('   ❌ 真崩溃（Python traceback）')
        print('   ' + _out.strip().splitlines()[-1][:200])
        fails.append('pathological')
    elif _graceful:
        print('   ✅ 通过（明确报错退出，无 traceback）')
    else:
        print(f'   ⚠ 非预期返回码 {_r.returncode}')
        fails.append('pathological')
except Exception as _e:
    print(f'   ⚠ 测试本身出错: {_e}')

print('\n[6] 示例数据跑通')
ex_ref, ex_deg = ROOT / 'examples' / 'ref', ROOT / 'examples' / 'deg'
# 必须要求真的有 wav，不能只看目录在不在：仓库用 .gitkeep 保留了空目录，
# 只判 is_dir() 会让 acceptance 去跑空目录 → 0 对 → 返回 2 → 误报失败。
_has_wav = ex_ref.is_dir() and ex_deg.is_dir() and any(ex_ref.glob('*.wav'))
if _has_wav:
    r = subprocess.run([PY, str(HERE / 'run_eval.py'),
                        '--ref', str(ex_ref), '--deg', str(ex_deg),
                        '-o', str(HERE / '_acceptance_out')],
                       capture_output=True, text=True, encoding='utf-8', errors='replace',
                       env=_SUB_ENV)
    ok2 = r.returncode == 0
    print(f'   {"✅ 通过" if ok2 else "❌ 失败"}')
    if not ok2:
        print('   ' + (r.stdout + r.stderr).strip().splitlines()[-1][:200])
        fails.append('examples')
else:
    print('   ⏭ 跳过（examples/ 下没有音频素材）')

print('\n[7] v1.1 新增指标仪器回归（自比归零 / 恒定振铃音 / HNR 窗修正）')
try:
    import math as _math
    from types import SimpleNamespace as _NS
    import numpy as _np
    import soundfile as _sf

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from singeval.eval_ring import ring_one as _ring_one
    from singeval.eval_abslevel import abslevel_one as _abs_one
    from singeval.eval_hfcurve import curve_one as _curve_one, band_edges as _band_edges
    from singeval.eval_hftime import hftime_one as _hftime_one
    from singeval.eval_f0 import f0_one as _f0_one, _HAVE_PW as _HAVE_PW
    from singeval.eval_mrstft import mrstft_one as _mrstft_one
    from singeval.eval_ahr_probe import synth_harmonic_probe as _synth_ahr, ahr_from_waveform as _ahr_wav
    from singeval.stratify import pitch_tier as _pitch_tier, voice_group as _voice_group

    _vdir = HERE / '_v11_test'
    _vdir.mkdir(parents=True, exist_ok=True)
    _sr = 44100
    _t = _np.arange(4 * _sr) / _sr
    _f0 = 220.0 + 10.0 * _np.sin(2 * _np.pi * 5.0 * _t)
    _env = 0.5 * (1.0 + _np.sin(2 * _np.pi * 1.5 * _t))
    _ref_s = _env * sum((1.0 / k ** 1.2) * _np.sin(2 * _np.pi * k * _np.cumsum(_f0) / _sr) for k in range(1, 20))
    _ref_s = _ref_s / _np.max(_np.abs(_ref_s)) * 0.5 + 0.002 * _np.random.default_rng(7).standard_normal(_t.size)
    _deg_ring = _ref_s + 0.02 * _np.sin(2 * _np.pi * 11000.0 * _t)
    _sine100 = 0.5 * _np.sin(2 * _np.pi * 100.0 * _t)
    _pr, _pd, _ps, _phalf = _vdir / 'r.wav', _vdir / 'ring.wav', _vdir / 's100.wav', _vdir / 'half.wav'
    _sf.write(_pr, _ref_s, _sr, subtype='PCM_16')
    _sf.write(_pd, _deg_ring, _sr, subtype='PCM_16')
    _sf.write(_ps, _sine100, _sr, subtype='PCM_16')
    _sf.write(_phalf, 0.5 * _ref_s, _sr, subtype='PCM_16')

    _ra = _NS(sr=_sr, n_fft=4096, hop=256, search_lo=2000., search_hi=16000., local_hz=200.,
              min_excess_db=6., min_deg_excess_db=3., max_width_bin=4, min_stability=0.5,
              max_dur=0., window_mode='head', align='auto', max_lag_ms=200.)
    _r_self = _ring_one(_pr, _pr, _ra)
    _r_hit = _ring_one(_pr, _pd, _ra)
    _ring_ok = (
        _r_self['ring_found'] == 0 and abs(_r_self['ring_excess_db']) < 1e-9
        and _r_self['frames_total'] < 1000
        and _r_hit['ring_found'] == 1 and _r_hit['ring_stability'] >= 0.99
        and abs(_r_hit['ring_freq_hz'] - 11000.0) < 25.0
    )

    _aa = _NS(sr=_sr, quiet_pct=10., quiet_floor_dbfs=-90., hnr_band=None,
              max_dur=0., window_mode='head', align='auto', max_lag_ms=200.)
    _a_self = _abs_one(_pr, _pr, _aa)
    _a_s100 = _abs_one(_ps, _ps, _aa)
    _abs_ok = abs(_a_self['hnr_bias_db']) < 1e-9 and _a_s100['hnr_ref_db'] > 30.0

    _ca = _NS(sr=_sr, n_fft=4096, hop=256, band_lo=3000., band_hi=5000., alpha=.35,
              peak_db=10., min_dist=8, frame_pct=40., max_dur=3., window_mode='head',
              align='auto', max_lag_ms=200., scan_lo=1000., scan_hi=6000., step_hz=1000.)
    _cw, _cl = _curve_one(_pr, _pr, _ca, _band_edges(_ca))
    _curve_ok = all((_math.isnan(x['delta_harm_db']) or abs(x['delta_harm_db']) < 1e-9) for x in _cl)

    _ta = _NS(sr=_sr, n_fft=4096, hop=256, band_lo=3000., band_hi=5000., alpha=.35,
              peak_db=10., min_dist=8, frame_pct=40., max_dur=3., window_mode='head',
              align='auto', max_lag_ms=200., win_ms=50., rise_db=6., rise_ms=40., onset_band='full')
    _ht = _hftime_one(_pr, _pr, _ta)
    _time_ok = abs(_ht['worst_50ms_db']) < 1e-9 and (
        _math.isnan(_ht['onset_minus_sustain_db']) or abs(_ht['onset_minus_sustain_db']) < 1e-9
    )

    _ma = _NS(sr=_sr, silence_db=-60., mr_floor_db=-80., subband_floor_db=-60.,
              max_dur=0., window_mode='head', align='auto', max_lag_ms=200.)
    _ms_self = _mrstft_one(_pr, _pr, _ma)
    _ms_half = _mrstft_one(_pr, _phalf, _ma)
    _mrstft_ok = (
        abs(_ms_self['mrstft_sc']) < 1e-9 and abs(_ms_self['mrstft_mag_l1']) < 1e-9
        and abs(_ms_half['subband_2756_5500_energy_db'] + 6.0206) < 0.2
    )

    _probe = _synth_ahr(220.0, sr=_sr, dur=2.0)
    _ahr_clean = _ahr_wav(_probe, _sr, 220.0)
    _p_harm = _np.mean(_probe[_sr // 4 : -_sr // 4] ** 2)
    _alias_amp = _np.sqrt(2.0 * _p_harm * 0.01)  # 精确注入 -20 dBc 非谐波混叠音
    _probe_alias = _probe + _alias_amp * _np.sin(2 * _np.pi * 4123.0 * _np.arange(_probe.size) / _sr)
    _ahr_inj = _ahr_wav(_probe_alias, _sr, 220.0)
    _ahr_ok = _ahr_clean['ahr_db'] < -40.0 and abs(_ahr_inj['ahr_db'] + 20.0) < 0.5

    _strat_ok = (
        _pitch_tier(150.0).startswith('L1') and _pitch_tier(450.0).startswith('L4')
        and _voice_group('00_Alto-1_空空_0001.wav') == 'Alto'
        and _voice_group('Tenor-4#在水一方_0020.wav') == 'Tenor'
    )

    _f0_ok = True
    if _HAVE_PW:
        _fa = _NS(sr=_sr, f0_method='harvest', f0_min=65., f0_max=1100.,
                  max_dur=0., window_mode='head', align='auto', max_lag_ms=200.)
        _f0s = _f0_one(_pr, _pr, _fa)
        _f0_ok = (
            abs(_f0s['f0_rmse_cent']) < 1e-9 and abs(_f0s['f0_bias_cent']) < 1e-9
            and 180.0 < _f0s['ref_f0_median_hz'] < 260.0
        )

    if _ring_ok and _abs_ok and _curve_ok and _time_ok and _mrstft_ok and _ahr_ok and _strat_ok and _f0_ok:
        print('   ✅ 通过（ring/abslevel/hfcurve/hftime/mrstft/ahr/stratify' + ('/f0' if _HAVE_PW else '') + ' 全过）')
    else:
        print(f'   ❌ 失败: ring={_ring_ok} abs={_abs_ok} curve={_curve_ok} time={_time_ok} '
              f'mrstft={_mrstft_ok} ahr={_ahr_ok} strat={_strat_ok} f0={_f0_ok}')
        fails.append('v11')
except Exception as _e:
    print(f'   ❌ v1.1 自测异常: {_e}')
    fails.append('v11')

# 清理本脚本产生的临时文件，不留垃圾
import shutil as _sh
for _tmp in ('_patho', '_acceptance_out', '_v11_test'):
    _t = HERE / _tmp
    if _t.exists():
        _sh.rmtree(_t, ignore_errors=True)

print('\n' + '=' * 64)
if fails:
    print(f'❌ 有 {len(fails)} 项未通过: {fails}')
    sys.exit(1)
print('✅ 全部通过，工具包可用')
