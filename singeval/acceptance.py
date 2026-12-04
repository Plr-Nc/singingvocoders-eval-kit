#!/usr/bin/env python
"""交付验收：检查工具包是否完整、能否跑通。

跨平台（Windows / Linux / macOS）。不依赖任何外部数据。

    python acceptance.py
"""
import subprocess
import sys
from pathlib import Path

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
                   capture_output=True, text=True, encoding='utf-8', errors='replace')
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
                        capture_output=True, text=True, encoding='utf-8', errors='replace')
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

print('\n[5] 示例数据跑通')
ex_ref, ex_deg = ROOT / 'examples' / 'ref', ROOT / 'examples' / 'deg'
# 必须要求真的有 wav，不能只看目录在不在：仓库用 .gitkeep 保留了空目录，
# 只判 is_dir() 会让 acceptance 去跑空目录 → 0 对 → 返回 2 → 误报失败。
_has_wav = ex_ref.is_dir() and ex_deg.is_dir() and any(ex_ref.glob('*.wav'))
if _has_wav:
    r = subprocess.run([PY, str(HERE / 'run_eval.py'),
                        '--ref', str(ex_ref), '--deg', str(ex_deg),
                        '-o', str(HERE / '_acceptance_out')],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    ok2 = r.returncode == 0
    print(f'   {"✅ 通过" if ok2 else "❌ 失败"}')
    if not ok2:
        print('   ' + (r.stdout + r.stderr).strip().splitlines()[-1][:200])
        fails.append('examples')
else:
    print('   ⏭ 跳过（examples/ 下没有音频素材）')

# 清理本脚本产生的临时文件，不留垃圾
import shutil as _sh
for _tmp in ('_patho', '_acceptance_out'):
    _t = HERE / _tmp
    if _t.exists():
        _sh.rmtree(_t, ignore_errors=True)

print('\n' + '=' * 64)
if fails:
    print(f'❌ 有 {len(fails)} 项未通过: {fails}')
    sys.exit(1)
print('✅ 全部通过，工具包可用')
