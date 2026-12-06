#!/usr/bin/env python
"""run_eval.py —— 四个指标一次跑完（MCD / LSD / PESQ / HFDiag）。

用法：
    python run_eval.py --ref ref/ --deg deg/ -o out/
    python run_eval.py --ref ref/ --deg deg/ -o out/ --only mcd,hfdiag
    python run_eval.py --ref ref/ --deg deg/ -o out/ --serial
    python run_eval.py --ref ref/ --deg deg/ -o out/ --limit 5

产出：
    out/<指标>_detail.csv          逐文件明细
    out/<指标>_detail_summary.csv  汇总统计
    out/ALL.csv                    横向汇总（每对音频一行，含全部指标）

跨平台：Windows / Linux / macOS。
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

METRICS = {
    'mcd':    ('eval_mcd.py',    'MCD',    '梅尔倒谱失真'),
    'lsd':    ('eval_lsd.py',    'LSD',    '对数谱距离'),
    'pesq':   ('eval_pesq.py',   'PESQ',   '语音质量感知'),
    'hfdiag': ('eval_hfdiag.py', 'HFDiag', '3-5kHz 谐波/空隙'),
    # v1.1 新增：默认不跑（会明显变慢、且多数要口径标定），用 --only 显式启用。
    # 只注册经裁定保留的 5 个；smooth / timbre / alias 未纳入（见各自文件抬头）。
    'f0':     ('eval_f0.py',     'F0',     '音高（需 pyworld）'),
    'ring':   ('eval_ring.py',   'Ring',   '固定频率振铃音'),
    'hfcurve': ('eval_hfcurve.py', 'HFCurve', '频段扫描曲线'),
    'hftime': ('eval_hftime.py', 'HFTime', '时间结构（最差50ms/起音）'),
    'abslevel': ('eval_abslevel.py', 'AbsLevel', '安静帧电平+HNR'),
    'mrstft': ('eval_mrstft.py', 'MRSTFT', '多分辨率谱距离+0-22k分段'),
}
# 不给 --only 时只跑这四个：保持原有行为与耗时
DEFAULT_KEYS = ['mcd', 'lsd', 'pesq', 'hfdiag']
# 只有这些指标接受 --align / --max-lag-ms，别的脚本收到会报错
ALIGN_KEYS = {'hfdiag', 'ring', 'alias', 'hfcurve', 'hftime', 'abslevel',
              'smooth', 'timbre', 'f0', 'mrstft'}
try:  # 包内导入
    from .common import AUDIO_EXTS as AUDIO_EXT, fix_stdio
except ImportError:  # 直接以脚本运行
    from common import AUDIO_EXTS as AUDIO_EXT, fix_stdio

fix_stdio()

# AUDIO_EXTS 与评测脚本同源，杜绝两处列表不一致导致"报 N 对、实测 M 对"
TIMEOUT = 3600


# ────────────────────────── 前置检查 ──────────────────────────
def scan_pairs(ref_dir: Path, deg_dir: Path):
    """扫描两边音频，返回 (配对数, 仅ref有的, 仅deg有的, 错误)。

    配对按 stem 不区分大小写（Windows/macOS 文件系统本就不区分），
    与 common.pair_files 的行为保持一致。
    """
    def stems(d):
        if not d.is_dir():
            return None
        return {p.stem for p in d.iterdir() if p.suffix.lower() in AUDIO_EXT}

    r, d = stems(ref_dir), stems(deg_dir)
    if r is None:
        return 0, [], [], f'参考目录不存在: {ref_dir}'
    if d is None:
        return 0, [], [], f'待测目录不存在: {deg_dir}'

    r_ci = {x.lower() for x in r}
    d_ci = {x.lower() for x in d}
    only_ref = sorted(x for x in r if x.lower() not in d_ci)
    only_deg = sorted(x for x in d if x.lower() not in r_ci)
    return len(r_ci & d_ci), only_ref, only_deg, None


def preflight(args):
    """统一输入检查，返回 (配对数, 是否致命)。"""
    n, only_ref, only_deg, err = scan_pairs(Path(args.ref), Path(args.deg))
    if err:
        print(f'[错误] {err}')
        return 0, True

    print(f'参考: {args.ref}')
    print(f'待测: {args.deg}')
    print(f'配对: {n} 对')

    if n == 0:
        print('[错误] 没有任何可配对的文件。')
        print('       两个目录按文件名（不含扩展名）配对，请确认一致。')
        if only_ref[:3]:
            print(f'       仅参考目录有: {only_ref[:3]}')
        if only_deg[:3]:
            print(f'       仅待测目录有: {only_deg[:3]}')
        return 0, True

    if only_ref or only_deg:
        print('')
        print('⚠ 警告：两边文件数量不一致，以下文件不会被评测')
        if only_ref:
            print(f'   仅参考目录有 {len(only_ref)} 个: {only_ref[:5]}'
                  + (' ...' if len(only_ref) > 5 else ''))
        if only_deg:
            print(f'   仅待测目录有 {len(only_deg)} 个: {only_deg[:5]}'
                  + (' ...' if len(only_deg) > 5 else ''))
        print(f'   → 实际只评测 {n} 对。若不符预期，请先核对文件。')
    return n, False


# ────────────────────────── 指标执行 ──────────────────────────
def _backend_unavailable(detail_csv):
    """指标在缺依赖时会写 backend=unavailable 并正常退出——识别为"跳过"。"""
    try:
        with open(detail_csv, encoding='utf-8-sig') as fh:
            first = next(csv.DictReader(fh), None)
        return bool(first) and first.get('backend') == 'unavailable'
    except Exception:
        return False


def run_one(key, args, outdir):
    script = HERE / METRICS[key][0]
    detail = outdir / f'{key}_detail.csv'
    cmd = [PY, str(script), '--ref', args.ref, '--deg', args.deg, '-o', str(detail)]
    if args.limit:
        cmd += ['--limit', str(args.limit)]
    if key in ALIGN_KEYS:
        cmd += ['--align', args.align, '--max-lag-ms', str(args.max_lag_ms)]
        if getattr(args, 'window_mode', None):
            cmd += ['--window-mode', args.window_mode]
        if getattr(args, 'max_dur', None) is not None:
            cmd += ['--max-dur', str(args.max_dur)]

    name = METRICS[key][1]
    sub_env = dict(os.environ, PYTHONIOENCODING='utf-8')
    t0 = time.time()
    try:
        if args.verbose:
            # 流式转发子进程输出，能实时看到进度
            print(f'  ▶ {name} 开始…', flush=True)
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', bufsize=1,
                env=sub_env,
            )
            buf = []
            for line in proc.stdout:
                buf.append(line)
                s = line.strip()
                if s:
                    print(f'    [{name}] {s}', flush=True)
            proc.wait(timeout=TIMEOUT)
            code = proc.returncode
            out_text = ''.join(buf)
            err_text = ''
        else:
            print(f'  ▶ {name} 运行中…', flush=True)
            r = subprocess.run(
                cmd, capture_output=True, text=True,
                encoding='utf-8', errors='replace',
                timeout=TIMEOUT, env=sub_env,
            )
            code = r.returncode
            out_text, err_text = r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return key, False, time.time() - t0, f'超时（>{TIMEOUT}s）'
    el = time.time() - t0

    if code == 0:
        if _backend_unavailable(outdir / f'{key}_detail.csv'):
            return key, None, el, '未安装依赖'
        return key, True, el, ''

    err = (err_text or out_text).strip()
    last = err.splitlines()[-1][:200] if err else '未知错误'

    low = err.lower()
    if key == 'pesq' and any(k in low for k in ('no module named', 'pesq', 'wheel', 'compiler')):
        return key, None, el, '未安装 pesq 包'
    return key, False, el, last


def _tool_version():
    """从 __init__.py 里读版本号（脚本方式运行时没有包上下文，不能 import）。"""
    try:
        import re
        txt = (HERE / '__init__.py').read_text(encoding='utf-8')
        m = re.search(r'__version__\s*=\s*["\']([^"\']+)', txt)
        return m.group(1) if m else '?'
    except Exception:
        return '?'


def write_env(outdir, args, keys):
    """记录工具与依赖版本。

    论文复现要求能回答"这批数字是哪套环境跑出来的"，而 ALL.csv 里没有地方放
    版本信息。单独写一份 ENV.txt，不干扰已有列。
    """
    import platform
    lines = [f'eval-kit {_tool_version()}',
             f'python {platform.python_version()} ({platform.platform()})']
    for m in ('numpy', 'scipy', 'soundfile', 'pyworld', 'pesq', 'pysptk'):
        try:
            mod = __import__(m)
            lines.append(f'{m} {getattr(mod, "__version__", "?")}')
        except Exception:  # noqa: BLE001
            lines.append(f'{m} (未安装)')
    lines.append(f'指标: {",".join(keys)}')
    lines.append(
        f'align={args.align} max_lag_ms={args.max_lag_ms} limit={args.limit} '
        f'window_mode={getattr(args, "window_mode", None) or "default"} '
        f'max_dur={getattr(args, "max_dur", None) if getattr(args, "max_dur", None) is not None else "default(hfdiag/hfcurve/hftime=3s, ring/abslevel/f0/mrstft=full)"}'
    )
    lines.append('note=mcd/lsd/pesq 使用全文件且不做 --align 时延对齐')
    lines.append(f'ref={args.ref}')
    lines.append(f'deg={args.deg}')
    try:
        (outdir / 'ENV.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    except Exception as e:  # noqa: BLE001
        print(f'[提示] ENV.txt 写入失败（不影响结果）: {e}')


# ────────────────────────── 汇总合并 ──────────────────────────
def merge(outdir: Path, keys):
    """把各 detail.csv 按 file 列横向合并成 ALL.csv。"""
    rows, present = {}, []
    for key in keys:
        f = outdir / f'{key}_detail.csv'
        if not f.exists():
            continue
        with open(f, encoding='utf-8-sig') as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                continue
            present.append(key)
            for r in reader:
                name = r.get('file') or r.get('filename') or ''
                if not name:
                    continue
                d = rows.setdefault(name, {'file': name})
                for k, v in r.items():
                    if k in ('file', 'filename') or v in ('', None):
                        continue
                    d[f'{key}_{k}'] = v
    if not rows:
        return None

    allcols = set()
    for d in rows.values():
        allcols |= set(d.keys())
    cols = ['file']
    for key in (k for k in METRICS if k in present):
        cols += sorted(c for c in allcols if c.startswith(key + '_'))

    out = outdir / 'ALL.csv'
    with open(out, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval='')
        w.writeheader()
        for name in sorted(rows):
            w.writerow(rows[name])
    return out


# ────────────────────────── 主流程 ──────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description='指标一次跑完（默认 MCD / LSD / PESQ / HFDiag；v1.1 起可选 5 个新指标）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='示例：\n'
               '  python run_eval.py --ref examples/ref --deg examples/deg -o out\n'
               '  python run_eval.py --ref r/ --deg d/ -o out --only mcd,hfdiag\n'
               '  python run_eval.py --ref r/ --deg d/ -o out --only f0,hftime,ring\n'
               '  python run_eval.py --ref r/ --deg d/ -o out --align none   # 对照组\n')
    ap.add_argument('--ref', required=True, help='参考音频目录')
    ap.add_argument('--deg', required=True, help='待测音频目录')
    ap.add_argument('-o', '--out', default='eval_out', help='输出目录')
    ap.add_argument('--only', default='',
                    help=f'只跑部分，可选 {",".join(METRICS)}；不给则跑默认四项 '
                         f'({",".join(DEFAULT_KEYS)})')
    ap.add_argument('--limit', type=int, default=None, help='只处理前 N 对')
    ap.add_argument('--align', choices=['auto', 'none'], default='auto',
                    help='时延对齐（只作用于 HFDiag 系指标），默认 auto')
    ap.add_argument('--max-lag-ms', type=float, default=200.0,
                    help='时延搜索上限（毫秒），默认 200')
    ap.add_argument('--window-mode', choices=['head', 'energy'], default=None,
                    help='截断窗口模式（仅作用于 HFDiag 系指标；默认各自沿用脚本默认 head）')
    ap.add_argument('--max-dur', type=float, default=None,
                    help='截断时长秒数（仅作用于 HFDiag 系指标；不传时 hfdiag/hfcurve/hftime=3s，ring/abslevel/f0=全长）')
    ap.add_argument('--serial', action='store_true', help='串行执行（默认并行）')
    ap.add_argument('-v', '--verbose', action='store_true',
                    help='实时显示各指标的进度输出')
    args = ap.parse_args()

    raw = ([k.strip() for k in args.only.split(',') if k.strip()]
           if args.only else list(DEFAULT_KEYS))
    keys = list(dict.fromkeys(raw))          # 去重且保序（--only mcd,mcd 只跑一次）
    if len(keys) != len(raw):
        print(f'[提示] --only 有重复项，已去重: {raw} → {keys}')
    bad = [k for k in keys if k not in METRICS]
    if bad:
        sys.exit(f'未知指标: {bad}\n可选: {", ".join(METRICS)}')

    print('=' * 62)
    print('评测')
    print('=' * 62)

    n_pairs, fatal = preflight(args)
    if fatal:
        return 2
    # --limit 后实际处理的对数（用于报告，避免"扫描 20 对"被误读成"测了 20 对"）
    n_effective = min(n_pairs, args.limit) if args.limit else n_pairs
    if args.limit and args.limit < n_pairs:
        print(f'--limit {args.limit}：本次只评测前 {n_effective} 对')

    outdir = Path(args.out)
    # -o 常见误解：以为要填一个 csv 文件名，实际要的是目录
    if outdir.suffix.lower() in ('.csv', '.xlsx', '.json', '.txt'):
        print(f'[提示] -o 需要的是目录，不是文件名。')
        print(f'       已改用目录: {outdir.with_suffix("")}')
        outdir = outdir.with_suffix('')
    if outdir.exists() and outdir.is_file():
        print(f'[错误] 输出路径已存在且是文件: {outdir}')
        return 2
    outdir.mkdir(parents=True, exist_ok=True)
    print(f'输出: {outdir.resolve()}')
    print(f'指标: {", ".join(keys)}')
    print('-' * 62)
    write_env(outdir, args, keys)

    t0 = time.time()
    results = {}
    if args.serial or len(keys) == 1:
        for k in keys:
            key, ok, el, msg = run_one(k, args, outdir)
            results[key] = (ok, el, msg)
            _report(key, ok, el, msg)
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(keys))) as ex:
            futs = [ex.submit(run_one, k, args, outdir) for k in keys]
            for fut in futs:
                key, ok, el, msg = fut.result()
                results[key] = (ok, el, msg)
                _report(key, ok, el, msg)
    total = time.time() - t0

    print('-' * 62)
    ok_list = [k for k, v in results.items() if v[0] is True]
    skip_list = [k for k, v in results.items() if v[0] is None]
    fail_list = [k for k, v in results.items() if v[0] is False]

    if ok_list:
        merged = merge(outdir, keys)
        if merged:
            print(f'汇总 → {merged.name}  （{n_effective} 对）')

    print('')
    print(f'{"指标":<8}{"状态":<6}{"耗时":>8}  说明')
    print('-' * 62)
    for k in keys:
        ok, el, msg = results[k]
        tag = '✓' if ok is True else ('⏭' if ok is None else '✗')
        note = '' if ok is True else msg
        print(f'{METRICS[k][1]:<8}{tag:<6}{el:>7.1f}s  {note}')
    print('-' * 62)
    print(f'总计 {total:.1f}s（{len(ok_list)} 成功 / {len(skip_list)} 跳过 / {len(fail_list)} 失败）')

    # 关键配置检查：MCD 后端影响数值是否与文献可比，必须在报告里明说
    mcd_detail = outdir / 'mcd_detail.csv'
    if mcd_detail.exists():
        try:
            with open(mcd_detail, encoding='utf-8-sig') as fh:
                first = next(csv.DictReader(fh), None)
            if first and first.get('backend') == 'mfcc':
                print('')
                print('⚠ 注意：MCD 使用的是 mfcc 后端（未装 pysptk）。')
                print('   该数值与文献里的 SPTK MCD 不可直接比较——')
                print('   只能用于同一批数据内部排序，不能和论文表格对数字。')
                print('   要得到可发表数值：pip install pysptk')
        except Exception:
            pass

    if 'pesq' in skip_list and not fail_list:
        print('\n提示：PESQ 未安装。')
        print('  Linux/Mac : pip install pesq')
        print('  Windows   : conda install -c conda-forge pesq')
        print('  其余指标不受影响。')

    print(f'\n结果目录: {outdir.resolve()}')
    # 三态退出码：0=全过（含"跳过"）/ 1=部分失败 / 3=全失败；2 留给输入错误
    if fail_list and not ok_list:
        print(f'[退出码 3] 全部指标失败（{len(fail_list)} 个）')
        return 3
    if fail_list:
        print(f'[退出码 1] 部分失败：{fail_list}')
        return 1
    return 0


def _report(key, ok, el, msg):
    name = METRICS[key][1]
    if ok is True:
        print(f'  ✓ {name:<7} 完成 ({el:.1f}s)')
    elif ok is None:
        print(f'  ⏭ {name:<7} 跳过 ({msg})')
    else:
        print(f'  ✗ {name:<7} 失败 ({el:.1f}s)')
        if msg:
            print(f'     {msg}')


if __name__ == '__main__':
    raise SystemExit(main())
