#!/usr/bin/env python
"""HFDiag 统一入口 —— 一个命令出诊断 + 汇总。

    python analyze.py --ref 原声目录 --deg 待测目录 -o out/
    python analyze.py --ref X --deg X --validate          # 自检
    python analyze.py --ref X --deg Y -o out/ --plot      # 顺便出图

核心算法通过 hfdiag.py 垫片转发到 singeval/eval_hfdiag.py（单一实现源）。
本文件只负责：参数解析、文件遍历、写 CSV、组织输出。
"""
from __future__ import annotations

import argparse
import csv
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Progress, die, info, ok, pair_files, warn, write_csv, write_summary  # noqa: E402
from hfdiag import FIELDS, hfdiag_one, params_str  # noqa: E402

H = argparse.SUPPRESS

# 默认参数与原 eval_hfdiag.py 完全一致
DEFAULTS = dict(sr=44100, n_fft=4096, hop=256, band_lo=3000., band_hi=5000.,
                alpha=.35, peak_db=10., min_dist=8, frame_pct=40., win=.15,
                step=.075, pct=25., max_dur=3., window_mode='head',
                align='auto', max_lag_ms=200.)


def build_args(ap):
    ap.add_argument('--ref', help='参考音频目录（真值）')
    ap.add_argument('--deg', help='待测音频目录（生成）')
    ap.add_argument('-o', '--out', default='hf_out', help='输出目录（默认 hf_out）')
    ap.add_argument('--limit', type=int, help='只处理前 N 对')
    ap.add_argument('--validate', action='store_true', help='先自检（ref=deg）再跑')
    ap.add_argument('--plot', action='store_true', help='顺便出图（需 matplotlib）')
    ap.add_argument('--quiet', action='store_true', help='只写文件，终端不打结论')
    # 对齐开关放在可见参数里：它会改变数值，不该藏进 --show-advanced
    ap.add_argument('--align', choices=['auto', 'none'], default='auto',
                    help='auto=GCC-PHAT 估计并补偿整体时延（默认）；none=关闭，用于对照')
    ap.add_argument('--max-lag-ms', type=float, default=200.,
                    help='时延搜索上限（毫秒），默认 200')
    for k, typ in [('band-lo', float), ('band-hi', float), ('sr', int), ('n-fft', int),
                   ('hop', int), ('alpha', float), ('peak-db', float), ('min-dist', int),
                   ('frame-pct', float), ('win', float), ('step', float), ('pct', float),
                   ('max-dur', float)]:
        ap.add_argument('--' + k, type=typ, default=DEFAULTS[k.replace('-', '_')], help=H)
    ap.add_argument('--window-mode', choices=['head', 'energy'],
                    default=DEFAULTS['window_mode'], help=H)
    return ap


def run_one(ref, deg, args):
    """跑一对，返回 row dict。算法调用只有这一行。"""
    return hfdiag_one(ref, deg, args)


def summarize(rows, args):
    """写汇总 CSV，返回主结果 dict。字段与原版一致。"""
    col = lambda k: [r[k] for r in rows if np.isfinite(r[k])]
    if not col('delta_harm_db'):
        die('全部文件都无有效帧。检查：静音/纯噪声/过短？频段是否合适？采样率是否正常？')
    med = lambda k: round(float(np.median(col(k))), 4)
    summary = {
        'metric': 'delta_harm_dB', 'n': len(col('delta_harm_db')),
        'delta_harm_median': med('delta_harm_db'),
        'delta_harm_adj_median': med('delta_harm_adj'),
        'delta_gap_median': med('delta_gap_db'),
        'delta_hrr_median': med('delta_hrr_db'),
        'hf_p25_median': med('hf_p25_db'),
        'level_db_median': med('level_db'),
        'mask_coverage_median': med('mask_coverage'),
        'outlier_frames_pct_median': med('outlier_frames_pct'),
        'frames_pct_median': med('frames_pct'),
        'mask_coverage_range': (f'{min(col("mask_coverage")):.2f}-{max(col("mask_coverage")):.2f}'
                                if col('mask_coverage') else 'nan'),
        # 口径串统一由 hfdiag.params_str 生成：手拼一份必然和明细里的 params 漂移
        # （此前这里手拼的串连 align 都没有，和 detail.csv 对不上）
        'params': params_str(args),
        'note': '报 *_median；正=生成比参考大；偏离≠质量',
    }
    return summary, med, col


def print_result(r, n, n_total):
    dh, dg = r['delta_harm_median'], r['delta_gap_median']
    p25, lv = r['hf_p25_median'], r['level_db_median']
    morph = (f'谐波带能量比参考低 {abs(dh):.2f} dB' if dh < -0.3 else
             f'谐波带能量比参考高 {dh:.2f} dB' if dh > 0.3 else
             '谐波带能量与参考基本一致（差 < 0.3 dB）')
    gap = (f'空隙也更干净 {abs(dg):.2f} dB' if dg < -0.25 else
           f'空隙被填充 {dg:.2f} dB' if dg > 0.25 else '空隙基本不变')
    print(f'\n{"="*54}\n结论（看这两行就够）\n{"="*54}')
    print(f'  高频偏离 : {morph}，{gap}')
    print(f'  局部最差 : hf_p25={p25:+.2f} dB   电平差 : {lv:+.2f} dB（仅诊断）')
    print(f'  已扣电平 : Δharm_adj={r["delta_harm_adj_median"]:+.2f} dB')
    out_pct = r.get('outlier_frames_pct_median', float('nan'))
    if np.isfinite(out_pct) and out_pct > 0.05:
        print(f'  ⚠ 超界帧占比中位 {out_pct*100:.1f}% —— 留下来的中位数可能偏乐观；先看 outlier_frames_pct 再引用')
    print(f'  ⚠ 偏离 ≠ 质量。判可闻性需另做 ABX / MOS。\n{"="*54}')
    ok(f'处理完成：{n}/{n_total} 个文件有效')


def main():
    ap = build_args(argparse.ArgumentParser(description='HFDiag 统一入口',
                                            epilog='高级参数默认与论文一致，一般不用改。'))
    a = ap.parse_args()

    if not a.ref or not a.deg:
        die('必须给 --ref 和 --deg。自检用同一个目录，或加 --validate。')

    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # --validate：先跑自检
    if a.validate:
        info('自检：ref vs ref（应全 0）')
        pairs = pair_files(a.ref, a.ref, limit=1)
        r = run_one(pairs[0][0], pairs[0][1], a)
        vals = [r[k] for k in ('delta_harm_db', 'delta_gap_db', 'delta_hrr_db', 'hf_p25_db')]
        if all(abs(v) < 1e-6 for v in vals):
            ok('自检通过')
        else:
            die(f'自检失败：{vals}')

    def _fmt(v):
        if isinstance(v, str):
            return v
        if isinstance(v, float):
            return f'{v:g}'
        return str(v)

    changed = [f'{k}={_fmt(getattr(a, k))}' for k, v in DEFAULTS.items()
               if getattr(a, k) != v]
    info(f'频段 {a.band_lo:g}-{a.band_hi:g} Hz'
         + (f'（非默认: {", ".join(changed)}）' if changed else ''))

    pairs = pair_files(a.ref, a.deg, limit=a.limit)
    rows = []
    with Progress(len(pairs)) as prog:
        for i, (ref, deg) in enumerate(pairs, 1):
            try:
                rows.append(run_one(ref, deg, a))
            except Exception as e:  # noqa: BLE001
                warn(f'跳过 {deg.name}: {e}')
            prog.update(i)

    summary, med, col = summarize(rows, a)
    detail = outdir / 'detail.csv'
    with redirect_stdout(StringIO()):
        write_csv(detail, rows, FIELDS)
    sp = outdir / 'summary.csv'
    with redirect_stdout(StringIO()):
        write_summary(sp, 'delta_harm_dB', col('delta_harm_db'), extra=summary)
    ok(f'已写入 {detail} / {sp}')

    if not a.quiet:
        print_result(summary, len(col('delta_harm_db')), len(pairs))

    if a.plot:
        try:
            from report import make_figure
            make_figure(rows, outdir / 'figure.png')
        except ImportError:
            warn('出图跳过：缺 matplotlib（pip install matplotlib）')


if __name__ == '__main__':
    main()
