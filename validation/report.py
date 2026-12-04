#!/usr/bin/env python
"""HFDiag 出图 —— 解决字体重叠：自动找中文字体 + 按内容动态调画布。

    python report.py detail.csv -o figure.png
    或在 analyze.py 里加 --plot 自动调用

只画图，不改算法、不改数值。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def setup_font():
    """找系统中文字体，找不到就退回英文标签（绝不出现方框/重叠）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
                  'Source Han Sans SC', 'PingFang SC', 'WenQuanYi Micro Hei']
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams['font.sans-serif'] = [name]
            plt.rcParams['axes.unicode_minus'] = False
            return True
    # 没中文字体 → 全部用英文标签，避免豆腐块
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return False


def load(rows):
    """容错读取：缺列给空数组，不崩。"""
    d = {}
    for key in ('delta_harm_db', 'delta_gap_db', 'delta_hrr_db', 'hf_p25_db',
                'delta_harm_adj', 'level_db', 'mask_coverage'):
        vals = []
        for r in rows:
            v = r.get(key)
            if v in (None, '', 'nan'):
                continue
            try:
                f = float(v)
                if np.isfinite(f):
                    vals.append(f)
            except (ValueError, TypeError):
                continue
        d[key] = np.array(vals)
    return d


def make_figure(rows, out, lang=None):
    """出 2×2 四格图；返回输出路径。"""
    zh = setup_font() if lang is None else (lang == 'zh')
    import matplotlib.pyplot as plt

    d = load(rows)
    if len(d['delta_harm_db']) == 0:
        raise ValueError('没有有效数据')

    # 文字字典（无中文字体时自动切英文）
    L = {
        'scatter': '每个文件的 Δharm vs Δgap' if zh else 'Per-file Δharm vs Δgap',
        'harm': '谐波带 Δharm (dB)' if zh else 'Harmonic Δharm (dB)',
        'gap': '空隙 Δgap (dB)' if zh else 'Gap Δgap (dB)',
        'dist': '分布（中位数为竖线）' if zh else 'Distribution (line = median)',
        'adj': '扣电平前/后对比' if zh else 'Before/After level correction',
        'p25': '局部最差 hf_p25' if zh else 'Worst-window hf_p25',
        'n': f'n = {len(d["delta_harm_db"])}',
        'zero': '0 = 与参考一致' if zh else '0 = identical to ref',
    }

    # 画布随数量自适应：文件多时高度增加，避免标签挤在一起
    n = len(d['delta_harm_db'])
    fig_h = max(7.5, 6 + n * 0.04)
    fig, ax = plt.subplots(2, 2, figsize=(12, fig_h), dpi=150)
    fig.suptitle(L['scatter'], fontsize=13, y=0.98)
    fig.subplots_adjust(hspace=0.42, wspace=0.28, top=0.90, bottom=0.08)

    # (0,0) 散点：Δharm vs Δgap
    a = ax[0, 0]
    a.scatter(d['delta_harm_db'], d['delta_gap_db'], s=28, alpha=.7, edgecolor='none')
    a.axhline(0, color='gray', lw=.8, ls='--')
    a.axvline(0, color='gray', lw=.8, ls='--')
    a.set_xlabel(L['harm']); a.set_ylabel(L['gap'])
    a.set_title(L['zero'], fontsize=10)
    a.grid(alpha=.2)

    # (0,1) Δharm 分布
    a = ax[0, 1]
    a.hist(d['delta_harm_db'], bins=20, color='steelblue', alpha=.8, edgecolor='white')
    a.axvline(np.median(d['delta_harm_db']), color='crimson', lw=2)
    a.set_xlabel(L['harm']); a.set_ylabel('count' if not zh else '文件数')
    a.set_title(f'{L["dist"]}  {L["n"]}', fontsize=10)
    a.grid(alpha=.2)

    # (1,0) 扣电平前后
    a = ax[1, 0]
    if len(d.get('delta_harm_adj', 0)):
        x = np.arange(len(d['delta_harm_db']))
        a.plot(x, d['delta_harm_db'], 'o-', ms=4, alpha=.7, label='Δharm')
        a.plot(x, d['delta_harm_adj'], 's-', ms=4, alpha=.7, label='Δharm_adj')
        a.axhline(0, color='gray', lw=.8, ls='--')
        a.legend(fontsize=9)
    a.set_xlabel('file index' if not zh else '文件序号'); a.set_ylabel('dB')
    a.set_title(L['adj'], fontsize=10)
    a.grid(alpha=.2)

    # (1,1) hf_p25
    a = ax[1, 1]
    a.hist(d['hf_p25_db'], bins=20, color='darkorange', alpha=.8, edgecolor='white')
    a.axvline(np.median(d['hf_p25_db']), color='crimson', lw=2)
    a.set_xlabel('dB'); a.set_ylabel('count' if not zh else '文件数')
    a.set_title(L['p25'], fontsize=10)
    a.grid(alpha=.2)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description='HFDiag 出图')
    ap.add_argument('csv', help='detail.csv')
    ap.add_argument('-o', '--out', default='figure.png')
    ap.add_argument('--lang', choices=['zh', 'en'], help='强制语言（默认自动探测）')
    args = ap.parse_args()

    with open(args.csv, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    p = make_figure(rows, args.out, args.lang)
    print(f'✓ 已出图 {p}')


if __name__ == '__main__':
    main()
