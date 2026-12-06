#!/usr/bin/env python
"""按音域（L1–L5）、声部（Alto/Tenor/Bass/Soprano）或自定义元数据做分层汇总与多系统显著性对照。

为什么需要
----------
`ALL.csv` 全局中位数会掩盖“中低音正常、高音区（L4/L5）塌陷”或不同声部的分化。
本脚本读取 `run_eval.py` 产出的 `ALL.csv`（或单指标明细 CSV），自动按：
  1. 音域分层（基于 `f0_ref_f0_median_hz`）：
       L1: <200 Hz | L2: 200–300 Hz | L3: 300–400 Hz | L4: 400–600 Hz | L5: >=600 Hz
  2. 声部分层（自动识别文件名中的 `Alto` / `Tenor` / `Bass` / `Soprano`）
  3. 可选 `--meta` CSV 提供的任意分组列（如 `seen` / `singer` / `technique`）
输出分组中位数表；若同时传入多个系统（如 `--inputs pre=a/ALL.csv amp=b/ALL.csv --baseline pre`），
还会按样本配对做双侧符号检验（Sign test）与 Wilcoxon 检验（总体及分音域）。

用法
----
    python stratify.py --inputs pre=out_pre/ALL.csv ft=out_ft/ALL.csv --baseline pre -o strat_out/
    python stratify.py --inputs out/ALL.csv -o strat_out/ --ref-dir valid_wav/ref
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

try:
    from .common import die, fix_stdio, info, ok, warn, write_csv
except ImportError:
    from common import die, fix_stdio, info, ok, warn, write_csv

fix_stdio()

PITCH_TIERS = (
    ("L1_<200Hz", 0.0, 200.0),
    ("L2_200-300Hz", 200.0, 300.0),
    ("L3_300-400Hz", 300.0, 400.0),
    ("L4_400-600Hz", 400.0, 600.0),
    ("L5_>=600Hz", 600.0, float("inf")),
)

# 常用汇总列与"越大越好 / 越小越好"方向定义（None=双向/诊断量，不判好坏）
METRIC_SPECS = (
    ("mcd_mcd_db", "lower"),
    ("lsd_lsd_db", "lower"),
    ("pesq_pesq", "higher"),
    ("hfdiag_delta_harm_db", "abs_lower"),
    ("hfdiag_delta_harm_adj", "abs_lower"),
    ("hfdiag_delta_gap_db", "abs_lower"),
    ("hfdiag_delta_hrr_db", "abs_lower"),
    ("hfdiag_hf_p25_db", "abs_lower"),
    ("f0_f0_rmse_cent", "lower"),
    ("f0_f0_bias_cent", "abs_lower"),
    ("f0_vuv_error_pct", "lower"),
    ("ring_ring_found", "lower"),
    ("ring_ring_excess_db", None),
    ("hftime_worst_50ms_db", "abs_lower"),
    ("hftime_onset_minus_sustain_db", None),
    ("abslevel_quiet_diff_db", "abs_lower"),
    ("abslevel_hnr_bias_db", "abs_lower"),
    ("mrstft_mrstft_sc", "lower"),
    ("mrstft_mrstft_mag_l1", "lower"),
    ("mrstft_subband_0_2756_lsd_db", "lower"),
    ("mrstft_subband_2756_5500_lsd_db", "lower"),
    ("mrstft_subband_5500_16000_lsd_db", "lower"),
    ("mrstft_subband_16000_22050_lsd_db", "lower"),
    ("mrstft_subband_16000_22050_energy_db", "abs_lower"),
    # 兼容直接喂单指标 CSV（非 ALL.csv 前缀）
    ("mcd_db", "lower"),
    ("lsd_db", "lower"),
    ("pesq", "higher"),
    ("delta_harm_db", "abs_lower"),
    ("delta_harm_adj", "abs_lower"),
    ("delta_gap_db", "abs_lower"),
    ("delta_hrr_db", "abs_lower"),
    ("hf_p25_db", "abs_lower"),
    ("f0_rmse_cent", "lower"),
    ("worst_50ms_db", "abs_lower"),
    ("hnr_bias_db", "abs_lower"),
    ("mrstft_sc", "lower"),
    ("mrstft_mag_l1", "lower"),
)

VOICE_RE = re.compile(r"(Soprano|Alto|Tenor|Bass)(?:-\d+)?", flags=re.IGNORECASE)


def _to_float(v) -> float:
    if v in (None, "", "nan", "NaN"):
        return float("nan")
    try:
        x = float(v)
        return x if np.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def pitch_tier(f0_hz: float) -> str:
    if not np.isfinite(f0_hz) or f0_hz <= 0:
        return "unknown"
    for label, lo, hi in PITCH_TIERS:
        if lo <= f0_hz < hi:
            return label
    return "unknown"


def voice_group(filename: str) -> str:
    m = VOICE_RE.search(filename)
    if not m:
        return "unknown"
    # Alto / Tenor / Bass / Soprano（首字母大写统一）
    part = m.group(1).capitalize()
    return part


def canonical_stem(filename: str) -> str:
    """去掉前导序号 `00_` 或 `#` 差异，便于跨目录匹配元数据。"""
    return Path(filename).stem


def _extract_f0_map(ref_dir: Path, names: list[str]) -> dict[str, float]:
    try:
        import pyworld as pw
        try:
            from .common import load_audio
        except ImportError:
            from common import load_audio
    except Exception:  # noqa: BLE001
        return {}

    out: dict[str, float] = {}
    ref_map = {p.name: p for p in ref_dir.iterdir() if p.is_file()}
    ref_stem = {p.stem.lower(): p for p in ref_dir.iterdir() if p.is_file()}
    for name in names:
        p = ref_map.get(name) or ref_stem.get(Path(name).stem.lower())
        if p is None:
            continue
        try:
            x, sr = load_audio(p, target_sr=44100)
            f0, _ = pw.harvest(x, sr, f0_floor=65.0, f0_ceil=1100.0, frame_period=5.0)
            voiced = f0[f0 > 0]
            if voiced.size >= 10:
                out[name] = float(np.median(voiced))
        except Exception:  # noqa: BLE001
            continue
    return out


def _read_csv_rows(path: Path) -> tuple[list[dict], list[str]]:
    with open(path, encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return rows, list(reader.fieldnames or [])


def _present_metrics(rows_by_sys: dict[str, list[dict]]) -> list[tuple[str, str | None]]:
    cols = set()
    for rows in rows_by_sys.values():
        for r in rows:
            cols |= set(r.keys())
    return [(col, direction) for col, direction in METRIC_SPECS if col in cols]


def _summarize_group(rows_by_sys: dict[str, list[dict]], group_key: str, metrics: list[tuple[str, str | None]]) -> list[dict]:
    out = []
    for sysname, rows in rows_by_sys.items():
        groups: dict[str, list[dict]] = {}
        for r in rows:
            groups.setdefault(r.get(group_key, "unknown"), []).append(r)
        order = sorted(groups.keys(), key=lambda g: (g == "unknown", g))
        for g in order:
            sub = groups[g]
            rec = {"system": sysname, group_key: g, "n_files": len(sub)}
            for col, _ in metrics:
                vals = [_to_float(r.get(col)) for r in sub]
                vals = [v for v in vals if np.isfinite(v)]
                if col == "ring_ring_found":
                    rec[f"{col}_rate"] = round(float(np.mean(vals)), 4) if vals else float("nan")
                else:
                    rec[f"{col}_median"] = round(float(np.median(vals)), 4) if vals else float("nan")
            out.append(rec)
    return out


def _is_worse(v_cand: float, v_base: float, direction: str) -> int | None:
    """返回 1=候选更差，0=候选更好，None=平局。"""
    if abs(v_cand - v_base) <= 1e-12:
        return None
    if direction == "lower":
        return 1 if v_cand > v_base else 0
    if direction == "higher":
        return 1 if v_cand < v_base else 0
    if direction == "abs_lower":
        return 1 if abs(v_cand) > abs(v_base) else 0
    return None


def _paired_compare(
    rows_by_sys: dict[str, list[dict]],
    baseline: str,
    group_key: str | None,
    metrics: list[tuple[str, str | None]],
) -> list[dict]:
    base_map = {r["file"]: r for r in rows_by_sys[baseline]}
    out = []
    for sysname, rows in rows_by_sys.items():
        if sysname == baseline:
            continue
        cand_map = {r["file"]: r for r in rows}
        common_files = sorted(set(base_map) & set(cand_map))
        if not common_files:
            continue
        if group_key is None:
            buckets = [("ALL", common_files)]
        else:
            tmp: dict[str, list[str]] = {}
            for fn in common_files:
                tmp.setdefault(base_map[fn].get(group_key, "unknown"), []).append(fn)
            buckets = [("ALL", common_files)] + [(k, tmp[k]) for k in sorted(tmp, key=lambda g: (g == "unknown", g))]

        for stratum, files in buckets:
            for col, direction in metrics:
                if direction is None or col == "ring_ring_found":
                    continue
                vb, vc = [], []
                for fn in files:
                    b = _to_float(base_map[fn].get(col))
                    c = _to_float(cand_map[fn].get(col))
                    if np.isfinite(b) and np.isfinite(c):
                        vb.append(b)
                        vc.append(c)
                if len(vb) < 3:
                    continue
                worse_flags = [w for b, c in zip(vb, vc) if (w := _is_worse(c, b, direction)) is not None]
                n_eff = len(worse_flags)
                n_worse = sum(worse_flags)
                sign_p = float(binomtest(n_worse, n_eff, 0.5).pvalue) if n_eff > 0 else float("nan")
                if direction == "abs_lower":
                    diffs = np.abs(vc) - np.abs(vb)
                elif direction == "higher":
                    diffs = np.asarray(vb) - np.asarray(vc)
                else:
                    diffs = np.asarray(vc) - np.asarray(vb)
                nz = diffs[np.abs(diffs) > 1e-12]
                wil_p = float(wilcoxon(nz).pvalue) if nz.size >= 5 else float("nan")
                out.append({
                    "baseline": baseline,
                    "candidate": sysname,
                    "stratum": stratum,
                    "metric": col,
                    "direction": direction,
                    "n_paired": len(vb),
                    "baseline_median": round(float(np.median(vb)), 4),
                    "candidate_median": round(float(np.median(vc)), 4),
                    "worse_count": n_worse,
                    "non_tie_count": n_eff,
                    "sign_p": round(sign_p, 6) if np.isfinite(sign_p) else float("nan"),
                    "wilcoxon_p": round(wil_p, 6) if np.isfinite(wil_p) else float("nan"),
                })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="按音域 L1–L5 / 声部 / 元数据分组汇总与配对检验")
    ap.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="待分析的 CSV，支持 `名称=路径` 或直接传路径（如 pretrained=pre/ALL.csv amp=amp/ALL.csv）",
    )
    ap.add_argument("--baseline", default=None, help="可选：对照系统名称（如 pretrained），用于输出配对显著性")
    ap.add_argument("--ref-dir", default=None, help="可选：当 CSV 无 F0 列时，用 pyworld 从参考音频提取 F0")
    ap.add_argument("--meta", default=None, help="可选：元数据 CSV（按 file 或文件名主干连接附加分组列）")
    ap.add_argument("--f0-col", default=None, help="可选：显式指定参考 F0 列名")
    ap.add_argument("-o", "--out", default="stratified_out", help="输出目录")
    args = ap.parse_args()

    inputs: dict[str, Path] = {}
    for item in args.inputs:
        if "=" in item and not Path(item).exists():
            name, path_s = item.split("=", 1)
            inputs[name] = Path(path_s)
        else:
            p = Path(item)
            name = p.parent.name if p.stem.upper() == "ALL" else p.stem
            inputs[name] = p

    rows_by_sys: dict[str, list[dict]] = {}
    for sysname, path in inputs.items():
        if not path.is_file():
            die(f"找不到输入文件: {path}")
        rows, _ = _read_csv_rows(path)
        if not rows:
            die(f"CSV 为空: {path}")
        rows_by_sys[sysname] = rows

    meta_by_file: dict[str, dict] = {}
    meta_cols: list[str] = []
    if args.meta:
        mp = Path(args.meta)
        if not mp.is_file():
            die(f"找不到元数据 CSV: {mp}")
        mrows, mfields = _read_csv_rows(mp)
        meta_cols = [c for c in mfields if c not in ("file", "filename")]
        for r in mrows:
            fn = r.get("file") or r.get("filename") or ""
            if fn:
                meta_by_file[fn] = r
                meta_by_file[Path(fn).stem] = r

    # 识别或补算参考 F0（优先从 CSV，其次从 --ref-dir）
    f0_col = args.f0_col
    if f0_col is None:
        sample_keys = set(next(iter(rows_by_sys.values()))[0].keys())
        for cand in ("f0_ref_f0_median_hz", "ref_f0_median_hz", "ref_f0_hz", "f0_hz"):
            if cand in sample_keys:
                f0_col = cand
                break

    f0_fallback: dict[str, float] = {}
    if f0_col is None and args.ref_dir:
        all_names = sorted({r["file"] for rows in rows_by_sys.values() for r in rows if r.get("file")})
        f0_fallback = _extract_f0_map(Path(args.ref_dir), all_names)
        if f0_fallback:
            info(f"已从 {args.ref_dir} 提取 {len(f0_fallback)} 条参考基频用于 L1–L5 分层")
        else:
            warn("未能从 --ref-dir 提取 F0（可能未安装 pyworld），音域分层将标记为 unknown")

    for rows in rows_by_sys.values():
        for r in rows:
            fn = r.get("file", "")
            f0_v = _to_float(r.get(f0_col)) if f0_col else f0_fallback.get(fn, float("nan"))
            r["_pitch_tier"] = pitch_tier(f0_v)
            r["_voice"] = voice_group(fn)
            if meta_cols:
                mrow = meta_by_file.get(fn) or meta_by_file.get(Path(fn).stem) or {}
                for mc in meta_cols:
                    r[mc] = mrow.get(mc, "unknown") or "unknown"

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    metrics = _present_metrics(rows_by_sys)
    if not metrics:
        die("输入 CSV 中未找到已知指标列")

    tier_rows = _summarize_group(rows_by_sys, "_pitch_tier", metrics)
    for r in tier_rows:
        r["pitch_tier"] = r.pop("_pitch_tier")
    tier_fields = ["system", "pitch_tier", "n_files"] + [k for k in tier_rows[0] if k not in ("system", "pitch_tier", "n_files")]
    write_csv(outdir / "stratified_pitch_tier.csv", tier_rows, tier_fields)

    voice_rows = _summarize_group(rows_by_sys, "_voice", metrics)
    for r in voice_rows:
        r["voice"] = r.pop("_voice")
    voice_fields = ["system", "voice", "n_files"] + [k for k in voice_rows[0] if k not in ("system", "voice", "n_files")]
    write_csv(outdir / "stratified_voice.csv", voice_rows, voice_fields)

    for mc in meta_cols:
        m_rows = _summarize_group(rows_by_sys, mc, metrics)
        write_csv(outdir / f"stratified_{mc}.csv", m_rows, list(m_rows[0].keys()))

    if len(rows_by_sys) >= 2:
        base = args.baseline or next(iter(rows_by_sys))
        if base not in rows_by_sys:
            die(f"--baseline {base} 不在输入系统列表中: {list(rows_by_sys)}")
        has_tiers = any(r["pitch_tier"] != "unknown" for r in tier_rows)
        comp = _paired_compare(rows_by_sys, base, "_pitch_tier" if has_tiers else None, metrics)
        if comp:
            write_csv(outdir / "paired_comparison.csv", comp, list(comp[0].keys()))

    print(f"\n{'='*64}")
    print(f"  音域分层汇总（L1–L5）→ {outdir / 'stratified_pitch_tier.csv'}")
    for r in tier_rows:
        print(f"    {r['system']:<12} {r['pitch_tier']:<15} n={r['n_files']}")
    print(f"  声部分层汇总         → {outdir / 'stratified_voice.csv'}")
    if len(rows_by_sys) >= 2 and (outdir / "paired_comparison.csv").exists():
        print(f"  配对显著性检验       → {outdir / 'paired_comparison.csv'}")
    print(f"{'='*64}")
    ok("分层汇总完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
