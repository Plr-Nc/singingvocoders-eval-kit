#!/usr/bin/env python
"""PESQ（Perceptual Evaluation of Speech Quality，ITU-T P.862）—— 逐文件计算。

定义（固定，写进文档）
----------------------
- 参考实现：[pesq](https://pypi.org/project/pesq/) 0.0.4（同 ITU-T P.862 参考 C 代码）
- 宽带回退模式 wb（需 16 kHz）、窄带 nb（需 8 kHz）
- **强制重采样**：PESQ 只接受 8k / 16k，44.1k 必须先降采样
- 输入转 int16 PCM（参考 C 代码按 16bit 定点处理，float 会导致电平不对）
- 输出 MOS-LQO，范围约 -0.5 ~ 4.5，**越大越好**

⚠️ 注意（答辩要能解释）
- PESQ 是为**语音**编码/传输损伤设计的，对歌唱的颤音、高频泛音不敏感
- 所以它只能作辅助指标，主指标应看 MCD / LSD

安装
----
    pip install pesq        # 只有 sdist，需要 C 编译器（AutoDL 有 gcc，能过）

用法
----
    python tools/eval/eval_pesq.py --ref 参考目录 --deg 待测目录 -o out.csv
    python tools/eval/eval_pesq.py --ref A --deg B --mode nb --sr 8000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:  # 包内导入（pip 安装后 / python -m singeval.eval_pesq）
    from .common import (
        Progress,
        die,
        info,
        load_audio,
        ok,
        pair_files,
        to_int16,
        warn,
        write_csv,
        write_summary,
    )
except ImportError:  # 直接以脚本运行（python singeval/eval_pesq.py）
    from common import (
        Progress,
        die,
        info,
        load_audio,
        ok,
        pair_files,
        to_int16,
        warn,
        write_csv,
        write_summary,
    )


def pesq_one(ref_path: Path, deg_path: Path, sr: int, mode: str) -> float:
    from pesq import PesqError, pesq

    ref, sr_ref = load_audio(ref_path, target_sr=sr)
    deg, sr_deg = load_audio(deg_path, target_sr=sr)
    if sr_ref != sr or sr_deg != sr:  # 理论上不会发生，留个保险
        die(f"重采样失败：期望 {sr}，实际 ref={sr_ref} deg={sr_deg}")

    n = min(ref.size, deg.size)
    if n < ref.size or n < deg.size:
        warn(f"{deg_path.name}: 长度不一致（{ref.size} vs {deg.size}），按较短的对齐")
    ref, deg = ref[:n], deg[:n]

    score = pesq(sr, to_int16(ref), to_int16(deg), mode, on_error=PesqError.RETURN_VALUES)
    return float(score)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="PESQ（逐文件）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--ref", required=True, help="参考音频目录（真值）")
    ap.add_argument("--deg", required=True, help="待测音频目录（生成）")
    ap.add_argument("-o", "--out", default=None, help="明细 CSV 路径")
    ap.add_argument("--mode", choices=["wb", "nb"], default="wb", help="wb=宽带(16k) nb=窄带(8k)")
    ap.add_argument("--sr", type=int, default=None, help="分析采样率，默认 wb->16000, nb->8000")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 对")
    args = ap.parse_args()

    try:
        import pesq  # noqa: F401
    except Exception:
        die(
            "没装 pesq。请先执行：\n"
            "    pip install pesq\n"
            "（该包只有 sdist，需要 C 编译器；若编译失败，可试：\n"
            "    conda install -c conda-forge gcc_linux-64 gxx_linux-64  然后再 pip install pesq）"
        )

    sr = args.sr or (16000 if args.mode == "wb" else 8000)
    if args.mode == "wb" and sr != 16000:
        die("wb 模式只支持 16000 Hz")
    if args.mode == "nb" and sr != 8000:
        die("nb 模式只支持 8000 Hz")

    info(f"模式={args.mode} 分析采样率={sr}（输入会被强制重采样到该采样率）")

    pairs = pair_files(args.ref, args.deg, limit=args.limit)
    rows: list[dict] = []
    values: list[float] = []
    failed = 0
    with Progress(len(pairs)) as prog:
        for i, (ref, deg) in enumerate(pairs, 1):
            try:
                s = pesq_one(ref, deg, sr, args.mode)
                ok_val = bool(np.isfinite(s) and s > 0)
                # 失败时写 nan：避免 -1/-2 这类错误码流进 ALL.csv 被误读成"分数很低"
                rows.append({"file": deg.name, "pesq": s if ok_val else float("nan"),
                             "mode": args.mode, "sr": sr})
                if ok_val:
                    values.append(s)
                else:
                    failed += 1
                    warn(f"{deg.name}: PESQ 返回 {s}（计算失败，detail 记为 nan）")
            except Exception as e:  # noqa: BLE001
                failed += 1
                warn(f"跳过 {deg.name}: {e}")
            prog.update(i)

    if not rows:
        die("没有任何文件计算成功")

    if args.out:
        write_csv(args.out, rows, list(rows[0].keys()))
        summary_path = Path(args.out).with_name(Path(args.out).stem + "_summary.csv")
    else:
        summary_path = "pesq_summary.csv"

    write_summary(
        summary_path,
        "PESQ_MOS_LQO",
        values,
        extra={
            "mode": args.mode,
            "sr": sr,
            "failed": failed,
            "note": "越大越好，满值约 4.5；为语音设计，对歌唱仅供参考",
        },
    )
    ok(f"处理完成：{len(values)}/{len(pairs)} 个文件有效（失败 {failed} 个）")


if __name__ == "__main__":
    main()
