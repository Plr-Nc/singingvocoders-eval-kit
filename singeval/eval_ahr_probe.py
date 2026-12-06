#!/usr/bin/env python
r"""真·AHR（Aliasing-to-Harmonic Ratio，混叠谐波比）模型探针工具。

定位与边界
----------
真实歌声中“混叠噪声”与歌手本身的“气声/齿音”混叠在一起，`eval_alias.py` 只能给出
高频空隙填充代理量。要直接测量声码器非线性（如 LeakyReLU vs SnakeBeta / ADAA）的
真实混叠比例，必须向模型送入已知基频 $f_0$ 的测试信号，在输出波形中把**谐波带**
（$k f_0 \pm \Delta f$）与**非谐波/混叠折叠成分**严格分离：

    AHR = 10 * log10( P_non_harmonic / P_harmonic )   [dB]

（越小/越负越干净；如果 5512.5 Hz / 11025 Hz 上采样级产生严重混叠，非谐波能量会
明显抬升 `ahr_db`。）

两步用法（零 torch 依赖，纯音频接口）
-----------------------------------
1. 生成标准谐波测试信号与清单：
       python singeval/eval_ahr_probe.py generate -o probe_ref/
   随后用你的声码器对 `probe_ref/*.wav` 提特征并推理到 `probe_deg/`。
2. 测量输出波形的真 AHR（配合 `probe_ref/manifest.csv` 或显式 `--f0-hz`）：
       python singeval/eval_ahr_probe.py measure --deg probe_deg/ --ref probe_ref/ -o ahr.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal.windows import blackmanharris

try:
    from .common import Progress, die, fix_stdio, info, load_audio, ok, warn, write_csv, write_summary
except ImportError:
    from common import Progress, die, fix_stdio, info, load_audio, ok, warn, write_csv, write_summary

fix_stdio()

DEFAULT_F0S = (110.0, 220.0, 330.0, 440.0, 660.0, 880.0)
SUBBANDS = (
    ("0_2756", 0.0, 2756.0),
    ("2756_5500", 2756.0, 5500.0),
    ("5500_16000", 5500.0, 16000.0),
    ("16000_22050", 16000.0, 22050.0),
)
FIELDS = [
    "file",
    "f0_hz",
    "probe_type",
    "ahr_db",
    "ref_ahr_db",
    "delta_ahr_db",
    "ahr_0_2756_db",
    "ahr_2756_5500_db",
    "ahr_5500_16000_db",
    "ahr_16000_22050_db",
    "harm_power_db",
    "alias_power_db",
    "sr",
    "params",
]


def synth_harmonic_probe(f0: float, sr: int = 44100, dur: float = 2.0, rolloff: float = 1.0) -> np.ndarray:
    """合成带限谐波信号（仅整数次谐波 k*f0 < 0.45*sr，带 20 ms 淡入淡出防截断毛刺）。"""
    t = np.arange(int(round(dur * sr)), dtype=np.float64) / sr
    x = np.zeros_like(t)
    k_max = int((0.45 * sr) // f0)
    for k in range(1, k_max + 1):
        x += (1.0 / (k ** rolloff)) * np.sin(2.0 * np.pi * k * f0 * t)
    peak = float(np.max(np.abs(x))) if x.size else 1.0
    if peak > 0:
        x = 0.5 * x / peak
    fade = min(int(round(0.02 * sr)), x.size // 4)
    if fade > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
        x[:fade] *= ramp
        x[-fade:] *= ramp[::-1]
    return x


def generate_probes(out_dir: Path, sr: int = 44100, dur: float = 2.0, f0s=DEFAULT_F0S) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f0 in f0s:
        stem = f"probe_harm_{int(round(f0))}Hz"
        wav_path = out_dir / f"{stem}.wav"
        x = synth_harmonic_probe(float(f0), sr=sr, dur=dur, rolloff=1.0)
        sf.write(str(wav_path), x, sr, subtype="PCM_16")
        rows.append({"file": wav_path.name, "f0_hz": float(f0), "probe_type": "harmonic_1_over_k", "sr": sr, "dur": dur})
    manifest = out_dir / "manifest.csv"
    write_csv(manifest, rows, ["file", "f0_hz", "probe_type", "sr", "dur"])
    ok(f"已生成 {len(rows)} 条谐波探针信号至 {out_dir}")
    return manifest


def ahr_from_waveform(
    x: np.ndarray,
    sr: int,
    f0: float,
    n_fft: int = 8192,
    hop: int = 512,
    trim_s: float = 0.15,
    harm_half_hz: float | None = None,
    dc_cut_hz: float = 50.0,
) -> dict:
    """按固定基频 f0 计算真 AHR（dB）与各频段 AHR。"""
    trim_n = int(round(trim_s * sr))
    if x.size > 2 * trim_n + n_fft:
        x = x[trim_n : x.size - trim_n]
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    # 不做零填充、改用 4 项 Blackman-Harris 窗（旁瓣 -92 dB），避免首尾零填截断
    # 跳变把 -27 dB 边缘泄漏混进非谐波带
    win = blackmanharris(n_fft, sym=False)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    mag = np.abs(np.fft.rfft(frames * win, axis=1)).T
    pow_spec = np.mean(mag ** 2, axis=1)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    df = sr / n_fft
    if harm_half_hz is None:
        # Blackman-Harris 主瓣半宽 4 bin（≈21.5 Hz @ 8192），留足安全边际同时不超过 f0/3
        harm_half_hz = min(max(4.5 * df, 25.0), 0.35 * f0)

    harm_mask = np.zeros_like(freqs, dtype=bool)
    k = 1
    while k * f0 <= freqs[-1]:
        harm_mask |= np.abs(freqs - k * f0) <= harm_half_hz
        k += 1
    valid_mask = freqs >= dc_cut_hz
    alias_mask = valid_mask & (~harm_mask)

    p_harm = float(np.sum(pow_spec[harm_mask & valid_mask]))
    p_alias = float(np.sum(pow_spec[alias_mask]))
    ahr_db = 10.0 * np.log10((p_alias + 1e-20) / (p_harm + 1e-20)) if p_harm > 0 else float("nan")

    sub = {}
    for tag, lo, hi in SUBBANDS:
        if lo >= sr / 2.0:
            sub[tag] = float("nan")
            continue
        bmask = valid_mask & (freqs >= lo) & ((freqs <= sr / 2.0) if hi >= sr / 2.0 else (freqs < hi))
        ph = float(np.sum(pow_spec[bmask & harm_mask]))
        pa = float(np.sum(pow_spec[bmask & (~harm_mask)]))
        sub[tag] = 10.0 * np.log10((pa + 1e-20) / (ph + 1e-20)) if ph > 0 else float("nan")

    return {
        "ahr_db": ahr_db,
        "sub": sub,
        "harm_power_db": 10.0 * np.log10(p_harm + 1e-20),
        "alias_power_db": 10.0 * np.log10(p_alias + 1e-20),
    }


def _load_manifest(manifest_path: Path | None) -> dict[str, tuple[float, str]]:
    if manifest_path is None or not manifest_path.exists():
        return {}
    out: dict[str, tuple[float, str]] = {}
    with open(manifest_path, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            name = r.get("file") or ""
            if not name:
                continue
            out[Path(name).stem.lower()] = (float(r["f0_hz"]), r.get("probe_type") or "probe")
    return out


def _infer_f0_from_name(stem: str) -> float | None:
    import re

    m = re.search(r"(\d+(?:\.\d+)?)\s*hz", stem, flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


def measure_probes(args) -> int:
    deg_dir = Path(args.deg)
    if not deg_dir.is_dir():
        die(f"待测目录不存在: {deg_dir}")
    ref_dir = Path(args.ref) if args.ref else None
    manifest_path = Path(args.manifest) if args.manifest else (ref_dir / "manifest.csv" if ref_dir else None)
    meta = _load_manifest(manifest_path)

    wavs = sorted(p for p in deg_dir.iterdir() if p.is_file() and p.suffix.lower() in (".wav", ".flac", ".ogg", ".mp3"))
    if not wavs:
        die(f"目录里没有音频文件: {deg_dir}")
    if args.limit:
        wavs = wavs[: args.limit]

    rows = []
    with Progress(len(wavs)) as prog:
        for i, p in enumerate(wavs, 1):
            stem_l = p.stem.lower()
            if stem_l in meta:
                f0, ptype = meta[stem_l]
            elif args.f0_hz is not None:
                f0, ptype = float(args.f0_hz), "manual"
            else:
                inferred = _infer_f0_from_name(p.stem)
                if inferred is None:
                    warn(f"跳过 {p.name}: 找不到 f0（缺少 manifest.csv 且文件名无 *Hz，也未传 --f0-hz）")
                    prog.update(i)
                    continue
                f0, ptype = inferred, "filename"

            deg, sr = load_audio(p, target_sr=args.sr)
            res_d = ahr_from_waveform(deg, sr, f0, n_fft=args.n_fft, hop=args.hop, trim_s=args.trim_s)
            ref_ahr = float("nan")
            delta_ahr = float("nan")
            if ref_dir and ref_dir.is_dir():
                cands = [q for q in ref_dir.iterdir() if q.is_file() and q.stem.lower() == stem_l]
                if cands:
                    ref_x, _ = load_audio(cands[0], target_sr=args.sr)
                    res_r = ahr_from_waveform(ref_x, sr, f0, n_fft=args.n_fft, hop=args.hop, trim_s=args.trim_s)
                    ref_ahr = res_r["ahr_db"]
                    if np.isfinite(res_d["ahr_db"]) and np.isfinite(ref_ahr):
                        delta_ahr = res_d["ahr_db"] - ref_ahr
            rows.append({
                "file": p.name,
                "f0_hz": f0,
                "probe_type": ptype,
                "ahr_db": round(res_d["ahr_db"], 4) if np.isfinite(res_d["ahr_db"]) else float("nan"),
                "ref_ahr_db": round(ref_ahr, 4) if np.isfinite(ref_ahr) else float("nan"),
                "delta_ahr_db": round(delta_ahr, 4) if np.isfinite(delta_ahr) else float("nan"),
                "ahr_0_2756_db": round(res_d["sub"]["0_2756"], 4) if np.isfinite(res_d["sub"]["0_2756"]) else float("nan"),
                "ahr_2756_5500_db": round(res_d["sub"]["2756_5500"], 4) if np.isfinite(res_d["sub"]["2756_5500"]) else float("nan"),
                "ahr_5500_16000_db": round(res_d["sub"]["5500_16000"], 4) if np.isfinite(res_d["sub"]["5500_16000"]) else float("nan"),
                "ahr_16000_22050_db": round(res_d["sub"]["16000_22050"], 4) if np.isfinite(res_d["sub"]["16000_22050"]) else float("nan"),
                "harm_power_db": round(res_d["harm_power_db"], 4),
                "alias_power_db": round(res_d["alias_power_db"], 4),
                "sr": sr,
                "params": f"sr={args.sr} nfft={args.n_fft} hop={args.hop} trim={args.trim_s:g}s",
            })
            prog.update(i)

    if not rows:
        die("没有任何文件完成 AHR 测量")

    out = Path(args.out) if args.out else Path("ahr_probe.csv")
    write_csv(out, rows, FIELDS)
    vals = [r["ahr_db"] for r in rows if np.isfinite(r["ahr_db"])]
    dvals = [r["delta_ahr_db"] for r in rows if np.isfinite(r["delta_ahr_db"])]
    with redirect_stdout(StringIO()):
        write_summary(
            out.with_name(out.stem + "_summary.csv"),
            "ahr_dB",
            vals,
            extra={
                "metric": "ahr_dB",
                "n": len(vals),
                "ahr_median_db": round(float(np.median(vals)), 4) if vals else float("nan"),
                "delta_ahr_median_db": round(float(np.median(dvals)), 4) if dvals else float("nan"),
                "params": rows[0]["params"],
                "note": "越负越干净；delta_ahr_db=deg-ref",
            },
        )
    print(f"\n{'='*56}")
    print(f"  真 AHR（中位）  : {float(np.median(vals)):+.2f} dB（越负越干净）")
    if dvals:
        print(f"  相对参考 ΔAHR   : {float(np.median(dvals)):+.2f} dB")
    print(f"{'='*56}")
    ok(f"处理完成：{len(rows)}/{len(wavs)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="真 AHR（混叠谐波比）探针生成与测量工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="生成标准谐波测试信号与 manifest.csv")
    g.add_argument("-o", "--out", default="ahr_probe_ref", help="输出目录")
    g.add_argument("--sr", type=int, default=44100, help="采样率，默认 44100")
    g.add_argument("--dur", type=float, default=2.0, help="单条时长（秒），默认 2.0")
    g.add_argument("--f0s", type=float, nargs="+", default=list(DEFAULT_F0S), help="测试基频列表 Hz")

    m = sub.add_parser("measure", help="测量声码器输出或测试信号的 AHR")
    m.add_argument("--deg", required=True, help="待测音频目录")
    m.add_argument("--ref", default=None, help="可选：参考探针目录（含 manifest.csv）")
    m.add_argument("--manifest", default=None, help="可选：显式指定 manifest.csv")
    m.add_argument("--f0-hz", type=float, default=None, help="当无 manifest 且文件名不含 *Hz 时指定统一 f0")
    m.add_argument("-o", "--out", default="ahr_probe.csv", help="明细 CSV 输出路径")
    m.add_argument("--sr", type=int, default=44100, help="分析采样率，默认 44100")
    m.add_argument("--n-fft", type=int, default=8192, help="STFT 点数，默认 8192（≈5.38 Hz/bin）")
    m.add_argument("--hop", type=int, default=512, help="帧移，默认 512")
    m.add_argument("--trim-s", type=float, default=0.15, help="首尾淡入淡出裁剪秒数，默认 0.15")
    m.add_argument("--limit", type=int, default=None, help="只处理前 N 条")

    args = ap.parse_args()
    if args.cmd == "generate":
        generate_probes(Path(args.out), sr=args.sr, dur=args.dur, f0s=args.f0s)
        return 0
    return measure_probes(args)


if __name__ == "__main__":
    raise SystemExit(main())
