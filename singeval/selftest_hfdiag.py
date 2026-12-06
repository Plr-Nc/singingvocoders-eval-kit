#!/usr/bin/env python
"""HFDiag 仪器自测：注入已知值，断言读回值（不是冒烟测试）。

    python selftest_hfdiag.py     # 退出码 0 = 全部断言通过

只依赖 numpy / scipy / soundfile + 同目录 common.py 与 eval_hfdiag.py。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass

import numpy as np
import soundfile as sf

try:  # 包内导入
    from .eval_hfdiag import estimate_lag, hfdiag_one
except ImportError:  # 直接以脚本运行
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_hfdiag import estimate_lag, hfdiag_one

FS, DUR, TOL = 44100, 3.0, 0.10
T = np.arange(int(DUR * FS)) / FS
ARGS = NS(sr=FS, n_fft=4096, hop=256, band_lo=3000., band_hi=5000., alpha=.35,
          peak_db=10., min_dist=8, frame_pct=40., win=.15, step=.075,
          pct=25., max_dur=3.0, window_mode="head")

tmp = Path(tempfile.mkdtemp(prefix="hfsemi_"))
R, D = tmp / "r.wav", tmp / "d.wav"
FAILED = []
SKIPPED = []


def harm(f0, g):
    x = np.zeros_like(T)
    for k in range(1, int(18000 // f0)):
        a = 1.0 / k ** 1.1
        if 3000 <= k * f0 < 5000:
            a *= g
        x += a * np.sin(2 * np.pi * k * f0 * T + 0.3 * k)
    return x


def write_pair(hr, hd, noise_dbfs=-50):
    """ref/deg 共用同一噪声实现与归一化 —— 关键，否则增益差混入"""
    peak = float(np.max(np.abs(hr)))
    noise = (peak * 10 ** (noise_dbfs / 20)) * np.random.default_rng(0).standard_normal(T.size)
    ref, deg = hr + noise, hd + noise
    norm = 0.5 / float(np.max(np.abs(ref)))
    sf.write(R, norm * ref, FS, subtype="PCM_16")
    sf.write(D, norm * deg, FS, subtype="PCM_16")


def check(name, cond, detail):
    print(f"  [{'✓' if cond else '✗'}] {name:34s} {detail}")
    if not cond:
        FAILED.append(name)


def inject(f0, gdb, noise=-50):
    write_pair(harm(f0, 1.0), harm(f0, 10 ** (gdb / 20)), noise)
    r = hfdiag_one(R, D, ARGS)
    return r["delta_harm_db"], r["delta_gap_db"], r


def main():
    print("=" * 66)
    print(f"HFDiag 自测：注入已知值 → 断言读回 ±{TOL:.2f} dB")
    print("=" * 66)

    print("\n[1] 刻度：注入 X dB → 读回 X dB")
    for f0 in (110, 220, 440):
        for gdb in (-1, -3, -6, -12):
            dh, _, _ = inject(f0, gdb)
            e = abs(dh - gdb)
            check(f"f0={f0:>3} 注入 {gdb:>3} dB", e <= TOL,
                  f"读回 {dh:+.3f} dB，误差 {e:.3f}")

    print("\n[2] 正交：只压谐波 → Δgap ≈ 0（真实语料噪声 -50 dBFS）")
    for f0 in (220, 440):
        _, dg, _ = inject(f0, -3)
        check(f"f0={f0:>3} Δgap", abs(dg) <= 0.05, f"{dg:+.4f} dB")

    print("\n[3] 恒等式 ΔHRR = Δharm − Δgap")
    _, _, r = inject(440, -3)
    resid = r["delta_hrr_db"] - (r["delta_harm_db"] - r["delta_gap_db"])
    check("逐帧作差一致性", abs(resid) < 0.01,
          f"残差 {resid:.2e} dB（三列各取中位后的舍入）")

    print("\n[4] 自检：ref vs ref → 全 0")
    sf.write(D, sf.read(R)[0], FS, subtype="PCM_16")
    r = hfdiag_one(R, R, ARGS)
    for k in ("delta_harm_db", "delta_gap_db", "delta_hrr_db", "hf_p25_db", "level_db"):
        check(f"self {k}", abs(r[k]) < 1e-9, f"{r[k]:+.6f}")

    print("\n[5] 已知行为：整体 -1 dB → 两列都读 -1 dB（不抗增益）")
    write_pair(harm(220, 1.0), 0.891250938 * harm(220, 1.0))
    r = hfdiag_one(R, D, ARGS)
    check("整体增益 -1 dB → Δharm", abs(r["delta_harm_db"] + 1) <= TOL,
          f'{r["delta_harm_db"]:+.3f} dB（预期 -1.000）')
    # 回归锁：level 必须是 20log10（曾误用 10log10，导致 adj 只扣一半）
    check("整体增益 -1 dB → level", abs(r["level_db"] + 1) <= TOL,
          f'{r["level_db"]:+.3f} dB（预期 -1.000；若为 -0.5 说明用了 10log10）')
    check("整体增益 -1 dB → adj 扣平", abs(r["delta_harm_adj"]) <= TOL,
          f'{r["delta_harm_adj"]:+.3f} dB（预期 ≈0；若为 -0.5 说明 level 算错）')

    print("\n[5b] 病态输入不产生无意义数值（DC / 静音 / 极短）")
    import numpy as _np
    n_len = max(FS, 1)
    pathological = {
        "dc": _np.full(n_len, 0.5),
        "silence": _np.zeros(n_len),
        "too_short": _np.zeros(200),
    }
    for nm, sig in pathological.items():
        sf.write(R, sig, FS, subtype="PCM_16")
        sf.write(D, sig, FS, subtype="PCM_16")
        rr = hfdiag_one(R, D, ARGS)
        v = rr["delta_harm_db"]
        ok_val = (not _np.isfinite(v)) or abs(v) <= 60.0
        check(f"{nm} 不产生越界值", ok_val, f"Δharm={v}")

    print("\n[6] 特异性：对非伪影变化不应误报")
    # 用真实音频片段（不是合成信号），验证时移与轻噪
    import soundfile as sf2
    from pathlib import Path as _P
    # 从脚本位置往上找 valid_wav/ref；找不到就跳过这一组（不依赖绝对路径）
    # 优先用包内 examples/ref（打包自带）；再找项目里的 valid_wav/ref
    vp = None
    _here = _P(__file__).resolve().parent
    for cand in (_here / "examples" / "ref",
                 _here.parent / "examples" / "ref",
                 _P.cwd() / "examples" / "ref",
                 _P.cwd() / "valid_wav" / "ref"):
        if cand.is_dir() and list(cand.glob("*.wav")):
            vp = cand
            break
    if vp is None:
        for base in (_P.cwd(), _P(__file__).resolve().parent,
                     *list(_P(__file__).resolve().parents)):
            cand = base / "valid_wav" / "ref"
            if cand.is_dir():
                vp = cand
                break
    if vp is None or not list(vp.glob("*.wav")):
        print("   [—] 跳过：找不到参考音频（放 examples/ref/ 或设项目目录）")
        wavs = []
    else:
        wavs = sorted(vp.glob("*.wav"))
    if wavs:
        ref, _ = sf2.read(str(wavs[0]), always_2d=False)
        ref = ref[:int(3*FS)]
        if ref.ndim > 1:
            ref = ref.mean(1)
        sf.write(R, ref, FS, subtype="PCM_16")
        # ── 时移三档：10 / 20 / 50 ms ──────────────────────────────────
        # 只测 1~10 个样本（0.02~0.23 ms）证明不了什么：实测 20 ms 就能让
        # Δgap 走 +0.5 dB、30 ms 让 Δharm 走 −1.5 dB，这个量级才覆盖真实风险。
        print("\n  对齐开启时：10 / 20 / 50 ms 平移应被补偿")
        for ms in (10, 20, 50):
            n_shift = int(round(ms * FS / 1000))
            sf.write(D, np.roll(ref, n_shift), FS, subtype="PCM_16")
            r = hfdiag_one(R, D, ARGS)
            dh, dg = r["delta_harm_db"], r["delta_gap_db"]
            ok_h = abs(dh) < 0.3
            ok_g = abs(dg) < 0.5
            check(f"{ms:>2} ms 平移 → Δharm", ok_h, f"{dh:+.4f} dB（阈值 0.3）")
            check(f"{ms:>2} ms 平移 → Δgap", ok_g, f"{dg:+.4f} dB（阈值 0.5）")
            print(f"       lag 估计 {r['lag_ms']:+.3f} ms")

        # 反向断言：关掉对齐，50 ms 错位必须被检出（把失效模式钉进测试）
        print("\n  对齐关闭时：50 ms 平移必须被检出（否则该维度形同虚设）")
        n_shift = int(round(50 * FS / 1000))
        sf.write(D, np.roll(ref, n_shift), FS, subtype="PCM_16")
        ARGS_NOALIGN = NS(**{**vars(ARGS), "align": "none", "max_lag_ms": 200.0})
        r0 = hfdiag_one(R, D, ARGS_NOALIGN)
        check("50 ms 平移 + 不对齐 → Δharm 应显著",
              abs(r0["delta_harm_db"]) > 1.0,
              f'{r0["delta_harm_db"]:+.4f} dB（阈值 >1.0）')

        # ── 多窗路径：上面三档都落在"1 窗"（片段短于 2×win_s），多窗分支从未被测 ──
        print("\n[7] 多窗对齐路径（片段 ≥ 2×win_s 才会走多窗）")
        long_ref, _ = sf2.read(str(wavs[0]), always_2d=False)
        if long_ref.ndim > 1:
            long_ref = long_ref.mean(1)
        long_ref = long_ref[:int(7.5 * FS)]
        sf.write(R, long_ref, FS, subtype="PCM_16")
        ARGS_ALIGN = NS(**{**vars(ARGS), "align": "auto", "max_lag_ms": 200.0})
        ARGS_NOALIGN2 = NS(**{**vars(ARGS_ALIGN), "align": "none"})

        # 先确认真的进了多窗：片段一旦短于 2×win_s 就退化成单窗，
        # 下面几条会照样通过，等于这个测试悄悄失效。
        est = estimate_lag(long_ref, np.roll(long_ref, int(round(30 * FS / 1000))),
                           FS, 200.0)
        check("[7] 片段确实走多窗（≥2 窗）", est["n_windows"] >= 2,
              f'n_windows={est["n_windows"]}（若为 1，说明参考音频短于 {2*3.0:g} s，本组失去意义）')

        # (a) 窗内精确平移：多窗应照常补偿
        n_shift = int(round(30 * FS / 1000))
        sf.write(D, np.roll(long_ref, n_shift), FS, subtype="PCM_16")
        r = hfdiag_one(R, D, ARGS_ALIGN)
        check("30 ms 多窗平移 → status=applied",
              r["lag_status"] == "applied",
              f'status={r["lag_status"]}，lag={r["lag_ms"]:+.2f} ms')
        check("30 ms 多窗平移 → Δharm/Δgap 应被补偿",
              abs(r["delta_harm_db"]) < 0.3 and abs(r["delta_gap_db"]) < 0.5,
              f'Δharm={r["delta_harm_db"]:+.4f}  Δgap={r["delta_gap_db"]:+.4f}')

        # (b) 解贴在搜索边界：应补偿，但必须标出 applied_boundary
        n_shift = int(round(200 * FS / 1000))
        sf.write(D, np.roll(long_ref, n_shift), FS, subtype="PCM_16")
        r = hfdiag_one(R, D, ARGS_ALIGN)
        check("200 ms 平移（贴搜索上限）→ status=applied_boundary",
              r["lag_status"] == "applied_boundary",
              f'status={r["lag_status"]}，lag={r["lag_ms"]:+.2f} ms')

        # (c) 回归护栏：声码器输出整体平移时 PSR 很低（相位被重建，波形级相关峰是平的），
        #     多窗仍须采信。曾因给多窗分支加 PSR 门限把这条打死：
        #     Δgap 从 −0.2264 退回 +2.1431，等于把本工具唯一该处理的场景拒掉。
        dsrc = vp.parent / "deg" / wavs[0].name
        if not dsrc.exists():
            print("   [—] 跳过：找不到同名 deg（放 examples/deg/ 即可启用这条护栏）")
        else:
            voc, _ = sf2.read(str(dsrc), always_2d=False)
            if voc.ndim > 1:
                voc = voc.mean(1)
            voc = voc[:int(7.5 * FS)]
            sf.write(D, np.roll(voc, int(round(30 * FS / 1000))), FS, subtype="PCM_16")
            r = hfdiag_one(R, D, ARGS_ALIGN)
            r0 = hfdiag_one(R, D, ARGS_NOALIGN2)
            check("声码器输出平移 30 ms（PSR 低）→ 仍须采信",
                  r["lag_status"] == "applied",
                  f'status={r["lag_status"]}，PSR={r["lag_psr"]:.0f}，lag={r["lag_ms"]} ms')
            check("…且对齐确实把 Δgap 拉回来",
                  r["delta_gap_db"] < r0["delta_gap_db"] - 1.0,
                  f'对齐 {r["delta_gap_db"]:+.4f} vs 不对齐 {r0["delta_gap_db"]:+.4f}')
    else:
        print("  [—] 跳过（找不到 valid_wav/ref）")
        SKIPPED.append("[6] 时移特异性 + [7] 多窗对齐路径")

    print("\n" + "=" * 66)
    if FAILED:
        print(f"❌ {len(FAILED)} 项失败：{', '.join(FAILED)}")
        return 1
    if SKIPPED:
        # [6]/[7] 是唯一验证"对齐真的在做事"的两组。没跑就报"可交付"是误导：
        # 刻度（[1]-[5]）可信，但特异性与多窗路径未被验证。
        print("✅ 已跑的断言全部通过，但**覆盖不完整**：")
        for s in SKIPPED:
            print(f"   ⏭ 未跑 {s}")
        print("   原因：找不到参考音频。放一对真实音频到 examples/ref|deg/ 即可补齐；")
        print("   合成信号不行——Δharm 对平稳谐波的时间平移不敏感，测不出对齐是否生效。")
        print("=" * 66)
        return 0
    print("✅ 全部通过：仪器刻度可信，可交付")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
