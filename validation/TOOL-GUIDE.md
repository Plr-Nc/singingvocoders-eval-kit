# HFDiag · 高频伪影分析工具

一套"诊断仪 + 校准证书 + 出图"的高频伪影分析工具。

**算法同源**：核心算法通过 `hfdiag.py` / `common.py` 垫片直接转发自 `singeval/eval_hfdiag.py` 与 `singeval/common.py`（单一实现源），
本目录只做封装（独立分析入口、验证脚本、出图）。

---

## 目录

```
hf-analysis/
├── analyze.py    统一入口：一个命令出诊断 + 汇总（+ 可选出图）
├── hfdiag.py     核心算法（逐字复制，零改动）
├── validate.py   仪器验证：刻度 / 正交 / 恒等式 / 特异性 / 边界
├── report.py     出图：2×2 四格图，自动中文字体，无重叠
└── common.py     组里的原版，未改动
```

---

## 一、最快上手

```bash
pip install numpy scipy soundfile        # 必需
pip install matplotlib                   # 只在 --plot 时需要

python analyze.py --ref 原声目录 --deg 待测目录 -o out/
```

两个目录**按文件名（不含扩展名）配对**，两边文件名必须一致。

**产物**：

| 文件 | 内容 |
|---|---|
| `out/detail.csv` | 逐文件明细（每行一条音频） |
| `out/summary.csv` | 汇总（单行，中位数口径） |
| `out/figure.png` | 四格图（加 `--plot` 才生成） |

**终端只打两行结论**：

```
  高频偏离 : 谐波带能量比参考低 1.13 dB，空隙也更干净 0.39 dB
  局部最差 : hf_p25=-1.57 dB   电平差 : -0.22 dB（仅诊断）
```

---

## 二、自检（每次换环境先跑）

```bash
python analyze.py --ref X --deg X --validate --limit 1
```

自检应打印 `[完成] 自检通过`，即 ref vs ref 五个字段全 0。

**仪器级验证**（22 项断言，注入已知值 → 断言读回 ±0.1 dB）：

```bash
python validate.py             # 全过退出码 0
python validate.py --sweep     # 附噪声底 × f0 扫描曲线
```

---

## 三、报数看哪一列

**summary.csv 一律报 `*_median`**：

| 字段 | 含义 |
|---|---|
| **`delta_harm_median`** | ★主指标。0=一致，负=谐波被压低 |
| `delta_harm_adj_median` | 扣电平后（一阶补偿），需排除音量差时用 |
| `delta_gap_median` | 负=空隙更干净，正=被填充 |
| `delta_hrr_median` | = harm − gap，逐帧恒等 |
| `hf_p25_median` | 最差 25% 时间窗的偏离 |
| `level_db_median` | 仅诊断，不参与计算 |

**summary.csv 完整字段（写死，别再猜）**：

| 字段 | 含义 |
|---|---|
| `metric` / `n` | 指标名 / 有效文件数 |
| `mean` / `std` / `min` / `max` | delta_harm_db 的逐文件分布（**平均值口径**） |
| `delta_harm_median` / `delta_harm_adj_median` | 主指标 / 扣电平后 |
| `delta_gap_median` / `delta_hrr_median` | 空隙 / 恒等式分量 |
| `hf_p25_median` / `level_db_median` | 局部最差 / 电平差 |
| `mask_coverage_median` / `mask_coverage_range` / `outlier_frames_pct_median` / `frames_pct_median` | 掩码/超界丢弃/帧覆盖 |
| `params` / `note` | 口径 / 提示 |

**`mean` 是平均值口径，和 `*_median` 不同，报数只用后者。**
`params` 记录本次口径，**报数时连同它一起贴出去**。

**detail.csv 的时延四列**（v1.0.5 起，`lag_status` 于 v1.0.7 增加 `applied_boundary`）：

| 字段 | 含义 |
|---|---|
| `lag_ms` | 实际补偿的时延；`NaN` = 未平移 |
| `lag_status` | `applied` / `applied_boundary` / `zero` / `unreliable` / `unreliable_boundary` / `disabled` |
| `lag_reliable` | `1`/`0`，**对齐决策**是否可信（不是"时延估计是否可信"——死区内一律记 1） |
| `lag_psr` | GCC-PHAT 峰值旁瓣比（**单窗**判据依据，门限 400；多窗靠交叉验证，不看它） |

`lag_ms = NaN` 有三种原因（未启用 / 估计不可信 / 峰值贴边界），
**必须看 `lag_status` 才能区分**。看到 `unreliable` 不必紧张——
它只表示"无法确定整体时延，所以不动波形"，数值与不对齐时完全一致。
看到 `applied_boundary` 则要留意：解贴在搜索边界上，真实时延可能超出 `--max-lag-ms`，
加大上限复核后再引用。

---

## 四、适用边界（必须知道）

| 条件 | 影响 |
|---|---|
| **偏离 ≠ 质量** | 参考含底噪/混响，复现它们会让距离变大但听感未必更差。判可闻性需 ABX/MOS |
| **不抗增益** | 整体 −1 dB 精确读回 −1.00 dB。用 `delta_harm_adj`（逐文件扣 level）处理 |
| **噪声底 −50 ~ −30 dBFS** | 刻度误差 <0.05 dB 且两列正交；> −30 dBFS 时刻度失真 |
| **f0 ≲86 Hz** | 峰间距 < `min_dist`（8 bin），分解退化 |
| **f0 >800 Hz** | 有效帧率塌到 12%，结果不稳（`frames_pct` <15% 会告警） |
| **相位** | Δharm 对相位不敏感（±0.7 dB），但 Δgap 对相位随机化敏感（+9 dB） |
| **窗口口径** | `head`（默认，与 MCD/PESQ 对齐）/ `energy`（参考能量最大）。**两者不可混比** |

---

## 五、参数

日常只用前四个：

```bash
--ref / --deg / -o / --plot
```

高级参数（默认值）：`--band-lo/hi` 3000/5000、`--sr` 44100、
`--n-fft` 4096、`--hop` 256、`--alpha` .35、`--peak-db` 10、`--min-dist` 8、
`--frame-pct` 40、`--win/step` .15/.075、`--pct` 25、`--max-dur` 3、`
--window-mode` head|energy。

**换声码器架构必须重新标定频段**：默认 3–5 kHz 是针对激励源奈奎斯特上限约 2.8 kHz 的架构选的；若你的模型激励带宽不同，需据其重选。

---

## 六、和原脚本的关系

| | 原 `tools/eval/eval_hfdiag.py` | 本工具 |
|---|---|---|
| 核心算法 | ✅ | ✅ **逐字相同** |
| 数值 | 基准 | ✅ 逐位一致 |
| 用法 | 单脚本 | 诊断 + 验证 + 出图一体 |
| 依赖 | numpy/scipy/soundfile + common | 同左（+ matplotlib 仅出图） |

**可以同时用，结果一样。** 本工具是封装，不是替代喵 🐾
