# SingingVocoders 评测工具包

四个指标，一条命令跑完。**Windows / Linux / macOS 通用。**
v1.1 起另有 5 个可选指标（音高 / 伪影归因 / 频段定位 / 时间定位 / 绝对量），见下文。

> ### ⚠ 本仓库不附带音频素材
>
> `examples/ref/` 与 `examples/deg/` 是**空的**（真实歌声素材有数据集许可，不随仓库分发）。
> 要跑全量自检，请自备一对真实音频放进去，**文件名一一对应**：
>
> ```bash
> # 例如把任意一对真实音频放进来
> cp 你的参考.wav examples/ref/demo.wav
> cp 你的生成.wav examples/deg/demo.wav
> python selftest_hfdiag.py
> ```
>
> **没有素材时**：`selftest_hfdiag.py` 仍会 exit 0，但会明确报告
> 「✅ 已跑的断言全部通过，但**覆盖不完整**」并列出未跑的 [6] 时移特异性与
> [7] 多窗对齐路径——这两组是唯一验证「对齐真的在做事」的测试。
> `acceptance.py` 则会 `⏭ 跳过（无 examples/ 目录）`。
>
> **合成信号替代不了**：定音高的平稳谐波信号在频谱上对时间平移不敏感，
> Δharm 读不到错位（实测 −0.003 dB，而真实歌声是 −1.895 dB）；
> 且合成参考的空隙几乎零能量，任何相位摊开都会把 Δgap 冲到 +23 dB 盖过对齐效应。
>
> 本 README 中**涉及真实语料的数字**（真实 20 对的 `lag_status` 分布、
> Alto 示例的 Δharm/Δgap、11.9 kHz 振铃音检出等）来自项目内部数据，**不随仓库分发**，
> 需自备素材复现。

## 快速开始

```bash
# 装依赖
pip install -r requirements.txt
pip install pesq        # 可选；Windows 装不上见下方说明
# MCD 需要 pyworld；某些 Python 版本（如 3.14）无预编译 wheel，
# 装不上时 MCD 会标 backend=unavailable，其余三个指标照跑

# 跑全部四个指标（默认并行）
python run_eval.py --ref 参考目录 --deg 待测目录 -o 输出目录
```

两个目录**按文件名（不含扩展名）配对**，文件名必须一致。
文件数不一致时**会警告并列出被忽略的文件**，不会静默丢数据。

### 试跑示例

```bash
python run_eval.py --ref examples/ref --deg examples/deg -o out
```

先把一对自己的真实音频放进 `examples/ref/` 与 `examples/deg/`（见顶部说明），
再试跑：

```bash
python run_eval.py --ref examples/ref --deg examples/deg -o out
```

想亲眼看到对齐的作用，可以自备一对素材、让待测音频相对参考**整体延后 30 ms**
（比如用音频工具把 deg 前插 30 ms 静音），然后对比两种设置：

```bash
python singeval/eval_hfdiag.py --ref examples/ref --deg examples/deg -o a.csv                  # 默认自动对齐
python singeval/eval_hfdiag.py --ref examples/ref --deg examples/deg -o b.csv --align none     # 关闭对齐
```

**项目内部实测**（素材不随仓库分发）：这类 30 ms 错位样本的 Δgap 不做对齐时
**+2.14 dB**，对齐后回到 **−0.23 dB**（同源未错位版本为 −0.09 dB）。

也就是说：**30 ms 的错位足以伪造出比真实声码器差异更大的"伪影"**，
评测生成音频前必须确认两者是对齐的。

> ⚠ **对齐目前只作用于 HFDiag 及其衍生指标。** MCD / LSD / PESQ 仍按波形原样比较，
> 不做时延补偿。同一行 `ALL.csv` 里，`hfdiag_*` 是"已对齐"的值，而 `lsd_*` 仍含错位误差。

### 对齐的适用边界（方法学声明）

**本对齐只处理"同一内容的整体平移"**——即两份录音/渲染是同一段时间轴、只是起点错了
几毫秒到几十毫秒。它对**声码器输出与参考之间**的所谓"时延"通常拒绝补偿，因为
声码器重建了相位，两者**不存在确定的波形级时延**：同一段音频在不同位置会读出互相矛盾的值
（实测 144 / 81 / 5 / 75 / 65 样本），此时任何平移都是在拟合噪声。

所以判据的失败是**预期行为**，不是缺陷。真实 20 对（`local8000` vs `ref`）的实测分布：

| `lag_status` | 条数 | 占比 | 含义 |
|---|---|---|---|
| `zero` | 15 | 75% | 估计量在 1 ms 死区内，本来就没有可纠正的量 |
| `unreliable` | 5 | 25% | 估到了但各窗不一致 / 峰不尖，**拒绝平移** |
| `applied` | **0** | 0% | —— |
| `applied_boundary` | **0** | 0% | 已平移且解贴搜索边界（v1.0.7 新增，真实语料未出现） |

也就是说**在真实语料上这个对齐默认一次都不动手**，`auto` 与 `none` 的数值逐位相同
（实测最大差异 `0.00000000 dB`）。它只在真正整体错位时才介入——
见示例负样本：`--align none` 时 Δgap `+2.1431 dB`，`auto` 修正到 `−0.2264 dB`。

### 时延列怎么读

`ALL.csv` 里与对齐相关的四列：

| 列 | 含义 |
|---|---|
| `hfdiag_lag_ms` | 实际补偿的时延（毫秒）。`NaN` = **没有做平移**，原因看 `lag_status` |
| `hfdiag_lag_status` | `applied`=已平移；`applied_boundary`=已平移但解贴在搜索边界（真实时延可能超出 `--max-lag-ms`，建议加大后复核）；`zero`=估计量在死区（<1 ms）无需平移；`unreliable`=估到了但不采信；`unreliable_boundary`=峰值贴在搜索边界；`disabled`=`--align none` |
| `hfdiag_lag_reliable` | `1`/`0`：估计是否通过可信判据。`NaN` 仅当 `align=none` |
| `hfdiag_lag_psr` | GCC-PHAT 峰值旁瓣比。单窗时靠它判断峰是否够尖锐（门限 400） |

**看到 `unreliable` 不必紧张**：它只说明"无法确定整体时延，所以不动波形"，
数值与不做对齐时完全一致（三条原示例在两种设置下逐位相同）。

### 也可以装成命令

```bash
pip install -e .            # 基础三个指标
pip install -e ".[mcd]"     # 再加 MCD（pyworld）
pip install -e ".[all]"     # 全装（含 PESQ）
singeval --ref ref/ --deg deg/ -o out/
```

## 常用选项

| 选项 | 作用 |
|---|---|
| `--only mcd,hfdiag` | 只跑指定指标 |
| `--limit 5` | 只测前 5 对（快速试跑） |
| `--serial` | 串行执行（默认并行，约快 1.8 倍） |
| `-o out/` | 输出目录 |
| `-v` | 显示各指标实时进度 |

HFDiag 另有 `--align auto|none`（默认 auto）与 `--max-lag-ms 200`。

## 与旧 hfdiag-validation 仓库的关系

`hfdiag-validation` 的内容已**合并进本仓库的 `validation/`**，那边不再单独维护。
合并前 HFDiag 算法有三份副本（小组项目一份、旧仓库一份、本仓库一份），靠提取脚本
手工保持同步；合并后**只剩 `singeval/eval_hfdiag.py` 一份实现**，
`validation/hfdiag.py` 与 `validation/common.py` 只是转发垫片。

| 旧位置 | 现在的位置 |
|---|---|
| `analyze.py` / `report.py` | `validation/analyze.py` / `validation/report.py` |
| `validate.py` / `validate_edge.py` / `validate_real.py` | `validation/` 同名文件 |
| `TOOL-GUIDE.md` | `validation/TOOL-GUIDE.md` |
| `hfdiag.py`（371 行算法副本） | `validation/hfdiag.py`（**垫片，零实现**） |
| `common.py`（副本） | `validation/common.py`（**垫片，零实现**） |

```bash
python validation/validate.py         # 仪器刻度、时移特异性、增益线性
python validation/validate_edge.py    # 边界输入、参数边界、确定性
python validation/validate_real.py    # 真实音频（无素材时跳过）
python validation/analyze.py --ref 参考目录 --deg 待测目录 -o out/
```

`validate.py` 与 `validate_edge.py` 自己合成测试信号，零素材也能跑；
`validate_real.py` 和 `analyze.py` 的实跑需要自备音频。详见 `validation/README.md`。

## 四个指标

| 指标 | 命令 | 测什么 | 单位 |
|---|---|---|---|
| **MCD** | `singeval/eval_mcd.py` | 梅尔倒谱失真（谱包络距离） | dB |
| **LSD** | `singeval/eval_lsd.py` | 对数谱距离 | dB |
| **PESQ** | `singeval/eval_pesq.py` | 语音质量感知评分（ITU-T P.862） | MOS-LQO |
| **HFDiag** | `singeval/eval_hfdiag.py` | 3–5 kHz 谐波带 / 空隙带偏差 | dB |

## 单独运行

每个脚本都能单独跑，接口一致：


```bash
python singeval/eval_mcd.py    --ref ref/ --deg deg/ -o mcd.csv
python singeval/eval_lsd.py    --ref ref/ --deg deg/ -o lsd.csv
python singeval/eval_pesq.py   --ref ref/ --deg deg/ -o pesq.csv
python singeval/eval_hfdiag.py --ref ref/ --deg deg/ -o hfdiag.csv
```

## 输出

```
输出目录/
├── ALL.csv               ← 四指标横向汇总，每对音频一行（推荐用这个）
├── mcd_detail.csv        逐文件明细
├── mcd_detail_summary.csv  汇总统计
├── lsd_*.csv  pesq_*.csv  hfdiag_*.csv
```

**ALL.csv** 是最有用的：一行里同时有 MCD / LSD / PESQ / HFDiag，直接进 pandas 做相关分析。

## HFDiag 输出字段说明

| 字段 | 含义 |
|---|---|
| `delta_harm_db` | 谐波带（骨架）变化，负 = 谐波弱了 |
| `delta_gap_db` | 空隙带（噪点）变化，正 = 空隙被填了 |
| `delta_harm_adj` | 扣除整体增益后的谐波变化 |
| `delta_hrr_db` | = delta_harm − delta_gap（逐帧） |
| `hf_p25_db` | 最差 25% 窗口的 ΔHRR（抓局部最坏处） |
| `level_db` | 整体电平差（诊断用） |
| `mask_coverage` | 谐波掩码覆盖率（数据质量） |
| `frames_pct` | 有效帧占比（太低则结果不可信） |
| `outlier_frames_pct` | 候选中因 \|偏差\|>60 dB 被丢弃的帧占比。异常高说明"有效帧中位数"可能是幸存者偏差，先查它再引用主指标 |

**报数用中位数**（`*_median`）在 `summary.csv` 里。

## 适用边界

- **偏离 ≠ 质量**：判可闻性需 ABX / MOS
- **MCD / LSD / PESQ 是全频带**，被 0–3 kHz 的 98% 能量主导
- **HFDiag 只看 3–5 kHz**（该频段仅占总能量 1–2.5%，对整体听感影响有限）
- HFDiag 不抗增益：报 `delta_harm_adj`
- HFDiag 的 Δgap 依赖噪声底（−50 ~ −30 dBFS）
- HFDiag 的 f0 适用范围 86–800 Hz

## PESQ 安装说明

```bash
# Linux / macOS
pip install pesq

# Windows（需要 C 编译器）
conda install -c conda-forge pesq
```

装不上也没关系——`run_eval.py` 会自动跳过 PESQ，其余三个照跑。

## 跨平台说明

已验证可跨 Windows / Linux / macOS 运行：

| 项 | 处理方式 |
|---|---|
| 路径 | 全部用 `pathlib`，无硬编码路径 |
| CSV 编码 | `utf-8-sig` + `newline=''`（Excel 中文不乱码，Linux 也正常） |
| 子进程 | `sys.executable`，不依赖 `python` 命令名 |
| 换行符 | `newline=''` 显式处理 CRLF/LF 差异 |
| 文件编码 | 所有文本读写显式 `encoding='utf-8'` |

**自检跨平台是否正常**：
```bash
python acceptance.py
```
会检查依赖、语法、自检、示例跑通。

## 目录结构（v1.0.4 起）

```
eval-kit/
├── run_eval.py            兼容入口（薄壳，转发到包内）
├── stratify.py            兼容入口（音域/声部分层汇总 + 配对显著性检验）
├── acceptance.py          兼容入口
├── selftest_hfdiag.py     兼容入口
├── examples/ref|deg/      示例素材（4 对，含 1 条故意错位负样本）
├── singeval/              主力实现包（pip 安装时只装这个包）
│   ├── run_eval.py        统一入口（默认四项，可 --only 启用扩展指标）
│   ├── stratify.py        音域（L1–L5）/ 声部分层与配对检验（Sign / Wilcoxon）
│   ├── common.py          配对/读音频/写 CSV
│   ├── hf_common.py       v1.1：只读复用 eval_hfdiag 的对齐与逐帧分解
│   ├── eval_mcd.py  eval_lsd.py  eval_pesq.py  eval_hfdiag.py
│   ├── eval_f0.py  eval_ring.py  eval_hfcurve.py  eval_hftime.py  eval_abslevel.py   ← v1.1 保留
│   ├── eval_mrstft.py  eval_ahr_probe.py                                              ← v1.2 新增（MR-STFT/子带 & 模型探针）
│   ├── selftest_hfdiag.py  acceptance.py
│   └── __init__.py
├── validation/            HFDiag 仪器验证套件（直接调 singeval.eval_hfdiag）
│   ├── validate.py  validate_edge.py  validate_real.py
│   └── README.md
└── legacy/                归档历史/实验脚本（不进主力包，保留可运行）
    ├── eval_alias.py  eval_smooth.py  eval_timbre.py
    ├── hfdiag_standalone/ 原独立包装（analyze.py / report.py / 垫片 / 旧指南）
    └── README.md
```

`pip install` 只装 `singeval` 包，**不会**在 `site-packages` 顶层留下 `common` 这类通用名模块。

---

## v1.1+ 新增指标（默认不跑，须 `--only` 显式启用）

```bash
python run_eval.py --ref r/ --deg d/ -o out --only f0,ring,hfcurve,hftime,abslevel,mrstft
python run_eval.py --ref r/ --deg d/ -o out --align none      # 对照组：关掉时延对齐
python stratify.py --inputs pre=out_pre/ALL.csv amp=out_amp/ALL.csv --baseline pre -o strat_out/
python singeval/eval_ahr_probe.py generate -o probe_ref/       # 模型级真 AHR 探针
python singeval/eval_ahr_probe.py measure --deg probe_deg/ --ref probe_ref/ -o ahr.csv
```

不给 `--only` 时仍只跑原来四项，**行为与耗时完全不变**。

### 六个诊断/扩展指标各回答什么问题

| key | 回答什么 | 关键列 |
|---|---|---|
| `f0` | 音高准不准 | `ref_f0_median_hz` / `f0_rmse_cent` / `f0_bias_cent` / `f0_corr` / `vuv_error_pct` / `f0_gross_error_pct` |
| `ring` | 有没有**固定频率**的架构伪影（窄峰振铃音） | `ring_found` / `ring_freq_hz` / `ring_excess_db` / `ring_stability` |
| `hfcurve` | 伪影**在哪个频段**（1 kHz 步长扫描） | `hfcurve_b1000_2000_dgap` … `hfcurve_b7000_8000_dband`；长表 `<out>_bands.csv` |
| `hftime` | 伪影**在什么时候**（最差 50 ms / 起音还是长音） | `worst_50ms_db` / `worst_50ms_at_s` / `worst_50ms_is_onset` / `onset_minus_sustain_db` |
| `abslevel` | 绝对量：安静处有没有灌噪声、谐波有没有被稀释 | `quiet_diff_db` / `quiet_valid` / `hnr_bias_db` / `hnr_dev_db`（支持 `--hnr-band`） |
| `mrstft` | 全频段多分辨率谱距离 + `0–22.05 kHz` 四段偏差 | `mrstft_sc` / `mrstft_mag_l1` / `subband_16000_22050_lsd_db` / `subband_16000_22050_energy_db` |

另有独立辅助工具：
- `stratify.py`（`singeval/stratify.py`）：按音域 `L1–L5`（`ref_f0_median_hz`）、声部（`Alto/Tenor/Bass/Soprano`）与 `--meta` 分组输出汇总表，并在多系统对比时输出配对符号检验与 Wilcoxon 检验。
- `singeval/eval_ahr_probe.py`：生成标准谐波探针信号并测量声码器输出真实 **AHR（混叠谐波比）**。

### 读数顺序（四步，漏了第 0 步后面都不可信）

0. **先筛可信度**：`lag_status`（`unreliable` = 没做对齐）→ `frames_used`（<30 帧丢弃）
   → `mask_coverage` → `quiet_valid`
1. **排除"不是伪影"的解释**：对比 `delta_harm_db` 与 `delta_harm_adj`——
   adj≈0 而 harm 明显负，说明只是整体增益没对齐，不是声码器问题
2. **定位**：`hfcurve` 找频段拐点，`hftime` 找时刻与起音/长音
3. **归因**：`ring`（架构）/ `hnr_bias`（稀释）/ `hfcurve` 形态（宽带 vs 窄带）

### 已知局限

- **`f0` 默认音域与提取器**：已对齐 PC-NSF-HiFiGAN 的 `65–1100 Hz`（`--f0-min/--f0-max`），`harvest` 直接调用不再叠加 `stonemask`。在无 `pyworld` 的环境会标 `backend=unavailable` 并正常退出，建议在含 `pyworld` 环境中运行以获得真实音高评测。
- **`ring` 门限与稳定度修复说明**：早期 40 对标定数（6 / 8 / 10 dB 分别检出 **33 / 17 / 6 每 40**）基于旧版 `block_stability`；旧版用 `blocks > median(band)*2` 存在逻辑反转（会把幅值恒定的振铃音判成稳定度 0.0 漏报，而把普通起伏人声判成 1.0）。现已修复为按 1 秒块逐块计算局部谱突出度，并新增 `--min-deg-excess-db 3.0` 防止参考凹陷虚高、`frames_total` 改回真实帧数。**新版实测重标定（`min_deg_excess_db=3.0`）**：在 `eval_local` / `valid_wav`（各 20 对相同参考/生成对）上，`4 / 6 / 8 / 10 dB` 门限于 `pretrained` 分别检出 **20 / 13 / 5 / 2** 例，于 `local4000` 分别检出 **17 / 12 / 6 / 2** 例，跨系统同频（`|Δf| < 200 Hz`）一致峰为 **6 / 5 / 2 / 0** 对，且参考轨最大局部突出度 `<= 0.08 dB`；在 `eval_test`（100 对、`6 dB` 默认门限）上分别检出 **67/100**（`pretrained`）与 **65/100**（`local4000`），两系统同时检出的 53 对中有 **23/53** 对中心频率偏差 `< 200 Hz`（其中 11 kHz / 11025 Hz 附近最为集中）。
  ⚠ **excess 高不等于能归因**：跨系统频率一致才是强证据，它**不能唯一归因到 ConvTranspose**，也可能是共有上游环节引入。
- **`hfcurve` 高频段不稳**：示例上 5–6 kHz 只有 2/4 个文件过 30 帧阈值，且 1 kHz 窄带在 `f0 > 333 Hz` 时物理上难以容纳 3 个谐波峰。**必须按 `frames_used>=30` 过滤后再取中位**；`>4.5 kHz` 或高音段可配合新增的 `delta_band_db`（全子带能量差，不依赖找峰）一起看。
- **`abslevel` 口径说明**：HNR 已加入 Hann 窗自身自相关除偏（Boersma 1993，消除低音区被压低 10+ dB 的系统性偏差）；默认仍在**全带**计算，如需专注高频段可加 `--hnr-band 3000 5000`。安静帧在“两边均低于 `-90 dBFS`”时才标无效，避免参考数字静音时掩盖待测灌噪。
- **`mask_coverage` 跨文件不同**（示例 0.36~0.61），即 Δgap 覆盖的频带比例不同，
  跨文件比 Δgap 时要同时报这一列。
- **没有可闻性结论**：全部指标都是偏离量，判可闻性须另做 ABX/MOS。
- **分组统计与全频段谱指标已补齐**：见 `stratify.py`（`L1–L5` 音域/声部分层 + 配对检验）与 `--only mrstft`（覆盖 `0–22.05 kHz` 含 `16–22 kHz` 盲区，全带参考峰值固定地板）。真 AHR 探针见 `singeval/eval_ahr_probe.py`。

### 归档于 `legacy/` 的实验脚本与旧包装

`legacy/eval_alias.py`（高频带混叠代理，非 AHR，已被 `eval_ahr_probe.py` 替代）、
`legacy/eval_smooth.py`（频谱过平滑）、`legacy/eval_timbre.py`（LTAS 音色代理，**不是 SPK-SIM**），
以及原 `hfdiag-validation` 独立包装（`legacy/hfdiag_standalone/`）。未纳入主力包的原因：
前两者与 `hfcurve` 高带档位重叠或在示例上无信号（过平滑 −0.09 dB、
LTAS 相关 0.9983），第三个本就不能替代歌手相似度。文件全部保留在 `legacy/` 中，仍可直接
`python legacy/eval_smooth.py ...` 运行，但不再占用 `singeval/` 与 `validation/` 目录。

## 版本记录

### v1.1.0
**新增 5 个指标（音高 / 伪影归因 / 频段定位 / 时间定位 / 绝对量），默认不启用。**

原有四项与 HFDiag 的数值**逐位未变**（Δharm −0.3391/−1.6856/−0.7104，
Δgap −0.0877/−0.6062/−1.1934）；selftest / acceptance 全绿。

- 新增 `hf_common.py`：只读复用 `eval_hfdiag` 的 STFT / 找峰 / `estimate_lag`，
  **不改它**。9 个 HF 系指标因此共享同一套对齐语义（含 1 ms 死区与
  `applied_boundary`），实测各指标 `lag_status` 逐文件完全一致
- 新增 `eval_f0.py`：F0 RMSE(音分) / 偏置 / 相关 / V-UV / gross error。补上当前
  最大的缺口——工具包此前**完全没有音高维度**。缺 pyworld 时标
  `backend=unavailable` 正常退出
- 新增 `eval_ring.py`：固定频率振铃音检测。上采样声码器的高频伪影有两条独立
  架构来源（非线性激活折叠 / ConvTranspose 镜像+振铃音），
  HFDiag 的能量比无法区分；本脚本专测后者
- 新增 `eval_hfcurve.py`：1 kHz 步长频段扫描，把 HFDiag 从"一个聚合数"变成
  "随频率变化的曲线"，消除"换架构必须重新标定频段"这个软肋
- 新增 `eval_hftime.py`：最差 50 ms 定位 + 起音/稳态对比，回答"伪影集中在起音
  还是长音"——两者指向完全不同的改进方向
- 新增 `eval_abslevel.py`：安静帧电平（dBFS）+ 自相关 HNR 偏差/标准差。补上
  "相对量在参考本身有底噪时会混"的短板
- `run_eval.py`：新指标注册进 `METRICS` 但 `DEFAULT_KEYS` 仍是原四项；
  转发 `--align` / `--max-lag-ms`；写 `out/ENV.txt`（工具与依赖版本 + 本次口径）；
  `_mcd_unavailable` 泛化为 `_backend_unavailable`
- 试过又删掉 `eval_audibility.py`：想用 Bark 掩蔽门限做可闻性估计，但 HFDiag 的
  掩码只是"峰邻域"而非谐波/噪声分离（实测某帧掩码仅覆盖 28/186 bin，空隙里
  最高能量 +6.0 dB 几乎等于最强谐波 +6.7 dB），建在它上面的掩蔽模型不可验证
  （自检 ref vs ref 读出 +48 dB）。改用可验证的带内 HNR
- 复查自己新代码时修掉 3 个 bug：ΔHRR 误用"中位之差"（与逐帧差最多差 0.72 dB）、
  `abslevel` 的 dBFS 标签错（多除了一个 n，低约 43 dB，会让门限失效）、
  `hftime` 在全 NaN 时静默给出"分布均匀"的错误结论

### v1.0.7
**复审修的四件事：口径可追溯、贴边解可见、长度告警不再被吞、自测补上多窗路径。**

三条原始示例数值**逐位未变**（Δharm −0.3391/−1.6856/−0.7104，Δgap −0.0877/−0.6062/−1.1934），
负样本 `shift30ms` 仍为 `applied`（Δgap +2.1431 → −0.2264）。

- **`params` 口径串补齐 `sr` / `max_dur` / `max_lag_ms`**。此前这三个旋钮改了之后
  生成的 `params` 串与默认配置**逐字相同**，两批口径不同的数字混进同一张 ALL.csv
  却看不出差别——而 `max_dur` 决定分析哪 3 秒，是影响最大的旋钮之一
- **`lag_status` 新增 `applied_boundary`**：时延解贴在搜索边界上时（真实时延可能超出
  `--max-lag-ms`），此前只会报 `applied`，CSV 里没有任何线索；现在会标出并告警提示
  加大 `--max-lag-ms` 复核。`unreliable_boundary` 语义不变
- **长度不一致告警前移到对齐之前**。`shift_align` 会把两段裁成等长，放在它之后
  该告警永远不触发（实测 ref 7.66 s / deg 6.00 s 差 1660 ms + 30 ms 错位，
  本该报"⚠ 差异较大"却一声不吭）
- **自测新增 `[7]` 多窗对齐路径**。此前 `[6]` 的 10/20/50 ms 全部落在 `1 窗`
  （片段短于 2×win_s），多窗分支**从未被自检覆盖**；新增 30 ms 多窗补偿、
  200 ms 贴边标记，以及一条回归护栏：声码器输出整体平移时 PSR 很低（相位被重建），
  多窗仍须采信
- 删掉 `estimate_lag` 里 `med_ms < 0.2` 的死代码（`LAG_DEADZONE_MS = 1.0` 已在
  `hfdiag_one` 优先拦截，该分支不可达），并注明**多窗分支刻意不要求 PSR** 的原因

### v1.0.6
**收尾：安装说明对齐 + 死区实测收紧 + 边界声明**

- **`requirements.txt` 的 `pyworld` 改为注释**，与 `pyproject.toml` 的 `[mcd]` extra 一致。
  实测：`pyworld` 无 Python 3.14 的预编译 wheel（3.12/3.13 有），未注释时
  `pip install -r requirements.txt` 在 3.14 上**整体失败**（连核心三个也装不上）。
  改后 3.14 下解析通过（有/无 pyworld 对照：`exit 1` → `exit 0`）
- **时延死区 0.2 → 1.0 ms**。真实 20 对实测：落在 0.2~1 ms 的估计全是噪声级
  （0.227/0.351/0.533/0.556/0.567/0.680/0.896 ms），其中唯一被采信的 0.227 ms 那条，
  平移后 Δgap 变 0.054 dB——纠正收益为零、代价却不可忽略。死区同时**优先于窗数判据**，
  避免"多窗一致地读到同一个噪声峰"也能过审。改后真实 20 对 `applied` 从 1 条降到 **0 条**，
  `auto` 与 `none` 最大差异 `0.00000000 dB`；10/20/30/50/120 ms 真平移仍全部精确纠正
- **方法学声明**：明确本对齐只处理"同一内容的整体平移"，声码器输出不存在确定的波形级
  时延故拒绝平移；附真实 20 对 `lag_status` 分布（zero 75% / unreliable 25% / applied 0%）
- `analyze.py` 暴露 `--align` / `--max-lag-ms`（此前只有内部默认值，用户无法做对照）；
  修掉 `DEFAULTS` 含字符串后 `:g` 格式化的崩溃
- 两个工件的分工写进双方 README；`NON_NUMERIC_FIELDS` 移入源文件，
  避免仓库侧手加的内容被下次程序化提取覆盖

### v1.0.5
**封掉 v1.0.4 开的口子：单窗时延估计不再无条件可信。**

v1.0.4 里 `reliable = (len(lags)==1) or ...` 让单窗分支直接通过，而 `win_s=3.0`
意味着**片段短于 6 秒就必然只有一窗**。后果实测：Alto-1 取全段（2 窗）判"不可信"
报 Δgap −0.088，取前 3 秒（1 窗）判"可信"、平移 3.27 ms 报 −0.193——
同一文件两种切片翻倍，而输出里没有任何一列说明该信哪个。

- 单窗分支加两个判据：**PSR ≥ 400** 且 **非边界解**。阈值由数据标定（3 秒窗）：
  真实声码器输出 20 对 PSR `max=113 / p95=91`，精确整体平移 `min=1610`，两侧各留 3.5 倍余量
- 新增死区语义：估计量 <0.2 ms 直接判 `zero`（本来就没有可纠正的量），
  不再报"不可信"吓人
- **CSV 新增三列**：`lag_status`（`applied`/`zero`/`unreliable`/`unreliable_boundary`/`disabled`）、
  `lag_reliable`（1/0）、`lag_psr`。`lag_ms=NaN` 的三种含义（未启用/不可信/边界）
  从此可由 `lag_status` 区分
- `psr` 原本算了却零使用，现在进入判据并落盘
- `acceptance.py` 不再把 pyworld 缺失判为失败（此前会把 v1.0.4 自己判成"未通过"，
  而 `run_eval` 说 exit 0，自相矛盾）
- 删除 `librosa` 声明（requirements / pyproject / acceptance 三处，全项目零 import）
- README 补两行：**对齐只作用于 HFDiag**，同一行 `ALL.csv` 里 LSD 仍在按错位比较
  （`shift30ms` 的 LSD 7.751 dB vs 同源 4.938 dB）；以及时延四列的读法

### v1.0.4
**HFDiag 新增时延估计与对齐**（`--align auto|none`，默认 auto）

实测：把 deg 整体平移 30 ms 而不补偿，Δgap 会从 −0.09 dB 走到 **+2.14 dB**，
量级超过三条示例的真实差异（Δharm −0.34/−1.69/−0.71，Δgap −0.09/−0.61/−1.19）——
即"不对齐"时这一列在测对齐误差，而不是测声码器。

- 新增 `estimate_lag()`：GCC-PHAT（`rfft(deg)·conj(rfft(ref))`，幅度归一化后 `irfft` 取峰），纯 numpy
- 采用**多窗共识**而非单窗：声码器重建相位，波形级时延常常无确定值
  （实测同一文件不同位置读出 144/81/5/75/65 样本）；各窗漂移远大于中位数时拒绝平移，
  避免按噪声峰值把已对齐的音频推开。对真正平移过的信号，各窗给出精确一致的读数
  （5/20/30/50/120 ms → 完全正确）
- 明细与 `ALL.csv` 新增 `lag_ms` 列
- 自检 [6] 从 1/10 样本改为 **10/20/50 ms** 三档，并加反向断言（关闭对齐时 50 ms 必须被检出）
- `examples/` 新增 1 条**故意错位 30 ms** 的负样本，第一次试跑就能撞见该失效模式

其他：
- `AUDIO_EXTS` 统一到 `common.py`（wav/flac/mp3/ogg；移除不支持的 m4a），
  `run_eval.py` 直接引用，避免"前置检查报 N 对、实际只测 M 对"
- MCD 缺 pyworld 时**不再判失败**：输出 `mcd_db=NaN / backend=unavailable` 与空 summary
- `run_eval.py` 退出码三态：0=全过 / 1=部分失败 / 3=全失败（2 保留给输入错误）
- `ALL.csv` 每行自带口径：`mcd_sr`、`pesq_mode`、`hfdiag_params`（含频段/nfft/hop/alpha/win/align）
- 布局改为 `singeval/` 包，`pip install` 不再往 `site-packages` 顶层落 `common`

### v1.0.3
针对**正常评测流程**修的 7 个 bug（不做极端输入优化）：

| # | 问题 | 影响 |
|---|---|---|
| 1 | `--limit 3` 却提示"20 对" | 误以为全测了 |
| 2 | `-o out.csv` 会建一个叫 `out.csv` 的**目录** | 找不到结果 |
| 3 | MCD 跑 10 秒**全程无进度** | 以为卡死 |
| 4 | 配对**区分大小写**：`Song_A` vs `song_a` 配不上 | Windows 上莫名 0 对 |
| 5 | `--only mcd,mcd` **不去重**，跑两遍 | 浪费时间 |
| 6 | **MCD 后端降级警告被吞**：用 mfcc 后端却不说，数值与其他后端不可比 | **可能误用不可比的数** |
| 7 | PESQ 失败返回 `-1/-2` **写进了 detail.csv**，污染 ALL.csv | 被误读成"分数很低" |

其他：新增 `--verbose` 实时看进度；`-o` 误传文件名会自动纠正并提示。

### v1.0.2
- **修复**：`empty` 字典缺 `delta_harm_adj`，扫描到静音/极短文件时整个报告 `KeyError` 崩溃
- **修复**：DC / 近静音输入产生 `-299 dB` 之类无意义数值 → 加 ±60 dB 单帧物理上限，超界帧丢弃
- **优化**：只对 3–5 kHz 频段做 dB 转换（原先全频段 log10 有 90% 是白算），数值逐位相同
- **加固**：`selftest` 新增病态输入回归（DC / 静音 / 极短，断言不产生越界值）
- 说明：掩码生成试过向量化，实测更慢（10.9 vs 7.2 µs），**保持原实现**

### v1.0.1
- **修复**：`level_db` 误用 `10log10`（rms 是幅度量，应用 `20log10`）——此前 `delta_harm_adj` 只扣掉一半增益
- **修复**：`stft_mag` 改用预分配，长音频内存占用降约 40%
- **修复**：`ref`/`deg` 文件数不一致时静默丢文件 → 现在警告并列出
- **修复**：子进程输出未指定编码，Windows GBK 环境可能解码失败
- **修复**：`--only` 单指标时不生成 `ALL.csv`
- **优化**：四指标默认并行，约快 1.8 倍；新增 `--serial` 回退
- **优化**：空目录等输入错误统一前置检查，不再四个脚本各报一遍
- **封装**：新增 `pyproject.toml`，可 `pip install -e .` 后用 `singeval` 命令
- **加固**：`selftest_hfdiag.py` 增加 `level`/`adj` 回归断言，防止增益 bug 复发

## 自检

```bash
python selftest_hfdiag.py      # HFDiag 仪器自检（注入已知值，断言读回）
python acceptance.py           # 全量验收
```
