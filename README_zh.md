# 在 NVIDIA DGX Spark (GB10) 上运行 MAGI-2（`magi2-dgx-spark` v1.5.0）

[English](README.md) · 简体中文

**v1.5.0** 在保持 v1.4.1 数值引擎逐字节不变（求解器、路由、GPU 核与 CX7 拓扑零改动）的基础上，新增生产工作流与全链路公开核验：
[条件缓存](docs/STAGE_A_CACHE.md)、[可撤销单镜重抽](docs/HARD_CUTS.md)、
[严格 30 秒交付与中文提示词工作流](docs/EXACT_DELIVERY.md)、
[构图预览、人工取消和量化恢复](docs/DIRECTOR.md)。

单条任务和队列均可走[公开回执流程](docs/ARCHITECTURE.md#public-receipts)。启动器记录四秩退出状态，`magi2-collect` 收集原始字节，`--issue` 签发并复验。
重抽前须显式选择 `--audio-policy`。第二条中文示例[冬巷纸灯](configs/public/zh_lantern_alley_540p5.json)使用独立画面和环境音设计。

[![CI](https://github.com/Lemniscate-Commons/magi2-dgx-spark/actions/workflows/ci.yml/badge.svg)](https://github.com/Lemniscate-Commons/magi2-dgx-spark/actions/workflows/ci.yml) [![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB)](pyproject.toml) [![Hardware](https://img.shields.io/badge/DGX%20Spark-GB10%20SM121-467A18)](docs/ARCHITECTURE.md) [![Repo code](https://img.shields.io/badge/Repo%20code-Apache--2.0-235789)](LICENSE) [![MAGI materials](https://img.shields.io/badge/MAGI%20materials-Community%20v1.0-AC5517)](THIRD_PARTY_LICENSES.md)

下列速度和驻留记录均来自 v1.4.0 实测。在四台通过 200 GbE ConnectX-7 无交换机环路互联的 NVIDIA DGX Spark（GB10，Blackwell SM 12.1，每机 128 GB 统一内存）上，以**单进程三阶段常驻（`69.24 GiB/机`）、四机 0 新增换出页、0 字节显存泄漏、全回执可核验**的方式运行 SandAI 的 **482B**（约 `27B` 激活、40 层、`64 Q / 8 KV` GQA、`16 MoE 头 × 256 专家 top-8`）**MAGI-2** 音视频扩散大模型，实现 **原生 720p 15 秒七图 `26 分 12.56 秒`（Quality）/ `19 分 56.90 秒`（Draft）** 稳定生成。

> **严格许可边界。** [Apache-2.0](LICENSE) **仅适用于**本仓库原创代码及 `stage_c_sp4_decode.py` 中基于 Apache-2.0 Wan2.2 VAE 的空间分条适配（上游署名完整保留在 [NOTICE](NOTICE)）。[SandAI 上游源码](https://github.com/SandAI-org/MAGI-2)（`7d76568`）与[模型权重](https://huggingface.co/sand-ai/MAGI-2)须另行取得并遵守 [MAGI Model Community License Agreement v1.0](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/LICENSE)。任何商业用途（含营利性机构内部评估）均须另行获取 SandAI 书面商业许可。本仓库不含任何 MAGI 许可源码、模型权重、量化分片或私有肖像媒体。详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。

## 预设选择（`v1.5.0`）

`v1.4.0` 采用正交双开关：引擎栈（`--profile v1.4`，默认）与采样日程预设（`--preset quality|draft`，默认 `quality`）。两档均开启三项**经 8/8 密码学 0 位差实证**的零损系统优化——异步 **BF16 Local-Q**（`runtime/local_q.py`）、**按接收卡排布的 QK/门控通信**（`qk96.py` / `cx7_ring.py`）以及 **P1-05 惰性 INT8 MoE 缓冲分配**（`int8_moe.py`，单次调用省 `304 MiB`），同时坚持原生 `30%` Path 1A 稀疏注意力、受保护 SM121 INT8 MoE（两档均执行 `<= 200,000` 填充 token 硬上限）、混合 BF16 卷积 SP-4 VAE 与三阶段锁步 UMA 卫生。

| 预设 | 命令行 | 求解器 / 步数 / 执行层 | 720p 15s 七图 | 720p 15s 文生 | 540p 15s 文生 | 适用场景与诚实边界披露 |
|---|---|---|---:|---:|---:|---|
| **`quality`** *(默认)* | `--profile v1.4 --preset quality` | 配对 Euler · 16 步（`13` 全量 + `3` 跳步，**526** 层） | **26 分 12.56 秒** | **21 分 03.58 秒** | **8 分 20.21 秒** | **正式成片。** 全部 4 组历史对照均与 `v1.3-rc` 保持潜变量/视频/音频 **0 位差**，同时再提速 `14.7–28.5 秒`（较 `v1.2.0` 快 `79.2 秒`）。 |
| **`draft`** *(可选)* | `--profile v1.4 --preset draft` | 配对 UniPC2 · 10 步（`0` 跳步，**400** 层） | **19 分 56.90 秒**（`-23.9%`） | **16 分 04.99 秒**（`-23.6%`） | **6 分 23.90 秒**（`-23.3%`） | **高速预览与创意试拍。** **在 720p 七图 3/4 镜超出 `0.025` 单镜小脸门槛**（`-0.0456 / -0.0462 / -0.0268`，540p 银镜 `-0.0832`）；`-14 LUFS` 校准后高频略暖偏暗（`>= 4 kHz` `-1.61 ~ -1.69 dB`，`0 ms` 延迟）；**同种子下会产出不同表演/构图细节**，并非 Quality 同拍无损重渲。 |

- **统一计时口径**：全表均为**常驻热生成 `A + B + C`**（三阶段各取四卡最慢值相加），不含单次 `~17.3 秒` 冷加载、进程退出及可选后期处理。
- **干净提交验收（`ba53376`）**：5 轮会话共 15 条样片全部 `0` 新增换出、`0 B` 驻留增长、`100%` 有限值四卡一致、严格 `526 / 400` 层调度，**8/8 历史基线密码学 0 位差**；旗舰 720p 15 秒七图 Quality 回执通过 `gates.py receipt`。
- **540p 5 秒公开可复现 SHA 锚点（`seed=121`，`30,986` token）**：固定软件栈上 `quality` 用时 `3 分 01.44 秒`（`latents_sha256: 8249edb0...b3a7d7`，`output_sha256: 21ee684d...0b862`），`draft` 用时 `2 分 16.63 秒`（`latents_sha256: 6833540d...363a0f`，`output_sha256: 1554a9ec...2b8a6`）。
- **防呆与兼容**：完整保留 `--profile v1.3 / v1.2 / v1.1 / v1.0`。`v1.4` 具名预设下硬拒绝静默覆写 `--steps / --solver / --step-schedule`；专家实验（如 `UniPC2-12` 或同算力 `Euler-10`）须显式传入 `--preset custom`（未标定日程另需 `--allow-uncalibrated`）。`UniPC2` 始终硬拒绝 `--cache-steps`。

## v1.4.0 · 干净提交树全量实测基准（`ba53376`）

下表全部来自 `v1.4.0` 干净代码提交（`ba53376`，5 轮 GPU 会话实跑 `185.63 分钟` / 含后处理 `186.62 分钟`，全程 `0` 新增换出、`0 B` 驻留增长、结束后四机可用内存 `116.2–116.6 GiB`）。七图行使用私有素材（仅公开 token 数与回执哈希）。

| 工作负载（15 秒 · 12.5 fps · `seed=121`） | 有效 / 补齐 Token | `v1.4.0 quality` 热生成（A / B / C 秒） | `v1.4.0 draft` 热生成（A / B / C 秒） | Draft 相对 Quality |
|---|---:|---:|---:|---:|
| **720p 七图五造型** *(私有)* | `199,509 / 199,512` | **26 分 12.56 秒**（`29.2 / 1493.7 / 49.7`） | **19 分 56.90 秒**（`30.7 / 1116.5 / 49.7`） | **-23.89%**（`1.314×`） |
| **720p 纯文生·东京雨夜** *(可公开)* | `173,839 / 173,840` | **21 分 03.58 秒**（`10.3 / 1204.0 / 49.3`） | **16 分 04.99 秒**（`10.3 / 903.1 / 51.6`） | **-23.63%**（`1.309×`） |
| **720p 纯文生·雨夜钟表工坊** *(可公开·非人物)* | `173,787 / 173,788` | **21 分 05.53 秒**（`10.3 / 1205.5 / 49.8`） | **16 分 01.15 秒**（`10.2 / 901.5 / 49.5`） | **-24.05%**（`1.317×`） |
| **540p 七图五造型** *(私有)* | `112,725 / 112,728` | **11 分 48.48 秒**（`28.0 / 651.3 / 29.1`） | **9 分 06.06 秒**（`29.6 / 487.3 / 29.2`） | **-22.93%**（`1.297×`） |
| **540p 纯文生·东京雨夜** *(可公开)* | `87,055 / 87,056` | **8 分 20.21 秒**（`10.4 / 461.3 / 28.5`） | **6 分 23.90 秒**（`10.1 / 345.0 / 28.9`） | **-23.25%**（`1.303×`） |

- **同算力 400 层对照（`dense_steps=[0,1,9]`，0 跳步）**：在 540p 15 秒七图上，`draft`（`UniPC2-10`，`9 分 06.06 秒`）对 `quality` 的 PSNR（`18.93` vs `18.53 dB`）、原 PCM 余弦（`0.9751` vs `0.9552`）与起音 F1（`0.8696` vs `0.8090`）全面胜过 `Euler-10`（`9 分 04.80 秒`），且稳住了纯白镜构图；在 540p 15 秒纯文生东京雨夜上两版画质近似平手（`21.40` vs `21.37 dB`），`Euler-10` 存在局部反超（PCM 余弦 `0.9870`、偏冷偏亮频谱）。`draft` 约 `23–24%` 的提速主要来自实算层数由 `526` 降至 `400`（`-23.95%`）。详情及被否决实验（`Grow K=2`、`18% V-aware`、`EP overlap`、`flat prefetch`）见[实测数据](docs/BENCHMARKS.md)与[误差账本](docs/ERROR_BUDGET.md)。

## v1.3.0 · 受保护 SM121 INT8 MoE、混合 BF16 卷积 SP-4 VAE 与四机同步 UMA 卫生

`v1.3.0` 在保持 `v1.2.0` 注意力策略与 `69.24 GiB/机` 单次常驻（`0 B` 分配增长、`0` 新增换出）不变的基础上，正式合入三项经四机实测签收的系统升级：

1. **受保护 SM121 原生 INT8 路由 MoE（`runtime/int8_moe.py`）**：仅在中间实算步（`2..steps-2`）启用上投影逐行/逐通道 INT8 + 下投影 `K64` absmax INT8，编译至原生 SM121 **`IMMA.16832.S8.S8.SAT`** 指令（`SwiGLU7` 保持 FP32 截断）；首两步（`0, 1`）与末步（`steps-1`）继续保留精确 W4A16。在进入 Step 0 前统一校验 **`200,000` 填充 token 上限**（`validate_int8_moe_tokens`）；超过上限时使用 `--profile v1.2` 或 `--moe-precision w4a16`（最高支持 `262,144` 有效 token）。
2. **混合 BF16 卷积 / FP32 归一化 SP-4 `Wan2.2_VAE`（`runtime/stage_c_sp4_decode.py`，`--vae-dtype bf16_conv`）**：仅将 `Conv2d/Conv3d` 转为 BF16，残差主路、时序缓存、全局注意力、`RMSNorm` 与分条拼接全部维持 FP32，并将逐潜帧有限值检查合并为单次主机同步（720p 同潜变量 189 帧对比 FP32 实测 **`PSNR = 55.08 dB`**，纯视频解码 720p `62.84 s → 43.51 s`、540p `35.52 s → 24.44 s`）。
3. **三阶段同步 UMA 卫生与独立 `MemFree` 监控**：在 Stage A/B/C 结束后四机同步回收分配器缓存，新增跨机同步 `global_low_memfree` 保护（全机最小 `MemFree < 8 GiB` 且最大分配器余量 `> 2 GiB`），`telemetry.py` 独立追踪 `min_free`，Rank 0 对实际落盘大文件执行 `fdatasync + POSIX_FADV_DONTNEED`。

以下常驻实测来自等价的 `v1.3-rc` 候选版本四机连续队列（16 步、15 秒请求 / 189 原生帧 @ 12.5 fps、种子 `121`、`0` 新增换出、`0/0` 热降频）；封版提交树的独立短烟测回执另行留档：

| 输入（15 秒 · 12.5 fps · 16 步） | 有效 Token | v1.2.0 常驻 | **v1.3-rc 常驻** | 节省时间 | A / B / C 分段（秒） |
|---|---:|---:|---:|---:|---|
| **540p 纯文本** | 87,055 | 9 分 11.65 秒 | **8 分 34.90 秒** | **-36.75 秒 (-6.66%)** | `11.29 / 474.36 / 29.25` |
| **540p 双肖像参考** | 95,435 | 10 分 19.63 秒 | **9 分 40.70 秒** | **-38.94 秒 (-6.28%)** | `22.85 / 528.79 / 29.06` |
| **540p 七图五造型** | 112,725 | 12 分 42.75 秒 | **12 分 04.23 秒** | **-38.52 秒 (-5.05%)** | `28.57 / 666.32 / 29.34` |
| **720p 七图五造型** | 199,509 | 27 分 31.78 秒 | **26 分 41.02 秒** | **-50.76 秒 (-3.07%)** | `29.65 / 1,522.21 / 49.17` |

- **720p 同输入对照 `v1.2.0`**：固定四镜小脸均值 `0.6481 → 0.6521`（`+0.0040`），四处转场零移帧，原始 PCM 余弦 `0.99695`，起音 F1 `0.99237`，同潜变量混合 VAE 对 FP32 实测 `55.08 dB`（`MAE 0.197/255`）。
- **档位回退**：默认 `--profile v1.4`（`--moe-precision int8 --vae-dtype bf16_conv`）。加 `--profile v1.2` 回退 W4A16 MoE + FP32 VAE，加 `--profile v1.1` 或 `--profile v1.0` 恢复历史配置。逐镜细节与限制见[实测数据](docs/BENCHMARKS.md)与[误差账本](docs/ERROR_BUDGET.md)。

## v1.2.0 · 四机常驻生成时间

编码、去噪、解码与封装三个阶段各取四机最大值再相加。启动、加载权重、退出、回传及可选后期处理单列。这组基准采用 16 步，请求 15 秒，原生 12.5 帧每秒，实际输出 189 帧、15.12 秒。

| 输入 | 常驻 A + B + C | 秒 |
|---|---:|---:|
| 540p 纯文本 | **9 分 18 秒** | 557.85 |
| 720p 纯文本 | **22 分 47 秒** | 1,367.33 |
| 720p 首帧与六组参考 | **27 分 44 秒** | 1,664.12 |
| 相同 720p 输入，更新驱动后、调整风道前 | **27 分 52 秒** | 1,672.46 |
| 相同 720p 输入，调整风道与分配器后 | **27 分 32 秒** | 1,651.78 |

在 v1.2.0 代码提交 `df980f84db` 的干净克隆中，参考图任务编码 30.74 秒、去噪 1,552.35 秒、解码与封装 68.69 秒，最低可用内存 21.12 GiB。第四台峰值 76°C，未采到软件或硬件热限频。风道和软件同时变动，无法从这组结果单独归因。随后在原进程用 204.94 秒完成 540p 纯文本 65 帧烟测，四机权重地址不变，两个任务结束后的 CUDA 已分配量均与加载后相同，全程无新增换出。

调整风道前的两项 720p 任务先跑参考图，再跑纯文本，合计常驻 **50 分 40 秒**。权重只加载一次，四机任务间及结束后的 CUDA 已分配量均增长 **0 字节**。驱动 580.178.04 与 580.196.11 在这组固定参考输入上得到逐字节相同的潜变量、RGB 和 PCM。调整风道前最慢节点曾达到 87 °C。硬件、提示词长度、散热和编译缓存会影响用时。纯文本输入没有身份锚点，序列也更短。

默认使用 IEEE 路由（tile 8）、Path 1A 稀疏注意力，保留比例 30%，有身份参考时优先保护前两张。仅第 6、8、10 步允许复用缓存。第 0、1 步全层 BF16，第 2、3、15 步的中间 36 层使用 SageAttention。可用 `--profile v1.1` 切回 C1 和全 BF16 末步，用 `--profile v1.0` 切回原 BF16 注意力路径。画质测量范围见[基准文档](docs/BENCHMARKS.md)。

## v1.1.0 正式版

四台 GB10 的五造型 720p 基准从 34 分 15 秒缩短到 **30 分 46 秒**（1,845.60 秒），用时减少 **10.2%**。单机系统内存峰值 99.24 GiB。四机均无新增换出，去噪和解码后两次热空闲采样的 CUDA 已分配内存相差 0 字节。长片数据来自实测集成版本，提交树另做短片烟测。插帧和响度处理另计。

v1.1 将前两张参考图视为身份肖像。请把身份图放在前面，若参考图用途不同，可用 `--no-protect-id-refs` 关闭。第 0、1、15 步全层使用稠密 BF16，第 2、3 步的中间 36 层调用 SageAttention 2.2.0。其余实算步使用保留 30% 块的稀疏注意力，QK 用 INT8，PV 用 BF16。只允许第 6、8、10 步复用缓存。

**人工审片结论**：已完成全速匿名 A/B 盲测（`v1.0` 在远景小脸维持上略优一点，全速观感差异已很小）。已知逐镜说明：银色镜面一段可能遮住眼睛，洋红转身时头发可能扫过脸；详见[逐镜对照](docs/BENCHMARKS.md)和[质量限制](docs/ERROR_BUDGET.md)。加 `--profile v1.0` 可逐字节恢复旧版 BF16 注意力、原有路由配置和四个缓存位置，无需 SageAttention。

## v1.0 核心实测成绩（4× GB10 · 15 秒 @ 12.5 fps · 16 步）

首行为原三进程分阶段 v0 基线；其余三行均在**同一四进程常驻世界内一次完成 Stage A + B + C**（同五镜多模态提示词、6 张参考图、种子 121、189 原生帧、Wan2.2 VAE FP32，四机全程 `0` 新增换出页）：

| 配置 | 有效 Token | 跳步索引 | 加载 | Stage A (Qwen) | Stage B (DiT) | Stage C (VAE) | **总墙钟** | 单机常驻 DiT | 最紧峰值 / 最低余量 | 新增换出 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 540p v0 基线（三进程） | 112,725 | 无 | — | 121.34 s | 1,649.38 s | 89.98 s | **31 分 01 秒** | 85.34 GiB | 110.54 / 11.09 GiB | 0 |
| 540p 常驻版（复制稠密权重） | 112,725 | `6, 8` | 22.54 s | 29.79 s | 1,096.45 s | 40.05 s | **20 分 01 秒** | 85.34 GiB | 110.46 / 11.16 GiB | 0 |
| **540p v1.0（`unified_resident`）** | 112,725 | `6, 8, 10, 12` | 17.99 s | 30.26 s | **802.15 s** | 39.27 s | **15 分 07 秒（`2.05×`）** | **69.24 GiB** | **92.81 / 28.82 GiB** | **0** |
| **原生 720p v1.0（`unified_resident`）** | **199,509** | `6, 8, 10, 12` | **17.79 s** | **30.95 s** | **1,921.04 s** | **67.70 s** | **34 分 15 秒** | **69.24 GiB** | **99.92 / 21.70 GiB** | **0** |

### v1.0 六大核心技术支柱

1. **四机比特无损稠密权重分摊（`FlatShards`，`--shard-dense`）**：将 `24.31 GiB` 复制稠密权重（横跨 `pre`、0–39 层、`post` 共 `964` 张量）按字节均匀切分到 4 机，推理时按层经 200 GbE CX7 环路同步 `all_gather_into_tensor`（每步仅 `998 ms` = 720p 完整步 **`0.63%`**；单卡聚合 `19.57 GB / 992.35 ms` = **`19.73 GB/s`**，约名义 200 Gb/s 的 `78.9%`）。单机常驻 DiT 由 **`85.34 → 69.24 GiB`（`-16.10 GiB/机`）**，同时**完整保留首尾 4 层（0/1/38/39）与 36 层 `split_linear` 的原始 BF16 精度**（逐字节与前向校验 `max_abs = 0.0`）。
2. **数学等价融合 Triton W4A16 MoE（`p0_route_fused.py`）**：单次 NVFP4 专家解包 + 融合 `gate_up + SwiGLU7` + 直写 `down` 投影（`199,512` token 单层路由加速 **`2.02×`**，相对非融合 W4A16 输出余弦 **`0.999999998`**；540p 整步 MoE 加速 **`1.73×`**：`35.89 → 20.69 s/步`）。
3. **同进程双层流式 BF16 Qwen3.5-27B TP-4（`streaming_qwen_tp4.py`）**：在 DiT 全程常驻的情况下，以无 mmap `preadv` + `POSIX_FADV_DONTNEED` 每次仅流式加载 2 层 Qwen 权重，配合纯编码器 Wan2.2 VAE（`0.41 GiB`），Stage A 从 `121.34 → 30.26–30.95 s`（**`4.0×`**，逐比特一致 `max_abs = 0.0`）。
4. **多模态保护无分支 SM121 块稀疏 Triton 注意力（`sparse_attn_sm121.py`）**：`30%` 块稀疏 KV 选取，同时对音/文查询行（100% 稠密 BF16）、首帧锚点、`[t-1, t+1]` 时序局部窗、参考图配额与 MAGI-2 原生每头可学习 attention sink（`sigmoid(lse - sinks)`）做精确硬保护。
5. **FP8 Log-SNR 割线 `MagCache`（`magcache.py` / `snapshot.py` / `flow.py`）**：四机同步 L0 探针按 `max(rel, video_err, audio_err) <= thresh` 门控，严禁连跳（`max_consec = 1`），死保首尾步 `[0, 1, 2, 3, 14, 15]`，残差快照压成 FP8（720p 省 `3.32 GiB`），分模态做 Log-SNR 割线外推（5 秒配对门控 **PSNR `38.01 dB`、音频余弦 `0.9953`**）。
6. **同进程四机 SP-4 `Wan2.2_VAE FP32` 精确分条解码（`stage_c_sp4_decode.py`）**：四机复制粗网格 `conv1 → middle（全局注意力）→ upsamples[0]`，随后沿长边切 4 条负载均衡条带并附带精确 `±12` 行感受野 Halo、逐潜帧流式转 `uint8` 聚合回 rank 0（540p `89.98 → 39.27 s` / 720p `67.70 s`，**`PSNR 72.68 dB`**，100% `≤ 1 ULP` 零接缝，`0 B` 泄漏）。

> **等价性严谨声明**：请勿将整条管线笼统称为“端到端无损”。四机权重分摊、流式 Qwen 与 SP-4 解码属于逐比特 / `≤ 1 ULP` 无损，融合 W4A16 等价于非融合 NVFP4 W4A16（底座 Layer-02 NVFP4 W4A16 + MXFP8 对原 BF16 余弦为 `0.982728`、`SNR 14.64 dB`、top-8 重合率 `95.61%`）；30% 稀疏注意力与 `MagCache` 属于受控近似。完整分级见[四档误差账本与排障手册](docs/ERROR_BUDGET.md)。

## 单进程常驻拓扑

```mermaid
flowchart TB
    M["10 GbE · enP7s7 · Gloo / 控制面"]
    A["Rank 0 · GB10 · 69.24 GiB DiT + 媒体 I/O"]
    B["Rank 1 · GB10 · 69.24 GiB DiT"]
    C["Rank 2 · GB10 · 69.24 GiB DiT"]
    D["Rank 3 · GB10 · 69.24 GiB DiT"]
    M -.-> A
    M -.-> B
    M -.-> C
    M -.-> D
    A <-->|200 GbE CX7| B
    B <-->|200 GbE CX7| C
    C <-->|200 GbE CX7| D
    D <-->|200 GbE CX7| A
```

在同一个四机 NCCL 进程世界内（`scripts/run_unified.sh`）：
1. **单次加载（`~17.8 s`）**：`O_DIRECT` 流式加载 `60.75 GiB` EP-4 NVFP4 专家 + `1/4` 分片稠密权重 + 一块复用 `2.34 GiB` 聚合缓冲（每机 `69.24 GiB`）。
2. **Stage A（`~30.9 s`）**：双层流式 BF16 Qwen3.5-27B TP-4 + rank 0 纯编码器 Wan2.2 VAE（`0.41 GiB`）。
3. **Stage B（540p `~13.4 min` / 720p `~32.0 min`）**：16 步去噪（`FlatShards` + 融合 W4A16 MoE + 多模态块稀疏注意力 + Fused mHC + FP8 Log-SNR `MagCache`）。
4. **Stage C（540p `~39.3 s` / 720p `~67.7 s`）**：四机 SP-4 FP32 Wan2.2 VAE 分条解码 + rank 0 EAR-VAE 音频解码与 FFmpeg 封装，结束后精确回落 `69.27 GiB`（`0 B` 泄漏）。

## v1.0 硬件与规格支持矩阵

| 场景（4× GB10，每机 128 GB UMA） | 有效 Token | 状态 | 实测整机峰值 / 最低余量 | 说明 |
|---|---:|---|---|---|
| **540p 2 秒 / 5 秒 @ 25 fps** | 27.8k / 70.5k | 已实测 | `~88–93 GiB` / `28+ GiB` | 高速迭代与配对标定门禁（`~4.5–7.1 min`） |
| **540p 15 秒 @ 12.5 fps** | 112,725 | 已实测 | **`92.81 GiB` / `28.82 GiB`** | **`15 分 07 秒`** 全流程，`0` 新增换出页 |
| **原生 720p 15 秒 @ 12.5 fps** | **199,509** | **已实测** | **`99.92 GiB` / `21.70 GiB`** | **`34 分 15 秒`** 全流程，`0` 新增换出页，`0 B` 泄漏 |
| 原生 720p 15 秒 @ 25 fps / 1080p | ~372k–450k | 未实测 | — | 需叠加注意力低精度核与步数调度（见[路线图](docs/ROADMAP.md)） |

## 快速开始

需四台 Linux `aarch64` GB10 主机，安装 CUDA 13.0、PyTorch 2.13.0、Triton 3.7.1、Comfy Kitchen 0.2.41、Transformers 5.17.0、NCCL 2.31.2（CX7 RoCEv2 双口环路）与 FFmpeg（支持 H.264/AAC）。

### 1. 克隆仓库、配置各节点并另行取得外部权重与上游源码

```bash
git clone https://github.com/Lemniscate-Commons/magi2-dgx-spark.git
cd magi2-dgx-spark
cp configs/cluster.example.env configs/cluster.env
# 按物理 CX7 环路顺序（rank 0..3）在每台主机编辑 configs/cluster.env
source scripts/env.sh
bash scripts/setup_upstream.sh --instructions
```

源清单已固定 69 个文件的大小与 SHA-256（由本地分发主机算得，覆盖第 41 号分片、文本编码器原件与编解码权重）。分发前请对照上游官方摘要核验原始下载件，并在可信来源上做深度审计。上游 EAR 使用 `weights_only=False` 反序列化，TP-4 分发还需安装含 Transformers 的 `runtime` 依赖组和 `quant` 依赖组。

| 变量 | 用途 |
|---|---|
| `MAGI2_UPSTREAM_DIR` | 独立的 SandAI 源码目录，提交 `7d76568cc97cae2c9788b4173a9a31cbf7e2f91c` |
| `MAGI2_SOURCE_DIR` | 完整源权重目录，含 `base/`、`text_encoder/`、`vae/`、`ear_vae/` |
| `MAGI2_MODEL_DIR` | 本机的 `ep4_ready/rankN/`、VAE 与音频权重 |
| `MAGI2_RUN_DIR` | 运行回执、内存采样、计时与成片 |

在各机用 `MAGI2_NCCL_LIBRARY` 指定 NCCL 2.31.2 的绝对路径。启动器核对实际加载的符号来源及版本。先用 `rdma link` 核对默认双 HCA 模板，只有硬件匹配时才使用注释中的四 HCA 示例。私网配置不纳入版本控制。`MAGI2_CACHE_ROOT` 分离每个 rank 的 CUDA 和 Triton 编译缓存。建议使用 `PYTORCH_ALLOC_CONF=backend:native`，启动器拒绝冲突的分配器别名及可扩展内存段。依赖报告会列出重复的安装元数据。实测环境虽留有 0.2.31 旧记录，Comfy Kitchen 生效文件与 0.2.41 的清单一致。

### 2. 安装环境并运行便携自检

```bash
bash scripts/setup_env.sh
# 准备适配 SM121 的 SageAttention 2.2.0 构建。
source scripts/env.sh
"$MAGI2_PYTHON" scripts/deps.py
PYTHONPATH=src "$MAGI2_PYTHON" -m unittest -v tests/test_portable.py
```

### 3. 打包一次量化分片并分发到各机

```bash
# 在一台有源目录写权限的主机上运行一次：
(
export CUDA_VISIBLE_DEVICES=""
"$MAGI2_PYTHON" -m magi2_gb10.quant.watcher --self-test
"$MAGI2_PYTHON" -m magi2_gb10.quant.watcher --once
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py audit
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py extract-bf16-split
)

# 各节点分别执行（rank 0..3）：
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py stage --rank "$MAGI2_RANK"
bash scripts/run_node.sh "$MAGI2_RANK" cpu
bash scripts/run_node.sh "$MAGI2_RANK" bench   # 四机同时启动，确认 NET/IB 通信
```

### 4. 原生生成与音频交付

`v1.5.0` 默认使用 `--profile v1.4 --preset quality`。四机使用同一条命令。首个公开示例读取种子 121 的 [Tokyo Rain](configs/public/tokyo_rain_540p5.json)，无需私人素材。下方图生示例需在 0 秩准备 `inputs/sample-portrait.png`。[六组参考示例](configs/six_groups.example.json) 只提供路径结构。

建议开启 `--loudnorm`。关闭时原声真峰超过 0 dBTP 会警告，编码可能削波。短于 3 秒按峰值约束线性增益，长片依次尝试 −14、−16、−18 LUFS，回读真峰须 ≤ −1.5 dBTP。静音单列。四秩终检通过后才发布 MP4。原始 PCM、裁齐 PCM 与交付文件各自校验。

```bash
bash scripts/run_unified.sh --run-id tokyo5 --profile v1.4 --preset quality --config configs/public/tokyo_rain_540p5.json --loudnorm

# 预演检查（校验 profile、preset 与生效调度，不初始化 CUDA）：
bash scripts/run_unified.sh --run-id demo720 --profile v1.4 --preset quality \
    --resolution 720p --aspect 9:16 --seconds 15 --fps 12.5 --config configs/sample_720p_i2av.example.json --image inputs/sample-portrait.png --loudnorm --dry-run

# 四机原生 720p 15 秒正式成片（v1.4 默认 quality：Euler-16 + BF16 Local-Q + Peer-QK + P1-05 INT8 MoE + 混合 VAE）：
bash scripts/run_unified.sh --run-id demo720 --profile v1.4 --preset quality \
    --resolution 720p --aspect 9:16 --seconds 15 --fps 12.5 --config configs/sample_720p_i2av.example.json --image inputs/sample-portrait.png --loudnorm

# 四机原生 720p 15 秒高速预览（draft：配对 UniPC2-10，七图 19 分 57 秒 / 文生 16 分 05 秒，见上方权衡说明）：
bash scripts/run_unified.sh --run-id demo720_draft --profile v1.4 --preset draft \
    --resolution 720p --aspect 9:16 --seconds 15 --fps 12.5 --config configs/sample_720p_i2av.example.json --image inputs/sample-portrait.png --loudnorm

# 回退 W4A16 MoE + FP32 VAE（或序列超过 200,000 填充 token 时）：
bash scripts/run_unified.sh --run-id demo720_v12 --profile v1.2 --resolution 720p --aspect 9:16 --seconds 15 --fps 12.5 \
    --config configs/sample_720p_i2av.example.json --image inputs/sample-portrait.png --loudnorm

# 四机 540p 15 秒实跑（纯文本 quality 8 分 20 秒 / draft 6 分 24 秒）：
bash scripts/run_unified.sh --run-id demo540 --profile v1.4 --preset draft --resolution 540p --aspect 9:16 \
    --seconds 15 --fps 12.5 --config configs/public/tokyo_rain_540p15.json --loudnorm
```

原三进程分阶段参考脚本仍保留在 `scripts/run_benchmark_540p.sh --run-id demo540`。

### 5. 在同一组进程里连续生成

复制[队列示例](configs/jobs.example.json)，在 rank 0 准备媒体，四台机器传入相同队列和未使用过的运行编号，输出在 `MAGI2_RUN_DIR/<run-id>/<id>` 下。

```bash
bash scripts/run_unified.sh --run-id pair --jobs configs/jobs.example.json --loudnorm --dry-run
bash scripts/run_unified.sh --run-id pair --jobs configs/jobs.example.json --loudnorm --save-artifacts
```

每项可写入完整参数，或用 `{"id":"shot","config":"request.json"}` 引用独立文件。纯文本任务用 `"image":null` 和 `"reference_groups":[]`，不固定首帧。参考组可为图片、音频、视频或配对音视频，数量仍受上游模型限制。保留原始提示词。若前两张图并非身份参考，可加 `--no-protect-id-refs`。用 `--geometry 512 896 65` 指定宽、高及准确帧数，宽高须为 16 的倍数。用 `--steps N` 或 `--step-schedule 1 0.8 0.45 0` 指定步数或严格递减的未平移时间序列。命令行覆盖项作用于整个队列。短日程需另做画质验证。`--save-artifacts` 还会保存原始条件和未压缩数组，建议保存在仓库外。

准确帧数与秒数同时指定时必须相符。指定 65 帧、12.5 fps 时应移除秒数字段或设为 5.2。 `--exact-steps` 仅控制稠密 Sage，仍受尾步覆盖影响，稀疏注意力与 MagCache 单独设置。正式核验使用独立保管的 `--weight-manifest` 和 `--weight-sha256`，格式见[架构说明](docs/ARCHITECTURE.md)。

## 文档导航

- [架构说明 (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md) — 四机分摊 `FlatShards`、流式 Qwen TP-4、多模态块稀疏 Triton 注意力、融合 W4A16 MoE、`MagCache`、SP-4 VAE 与 CX7 无交换机环路。
- [实测数据 (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md) — v1.2 与历史版本 540p/720p 计时、每卡权重明细、Layer-02 精度核验、缓存标定与热空闲常驻数据。
- [误差账本与排障手册 (`docs/ERROR_BUDGET.md`)](docs/ERROR_BUDGET.md) — 四档等价性/损耗分级、防误差滚雪球防火墙、观感质检门禁与集群常见故障排查。
- [路线图](docs/ROADMAP.md) — 实测进展与 25–27 分钟研究目标。

## 署名与许可

原创代码采用 [Apache-2.0](LICENSE)。第三方组件许可与净室研究致谢详见 [NOTICE](NOTICE) 与 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
