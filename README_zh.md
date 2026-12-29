# 在四台 GB10 上运行 MAGI-2

[English](README.md) · 简体中文

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB)](pyproject.toml) [![Hardware](https://img.shields.io/badge/GB10-4%20%C3%97%20SM121-467A18)](docs/ARCHITECTURE.md) [![Original code](https://img.shields.io/badge/Original%20code-Apache--2.0-235789)](LICENSE) [![MAGI materials](https://img.shields.io/badge/MAGI%20materials-Community%20v1.0-AC5517)](THIRD_PARTY_LICENSES.md)

本项目在四台 NVIDIA GB10 上运行 SandAI 的 482B 音视频模型 MAGI-2。编码器和专家权重分布在四台机器上，DiT 从各机的 NVMe 流式加载，ConnectX-7 无交换机环网负责转发数据。输入媒体只需放在 rank 0。

**建议从 W4A16 专家、BF16 分流投影和 Wan FP32 解码开始。** 这一组合完成了 5 秒 720p、25 fps 的测试，共 128,334 个有效位置，四机在阶段 B 均无新增换出。

> **许可范围。** Apache-2.0 仅适用于本仓库的原创代码。[SandAI 源码](https://github.com/SandAI-org/MAGI-2)和[权重](https://huggingface.co/sand-ai/MAGI-2)需要单独取得。使用前请阅读 [MAGI Model Community License Agreement v1.0](https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/LICENSE)。商业使用 MAGI 材料须另获书面许可。仓库不含上游源码树、权重或示例媒体。

## 实测进展

历史对照使用同一份 2 秒输入，分辨率 720 × 1280，25 fps，去噪 16 步。首次与最终结果相比，加载加速 **13.3 倍**，平均步速提高 **2.52 倍**。首轮取四机均值，后两轮取 rank 0 均值。

| 配置 | 冷加载 | 平均每步 |
|---|---:|---:|
| 初始内存映射加载（720p, 2 秒, 25 fps） | 298.52 秒 | 86.12 秒 |
| 双缓冲流式加载与 W4A16 分组计算（720p, 2 秒, 25 fps） | 63.95 秒 | 36.67 秒 |
| O_DIRECT、QK 融合与 PyTorch 分组矩阵乘（720p, 2 秒, 25 fps） | 22.40 秒 | 34.12 秒 |
| 540p 基线（512 × 896, 2 秒, 25 fps, W4A16） | 22.98 秒 | 17.04 秒 |
| 540p 基线（512 × 896, 5 秒, 25 fps, W4A16, 同加载复用） | 0 秒（批次常驻） | 53.71 秒 |

在 540p 下，四机通过单次 `O_DIRECT` 阶段 B 加载连续完成 2 秒（去噪 272.66 秒）、5 秒（去噪 859.50 秒，较 720p 快 **2.28 倍**）以及 15 秒 @ 12.5 fps 两步探针（75.17 秒/步，整机峰值 107.16 GiB），全程四机 **0 新增换出页**，且三次热空闲采样之间 PyTorch 已分配与已保留字节数 **零增长**（最紧节点剩余可用 21.30 GiB）。完整分项耗时、画质与解码对比、热空闲常驻数据以及长序列探针见[实测结果与限制](docs/BENCHMARKS.md)。

## 硬件与执行流程

```mermaid
flowchart TB
    M["10 GbE · enP7s7 · Gloo / rendezvous"]
    A["Rank 0 · GB10 · NVMe"]
    B["Rank 1 · GB10 · NVMe"]
    C["Rank 2 · GB10 · NVMe"]
    D["Rank 3 · GB10 · NVMe"]
    M -.-> A
    M -.-> B
    M -.-> C
    M -.-> D
    A <-->|200 GbE| B
    B <-->|200 GbE| C
    C <-->|200 GbE| D
    D <-->|200 GbE| A
```

虚线表示控制流量，实线是 200 GbE 物理链路。对角节点将数据平分，经两侧邻居转发。rank 顺序必须与接线顺序一致。每台机器使用一个 CUDA 设备、统一内存和本地 NVMe。历史测试中 Linux 报告每台可见总内存为 121.63 GiB。

1. **编码**使用 Qwen3.5-27B 四路张量并行，释放编码器后由 rank 0 保存条件。
2. **去噪**使用四路专家并行和序列并行。默认分流精度下，每台加载 85.34 GiB 模型张量。
3. **解码**在全部 DiT 进程退出后，由 rank 0 运行 Wan2.2 VAE 和 EAR-VAE。

[架构说明](docs/ARCHITECTURE.md)介绍路由、精度布局、页对齐读取、Triton 内核和阶段交接。

## 快速开始

四台 Linux aarch64 主机需具备 Bash、兼容的 CUDA、PyTorch、Triton、Comfy Kitchen、NCCL/RoCE 和支持 H.264/AAC 的 FFmpeg。历史环境使用 Python 3.12、PyTorch 2.13.0、Transformers 5.17.0 与 NCCL 2.31.2。请使用适配 GB10 的安装包，Python 安装脚本不会调整驱动或网络。

### 1. 配置各节点并单独取得外部材料

```bash
cp configs/cluster.example.env configs/cluster.env
# 在每台主机上编辑 configs/cluster.env 后继续。
source scripts/env.sh
bash scripts/setup_upstream.sh --instructions
```

先编辑每台机器的配置文件。按物理环路填写短主机名和控制网 IP，分别设置 0 至 3 的 `MAGI2_RANK`，并填写本机实际 HCA 名称。预留 TCP 29742–29744，或修改 `MASTER_PORT`。目录均使用仓库以外的绝对路径。

| 变量 | 用途 |
|---|---|
| `MAGI2_UPSTREAM_DIR` | 独立的 SandAI 源码目录，提交为 `7d76568cc97cae2c9788b4173a9a31cbf7e2f91c` |
| `MAGI2_SOURCE_DIR` | 完整共享或挂载源目录，含 `base/`、`text_encoder/`、`vae/`、`ear_vae/` 和可选的 `turbo_vae/` |
| `MAGI2_MODEL_DIR` | 各机本地的 `ep4_ready/rankN/` 和 rank 0 编解码器 |
| `MAGI2_RUN_DIR` | 各阶段回执、计时 JSON、潜变量和输出视频 |

说明命令只打印 Git 和 Hugging Face CLI 获取步骤。核对许可后，在下载所用的终端取消 `HF_HUB_OFFLINE`，推理前重新加载环境。原始材料约需 1.03 TB，量化文件和 BF16 分流权重另需约 279 GB。每台本地建议预留至少 120 GB 用于分片，另计输出空间。每个目标目录只允许一个写入进程。

### 2. 各机安装运行环境

```bash
bash scripts/setup_env.sh
source scripts/env.sh
"$MAGI2_PYTHON" scripts/deps.py
"$MAGI2_PYTHON" tests/test_portable.py
```

镜像已预装兼容 CUDA 包时可设 `SYSTEM_SITE_PACKAGES=1`。使用本地安装包时，可在安装前设置 `PIP_NO_INDEX=1` 和 `PIP_FIND_LINKS`。阶段 B 调用了 ATen 内部接口，更换软件版本后应重做数值对照。

### 3. 在共享源目录准备一次权重

在一台有写权限的主机上执行。量化器只读原始 BF16 分片，结果写入 `quant_46/`。先完成下载。自带摘要覆盖分片 1–40 和音频统计文件。分片 41 和辅助模型需另从可信来源核验。审计会检查全部 41 个分片的文件头和索引。

```bash
(
export CUDA_VISIBLE_DEVICES=""
"$MAGI2_PYTHON" -m magi2_gb10.quant.watcher --self-test
"$MAGI2_PYTHON" -m magi2_gb10.quant.watcher --once
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py audit
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py extract-bf16-split
)
```

### 4. 各机准备本地分片并校验

每台主机执行以下命令。分片工具直接读取挂载文件，无需远程会话。最后一条通信测试命令需四机同时启动。检查 NET/IB 选路和端口计数增量。生成前可在挂载完整源目录的一台主机上运行 `bash scripts/run_node.sh "$MAGI2_RANK" verify`，核对第 02 层数值。

```bash
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py stage --rank "$MAGI2_RANK" --dry-run
"$MAGI2_PYTHON" scripts/stage_ep4_cluster.py stage --rank "$MAGI2_RANK"
bash scripts/run_node.sh "$MAGI2_RANK" cpu
bash scripts/run_node.sh "$MAGI2_RANK" bench
```

### 5. 启动 540p 首帧驱动音视频测试

将自备首帧放到 rank 0 的 `inputs/waterfall-portrait.png`。四台主机在仓库根目录用同一个新任务名执行相同命令。预演只打印计划，不启动 GPU。540p 竖屏实际为 512 × 896，横屏为 896 × 512。

```bash
bash scripts/run_benchmark_540p.sh --run-id waterfall01 --aspect 9:16 --dry-run
bash scripts/run_benchmark_540p.sh --run-id waterfall01 --aspect 9:16
```

720p 横屏示例需要自备横向首帧并使用新的任务名。

```bash
bash scripts/run_benchmark_540p.sh --run-id waterfall02 --aspect 16:9 \
    --config configs/sample_720p_i2av.example.json --image inputs/waterfall-wide.png
```

成片位于 `$MAGI2_RUN_DIR/waterfall01/rank0/output.mp4`。各 rank 目录保存阶段回执。检查退出码、换页增量、NCCL 日志和计时记录。缺少日志时无法确认传输方式。每阶段默认超时 7,200 秒，可用 `--timeout` 调整。

## 精度选择

| 选项 | 范围 | 建议 |
|---|---|---|
| `w4a16` | 将 4/6 NVFP4 权重解包后做 BF16 分组矩阵乘 | 默认配置，同条件测试最快 |
| `flashinfer_hybrid` | 前两步全 A16，随后视频 A4、音频和文本 A16 | 实验配置，每步 42.74 秒 |
| `flashinfer_w4a4` | 全程使用 FP4 专家激活 | 实验配置，每步 41.44 秒 |
| `--split-dtype mxfp8` | 替换路由输入的 BF16 投影 | 每台节省约 1.63 GiB，需复核路由 |
| `--video-decoder turbo` | 可选 TurboVAED | 解码更快，建议以相同潜变量对照细节 |

在配置完成的集群上可用 `"$MAGI2_PYTHON" -m magi2_gb10.runtime.stage_b_dit_ep4 --help` 查看阶段 B 参数。FlashInfer 需安装可选的 `flashinfer` 依赖和兼容 CUDA 二进制包，使用前应完成 ABI 探针和数值对照。基线脚本固定使用 W4A16 和 Wan FP32。

## 测试与后续计划

无需模型依赖即可运行 `PYTHONPATH=src python tests/test_portable.py`。完整环境下，[测试目录](tests)中的独立程序覆盖 CPU 阶段交接、四进程 Gloo TP/SP、源文件头、解包、QK 打包和分组内核。GPU 和真实文件头测试需要相应硬件或模型。测试输出请留在本地。

[后续计划](docs/ROADMAP.md)包括渐进分辨率、跨任务驻留、Blackwell 内核和原生 1080p 精修。预期收益仍需实测。

## 署名

原创代码采用 [Apache-2.0](LICENSE)。SandAI、Qwen3.5、Wan2.2、EAR-VAE、Triton、FlashInfer、LightX2V 和 DeepSeek 的来源及许可范围见 [NOTICE](NOTICE) 和[第三方说明](THIRD_PARTY_LICENSES.md)。本项目为独立集成。
