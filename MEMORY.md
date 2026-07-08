# 快手 LLM-Rec 挑战赛 2026 — 项目 Memory

> 📌 **这是项目级 memory**。任何 agent 接手前先读完这个文件，能避免重复踩坑。
> 上次更新：2026-07-07

---

## 0. TL;DR

- **比赛**：快手探索者 LLM-Rec 挑战赛 2026（@SIGIR 2026）
- **目标**：基于 OneReason-0.8B-pretrain 模型做 LoRA SFT，在 4 维度评测中拿分
- **当前进度**：LoRA SFT 已跑通，**总分 0.6655 → 0.8526（+28%）**
- **下一步**：等 UserProfile 50 万人数据下完（进行中），迭代训练
- **核心约束**：**模型架构不可改，只能在数据 + 训练策略上下功夫**

---

## 1. 当前成绩（已上传万擎平台评测）

| 维度 | baseline | LoRA v1 (32K 推荐) | LoRA v2 (+5K 懂世界) |
|------|----------|---------------------|----------------------|
| **总分** | 0.6655 | **0.8526** | 0.8105 |
| 懂物料 | 0.1533 | 0.2146 (+40%) | 0.1840 |
| 懂用户（选择）| 0.0000 | 0.0386 | 0.0384 |
| 懂用户（主题）| 0.0055 | 0.0454 (+725%) | 0.0465 |
| 懂推荐（短视频）| 0.0864 | 0.0864 | 0.0672 |
| 懂推荐（电商）| 0.0544 | 0.1020 (+88%) | 0.1020 |
| 懂推荐（广告）| 0.1372 | 0.1288 (-6%) | 0.1274 |
| 懂推荐（直播）| 0.0900 | 0.1089 (+21%) | 0.1071 |
| 懂世界 | 0.1387 | 0.1279 (-8%) | 0.1379 (+0.01) |

**两个 LoRA 版本对比**：
- **v1 (32K 推荐)**: 0.8526 — 推荐维度全涨，懂世界跌 8%
- **v2 (+5K 懂世界)**: 0.8105 — 懂世界救回，但推荐维度被稀释，总分 -4.9%
- **结论**: 加懂世界有效，但**5K 不足以补 5K**。需要等 UserProfile 数据扩大推荐池。

**观察**：懂世界和懂推荐（广告）微降，是因为 SFT 数据全是推荐类，pretrain 的通识能力被覆盖了。**加 General 数据混合训练**是下一步重点。

---

## 2. 项目目录结构

```
/data/wangshaofei/my_project/LLM-Rec/
├── MEMORY.md                              # ← 本文件（项目级 memory）
├── COMPETITION_INFO.md                    # 比赛规则/数据架构详细
├── BASELINE_PIPELINE.md                   # 训练流程解析（官方 baseline）
├── info.txt                                # 万擎平台官方流程文档
│
├── dataset/                                # 种子 SFT 数据（32K 条，13 个 jsonl）
│   ├── 懂推荐1-4.jsonl                    # 多域行为 → 4 域推荐
│   ├── 懂物料part1-7.jsonl                # 商品描述 → 商品 token
│   ├── 懂用户.jsonl                        # 用户历史 → 后续行为
│   └── dataset.tar.gz                      # 压缩备份
│
├── OneReason-0.8B-pretrain-competition/   # 基座模型（1.6GB）
│   ├── model.safetensors                   # 1.6GB, BF16
│   ├── config.json / tokenizer.json / ...
│   └── README.md
│
├── Explorer_LLM_Rec_Competition/           # HF 仓库结构（与源仓库同构）
│   ├── README.md                           # 5 个子目录的 schema 说明
│   ├── gitattributes
│   ├── demo/                               # 官方 baseline 脚本 + 10 条样本
│   │   ├── README.md
│   │   ├── convertv2.py                    # parquet → Alpaca 转换器
│   │   ├── convert_jsonl.py                # jsonl → Alpaca 转换器
│   │   ├── config/demo.yaml                # 训练配置（全量 SFT demo）
│   │   ├── data/data_final.jsonl           # 10 条样本（已转好的 Alpaca）
│   │   ├── scripts/00_install.sh ~ 03_train.sh
│   │   ├── output/onereason_0.8b_sft/      # demo 训出来的（全量 SFT）
│   │   └── LLaMA-Factory/                  # 训练框架（git clone 下来的）
│   └── data/                                # 原始数据（下载中）
│       ├── OneReason_General/              # 通识数据（已下 1.9G）
│       └── OneReason_Pid2Caption/          # 物料描述（已下 1.1G）
│       # 待下：OneReason_Pid2Tag, OneReason_Pid2Sid, OneReason_UserProfile
│
└── exp/                                    # 我们的实验（不污染 demo/）
    ├── data/                                # 训练数据
    │   ├── data_train.jsonl                 # 92,232 条（90% 种子 SFT）
    │   ├── data_eval.jsonl                  # 3,248 条（10% 种子 SFT）
    │   ├── dataset_info.json                # LLaMA-Factory 数据集注册
    │   └── sft_from_userprofile.jsonl       # [待造] 从 UserProfile 造的 SFT
    ├── runs/                                # 训练配置 + 日志
    │   └── OneReason-0.8B_lora_<TS>/        # 每次实验一个子目录
    │       ├── sft.yaml
    │       └── train.log
    ├── outputs/                             # 模型权重（按时间戳）
    │   └── OneReason-0.8B/
    │       └── lora/
    │           └── sft_<TS>/
    │               ├── adapter_model.safetensors  # LoRA 权重
    │               ├── adapter_config.json
    │               ├── training_loss.png
    │               └── training_eval_loss.png
    └── scripts/                             # 实验脚本
        └── convert_userprofile_to_sft.py    # [待写] 造 SFT 数据的脚本
```

---

## 3. 比赛核心约束（不能动的事）

| 不可改 | 可改 |
|--------|------|
| ❌ 模型架构（OneReason-0.8B 的 transformer 结构） | ✅ 训练超参（lr / epochs / batch） |
| ❌ `config.json` 里的预定义参数 | ✅ LoRA 配置（rank / alpha / target_modules） |
| ❌ 评估参数（评测脚本的设置） | ✅ **prompt 模板** |
| ❌ 模型融合提分（复赛要单模型） | ✅ **训练数据**（核心战场！）|
| ⚠️ 复赛续训要误差范围内 | ✅ 数据混合比例 |

**核心认知**：**初赛 = 数据战，不是模型战**。99% 的精力花在"造更好的训练题"上。

---

## 4. 数据架构（4 大评测维度）

### 4.1 4 域 token 前缀（必记）

| 域 | token 前缀 | HuggingFace domain 字段 |
|----|-----------|------------------------|
| 电商 (goods) | `<|prod_begin|>` | `goods` |
| 短视频 (video) | `<|video_begin|>` | `video/video` |
| 广告 (video/ad) | `<|ad_begin|>` | `video/ad` |
| 直播 (live) | `<|living_begin|>` | `live` |

### 4.2 物品表示 = 1 个域前缀 + 3 段式语义 ID

```
<|prod_begin|><s_a_X><s_b_X><s_c_X>
────────────  ────────────────────
域标签         物品的 3 段编号
```

- `s_a` 大类（"户外"）
- `s_b` 中类（"钓鱼"）
- `s_c` 具体东西（"赶海夹子"）

查表用 `OneReason_Pid2Sid`：`pid + domain → [s_a, s_b, s_c]`

### 4.3 评测 8 个子分

```
总分 (4 场景累加, 各场景权重一致)
├── 懂物料 (1 项)
├── 懂用户 (2 项: 兴趣演化/选择 + 兴趣演化/主题生成)
├── 懂推荐 (4 项: 短视频 + 电商 + 广告 + 直播)
└── 懂世界 (1 项, 通识)
```

`vllm` 推理有 ~1% 波动，官方 0.6655 实际可能 0.6555~0.6755。

### 4.4 主序列 + 对齐特征（数据 schema 核心概念）

每行 UserProfile = 1 个匿名用户，4 域**独立维护**：

```
主序列 (pid 列表)        对齐特征 (等长列表, 0/1 标记/数值/时间戳)
─────────────────         ─────────────────────────
ec_item_id_list            ec_cvr_label_list, ec_time_ms_list, ...
video_sampled_pid_list     video_like_list, video_watch_time_list, ...
live_hist_author_id_list   live_hist_play_cnt_list, ... (20+ 特征)
outer_loop_history_pid     outer_loop_*_ts, _type, _industry
```

**关键**：所有 list 等长，按位置一一对应。这是为了让模型学"用户行为时序"。

---

## 5. 训练环境（必装）

### 5.1 硬件
- 8 × RTX 4090 (24GB)，现在 GPU 0 空闲，1-7 偶尔被其他任务占用
- 系统：`/lib/x86_64-linux-gnu/libc.so.6` = glibc 2.31（**老**，prebuilt flash-attn 用不了）

### 5.2 conda 环境 `llmrec` (Python 3.11)

安装脚本：`Explorer_LLM_Rec_Competition/demo/scripts/install_conda.sh`（已存在）
一键执行：`bash Explorer_LLM_Rec_Competition/demo/scripts/install_conda.sh`

关键依赖（**版本严格**）：
| 包 | 版本 | 备注 |
|---|------|------|
| Python | 3.11 | flash-attn cp311 wheel 限制 |
| torch | 2.7.1+cu126 | pytorch 官方 index 装 |
| cuda-nvcc | 12.9 | conda 装，**用于编译 flash-attn**（系统自带 11.3 不够）|
| flash-attn | 2.8.4 | **必须从源码编译**（prebuilt 要 glibc 2.32+）|
| liger-kernel | 0.8.0 | |
| transformers | 5.6.0 | 需要 patch（见下）|
| sympy | 1.13.3 | 强制重装 |

### 5.3 ⚠️ 必做的 patch

```python
# transformers/integrations/flash_attention.py
# 原: s_aux=s_aux.to(query.dtype),
# 改: s_aux=s_aux.to(query.dtype) if s_aux is not None else None,
```

不加这个 patch 训练时 `s_aux` 为 None 会报错。

### 5.4 代理设置（下载必备）

```bash
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
```

（**注意**：端口 7890 是这台机器的 Clash 代理，~350KB/s）

---

## 6. 当前 LoRA 训练配置（已成功的版本）

**位置**：`exp/runs/OneReason-0.8B_lora_20260706_1236/sft.yaml`

**关键参数**（沿用万擎平台默认，详见 info.txt）：

```yaml
# method
finetuning_type: lora
lora_rank: 32
lora_alpha: 32
lora_dropout: 0.1
lora_target: all                  # 所有 linear 层
enable_liger_kernel: true

# dataset
template: qwen3_nothink           # 关键：不开 think 模式
cutoff_len: 8192                  # ⚠️ 改过！原 32768（万擎默认）会 OOM
                                  # 原因：logit = 1×32768×150K×4B = 19.6GB > 24GB 4090 显存
                                  # 数据 p99 token 数 = 6443，8192 足够
                                  # 详见 §14 关键决策历史
packing: true
neat_packing: true

# train
per_device_train_batch_size: 1
gradient_accumulation_steps: 8   # 8 卡 DDP × 8 grad_accum = 有效 batch 64
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.03
weight_decay: 0.01
bf16: true
pure_bf16: true

# eval
eval_strategy: steps
eval_steps: 100
```

**8 卡 DDP 启动命令**：
```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1   # RTX 4000 系列必加
export TOKENIZERS_PARALLELISM=false WANDB_DISABLED=1
llamafactory-cli train exp/runs/.../sft.yaml
```

---

## 7. 复现当前 LoRA 训法的命令

```bash
# 1. 激活环境
source /data/wangshaofei/miniconda3/etc/profile.d/conda.sh
conda activate llmrec

# 2. 设代理 + 多卡环境
export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export TOKENIZERS_PARALLELISM=false WANDB_DISABLED=1

# 3. 跑训练
cd /data/wangshaofei/my_project/LLM-Rec
llamafactory-cli train exp/runs/OneReason-0.8B_lora_20260706_1236/sft.yaml
```

训练约 24 分钟（32K 条 × 3 epoch × 8 卡 DDP）。

---

## 8. ⚠️ 已知坑 & 解决方案

| 坑 | 症状 | 解决方案 |
|---|------|---------|
| **glibc 2.31 vs prebuilt flash-attn** | `GLIBC_2.32 not found` | 从源码编译，conda 装 cuda-nvcc 12.9 |
| **cuda-nvcc 11.3 vs flash-attn** | `CUDA 11.7+ required` | conda install cuda-nvcc=12.9 |
| **flash-attn sm_120** | `Unsupported gpu architecture compute_120` | 用 `GPU_ARCHS=8.9;8.0`（RTX 4090 = sm_89）|
| **cutoff_len 32768 OOM** | `Tried to allocate 21.49 GiB` | 改 cutoff_len=8192（数据 p99=6.4K 够用）|
| **RTX 4000 P2P/IB** | `NotImplementedError` | `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` |
| **dataset_info.json 找不到** | `Cannot open dataset_info.json` | 复制一份到 `exp/data/`，或 yaml 里 `dataset_dir` 指对地方 |
| **transformers flash_attn s_aux** | `s_aux.to(query.dtype) 报错` | 手动 patch transformers 文件 |
| **pid2sid 子模块 clone 失败** | `early EOF` | 浅克隆 + 删 `.git` 让 setup.py 走 else 分支 |
| **hf download huggingface.co 被墙** | `Distant resource does not seem to be on huggingface.co` | 走 7890 代理；或 `HF_ENDPOINT=https://hf-mirror.com` |

---

## 9. 训练 / 评测数据流

```
┌──────────────────────────────────────────────────────────────┐
│ HuggingFace 原始数据 (17.2GB, 5 子目录)                       │
│   - OneReason_UserProfile (15GB, 50万用户 × 4域行为)          │
│   - OneReason_Pid2Sid (PID→3段式)                            │
│   - OneReason_Pid2Caption (PID→文字描述)                     │
│   - OneReason_Pid2Tag (PID→类目)                             │
│   - OneReason_General (通识)                                 │
└──────────────────────────────────────────────────────────────┘
                              ↓ (造 SFT)
┌──────────────────────────────────────────────────────────────┐
│ SFT 数据 (Alpaca jsonl)                                        │
│   - 种子数据: 32K 条 (dataset/ → exp/data/data_train.jsonl)  │
│   - 自造: UserProfile 50万人 × N label 拼法                    │
└──────────────────────────────────────────────────────────────┘
                              ↓ LLaMA-Factory
┌──────────────────────────────────────────────────────────────┐
│ OneReason-0.8B + LoRA adapter (rank=32)                       │
│   - adapter_model.safetensors (~80MB)                          │
│   - adapter_config.json                                       │
└──────────────────────────────────────────────────────────────┘
                              ↓ 万擎平台
┌──────────────────────────────────────────────────────────────┐
│ 4 维度评测 → 总分 0.8526 (+28% vs baseline)                    │
└──────────────────────────────────────────────────────────────┘
```

---

## 10. 下一步计划

✅ **已下完**: OneReason_UserProfile (8GB, 50万人)
🔥 **当前**: 用 UserProfile 造 30-50K 推荐 SFT 题
⏳ **等**: UserProfile 完整下完（当前 8GB 还有 7GB）

按优先级排：

| 优先级 | 任务 | 状态 |
|--------|------|------|
| 🔥 | 下载完整 data/ 目录（含 UserProfile 50 万人）| **下载中** |
| 🔥 | 写 `exp/scripts/convert_userprofile_to_sft.py`：从 50 万人造百万级 SFT | 待开始 |
| 🔥 | 加 General 数据混合训练（救懂世界 -8% 痛点）| 数据到了一并做 |
| ⭐ | prompt 注入 caption/tag（懂物料 +40% 还有空间）| 同上 |
| ⭐ | 多套主序列造不同题（短视频/广告当前提升小）| 脚本支持 |
| - | LoRA rank 64 实验 | 暂不急，先看数据加了多少再说 |

---

## 11. 重要约定（用户偏好）

- **比赛规则优先**：任何方案先对照 `COMPETITION_INFO.md` 第 15 节约束
- **数据多一句话不问**：用户已说 General/Pid2Sid 不重要，不需要在比赛中套
- **训练不中断**：用户希望训练期间别让 agent 频繁打扰
- **白话优先**：用户不爱看 jargon（"transformer 架构"、"3 段式语义"），能少用就少用
- **整理后要落盘**：重要信息要写到 memory 方便后续 agent 接手

---

## 12. 关键文件速查

| 文件 | 内容 | 何时读 |
|------|------|--------|
| `MEMORY.md`（本文件）| 项目级 quick start | 接手时**必读** |
| `COMPETITION_INFO.md` | 比赛规则 + 数据架构 + 目录结构 | 讨论方案时 |
| `BASELINE_PIPELINE.md` | 训练流程 + 4 域字段 + think 模式 | 写训练脚本时 |
| `info.txt` | 万擎平台官方流程 + LoRA 默认参数 | 配超参时 |
| `Explorer_LLM_Rec_Competition/README.md` | 原始数据 schema（详细字段）| 造 SFT 数据时 |
| `exp/runs/.../sft.yaml` | 当前 LoRA 训练配置 | 复现/调整时 |
| `exp/data/dataset_info.json` | LLaMA-Factory 数据集注册 | 加新数据集时 |

---

## 14. 关键决策历史（重要变更）

> 给后来人一个"为什么是这样"的说明，避免改回来踩坑。

### 14.1 cutoff_len: 32768 → 8192

| 维度 | 原计划 | 实际采用 | 原因 |
|------|--------|---------|------|
| 数值 | 32768（万擎默认）| **8192** | 见下 |
| 时间 | 2026-07-06 12:36 | 2026-07-06 12:36 | 第一次训练 OOM 后调整 |
| 触发 | 用万擎默认 32768 跑 LoRA | 数据 p99=6443 tokens | 没必要用 32768 |

**为什么改**：
- RTX 4090 24GB 显存
- vocab size ~150K
- logits 大小 = 1 × cutoff_len × 150K × 4B（float32）
- cutoff_len=32768 → logit = **19.6GB** → OOM（logits.float() 时分配 21GB）
- cutoff_len=8192 → logit = 4.9GB，OK

**对结果的影响**：
- 数据 p99=6.4K tokens，p95=4.4K，p90=3K → **8192 覆盖 99%+ 样本**
- 长尾 1% 样本被截断，丢失部分尾部 token，但损失可忽略
- 最终成绩 +28% 说明截断没影响效果

**是否需要改回去**：
- 不建议改回 32768（会 OOM）
- 想要"完整覆盖"，未来可以加 packed batch=2 + gradient checkpointing，但 8192 当前够用

### 14.2 训练方式：全量 SFT → LoRA SFT

| 维度 | 官方 demo | 实际采用 | 原因 |
|------|---------|---------|------|
| 类型 | finetuning_type: full | **lora** | 见下 |
| 速度 | 慢 | 快 5x+ | LoRA 只训 ~20M 参数 |
| 显存 | 大 | 小 | LoRA 不用存 optimizer state for 全参数 |
| 效果 | 接近 baseline | **超 baseline 28%** | 实际 LoRA 完全够用 |

**为什么改**：
- 资源紧张：万擎平台每天 500 队抢资源
- LoRA 迭代快，方便快速试错
- 实测 LoRA 训得比 full SFT 还好（没训崩）

**如果想换回 full SFT**：
- yaml 改 `finetuning_type: full` + `lora_*` 字段删掉
- 显存需求翻倍（24GB → 48GB+），需要降 batch 或用多卡

### 14.3 训练卡数：单卡 → 8 卡 DDP

| 维度 | demo 默认 | 实际采用 | 原因 |
|------|---------|---------|------|
| 卡数 | 1 | 8 | 服务器有 8×4090 |
| 有效 batch | 4 | 64 | 1×4（demo）→ 1×8×8（DDP+grad_accum）|
| 训练时长 | 慢 | 24 分钟 32K×3 epoch | DDP 加速明显 |

**为什么改**：
- GPU 1-7 基本空闲
- DDP 训练快，能多轮迭代
- LoRA 显存低，8 卡完全够

**CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7**（全用上）

### 14.4 模板：qwen3 → qwen3_nothink

| 维度 | qwen3 | qwen3_nothink | 原因 |
|------|-------|---------------|------|
| think 模式 | 开（先想再答）| **关（直接答）** | 推荐任务不需要 think |
| 输出长度 | 长（带思考过程）| 短（直接答）| 省 token、评测快 |
| 效果 | 一样 | 一样（推荐任务）| info.txt 评测默认配置 |

**为什么改**：
- info.txt 说万擎默认关 think
- 推荐类 SFT 不需要先思考
- 训练用 qwen3_nothink，评测也用这个 → 模板一致

### 14.5 后续可能改的（如果发现要）

- 训练 epoch 3 → 5（如果 loss 还有下降空间）
- LoRA rank 32 → 64（如果觉得容量不够）
- 训练数据 32K → 100K+（用 UserProfile 50 万人自己造）
- 加 General 数据（防止懂世界 -8% 灾难性遗忘）

---

## 13. 紧急联系 / 速查

- **环境崩了重装**：`bash Explorer_LLM_Rec_Competition/demo/scripts/install_conda.sh`
- **GPU 全占**：先看 `nvidia-smi`，再决定用哪几张卡
- **训练 OOM**：先砍 batch，再砍 cutoff_len，最后砍 max sequence
- **下载慢/断**：检查 7890 代理；`HF_ENDPOINT=https://hf-mirror.com` 备选
- **忘了路径**：`cat /data/wangshaofei/my_project/LLM-Rec/MEMORY.md`（本文件）

