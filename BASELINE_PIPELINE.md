# Baseline 训练流程 & 数据 Schema 解析

> 整理时间：2026-07-06
> 来源：demo/ 目录 (OpenOneRec 官方 baseline) + HuggingFace README

---

## 一、训练端到端流程

```
原始 parquet (HuggingFace, 17.2GB)
  ↓
[convertv2.py] parquet → Alpaca JSONL
  ├─ 删除 6 个结束 token (sid_end / goods_sid_end / living_end / ad_end / prod_end / video_end)
  ├─ 标准化 token 命名 (去掉 |, 统一前缀)
  ├─ 过滤: itemic 字母种类 ≤ 3 (a/b/c)
  ├─ 注入 think 模式 (assistant 包裹 <think>, user 加 /think 或 /no_think)
  └─ 输出: {instruction, input, output, history} (Alpaca)
  ↓
[data_final.jsonl] (喂给 LLaMA-Factory)
  ↓
[02_register_dataset.py] 注册到 LLaMA-Factory dataset_info.json
  ↓
[03_train.sh] llamafactory-cli train demo/config/demo.yaml
  ├─ 全量 SFT, bf16, packing+neat_packing
  ├─ FlashAttention-2 + Liger Kernel
  ├─ qwen3_nothink template, cutoff_len=32768
  └─ 输出到 demo/output/onereason_0.8b_sft/
```

---

## 二、训练环境（00_install.sh）

| 组件 | 版本 |
|------|------|
| Python | 3.11 |
| LLaMA-Factory | 0.9.6.dev0 |
| torch | 2.7.1+cu126 |
| flash-attn | 2.7.4.post1+cu12torch2.7cxx11abiTRUE |
| liger-kernel | 0.8.0 |
| sympy | 1.13.3（需强制重装） |
| transformers | 默认版本，但需 patch flash_attention.py 的 s_aux None guard |

⚠️ **关键 patch**（demo 安装时强制）：

```python
# transformers/integrations/flash_attention.py
# 原: s_aux=s_aux.to(query.dtype),
# 改: s_aux=s_aux.to(query.dtype) if s_aux is not None else None,
```

---

## 三、训练超参（demo.yaml）

```yaml
### model
model_name_or_path: OpenOneRec/OneReason-0.8B-pretrain-competition
trust_remote_code: true
flash_attn: fa2

### method
stage: sft
do_train: true
finetuning_type: full
enable_liger_kernel: true

### dataset
dataset: data_final
dataset_dir: demo/LLaMA-Factory/data
template: qwen3_nothink
cutoff_len: 32768
packing: true
neat_packing: true
overwrite_cache: true
preprocessing_num_workers: 16
dataloader_num_workers: 8

### output
output_dir:  demo/output/onereason_0.8b_sft
logging_steps: 5
save_strategy: steps
save_steps: 500
save_total_limit: 2
plot_loss: true
overwrite_output_dir: true
save_only_model: false
report_to: tensorboard
logging_dir: demo/output/onereason_0.8b_sft/tb

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 4
learning_rate: 2.0e-5
num_train_epochs: 1
lr_scheduler_type: cosine
warmup_ratio: 0.03
weight_decay: 0.0
bf16: true
pure_bf16: true
seed: 20260701
```

**有效 batch size = 1 × 4 = 4**（单卡配置）

---

## 四、数据 Schema（来自 HuggingFace README）

### 4.1 四大域（domain）

| 域 | token 前缀 | 字段前缀 | 说明 |
|----|------------|----------|------|
| **电商** (goods) | `<|prod_begin|>` | `ec_*` | 商品域 |
| **短视频** (video/video) | `<|video_begin|>` | `video_*` | 主站视频 |
| **广告/外循环** (video/ad) | `<|ad_begin|>` | `outer_loop_*` | 广告投放 |
| **直播** (live) | `<|living_begin|>` | `live_hist_*` | 直播间 |

### 4.2 OneReason_UserProfile（~50 万行）

每行 = 1 个匿名用户，无 uid。**每域独立维护序列**，4 域各自的 item id 经过哈希。

| 域 | 主序列 | 关键字段 |
|----|--------|----------|
| 电商 | `ec_item_id_list` | cvr_label / time_ms / colossus_rs / click_extend / order_extend / trunc_lag |
| 短视频-当前 | `video_sampled_pid_list` | neg_feedback/like/comment/forward/collect/watch_time/play_done/duration/ts |
| 短视频-历史曝光 | `video_history_sampled_pid_list` | 同上一组（video_history_*），加 seq_len |
| 直播 | `live_hist_author_id_list` | live_id / show_cnt / play_cnt / duration / like / comment / follow / 5 类 0/1 flag |
| 广告 | `outer_loop_history_action_pid_list_pos` (深转) | click pid (点击) / deep_target (目标) / ts / industry / type |

### 4.3 OneReason_Pid2Sid
- `pid`: int64（哈希）
- `domain`: string
- `sid_three`: list[float] → `[s_a, s_b, s_c]`（三段式语义 ID）

### 4.4 OneReason_Pid2Caption
- `pid`: int64
- `domain`: string
- `caption`: string（文本描述或标签列表的字符串化）

### 4.5 OneReason_Pid2Tag
- `pid`: int64
- `domain`: string（目前有 `video/video`、`video/ad`、`live`）
- `tag_lv3`: string（三级类目标签）

**关联方式**：`UserProfile` 与 3 个元数据表通过 `(domain, pid)` 联合查询。

---

## 五、特殊 Token 与 Think 模式

### 5.1 特殊 token 列表（从 convertv2.py 提取）

**删除的 token**（数据清洗时去掉）：
```
<|sid_end|>, <|goods_sid_end|>, <|living_end|>,
<|ad_end|>, <|prod_end|>, <|video_end|>
```

**标准化的 token**（去 `|` 或换名）：
```
<|live_begin|>     → <|living_begin|>
<prod_s_           → <s_
<|pid_video_begin|> → <pid_video_begin>   （去掉 |）
<|pid_video_end|>, <|pid_ad_begin|>, <|pid_ad_end|>,
<|pid_prod_begin|>, <|pid_prod_end|>,
<|pid_living_begin|>, <|pid_living_end|>
```

### 5.2 Think 模式注入

`convertv2.py` 的 `add_think_pattern`（默认开启）：

| 情况 | 操作 |
|------|------|
| assistant 中**无** `<think>...</think>` 标签 | user 末尾加 `/no_think`，assistant 加 `<think>\n\n</think>\n` + 原内容 |
| assistant 中**有** `<think>...</think>` 且非空 | user 末尾加 `/think` |
| assistant 中 `<think>...</think>` 为空 | user 末尾加 `/no_think` |

模板 `qwen3_nothink` 配合 `/think` / `/no_think` 后缀控制思考开关。

---

## 六、Itemic Token 约束

**约束**：`max_token_types=3`（默认），即 `<s_a_X>`、`<s_b_X>`、`<s_c_X>` 三种字母必须同时存在且不超过 3 种。

正则：`r"<s_([a-z])_\d+>"`

超限样本会被丢弃，理由记录到 `convert_filter.log`。

---

## 七、Alpaca 数据格式

转换后的 jsonl 每行：
```json
{
  "instruction": "...",  // 来自 system
  "input": "...",         // 来自第一条 user
  "output": "...",        // 来自最后一条 assistant
  "history": [            // 多轮对话对（可选）
    ["user1", "assistant1"],
    ...
  ]
}
```

如果只有 1 个 user + 1 个 assistant（无 history），会保证**至少一条有 history 的记录在最前**（避免 LLaMA-Factory 的 datasets null-type 推断问题）。

---

## 八、待办（提分关键点）

| 想法 | 适用维度 | 难度 | 备注 |
|------|----------|------|------|
| **prompt 注入 caption** | 懂物料 / 懂推荐 | 中 | 把 `Pid2Caption` 拼到 prompt，让模型"理解"物料 |
| **prompt 注入 tag** | 懂推荐 | 中 | 加 `tag_lv3` 让模型感知域/类目 |
| **多域数据混合** | 全部 | 低 | 跨域 SFT 已支持，调配比 |
| **PID ↔ SID 反查做负采样** | 懂推荐 | 中 | 用 s_a 反查同 coarse 类目做 hard negative |
| **UserProfile 构造更长序列 SFT** | 懂用户 | 高 | 原始行为序列比种子数据长 10x+ |
| **CoT 增强** | 懂世界 | 中 | 加 reasoning trace，增大 LLM reasoning 权重 |
| **LoRA 微调** | 全部 | 低 | 速度/资源优先（资源紧张时用） |
| **数据清洗策略** | 全部 | 低 | 复现要求误差范围内即可，可激进 |

⚠️ **约束提醒**（来自比赛要求）：
- ✅ 可改：训练超参、数据配比、prompt 模板、LoRA 适配
- ❌ 不可改：OneReason-0.8B 模型结构、config、评估参数
- ❌ 不鼓励：模型融合提分（复赛要单模型）
- ⚠️ 复赛续训要误差范围内
