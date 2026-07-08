# 队友上手指南

## 1. Clone 仓库
```bash
git clone https://github.com/third-to-lastperson/LLM-Rec.git
cd LLM-Rec
```

## 2. 装环境
```bash
bash exp/setup/setup.sh
```

## 3. 拿数据（私下找队长要）

需要的数据（**不在 git 仓库里**）：
- `dataset/懂推荐1-4.jsonl` (4 × 100MB)
- `dataset/懂用户.jsonl` (73MB)
- `dataset/dataset.tar.gz` (70MB, 备选)
- `diy_dataset/general/data_world.jsonl` (25MB)
- `diy_dataset/material/data_item.jsonl` (33MB)

放回原位置（按 git 里的目录结构）：
```
LLM-Rec/
├── dataset/懂推荐1.jsonl, 2.jsonl, 3.jsonl, 4.jsonl, 懂用户.jsonl
└── diy_dataset/
    ├── general/data_world.jsonl
    └── material/data_item.jsonl
```

## 4. 造训练数据（如果只想要 train/eval 切分）
```bash
source /data/wangshaofei/miniconda3/etc/profile.d/conda.sh
conda activate llmrec

# 造懂物料 4 域 10K
python exp/scripts/build_item_sft.py

# 造懂世界 5K
python exp/scripts/build_world_sft.py

# （可选）造懂用户/懂推荐 — 需要 UserProfile 50 万数据
# python exp/scripts/build_userprofile_sft.py
```

## 5. 跑训练
```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
llamafactory-cli train exp/runs/OneReason-0.8B_lora_world_20260707_1112/sft.yaml
```

## 5 个训练实验参考
- `exp/runs/OneReason-0.8B_lora_20260706_1236/` — 32K seed baseline
- `exp/runs/OneReason-0.8B_lora_world_20260707_1112/` — +5K 懂世界
- `exp/runs/OneReason-0.8B_lora_item_20260708_0438/` — +10K 懂物料 1 域
- `exp/runs/OneReason-0.8B_lora_item4d_20260708_0611/` — +9K 懂物料 4 域（最新）

## 成绩历史（从高到低）
1. v1 (32K seed): **0.8526** ← 最高
2. v4 (+9K 懂物料 4 域): 0.8399
3. v2 (+5K 懂世界): 0.8105
4. v3 (+10K 懂物料 1 域): 0.7793

## 关键文档
- `MEMORY.md` — 项目级 memory（必读）
- `COMPETITION_INFO.md` — 比赛规则 + 数据架构
- `BASELINE_PIPELINE.md` — 训练流程解析
- `info.txt` — 万擎平台官方文档
