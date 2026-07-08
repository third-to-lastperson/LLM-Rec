# 快手探索者 LLM-Rec 挑战赛 2026 · 完整信息汇总

> 抓取时间：2026-07-06
> 比赛官网：https://ks-llmrec.streamlake.com/
> 流程文档：https://www.streamlake.com/document/WANQING/mq57afym1d7p20atnau

---

## 一、比赛定位

- **名称**：快手探索者 LLM-Rec 挑战赛 2026（@SIGIR 2026）
- **主题**：聚焦推荐模型与大模型结合的前沿探索
- **规模背景**：快手每天为数亿用户完成超过千亿次推荐决策
- **目标**：寻找"推荐系统下一个跃迁"——LLM 与推荐链路的真正融合，真实数据/真实评测/真实业务场景中经得起检验的方案

---

## 二、官方技术平台：万擎

万擎 = 企业级模型服务与 AI 算力云平台，集成高性能模型推理、低成本模型定制与托管服务。

**四大核心能力：**
1. **数据集**：支持 JSONL/CSV/XLSX 上传、自动校验、多版本管理、内置竞赛专项数据集
2. **模型训练**：两种方式——模型定制-精调（推荐，全托管）或 模型研发-开发机（自定义脚本）
3. **模型仓库**：精调自动归档或手动上传
4. **竞赛评测**：一键提交 OneRec Benchmark 评测，四维度打分

---

## 三、登录与认证

- 唯一站点：https://www.streamlake.com/product/wanqing
- 队长账号登录 → 「账号中心」→「实名认证」
- 个人扫脸认证（即时）或身份证认证（1-3 工作日）
- **推荐团队共用队长账号**，资源统一发放

---

## 四、参赛三种路径

| 路径 | 流程 | 适用场景 |
|------|------|----------|
| **路径一** | 平台精调能力：上传数据 → 精调 → 评测 | 推荐，全托管，零运维 |
| **路径二** | 开发机/本地训练后上传至仓库 | 自定义训练脚本 |
| **路径三** | 本地训练后上传模型 | 线下训练，直接 upload |

---

## 五、精调任务关键步骤

### 5.1 数据集创建
- 路径：左侧「数据管理」→「数据集」→「+ 新建数据集」
- 数据用途：选择「文本生成」
- 训练方式：选择「有监督微调 SFT」

### 5.2 精调任务创建
- 路径：左侧「模型定制」→「模型精调」→「+ 新建精调任务」
- 基础模型：**OneReason-0.8B-pretrain-competition**
- 训练方法：
  - **LoRA**（快、低耗）
  - 全量更新（精度高）
- 数据配置：支持多数据集混合训练

### 5.3 任务状态与监控
- **Loss 曲线**：train_loss / eval_loss，判断收敛与过拟合
- **Learning Rate 曲线**：warmup 后逐步衰减
- 多任务对比：最多叠加 5 个任务曲线

---

## 六、竞赛评测规则（关键）

| 项目 | 规则 |
|------|------|
| **每日限制** | 正式评测每天 **3 次** |
| **刷新时间** | 每日 **15:00（北京时间）** |
| **上榜要求** | 评估任务需在当日 **12:00 前结束** |
| **失败重试** | 评测失败不消耗次数 |
| **得分展示** | 四维度分别展示 + 总分 |

---

## 七、关键 URL

- 比赛官网：https://ks-llmrec.streamlake.com/
- 万擎平台：https://www.streamlake.com/product/wanqing
- HuggingFace 模型：https://huggingface.co/OpenOneRec/OneReason-0.8B-pretrain-competition
- 数据集说明：https://huggingface.co/datasets/OpenOneRec/Explorer_LLM_Rec_Competition
- 开发机文档：https://www.streamlake.com/document/WANQING/mh1g8b8aunh8esspfm
- 竞赛 FAQ：https://docs.qingque.cn/d/home/eZQAVR10RNyGdtIrSA08YFfr5?identityId=2J04lZy9e9D

---

## 八、技术要求

- 开发机预置 **PyTorch、ms-swift 框架镜像**
- 提供云端 VS Code + Terminal
- 支持共享存储挂载
- 线下训练建议 **Transformers v5.3.0**
- LoRA 需上传 `adapter_model.safetensors` + `adapter_config.json`
- 全量模型需上传 `model.safetensors`（分片则需 `model.safetensors.index.json`）

---

## 九、Baseline 性能参考

- **总分**：0.6655
- **懂物料**：0.1533
- **懂用户**：0.0000, 0.0055
- **懂推荐**：0.0864, 0.0544, 0.1372, 0.0900
- **懂世界**：0.1387
- pre-train 模型分数约 0.67，波动范围约 1 个百分位（vllm 推理导致）

---

## 十、算力资源

- **初赛训练**：限量发放资源代金券，第一周覆盖 500 支队伍，后续每周 Token 量级公告
- **初赛推理**：平台统一提供
- **复赛训推**：全流程资源由平台统一提供
- **排队时间**：3-6h，最长 12h（100+ 队伍并发时）
- **代金券扣减**：任务成功后触发，建议有效期前 24h 提交；费用记录延迟约 2h

---

## 十二、得分维度（4 大维度 8 个子分）

```
总分 = 4 场景累加（每个场景权重一致）
├── 懂物料
├── 懂用户
│   ├── 兴趣演化/选择
│   └── 兴趣演化/主题生成
├── 懂推荐
│   ├── 短视频
│   ├── 电商
│   ├── 广告
│   └── 直播
└── 懂世界（世界知识）
```

> 各子任务难度不同，**设了不同权重**来保证评估分量纲一致；总分由 4 个场景累加，每个场景权重一致。
> vllm 推理会导致 ~1% 波动，pretrain 模型分数约 0.67，Baseline 总分 0.6655。

---

## 十二、FAQ 关键约束

| 主题 | 约束 |
|------|------|
| **数据** | 平台提供"种子 SFT 数据"（LlamaFactory 直接可用）+ 原始行为序列/物料元信息/通识数据（HuggingFace 下载，需自行处理）|
| **数据集灵活性** | 允许引入外部通识数据、构造定制化推荐数据 |
| **复现要求** | 需提供构造好的数据集 + 训练脚本，官方续训误差范围内即可 |
| **模型限制** | **初赛仅允许基于 OneReason-0.8B 迭代**；不得修改模型结构、预定义参数、评估参数（评测时会严格校验 config）；但**可修改主要训练参数 + 自定义 loss 监控函数** |
| **蒸馏** | 允许模型蒸馏 |
| **多模融合** | 「不鼓励」使用模型融合提分；复赛需提供单模型方案进行代码审核与复现 |
| **RL 代码** | Baseline 不提供，需自行实现 |
| **序列长度** | 平台已选最佳值 + 批大小，无需调整 |
| **Custom Tasks** | 初赛**仅支持模型微调**（不支持免费自定义任务）；复赛才会开放开发机免费使用 |

---

## 十三、技术支持

- 参赛选手咨询微信群（扫码加入）
- Discord 社区（扫码加入）
- 比赛官方社群

---

## 十四、待补充信息（需要进一步抓取）

主页 `/` 上各 section（奖项 / 时间线 / FAQ / 委员会成员名单）通过后端 API `https://console.streamlake.com/api/v1/llm-rec/{introduction,awards,timeline,dataset,metrics,rules,committee,faq,bottom,proto-config}` 动态加载，需要登录后的会话才能调用。如需获取：
- 完整奖项金额
- 详细时间线
- 组委会成员名单
- 完整 FAQ
请提供登录后的浏览器 Cookie，或者直接在浏览器中打开网页让我看具体内容。

---

## 十五、本地数据集文件

### 当前目录布局（2026-07-06 更新）
```
/data/wangshaofei/my_project/LLM-Rec/
├── BASELINE_PIPELINE.md            # Baseline 训练流程解析
├── COMPETITION_INFO.md             # 比赛信息汇总（本文件）
├── info.txt                        # 万擎平台官方流程文档
├── dataset/                        # 种子 SFT 数据（506MB，用户最早下载）
│   ├── 懂推荐1-4.jsonl
│   ├── 懂物料part1-7.jsonl
│   ├── 懂用户.jsonl
│   └── dataset.tar.gz
├── OneReason-0.8B-pretrain-competition/  # 模型权重仓库（1.6GB）
│   ├── model.safetensors (1.6GB)
│   ├── config.json / tokenizer.json 等
│   └── README.md
└── Explorer_LLM_Rec_Competition/   # HuggingFace 数据集仓库
    ├── README.md
    ├── gitattributes
    └── demo/                       # baseline 训练脚本（240KB）
        ├── README.md
        ├── convertv2.py
        ├── convert_jsonl.py
        ├── config/demo.yaml
        ├── data/data_final.jsonl
        ├── scripts/00_install.sh
        ├── scripts/01_convert_data.sh
        ├── scripts/02_register_dataset.py
        ├── scripts/03_train.sh
        ├── scripts/run_all.sh
        └── baseline-data/baseline_data/sampled/sampled.parquet
    └── data/                       # ⏳ 原始数据（用户后续上传）
        ├── OneReason_Pid2Caption/  (2GB)
        ├── OneReason_Pid2Tag/      (61MB)
        ├── OneReason_UserProfile/  (15GB)
        ├── OneReason_Pid2Sid/      (几 GB)
        └── OneReason_General/      (几 GB)
```

### 数据说明（来自 info.txt）
- **种子 SFT 数据**：`dataset/` 下的 13 个 jsonl，从原始用户行为序列清洗得到，涵盖懂物料/懂用户/懂推荐三块，LlamaFactory 框架直接可用（仅作参考，选手可自行清洗/配比）
- **原始数据**：用户在短视频/电商/直播/广告 4 领域的交互行为，每条行为的物品 id 经哈希，通过 `pid2sid` 表找对应 `sid`，也可通过 `pid` 关联可能的 `caption` 和 `tag`
- 选手可基于 sid 行为序列构造 SFT 数据，转换为 LlamaFactory 可用格式，做增量数据配比训练

---

## 十六、训练与评测实操流程（来自 info.txt v2026-07-03）

### 16.1 三种参赛路径
1. **路径一（推荐）**：平台精调 → 自动入库 → 一键评测（全托管，零代码）
2. **路径二**：开发机/本地训练 → 手动上传至仓库 → 提交评测
3. **路径三**：线下/其他平台训练 → 直接上传模型 → 提交评测

### 16.2 模型上传文件要求
| 训练方式 | 必须上传的文件 |
|----------|---------------|
| **LoRA** | `adapter_model.safetensors` + `adapter_config.json` |
| **全量** | `model.safetensors`（分片则额外需 `model.safetensors.index.json`）|

- 其他依赖文件（tokenizer 等）将基于 `OneReason-0.8B-pretrain-competition` 自动填充
- 线下训练建议 **Transformers v5.3.0**

### 16.3 精调任务关键按钮
- 「数据管理」→「数据集」→「+ 新建数据集」：数据用途=文本生成，训练方式=SFT
- 「模型定制」→「模型精调」→「+ 新建精调任务」：任务类型=文本生成，模型=OneReason-0.8B-pretrain-competition
- 「模型仓库」→「上传模型」：从开发机/本地训练完成后上传
- 「模型评测」→「竞赛评测」：提交评测、查看分数、看排行榜

### 16.4 任务监控关键指标
- **Loss 曲线**：`train_loss` + `eval_loss`；eval_loss 明显高于 train_loss → 过拟合 → 减少轮次/增加数据
- **LR 曲线**：warmup 后逐步衰减至 0；过早归零 → 模型可能没收敛
- **Percentage**：训练进度 0%→100% 线性
- **多任务对比**：最多 5 个任务曲线叠加
- **自定义函数**：开启后可上报 `item_loss` / `text_loss` 等自定义指标

### 16.5 平台/数据访问入口
- 比赛数据集下载：「模型服务」→「数据管理」→「数据集」→「下载比赛数据集」
- 用户原始行为序列 + 本地微调 baseline：见 HuggingFace 数据集说明页

### 16.6 排队与扣费
- 100+ 队伍并发，底层资源打满，**排队 3-6h，最长 12h**
- 代金券任务成功后扣减，**有效期前 24h** 提交任务
- 费用记录延迟约 **2h**
