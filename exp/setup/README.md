# 环境安装说明

## 一键安装（推荐）

```bash
# 1. 编辑 setup.sh 第 7-11 行，填你的代理（如果需要）
# 2. 跑
bash exp/setup/setup.sh
```

大概 15-30 分钟（看 flash-attn 编译快慢）。

## 验证安装

```bash
conda activate llmrec
python -c "
import torch
print('CUDA:', torch.cuda.is_available(), '| devices:', torch.cuda.device_count())
"
llamafactory-cli version
```

## 手动安装（如果自动脚本失败）

### Step 1: 装 conda env

```bash
conda env create -f exp/setup/environment.yml
conda activate llmrec
```

### Step 2: 装 torch

```bash
pip uninstall -y torch torchvision torchaudio sympy
pip install --no-deps \
  --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.7.1+cu126 torchvision==0.22.1+cu126 torchaudio==2.7.1+cu126
pip install --force-reinstall --no-deps "sympy==1.13.3"
```

### Step 3: 装 LLM 训练栈

```bash
pip install -r exp/setup/requirements.txt \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://download.pytorch.org/whl/cu126
```

### Step 4: 装 LLaMA-Factory

```bash
# 项目内的 LLaMA-Factory 目录（已经 git clone 下来）
LLF=Explorer_LLM_Rec_Competition/demo/LLaMA-Factory
pip install -e "$LLF"
pip install -r "$LLF/requirements/metrics.txt"
```

### Step 5: 装 flash-attn

```bash
# 优先 prebuilt wheel
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl

# 如果 prebuilt 装不上（glibc < 2.32），源码编译：
pip uninstall -y flash-attn
MAX_JOBS=8 GPU_ARCHS="8.9;8.0" \
pip install git+https://github.com/Dao-AILab/flash-attention.git@v2.7.4.post1 \
  --no-build-isolation
```

### Step 6: Patch transformers

```bash
FA_PY=$(python -c "import site; print(site.getsitepackages()[0] + '/transformers/integrations/flash_attention.py')")
sed -i 's|s_aux=s_aux.to(query.dtype),|s_aux=s_aux.to(query.dtype) if s_aux is not None else None,|' "$FA_PY"
```

## 注意事项

| 事项 | 说明 |
|------|------|
| **Python 版本** | 必须 3.11（flash-attn cp311 wheel 限制） |
| **CUDA** | 12.6（torch 2.7.1+cu126 自带） |
| **GPU** | 至少 24GB 显存（RTX 4090 / A100 80G 等） |
| **多卡** | 8 卡 DDP 需 NCCL（conda 自带） |
| **glibc** | < 2.32 时必须源码编译 flash-attn（见 step 5） |

## 离线/内网安装

如果队员完全离线，预先把以下包下载好：
1. `cuda-nvcc-12.9`（conda 包）
2. `torch-2.7.1+cu126`（pytorch 官方）
3. `flash-attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp311`  wheel（GitHub release）
4. `transformers-5.6.0` 及依赖
5. LLaMA-Factory 源码

## 常见问题

**Q: `pip install` 超时**
A: 加代理（编辑 setup.sh 顶部），或换国内镜像（已默认清华源）

**Q: flash-attn 装不上**
A: 系统 glibc 太老的话必须源码编译（setup.sh 自动处理）

**Q: `CUDA out of memory`**
A: 把 `cutoff_len` 从 32768 改 8192，或减少 batch

**Q: `s_aux NoneType` 报错**
A: 没 patch transformers（见 Step 6）
