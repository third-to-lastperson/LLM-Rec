#!/usr/bin/env bash
# 一键复现 LLM-Rec 训练环境
# 跑法：bash exp/setup/setup.sh
set -euo pipefail

ENV_NAME=llmrec
echo "==========================================="
echo "LLM-Rec 环境一键安装"
echo "==========================================="

# ---------- 0. 代理设置（公司内网/学校网才需要）----------
# export http_proxy=http://127.0.0.1:7890
# export https_proxy=http://127.0.0.1:7890
# export HTTP_PROXY=http://127.0.0.1:7890
# export HTTPS_PROXY=http://127.0.0.1:7890
# ↑ 取消上面的注释，填自己的代理

# ---------- 1. 装 conda env（Python 3.11）----------
echo "[1/5] 创建 conda env '$ENV_NAME' (Python 3.11)"
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | grep -q "^$ENV_NAME "; then
  echo "  - env '$ENV_NAME' 已存在"
else
  conda env create -f "$(dirname "$0")/environment.yml"
fi
conda activate "$ENV_NAME"

# ---------- 2. 装 torch (PyTorch 官方 cu126 index)----------
echo "[2/5] 装 torch 2.7.1+cu126"
SP=$(python -c "import site; print(site.getsitepackages()[0])")
pip uninstall -y torch torchvision torchaudio sympy 2>/dev/null || true
rm -rf "$SP/torch" "$SP/sympy" "$SP/functorch" 2>/dev/null || true
pip install --no-deps \
  --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.7.1+cu126 torchvision==0.22.1+cu126 torchaudio==2.7.1+cu126
pip install --force-reinstall --no-deps "sympy==1.13.3"

# ---------- 3. 装 LLM 训练栈（从 requirements.txt）----------
echo "[3/5] 装 LLM 训练栈（transformers, peft, accelerate 等）"
pip install -r "$(dirname "$0")/requirements.txt" \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    --extra-index-url https://download.pytorch.org/whl/cu126

# ---------- 4. 装 LLaMA-Factory（git clone editable）----------
echo "[4/5] 装 LLaMA-Factory"
LLF_DIR="$(dirname "$0")/../Explorer_LLM_Rec_Competition/demo/LLaMA-Factory"
mkdir -p "$(dirname "$LLF_DIR")"
if [ ! -d "$LLF_DIR/.git" ]; then
  git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git "$LLF_DIR"
fi
pip install -e "$LLF_DIR" \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    --extra-index-url https://download.pytorch.org/whl/cu126
pip install -r "$LLF_DIR/requirements/metrics.txt" \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple

# ---------- 5. 装 flash-attn ----------
echo "[5/5] 装 flash-attn"

# 5.1 试 prebuilt wheel（推荐，新系统）
PREBUILT_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
if pip install "$PREBUILT_URL" 2>/dev/null; then
  echo "  - prebuilt flash-attn 装好"
else
  echo "  - prebuilt 失败，源码编译（glibc < 2.32 时）"
  pip uninstall -y flash-attn 2>/dev/null || true
  MAX_JOBS=8 GPU_ARCHS="8.9;8.0" \
  pip install git+https://github.com/Dao-AILab/flash-attention.git@v2.7.4.post1 \
      --no-build-isolation
fi

# ---------- 6. patch transformers ----------
echo "[6] patch transformers flash_attention.py"
FA_PY="$SP/transformers/integrations/flash_attention.py"
if [ -f "$FA_PY" ]; then
  if grep -q "s_aux=s_aux.to(query.dtype) if s_aux is not None else None" "$FA_PY"; then
    echo "  - patch 已存在"
  else
    sed -i 's|s_aux=s_aux.to(query.dtype),|s_aux=s_aux.to(query.dtype) if s_aux is not None else None,|' "$FA_PY"
    echo "  - patched"
  fi
fi

# ---------- 7. 验证 ----------
echo "[7] 验证"
python - <<'PY'
import torch, flash_attn, transformers, sympy
from importlib.metadata import version
print(f"  torch: {torch.__version__}, cuda_available: {torch.cuda.is_available()}")
print(f"  flash_attn: {flash_attn.__version__}")
print(f"  transformers: {transformers.__version__}")
print(f"  liger-kernel: {version('liger-kernel')}")
print(f"  sympy: {sympy.__version__}")
try:
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3
    print("  liger qwen3 hook: OK")
except Exception as e:
    print(f"  liger qwen3 hook: FAIL ({e})")
PY

echo ""
echo "==========================================="
echo "✅ 安装完成"
echo "==========================================="
echo "用法: conda activate $ENV_NAME"
echo "测试: llamafactory-cli version"
