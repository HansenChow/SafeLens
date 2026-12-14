#!/usr/bin/env bash
# SafeLens macOS 宿主机环境检查与配置脚本
# 检查 ffmpeg 与 Ollama（qwen2.5vl:7b），并验证 OpenAI 兼容接口就绪

set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

MODEL_NAME="${VLM_MODEL:-qwen3-vl:8b-instruct}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

MISSING=0

echo -e "${BLUE}================================================${NC}"
echo -e "${BLUE}   SafeLens macOS 宿主机依赖检查与环境准备${NC}"
echo -e "${BLUE}================================================${NC}"
echo ""

# 1. 检查 ffmpeg
echo -e "${BLUE}[1/3] 检查 ffmpeg...${NC}"
if command -v ffmpeg >/dev/null 2>&1; then
  FFMPEG_VER="$(ffmpeg -version | head -n 1)"
  echo -e "${GREEN}  ✓ 已安装 ffmpeg: ${FFMPEG_VER}${NC}"
else
  echo -e "${RED}  ✗ 未检测到 ffmpeg${NC}"
  if command -v brew >/dev/null 2>&1; then
    echo -e "${YELLOW}    请执行以下命令安装：${NC}"
    echo "      brew install ffmpeg"
  else
    echo -e "${YELLOW}    未检测到 Homebrew，请先安装 Homebrew 后再安装 ffmpeg：${NC}"
    echo '      /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
    echo "      brew install ffmpeg"
  fi
  MISSING=1
fi
echo ""

# 2. 检查 Ollama
echo -e "${BLUE}[2/3] 检查 Ollama 与服务状态...${NC}"
if command -v ollama >/dev/null 2>&1; then
  OLLAMA_VER="$(ollama --version 2>&1 || true)"
  echo -e "${GREEN}  ✓ 已安装 Ollama: ${OLLAMA_VER}${NC}"
else
  echo -e "${RED}  ✗ 未检测到 ollama 命令${NC}"
  echo -e "${YELLOW}    请通过 Homebrew 安装或从官网下载 macOS 原生客户端（走 Metal GPU 加速）：${NC}"
  echo "      brew install ollama"
  echo "    或访问：https://ollama.com/download"
  MISSING=1
fi

if [[ "${MISSING}" -ne 0 ]]; then
  echo ""
  echo -e "${YELLOW}检测到宿主机缺少必要依赖，请按上述提示安装完成后重新运行 ./scripts/setup_mac_host.sh${NC}"
  exit 1
fi

# 检查 Ollama 服务是否运行；若未运行则尝试启动（自动继承 macOS 系统代理以避免 Fake-IP 拦截）
if ! curl -sf "${OLLAMA_URL}/v1/models" >/dev/null 2>&1; then
  echo -e "${YELLOW}  ! Ollama 服务未启动，正在尝试启动...${NC}"
  if [[ -d "/Applications/Ollama.app" ]]; then
    open -a Ollama
  else
    PROXY_HOST="$(scutil --proxy 2>/dev/null | awk '/HTTPProxy/ {print $3; exit}')"
    PROXY_PORT="$(scutil --proxy 2>/dev/null | awk '/HTTPPort/ {print $3; exit}')"
    CTX_LEN="${OLLAMA_CONTEXT_LENGTH:-4096}"
    if [[ -n "${PROXY_HOST}" && -n "${PROXY_PORT}" && -z "${HTTPS_PROXY:-}" ]]; then
      echo -e "${BLUE}  ℹ 检测到系统代理 http://${PROXY_HOST}:${PROXY_PORT}，已自动配置给 ollama serve（context=${CTX_LEN}）${NC}"
      OLLAMA_CONTEXT_LENGTH="${CTX_LEN}" HTTP_PROXY="http://${PROXY_HOST}:${PROXY_PORT}" HTTPS_PROXY="http://${PROXY_HOST}:${PROXY_PORT}" \
        nohup ollama serve >/tmp/safelens-ollama.log 2>&1 &
    else
      OLLAMA_CONTEXT_LENGTH="${CTX_LEN}" nohup ollama serve >/tmp/safelens-ollama.log 2>&1 &
    fi
  fi

  READY=0
  for _ in $(seq 1 15); do
    if curl -sf "${OLLAMA_URL}/v1/models" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 1
  done

  if [[ "${READY}" -ne 1 ]]; then
    echo -e "${RED}  ✗ Ollama 服务启动超时，请手动打开 Ollama 应用或在终端运行 'ollama serve' 后重试。${NC}"
    exit 1
  fi
fi
echo -e "${GREEN}  ✓ Ollama 服务已运行 (${OLLAMA_URL})${NC}"
echo ""

# 3. 拉取并验证 qwen2.5vl:7b 模型
echo -e "${BLUE}[3/3] 检查并拉取视觉复核模型 ${MODEL_NAME}...${NC}"
if ollama list 2>/dev/null | awk '{print $1}' | grep -qx "${MODEL_NAME}"; then
  echo -e "${GREEN}  ✓ 模型 ${MODEL_NAME} 已存在本地${NC}"
else
  echo -e "${YELLOW}  ! 正在拉取 ${MODEL_NAME}（首次下载约 6GB，请耐心等待）...${NC}"
  ollama pull "${MODEL_NAME}"
fi

echo ""
echo -e "${BLUE}验证 OpenAI 兼容接口 (${OLLAMA_URL}/v1/models)...${NC}"
MODELS_JSON="$(curl -s "${OLLAMA_URL}/v1/models")"
echo "${MODELS_JSON}"
echo ""

if echo "${MODELS_JSON}" | grep -q "${MODEL_NAME}"; then
  echo -e "${GREEN}================================================${NC}"
  echo -e "${GREEN}  ✓ macOS 宿主机环境已全部就绪！${NC}"
  echo -e "${GREEN}  下一步：docker compose up -d --build${NC}"
  echo -e "${GREEN}  然后运行：./scripts/push_mac_cam.sh${NC}"
  echo -e "${GREEN}================================================${NC}"
else
  echo -e "${RED}  ✗ 未在 /v1/models 列表中找到 ${MODEL_NAME}，请检查 ollama list 输出。${NC}"
  exit 1
fi
