# SafeLens · 工厂视觉安全监控系统（MVP）

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](https://www.python.org/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://docs.docker.com/compose/)

**SafeLens** 是一套轻量、容器化、可零代码迁移到生产环境的工厂视觉安全监控系统，采用 **「轻量视觉初筛 + 多帧时序 VLM 语义复核」** 两阶段架构，聚焦两类高价值工厂安全场景：

1. **禁区人员闯入与自定义违规行为识别**：`YOLOv8s` + `ByteTrack` 目标追踪 + `Shapely` 多边形禁区（支持**脚底点 / 身体重叠**双模式热切换）+ 停留防抖与智能冷却 + 连续 3 帧 VLM 语义复核（自然语言自定义违规规则，如抽烟、玩手机、攀爬、滞留等）。
2. **工厂火灾 / 烟雾预警**：支持自动加载自定义 `models/fire_smoke.pt` 权重；无自定义权重时自动降级为**高亮度橘红/黄色动态闪烁启发式初筛** + 3 帧 VLM 真伪火情鉴别，有效过滤电焊火花、反光背心、暖色灯光、水蒸气与香烟红点等误报。
3. **证据闭环**：内置 10 秒内存环形帧缓存，VLM 确认告警后自动保存带框抓拍图（`.jpg`）+ 浏览器原生可播放的 H.264 存证视频（`.mp4`），落库 SQLite 并支持异步 Webhook 推送。

---

## 核心架构

```text
方式 A（推荐测试）：浏览器一键「初始化摄像头」──(WebRTC WHIP :8889)──┐
方式 B（终端脚本）：macOS 本机摄像头 ──(ffmpeg AVFoundation RTSP)───┼──▶ [Docker: MediaMTX :8554]
方式 C（工厂生产）：海康/大华 IPC 摄像头 ──────────────────────────┘             │ rtsp://mediamtx:8554/cam1
                                                                                 ▼ (PyAV 低延迟无积压拉流)
浏览器管理看板 :8000 ◀──(MJPEG :8001 / REST API :8000)────────────────── [Docker: yolo-worker :8001]
        │                                                                        │ 3 关键帧 OpenAI 兼容视觉接口
        ▼                                                                        ▼
[Docker: alert-api :8000] ──▶ SQLite + 抓拍图 / 10s H.264 MP4 存证      [宿主机 Ollama :11434 / 生产 vLLM]
   └─ 热更新 config/cameras.json + Webhook 推送                           (qwen3-vl:8b-instruct · Metal GPU)
```

### 零代码迁移到工厂生产环境（Linux + NVIDIA GPU）

| 环节 | 本机 macOS 开发测试 | 工厂生产环境（Linux + NVIDIA） |
| :--- | :--- | :--- |
| 视频源 | 浏览器一键「初始化摄像头」或 `scripts/push_mac_cam.sh` | 修改 `config/cameras.json` 中的 `rtsp_url` 为车间 IPC 地址 |
| 禁区判定 | `roi_match_mode: "bbox_overlap"`（适配桌面半身近景） | 界面下拉切换为 `foot_point`（脚底点，适配高空全景摄像头） |
| YOLO 推理 | `.env` 设置 `YOLO_DEVICE=cpu`、`DETECT_FPS=3` | `.env` 改为 `YOLO_DEVICE=0`（或 TensorRT `.engine`），提升 `DETECT_FPS` |
| VLM 复核 | `VLM_BASE_URL=http://host.docker.internal:11434/v1`（宿主机 Ollama） | `.env` 改为容器内 vLLM 地址（如 `http://vllm:8000/v1`）与对应模型名 |
| 火灾模型 | 启发式闪烁初筛 + VLM 复核 | 将训练好的权重放入 `models/fire_smoke.pt`，重启 `yolo-worker` 自动加载 |

---

## 目录结构

```text
SafeLens/
├── .env.example                 # 环境变量模板
├── docker-compose.yml           # 编排 mediamtx、yolo-worker、alert-api
├── config/
│   ├── mediamtx.yml             # MediaMTX RTSP / HLS / WebRTC WHIP 配置
│   └── cameras.json             # 摄像头、归一化禁区多边形、判定模式与违规规则（支持热重载）
├── models/                      # 挂载目录：首次启动自动下载 yolov8s.pt，可放置 fire_smoke.pt
├── storage/
│   └── alerts/                  # 挂载目录：告警抓拍图 (.jpg)、10 秒存证视频 (.mp4) 及 alerts.db
├── scripts/
│   ├── setup_mac_host.sh        # 检查/配置 macOS 宿主机 ffmpeg 与 Ollama (qwen3-vl:8b-instruct)
│   └── push_mac_cam.sh          # 将 MacBook 本机摄像头低延迟推流至 rtsp://127.0.0.1:8554/cam1
├── services/
│   ├── yolo-worker/             # PyAV 拉流、YOLO追踪、禁区/火烟规则、3帧 VLM 复核、MJPEG (:8001)
│   └── alert-api/               # FastAPI 告警后台、SQLite、Webhook 与单页看板 (:8000)
├── LICENSE                      # MIT License
└── README.md
```

---

## 快速开始（macOS Apple Silicon）

### 1. 安装宿主机依赖（ffmpeg + Ollama）

```bash
brew install ffmpeg ollama
./scripts/setup_mac_host.sh
```

> 脚本会自动以 `OLLAMA_CONTEXT_LENGTH=4096` 启动本机 Ollama（避免默认 32K 上下文导致内存占用过高，且自动继承系统代理），拉取 `qwen3-vl:8b-instruct` 并验证 `/v1/models` 就绪。

### 2. 复制环境变量并启动 Docker 服务

```bash
cp -n .env.example .env
docker compose up -d --build
```

> 首次启动 `yolo-worker` 时会自动下载 `yolov8s.pt` 并缓存到 `./models/yolov8s.pt`。

### 3. 打开管理看板并测试

浏览器访问 **http://localhost:8000**：

1. **开启摄像头（两种方式任选）**：
   - **方式 A（最简单）**：直接点击视频栏绿色 **「初始化摄像头」**，允许浏览器权限即可自动推流进 MediaMTX 并显示 YOLO 追踪画面；测完点 **「关闭摄像头」** 立即释放摄像头。
   - **方式 B（终端脚本）**：在终端执行 `./scripts/push_mac_cam.sh`（支持传入摄像头编号，如 `./scripts/push_mac_cam.sh 1`）。
2. **自定义禁区与热重载**：
   - 点击 **「绘制新禁区」**，左键点击多边形顶点，右键或点 **「闭合多边形」**；
   - 按需编辑 `violation_rule`（如 `人员禁止在禁区内抽烟、玩手机或攀爬`）、切换 **「禁区判定」**（桌面测试选 `身体重叠`，工厂高空摄像头选 `脚底点`），点 **「保存生效」** 1 秒内热更新生效。
3. **自动触发与手动联调**：
   - 人员进入禁区停留超过 `2.0` 秒后自动异步触发 VLM 3 帧复核，确认违规即生成告警卡片、抓拍放大图与 10 秒 MP4 存证回放；
   - 也可直接点击顶部 **「测试禁区复核」** 或 **「手动测试火灾复核」** 立即触发完整复核与入库流程。

### 4. 停止服务释放内存

```bash
docker compose down
pkill -f "ollama" 2>/dev/null || true
```

---

## 核心 API 接口

| 服务 | 接口 | 说明 |
| :--- | :--- | :--- |
| `alert-api` (`:8000`) | `GET /` | SafeLens Web 管理看板 |
| `alert-api` (`:8000`) | `GET /api/health` | 检查 `yolo-worker` 流状态与宿主机 Ollama 连通性 |
| `alert-api` (`:8000`) | `GET /api/cameras` / `PUT /api/cameras/{cam_id}` | 读取或热更新摄像头禁区、判定模式与违规规则 |
| `alert-api` (`:8000`) | `GET /api/alerts` / `POST /api/alerts` | 分页查询或写入告警（支持 `ALERT_WEBHOOK_URL` 异步推送） |
| `alert-api` (`:8000`) | `POST /api/trigger-test/{cam_id}?event_type=fire` | 代理触发手动 VLM 复核测试 |
| `yolo-worker` (`:8001`) | `GET /stream/{cam_id}` | MJPEG 实时标注视频流 |
| `yolo-worker` (`:8001`) | `POST /trigger-test/{cam_id}?event_type=fire` | 直接触发一次完整 VLM 复核与存证落库流程 |
| `yolo-worker` (`:8001`) | `GET /status` | 查看各路摄像头 RTSP 状态、FPS 与追踪计数 |

---

## 开源协议与第三方组件说明

- 本项目源代码采用 **[MIT License](LICENSE)** 开源。
- 第三方依赖各自遵循其开源协议：
  - `MediaMTX`：MIT License
  - `FastAPI` / `OpenCV` / `PyAV` / `Shapely`：MIT / Apache-2.0 / BSD
  - `Ultralytics`（`yolov8s`）：**AGPL-3.0**（如需用于闭源商业交付，建议将初筛推理替换为 ONNX Runtime / TensorRT 或 Apache-2.0 许可的检测框架，如 D-FINE / RT-DETR）。
