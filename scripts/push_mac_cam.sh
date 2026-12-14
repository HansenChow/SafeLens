#!/usr/bin/env bash
# SafeLens macOS 本机摄像头低延迟 RTSP 推流脚本
# 用法：./scripts/push_mac_cam.sh [摄像头编号，默认 0]
# 例如：./scripts/push_mac_cam.sh 0

set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[ERROR] 未检测到 ffmpeg，请先运行: brew install ffmpeg"
  exit 1
fi

CAM_INDEX="${1:-${CAM_INDEX:-0}}"
RTSP_URL="${RTSP_URL:-rtsp://127.0.0.1:8554/cam1}"
FRAMERATE="${FRAMERATE:-30}"
VIDEO_SIZE="${VIDEO_SIZE:-1280x720}"

echo "============================================================"
echo "  SafeLens macOS 摄像头推流 -> MediaMTX"
echo "============================================================"
echo "提示：如需查看或切换本机摄像头设备编号，可运行："
echo '  ffmpeg -f avfoundation -list_devices true -i ""'
echo ""
echo "当前检测到的 AVFoundation 视频设备："
ffmpeg -hide_banner -f avfoundation -list_devices true -i "" 2>&1 \
  | awk '/AVFoundation video devices:/,/AVFoundation audio devices:/' \
  | sed '$d' || true
echo ""
echo "推流参数："
echo "  摄像头索引 (CAM_INDEX) : ${CAM_INDEX}"
echo "  分辨率 / 帧率          : ${VIDEO_SIZE} @ ${FRAMERATE}fps"
echo "  目标 RTSP 地址         : ${RTSP_URL}"
echo ""
echo "提示：若尚未启动容器，请先在另一终端执行: docker compose up -d"
echo "按 Ctrl+C 停止推流。"
echo "============================================================"
echo ""

exec ffmpeg -f avfoundation -framerate "${FRAMERATE}" -video_size "${VIDEO_SIZE}" -i "${CAM_INDEX}" \
  -vcodec libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p \
  -f rtsp -rtsp_transport tcp "${RTSP_URL}"
