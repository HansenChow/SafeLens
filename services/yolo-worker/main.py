"""SafeLens YOLO Worker Service.

Responsibilities:
- Zero-backlog RTSP frame reader threads with 3-second auto-reconnect.
- In-memory 10-second ring buffer per camera for VLM keyframes & MP4 evidence clips.
- YOLOv8s person & phone tracking (ByteTrack) + Shapely polygon ROI stay-time debounce.
- Fire/smoke detection (custom YOLO weights or dynamic orange/yellow flicker heuristic).
- Async VLM second-stage verification via OpenAI-compatible endpoint (Ollama / vLLM).
- Hot-reload of config/cameras.json without restarting the container.
- FastAPI HTTP server (port 8001): /stream/{cam_id}, /trigger-test/{cam_id}, /status.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import av
import cv2
import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from ultralytics import YOLO

from fire_detector import FireBox, FireDetector, FireEvaluationResult
from roi_rules import ROIRuleEngine, ZoneEvaluationResult
from vlm_client import VLMClient, VLMVerificationResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("safelens.yolo_worker")

# Ensure OpenCV FFmpeg RTSP reader uses TCP and low-latency non-buffering mode
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|stimeout;5000000",
)

# Environment configuration
YOLO_DEVICE = os.getenv("YOLO_DEVICE", "cpu").strip() or "cpu"
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "/app/models/yolov8s.pt").strip()
FIRE_MODEL_PATH = os.getenv("FIRE_MODEL_PATH", "/app/models/fire_smoke.pt").strip()

DETECT_FPS = max(0.5, float(os.getenv("DETECT_FPS", "3")))
STAY_THRESHOLD_SEC = max(0.0, float(os.getenv("STAY_THRESHOLD_SEC", "2.0")))
ALERT_COOLDOWN_SEC = max(0.0, float(os.getenv("ALERT_COOLDOWN_SEC", "15.0")))

VLM_ENABLED = os.getenv("VLM_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
VLM_BASE_URL = os.getenv("VLM_BASE_URL", "http://host.docker.internal:11434/v1").strip()
VLM_API_KEY = os.getenv("VLM_API_KEY", "ollama").strip()
VLM_MODEL = os.getenv("VLM_MODEL", "qwen3-vl:8b-instruct").strip()

CONFIG_PATH = os.getenv("CONFIG_PATH", "/app/config/cameras.json").strip()
STORAGE_DIR = os.getenv("STORAGE_DIR", "/app/storage/alerts").strip()
ALERT_API_URL = os.getenv("ALERT_API_URL", "http://alert-api:8000").strip().rstrip("/")

RING_BUFFER_SECONDS = 10.0
RING_SAMPLE_FPS = 5.0
STREAM_RENDER_FPS = 12.0


def ensure_yolo_weights(model_path: str) -> str:
    """Ensure yolov8s.pt exists at model_path; download into mounted models dir if missing."""
    target = Path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 0:
        logger.info("Found YOLO weights at %s", target)
        return str(target)

    weight_name = target.name or "yolov8s.pt"
    logger.info("YOLO weights not found at %s; downloading %s...", target, weight_name)
    prev_cwd = os.getcwd()
    try:
        os.chdir(str(target.parent))
        YOLO(weight_name)
    finally:
        os.chdir(prev_cwd)

    if target.is_file():
        logger.info("YOLO weights downloaded to %s", target)
        return str(target)

    fallback = target.parent / weight_name
    if fallback.is_file():
        shutil.copy2(fallback, target)
        return str(target)

    return weight_name


def draw_roi_only(frame_bgr: np.ndarray, polygon_px: list[tuple[int, int]]) -> np.ndarray:
    """Draw a clean polygon outline on a copy of the frame so VLM knows the restricted zone."""
    out = frame_bgr.copy()
    if len(polygon_px) >= 3:
        pts = np.array(polygon_px, dtype=np.int32).reshape((-1, 1, 2))
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], (0, 200, 255))
        cv2.addWeighted(overlay, 0.12, out, 0.88, 0, out)
        cv2.polylines(out, [pts], isClosed=True, color=(0, 220, 255), thickness=2)
    return out


def encode_mp4_clip(frames_bgr: list[np.ndarray], output_path: Path, fps: float = 5.0) -> bool:
    """Encode BGR frames to browser-playable H.264 MP4 (PyAV primary, ffmpeg/OpenCV fallback)."""
    if not frames_bgr:
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    # H.264 yuv420p requires even width and height
    even_w = w - (w % 2)
    even_h = h - (h % 2)
    if even_w <= 0 or even_h <= 0:
        return False

    # Cap evidence clip width at 960px for compact fast encoding
    if even_w > 960:
        scale = 960.0 / even_w
        even_w = 960
        even_h = max(2, int(round(even_h * scale)) & ~1)

    safe_fps = max(2, min(15, int(round(fps))))

    # 1. Primary: PyAV H.264 (libx264 + yuv420p + faststart for instant browser playback)
    try:
        import av

        with av.open(str(output_path), mode="w", options={"movflags": "faststart"}) as container:
            stream = container.add_stream("libx264", rate=safe_fps)
            stream.width = even_w
            stream.height = even_h
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "veryfast", "crf": "26"}
            for fr in frames_bgr:
                if fr.shape[1] != even_w or fr.shape[0] != even_h:
                    fr = cv2.resize(fr, (even_w, even_h), interpolation=cv2.INTER_AREA)
                video_frame = av.VideoFrame.from_ndarray(fr, format="bgr24")
                for packet in stream.encode(video_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        if output_path.is_file() and output_path.stat().st_size > 0:
            return True
    except Exception as exc:
        logger.warning("PyAV H.264 encode failed (%s); trying fallback encoder.", exc)

    # 2. Secondary: ffmpeg CLI if present
    if shutil.which("ffmpeg"):
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{even_w}x{even_h}",
            "-r",
            str(safe_fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            assert proc.stdin is not None
            for fr in frames_bgr:
                if fr.shape[1] != even_w or fr.shape[0] != even_h:
                    fr = cv2.resize(fr, (even_w, even_h), interpolation=cv2.INTER_AREA)
                proc.stdin.write(fr.tobytes())
            proc.stdin.close()
            _, err = proc.communicate(timeout=30)
            if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
                return True
            logger.warning("ffmpeg MP4 encode failed (rc=%s): %s", proc.returncode, err.decode(errors="ignore")[-300:])
        except Exception as exc:
            logger.warning("ffmpeg MP4 encode exception: %s", exc)

    # 3. Fallback: OpenCV VideoWriter
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, float(safe_fps), (even_w, even_h))
        for fr in frames_bgr:
            if fr.shape[1] != even_w or fr.shape[0] != even_h:
                fr = cv2.resize(fr, (even_w, even_h), interpolation=cv2.INTER_AREA)
            writer.write(fr)
        writer.release()
        return output_path.is_file() and output_path.stat().st_size > 0
    except Exception as exc:
        logger.error("Fallback OpenCV MP4 encode failed: %s", exc)
        return False


def build_offline_placeholder(cam_id: str, rtsp_url: str, message: str = "") -> bytes:
    """Render a clean dark placeholder JPEG when the RTSP stream is offline."""
    canvas = np.full((540, 960, 3), (24, 28, 38), dtype=np.uint8)
    # Subtle grid
    for x in range(0, 960, 60):
        cv2.line(canvas, (x, 0), (x, 540), (32, 38, 52), 1)
    for y in range(0, 540, 60):
        cv2.line(canvas, (0, y), (960, y), (32, 38, 52), 1)

    cv2.rectangle(canvas, (18, 18), (942, 522), (56, 70, 96), 1)
    cv2.circle(canvas, (48, 52), 7, (72, 72, 240), -1)
    cv2.putText(
        canvas,
        f"SafeLens | {cam_id} | RTSP OFFLINE",
        (68, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 228, 242),
        2,
        cv2.LINE_AA,
    )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(
        canvas,
        now_str,
        (725, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        canvas,
        "WAITING FOR RTSP VIDEO STREAM...",
        (235, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Source: {rtsp_url}",
        (270, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (125, 211, 252),
        1,
        cv2.LINE_AA,
    )
    hint = message or "Run ./scripts/push_mac_cam.sh on macOS host to publish webcam"
    cv2.putText(
        canvas,
        hint,
        (165, 330),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (148, 163, 184),
        1,
        cv2.LINE_AA,
    )

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


class RTSPStreamReader:
    """Zero-backlog RTSP frame grabber thread with automatic 3-second reconnect."""

    def __init__(self, cam_id: str, rtsp_url: str, reconnect_delay_sec: float = 3.0) -> None:
        self.cam_id = cam_id
        self.rtsp_url = rtsp_url
        self.reconnect_delay_sec = reconnect_delay_sec

        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_ts: float = 0.0
        self._frame_seq: int = 0

        self.online: bool = False
        self.stream_fps: float = 0.0
        self.reconnect_count: int = 0
        self.last_error: str = ""
        self.frame_size: tuple[int, int] = (0, 0)

        self._thread = threading.Thread(
            target=self._run,
            name=f"rtsp-{cam_id}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def get_latest(self) -> tuple[np.ndarray | None, float, int]:
        with self._frame_lock:
            if self._latest_frame is None:
                return None, 0.0, 0
            return self._latest_frame.copy(), self._latest_frame_ts, self._frame_seq

    def _run(self) -> None:
        while not self._stop_event.is_set():
            container = None
            try:
                logger.info("[%s] Connecting to RTSP stream: %s", self.cam_id, self.rtsp_url)
                container = av.open(
                    self.rtsp_url,
                    options={
                        "rtsp_transport": "tcp",
                        "fflags": "nobuffer",
                        "flags": "low_delay",
                        "max_delay": "500000",
                    },
                    timeout=5.0,
                )
                video_stream = next((s for s in container.streams if s.type == "video"), None)
                if video_stream is None:
                    raise RuntimeError("No video stream found in RTSP source")
                video_stream.thread_type = "AUTO"

                logger.info("[%s] RTSP stream connected.", self.cam_id)
                self.online = True
                self.last_error = ""

                fps_counter = 0
                fps_window_start = time.monotonic()

                for av_frame in container.decode(video_stream):
                    if self._stop_event.is_set():
                        break

                    frame = av_frame.to_ndarray(format="bgr24")
                    if frame is None or frame.size == 0:
                        continue

                    now = time.monotonic()
                    h, w = frame.shape[:2]
                    if self.frame_size != (w, h):
                        logger.info("[%s] Stream resolution: %dx%d", self.cam_id, w, h)
                        self.frame_size = (w, h)

                    with self._frame_lock:
                        self._latest_frame = frame
                        self._latest_frame_ts = now
                        self._frame_seq += 1

                    fps_counter += 1
                    elapsed = now - fps_window_start
                    if elapsed >= 1.5:
                        self.stream_fps = round(fps_counter / elapsed, 1)
                        fps_counter = 0
                        fps_window_start = now

                if not self._stop_event.is_set():
                    self.online = False
                    self.stream_fps = 0.0
                    self.last_error = "RTSP stream ended"
                    self.reconnect_count += 1
                    logger.warning(
                        "[%s] RTSP stream ended; reconnecting in %.1fs...",
                        self.cam_id,
                        self.reconnect_delay_sec,
                    )
            except Exception as exc:
                self.online = False
                self.stream_fps = 0.0
                self.last_error = str(exc)
                self.reconnect_count += 1
                logger.info(
                    "[%s] Stream unavailable (%s), retrying in %.1fs...",
                    self.cam_id,
                    exc,
                    self.reconnect_delay_sec,
                )
            finally:
                if container is not None:
                    try:
                        container.close()
                    except Exception:
                        pass

            if not self._stop_event.is_set():
                self._stop_event.wait(self.reconnect_delay_sec)


@dataclass
class CameraConfig:
    id: str
    name: str
    rtsp_url: str
    enabled: bool = True
    roi_polygon: list[list[float]] = field(default_factory=list)
    roi_match_mode: str = "foot_point"
    violation_rule: str = ""
    enable_fire_detect: bool = True


class CameraPipeline:
    """Per-camera worker combining RTSP reading, YOLO tracking, fire detection, ring buffer, and MJPEG."""

    def __init__(
        self,
        config: CameraConfig,
        yolo_weights_path: str,
        fire_detector: FireDetector,
        vlm_client: VLMClient,
    ) -> None:
        self.config = config
        self._config_lock = threading.Lock()
        self._yolo_weights_path = yolo_weights_path
        self._fire_detector = fire_detector
        self._vlm_client = vlm_client

        self._stop_event = threading.Event()
        self._model = YOLO(yolo_weights_path)
        self._roi_engine = ROIRuleEngine(
            roi_polygon=config.roi_polygon,
            stay_threshold_sec=STAY_THRESHOLD_SEC,
            cooldown_sec=ALERT_COOLDOWN_SEC,
            match_mode=config.roi_match_mode,
        )

        self._reader = RTSPStreamReader(config.id, config.rtsp_url, reconnect_delay_sec=3.0)

        # Ring buffer holds up to 10 seconds of sampled (ts, raw_bgr, annotated_bgr)
        max_ring_len = max(15, int(RING_BUFFER_SECONDS * RING_SAMPLE_FPS) + 5)
        self._ring_lock = threading.Lock()
        self._ring_buffer: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=max_ring_len)

        # Latest inference results for overlay rendering
        self._state_lock = threading.Lock()
        self._last_zone_res: ZoneEvaluationResult = ZoneEvaluationResult()
        self._last_fire_res: FireEvaluationResult = FireEvaluationResult(mode=fire_detector.mode)
        self._detect_fps: float = 0.0
        self._latest_jpeg: bytes = build_offline_placeholder(config.id, config.rtsp_url)
        self._latest_annotated_frame: np.ndarray | None = None
        self._vlm_banner_text: str = ""
        self._vlm_banner_until: float = 0.0

        # Track in-flight async VLM verifications per event_type
        self._vlm_inflight_lock = threading.Lock()
        self._vlm_inflight: set[str] = set()

        self._detect_thread = threading.Thread(
            target=self._detect_loop,
            name=f"detect-{config.id}",
            daemon=True,
        )
        self._render_thread = threading.Thread(
            target=self._render_loop,
            name=f"render-{config.id}",
            daemon=True,
        )

    def start(self) -> None:
        if self.config.enabled:
            self._reader.start()
        self._detect_thread.start()
        self._render_thread.start()
        logger.info("[%s] Camera pipeline started (device=%s, detect_fps=%.1f)", self.config.id, YOLO_DEVICE, DETECT_FPS)

    def stop(self) -> None:
        self._stop_event.set()
        self._reader.stop()
        if self._detect_thread.is_alive():
            self._detect_thread.join(timeout=3.0)
        if self._render_thread.is_alive():
            self._render_thread.join(timeout=3.0)
        logger.info("[%s] Camera pipeline stopped.", self.config.id)

    def update_config(self, new_cfg: CameraConfig) -> None:
        with self._config_lock:
            rtsp_changed = new_cfg.rtsp_url != self.config.rtsp_url
            enabled_changed = new_cfg.enabled != self.config.enabled
            self.config = new_cfg

        self._roi_engine.update_polygon(new_cfg.roi_polygon, match_mode=new_cfg.roi_match_mode)

        if rtsp_changed or enabled_changed:
            logger.info(
                "[%s] Camera stream settings changed (enabled=%s, rtsp=%s); restarting reader...",
                new_cfg.id,
                new_cfg.enabled,
                new_cfg.rtsp_url,
            )
            self._reader.stop()
            self._reader = RTSPStreamReader(new_cfg.id, new_cfg.rtsp_url, reconnect_delay_sec=3.0)
            if new_cfg.enabled:
                self._reader.start()

    def get_config_snapshot(self) -> CameraConfig:
        with self._config_lock:
            return CameraConfig(
                id=self.config.id,
                name=self.config.name,
                rtsp_url=self.config.rtsp_url,
                enabled=self.config.enabled,
                roi_polygon=[list(pt) for pt in self.config.roi_polygon],
                roi_match_mode=self.config.roi_match_mode,
                violation_rule=self.config.violation_rule,
                enable_fire_detect=self.config.enable_fire_detect,
            )

    def _set_vlm_banner(self, text: str, duration_sec: float = 5.0) -> None:
        with self._state_lock:
            self._vlm_banner_text = text
            self._vlm_banner_until = time.monotonic() + duration_sec

    def _detect_loop(self) -> None:
        interval = 1.0 / DETECT_FPS
        last_processed_seq = -1
        det_count = 0
        det_window_start = time.monotonic()

        while not self._stop_event.is_set():
            tick_start = time.monotonic()
            cfg = self.get_config_snapshot()
            if not cfg.enabled or not self._reader.online:
                with self._state_lock:
                    self._detect_fps = 0.0
                self._stop_event.wait(0.3)
                continue

            frame, _, seq = self._reader.get_latest()
            if frame is None or seq == last_processed_seq:
                self._stop_event.wait(0.05)
                continue

            last_processed_seq = seq
            h, w = frame.shape[:2]

            # 1. YOLO person (class 0) & cell phone (class 67) tracking via ByteTrack
            persons_raw: list[tuple[int, int, int, int, int, float]] = []
            phones_raw: list[tuple[int, int, int, int, float]] = []
            try:
                results = self._model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0, 67],
                    conf=0.35,
                    device=YOLO_DEVICE,
                    verbose=False,
                )
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes
                    for i in range(len(boxes)):
                        cls_id = int(boxes.cls[i].item())
                        conf = float(boxes.conf[i].item())
                        x1, y1, x2, y2 = [int(round(v)) for v in boxes.xyxy[i].tolist()]
                        if cls_id == 0:
                            if boxes.id is not None:
                                tid = int(boxes.id[i].item())
                            else:
                                tid = 100000 + i
                            persons_raw.append((tid, x1, y1, x2, y2, conf))
                        elif cls_id == 67:
                            phones_raw.append((x1, y1, x2, y2, conf))
            except Exception as exc:
                logger.error("[%s] YOLO inference error: %s", cfg.id, exc)

            now = time.monotonic()
            zone_res = self._roi_engine.evaluate(persons_raw, phones_raw, w, h, now=now)

            # 2. Fire/smoke detection
            if cfg.enable_fire_detect:
                fire_res = self._fire_detector.evaluate(cfg.id, frame, now=now)
            else:
                fire_res = FireEvaluationResult(mode=self._fire_detector.mode)

            with self._state_lock:
                self._last_zone_res = zone_res
                self._last_fire_res = fire_res

            # 3. Async VLM submission if zone violation triggered
            if zone_res.trigger_candidates:
                tids = [p.track_id for p in zone_res.trigger_candidates]
                max_stay = max(p.stay_sec for p in zone_res.trigger_candidates)
                phone_in_zone = any(p.has_phone_nearby for p in zone_res.trigger_candidates)
                self._roi_engine.mark_triggered(tids, now=now)
                note = (
                    f"跟踪ID={tids}，禁区停留时长={max_stay:.1f}秒"
                    + ("，同时检测到手持手机" if phone_in_zone else "")
                )
                self._submit_vlm_async(
                    event_type="zone_violation",
                    context_note=note,
                )

            # 4. Async VLM submission if fire triggered
            if fire_res.triggered:
                self._fire_detector.mark_triggered(cfg.id, now=now)
                top_conf = max((b.confidence for b in fire_res.boxes), default=0.0)
                note = (
                    f"初筛模式={fire_res.mode}，连续命中={fire_res.consecutive_hits}帧，最高置信度={top_conf:.2f}"
                )
                self._submit_vlm_async(
                    event_type="fire",
                    context_note=note,
                )

            det_count += 1
            det_elapsed = time.monotonic() - det_window_start
            if det_elapsed >= 2.0:
                with self._state_lock:
                    self._detect_fps = round(det_count / det_elapsed, 1)
                det_count = 0
                det_window_start = time.monotonic()

            sleep_sec = interval - (time.monotonic() - tick_start)
            if sleep_sec > 0:
                self._stop_event.wait(sleep_sec)

    def _render_loop(self) -> None:
        render_interval = 1.0 / STREAM_RENDER_FPS
        ring_interval = 1.0 / RING_SAMPLE_FPS
        last_ring_ts = 0.0
        last_placeholder_ts = 0.0

        while not self._stop_event.is_set():
            tick = time.monotonic()
            cfg = self.get_config_snapshot()
            frame, _, _ = self._reader.get_latest()

            if not cfg.enabled or not self._reader.online or frame is None:
                if (tick - last_placeholder_ts) >= 1.0:
                    msg = "Camera disabled in cameras.json" if not cfg.enabled else ""
                    placeholder = build_offline_placeholder(cfg.id, cfg.rtsp_url, message=msg)
                    with self._state_lock:
                        self._latest_jpeg = placeholder
                        self._latest_annotated_frame = None
                    last_placeholder_ts = tick
                self._stop_event.wait(0.25)
                continue

            annotated = self._annotate_frame(frame, cfg)

            # Push into 10-second ring buffer at ~5 FPS
            if (tick - last_ring_ts) >= ring_interval:
                with self._ring_lock:
                    self._ring_buffer.append((tick, frame.copy(), annotated.copy()))
                    cutoff = tick - RING_BUFFER_SECONDS
                    while len(self._ring_buffer) > 3 and self._ring_buffer[0][0] < cutoff:
                        self._ring_buffer.popleft()
                last_ring_ts = tick

            ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                with self._state_lock:
                    self._latest_jpeg = buf.tobytes()
                    self._latest_annotated_frame = annotated

            sleep_sec = render_interval - (time.monotonic() - tick)
            if sleep_sec > 0:
                self._stop_event.wait(sleep_sec)

    def _annotate_frame(self, frame_bgr: np.ndarray, cfg: CameraConfig) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        now = time.monotonic()

        with self._state_lock:
            zone_res = self._last_zone_res
            fire_res = self._last_fire_res
            detect_fps = self._detect_fps
            vlm_banner = self._vlm_banner_text if now < self._vlm_banner_until else ""

        with self._vlm_inflight_lock:
            vlm_busy = bool(self._vlm_inflight)

        polygon_px = self._roi_engine.get_polygon_px(w, h)
        fire_alert_active = bool(fire_res.boxes) or self._fire_detector.is_alert_held(cfg.id, now=now)
        zone_alert_active = zone_res.alert_active

        # 1. Draw ROI polygon (Green = clear, Amber = person entered, Red = alert active)
        if len(polygon_px) >= 3:
            pts = np.array(polygon_px, dtype=np.int32).reshape((-1, 1, 2))
            if zone_alert_active:
                poly_color = (68, 68, 239)  # Red (BGR)
                alpha = 0.24
            elif zone_res.any_in_roi:
                poly_color = (11, 158, 245)  # Amber (BGR)
                alpha = 0.20
            else:
                poly_color = (94, 197, 34)  # Green (BGR)
                alpha = 0.14

            overlay = canvas.copy()
            cv2.fillPoly(overlay, [pts], poly_color)
            cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
            cv2.polylines(canvas, [pts], isClosed=True, color=poly_color, thickness=2, lineType=cv2.LINE_AA)

            # Polygon label at top-most vertex
            top_pt = min(polygon_px, key=lambda p: p[1])
            label_text = "RESTRICTED ZONE [ALERT]" if zone_alert_active else "RESTRICTED ZONE"
            cv2.putText(
                canvas,
                label_text,
                (max(8, top_pt[0]), max(26, top_pt[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                poly_color,
                2,
                cv2.LINE_AA,
            )

        # 2. Draw phone boxes
        for phone in zone_res.phones:
            x1, y1, x2, y2 = phone.bbox
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (246, 180, 56), 2)
            cv2.putText(
                canvas,
                f"PHONE {phone.confidence:.2f}",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (246, 180, 56),
                1,
                cv2.LINE_AA,
            )

        # 3. Draw person tracking boxes, foot points, IDs, and stay time
        for person in zone_res.persons:
            x1, y1, x2, y2 = person.bbox
            fx, fy = person.foot_point
            if person.exceeds_threshold:
                color = (68, 68, 239)
            elif person.in_roi:
                color = (11, 158, 245)
            else:
                color = (94, 197, 34)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.circle(canvas, (fx, fy), 5, color, -1)
            cv2.circle(canvas, (fx, fy), 7, (255, 255, 255), 1)

            tag = f"ID:{person.track_id}"
            if person.in_roi:
                tag += f" ROI {person.stay_sec:.1f}s"
            if person.has_phone_nearby:
                tag += " [PHONE]"

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            bg_y1 = max(0, y1 - th - 10)
            cv2.rectangle(canvas, (x1, bg_y1), (min(w - 1, x1 + tw + 10), y1), color, -1)
            cv2.putText(
                canvas,
                tag,
                (x1 + 5, max(th + 2, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # 4. Draw fire/smoke candidate boxes
        for fbox in fire_res.boxes:
            x1, y1, x2, y2 = fbox.bbox
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (38, 102, 255), 2)
            ftag = f"{fbox.label.upper()} {fbox.confidence:.2f} ({fire_res.consecutive_hits}/3)"
            cv2.putText(
                canvas,
                ftag,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (38, 102, 255),
                2,
                cv2.LINE_AA,
            )

        # 5. Top status watermark bar
        bar_h = 36
        bar_overlay = canvas.copy()
        cv2.rectangle(bar_overlay, (0, 0), (w, bar_h), (15, 23, 42), -1)
        cv2.addWeighted(bar_overlay, 0.72, canvas, 0.28, 0, canvas)

        if fire_alert_active:
            status_text = "FIRE ALERT"
            status_color = (68, 68, 239)
        elif zone_alert_active:
            status_text = "ZONE ALERT"
            status_color = (68, 68, 239)
        elif vlm_busy:
            status_text = "VLM CHECKING"
            status_color = (250, 204, 21)
        else:
            status_text = "MONITORING"
            status_color = (74, 222, 128)

        hud_left = (
            f"SafeLens | {cfg.id} | IN:{self._reader.stream_fps:.1f}fps "
            f"DET:{detect_fps:.1f}fps | {status_text}"
        )
        cv2.putText(
            canvas,
            hud_left,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            status_color,
            2,
            cv2.LINE_AA,
        )

        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        (ts_w, _), _ = cv2.getTextSize(ts_str, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.putText(
            canvas,
            ts_str,
            (max(12, w - ts_w - 12), 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

        if vlm_banner:
            cv2.rectangle(canvas, (10, bar_h + 8), (min(w - 10, 440), bar_h + 36), (30, 41, 59), -1)
            cv2.putText(
                canvas,
                vlm_banner,
                (18, bar_h + 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (250, 204, 21),
                1,
                cv2.LINE_AA,
            )

        return canvas

    def get_latest_jpeg(self) -> bytes:
        with self._state_lock:
            return self._latest_jpeg

    def _collect_keyframes_and_clip(
        self, event_type: str
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray | None]:
        """Extract 3 chronological keyframes for VLM and up to 10s of annotated frames for MP4."""
        with self._ring_lock:
            ring_items = list(self._ring_buffer)

        latest_raw, _, _ = self._reader.get_latest()
        with self._state_lock:
            latest_ann = (
                self._latest_annotated_frame.copy()
                if self._latest_annotated_frame is not None
                else None
            )

        if not ring_items and latest_raw is None:
            return [], [], None

        if not ring_items and latest_raw is not None:
            ann = latest_ann if latest_ann is not None else latest_raw.copy()
            ring_items = [(time.monotonic(), latest_raw.copy(), ann)]

        # Pick 3 chronological keyframes from recent ~4s window (or entire available buffer)
        now = ring_items[-1][0]
        recent = [item for item in ring_items if (now - item[0]) <= 4.5]
        if len(recent) < 3:
            recent = ring_items

        if len(recent) >= 3:
            indices = [0, len(recent) // 2, len(recent) - 1]
            selected_raw = [recent[i][1].copy() for i in indices]
        else:
            selected_raw = [item[1].copy() for item in recent]
            while len(selected_raw) < 3:
                selected_raw.append(selected_raw[-1].copy())

        # For zone_violation, draw ROI polygon onto keyframes so VLM sees the exact zone boundary.
        # For fire, keep raw frames clean so red overlays do not interfere with flame recognition.
        if event_type == "zone_violation":
            h, w = selected_raw[0].shape[:2]
            poly_px = self._roi_engine.get_polygon_px(w, h)
            keyframes = [draw_roi_only(f, poly_px) for f in selected_raw]
        else:
            keyframes = selected_raw

        clip_frames = [item[2].copy() for item in ring_items]
        snapshot = latest_ann if latest_ann is not None else ring_items[-1][2].copy()
        return keyframes, clip_frames, snapshot

    def _submit_vlm_async(self, event_type: str, context_note: str) -> None:
        with self._vlm_inflight_lock:
            if event_type in self._vlm_inflight:
                logger.info("[%s] VLM verification for %s already in progress; skipping duplicate.", self.config.id, event_type)
                return
            self._vlm_inflight.add(event_type)

        def _worker() -> None:
            try:
                self.run_vlm_and_report(
                    event_type=event_type,
                    context_note=context_note,
                    force_save=False,
                    source="auto",
                )
            finally:
                with self._vlm_inflight_lock:
                    self._vlm_inflight.discard(event_type)

        threading.Thread(
            target=_worker,
            name=f"vlm-{self.config.id}-{event_type}",
            daemon=True,
        ).start()

    def run_vlm_and_report(
        self,
        event_type: str,
        context_note: str = "",
        force_save: bool = False,
        source: str = "manual",
    ) -> dict[str, Any]:
        """Execute full VLM verification, save snapshot+MP4 if confirmed, and POST to alert-api."""
        cfg = self.get_config_snapshot()
        normalized_event = "fire" if event_type == "fire" else "zone_violation"

        keyframes, clip_frames, snapshot = self._collect_keyframes_and_clip(normalized_event)
        if not keyframes or snapshot is None:
            return {
                "ok": False,
                "error": "no_frame",
                "message": f"摄像头 {cfg.id} 当前无视频帧（RTSP 流未在线），请先启动推流脚本。",
            }

        self._set_vlm_banner(f"VLM VERIFYING: {normalized_event.upper()}...", duration_sec=20.0)
        logger.info("[%s] Running VLM verification (event=%s, source=%s)...", cfg.id, normalized_event, source)

        vlm_res: VLMVerificationResult = self._vlm_client.verify(
            event_type=normalized_event,
            frames_bgr=keyframes,
            violation_rule=cfg.violation_rule,
            context_note=context_note,
        )
        logger.info(
            "[%s] VLM result: confirmed=%s type=%s conf=%.2f desc=%s",
            cfg.id,
            vlm_res.confirmed,
            vlm_res.event_type,
            vlm_res.confidence,
            vlm_res.description,
        )

        should_save = vlm_res.confirmed or force_save
        if vlm_res.confirmed:
            if normalized_event == "zone_violation":
                self._roi_engine.mark_confirmed_alert()
            else:
                self._fire_detector.mark_triggered(cfg.id)
            self._set_vlm_banner(f"ALERT CONFIRMED ({vlm_res.confidence:.0%})", duration_sec=6.0)
        else:
            if normalized_event == "zone_violation" and source == "auto":
                self._roi_engine.shorten_cooldown_after_dismiss(recheck_sec=4.0)
            self._set_vlm_banner("VLM FILTERED (FALSE POSITIVE)", duration_sec=4.0)

        alert_record: dict[str, Any] | None = None
        save_error: str | None = None

        if should_save:
            ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
            uid = uuid.uuid4().hex[:6]
            base_name = f"{ts_slug}_{cfg.id}_{vlm_res.event_type}_{uid}"
            alerts_dir = Path(STORAGE_DIR)
            alerts_dir.mkdir(parents=True, exist_ok=True)

            img_file = alerts_dir / f"{base_name}.jpg"
            vid_file = alerts_dir / f"{base_name}.mp4"

            cv2.imwrite(str(img_file), snapshot, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            mp4_ok = encode_mp4_clip(clip_frames, vid_file, fps=RING_SAMPLE_FPS)

            image_url = f"/storage/alerts/{img_file.name}"
            video_url = f"/storage/alerts/{vid_file.name}" if mp4_ok else None

            alert_payload = {
                "camera_id": cfg.id,
                "camera_name": cfg.name,
                "event_type": vlm_res.event_type,
                "confidence": round(vlm_res.confidence, 3),
                "description": vlm_res.description,
                "confirmed": vlm_res.confirmed,
                "image_path": image_url,
                "video_path": video_url,
                "metadata": {
                    "source": source,
                    "context_note": context_note,
                    "vlm_model": self._vlm_client.model,
                    "vlm_enabled": self._vlm_client.enabled,
                    "force_save": force_save,
                },
                "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            }

            try:
                with httpx.Client(timeout=10.0) as client:
                    resp = client.post(f"{ALERT_API_URL}/api/alerts", json=alert_payload)
                    resp.raise_for_status()
                    alert_record = resp.json()
                logger.info("[%s] Alert persisted to alert-api (id=%s).", cfg.id, alert_record.get("id"))
            except Exception as exc:
                save_error = str(exc)
                logger.error("[%s] Failed to POST alert to %s: %s", cfg.id, ALERT_API_URL, exc)

        return {
            "ok": vlm_res.error is None,
            "camera_id": cfg.id,
            "source": source,
            "vlm_result": vlm_res.to_dict(),
            "alert_saved": alert_record is not None,
            "alert": alert_record,
            "save_error": save_error,
        }

    def get_status(self) -> dict[str, Any]:
        cfg = self.get_config_snapshot()
        with self._state_lock:
            zone_res = self._last_zone_res
            fire_res = self._last_fire_res
            detect_fps = self._detect_fps
        with self._vlm_inflight_lock:
            vlm_pending = list(self._vlm_inflight)

        return {
            "id": cfg.id,
            "name": cfg.name,
            "rtsp_url": cfg.rtsp_url,
            "enabled": cfg.enabled,
            "online": self._reader.online,
            "stream_fps": self._reader.stream_fps,
            "detect_fps": detect_fps,
            "frame_size": list(self._reader.frame_size),
            "reconnect_count": self._reader.reconnect_count,
            "last_error": self._reader.last_error,
            "person_count": len(zone_res.persons),
            "in_roi_count": sum(1 for p in zone_res.persons if p.in_roi),
            "zone_alert_active": zone_res.alert_active,
            "fire_detected": fire_res.detected_this_frame,
            "fire_hits": fire_res.consecutive_hits,
            "fire_mode": fire_res.mode,
            "vlm_pending": vlm_pending,
            "ring_buffer_frames": len(self._ring_buffer),
        }


class PipelineManager:
    """Manages all CameraPipelines and hot-reloads config/cameras.json on mtime change."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pipelines: dict[str, CameraPipeline] = {}
        self._last_mtime: float = -1.0

        self.yolo_weights_path = ensure_yolo_weights(YOLO_MODEL_PATH)
        self.fire_detector = FireDetector(
            fire_model_path=FIRE_MODEL_PATH,
            device=YOLO_DEVICE,
            consecutive_threshold=3,
            cooldown_sec=ALERT_COOLDOWN_SEC,
        )
        self.vlm_client = VLMClient(
            base_url=VLM_BASE_URL,
            api_key=VLM_API_KEY,
            model=VLM_MODEL,
            enabled=VLM_ENABLED,
        )
        self._watcher_thread = threading.Thread(
            target=self._watch_config_loop,
            name="config-watcher",
            daemon=True,
        )

    def start(self) -> None:
        Path(STORAGE_DIR).mkdir(parents=True, exist_ok=True)
        self.reload_config(force=True)
        self._watcher_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            for pipe in self._pipelines.values():
                pipe.stop()
            self._pipelines.clear()

    def _watch_config_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.reload_config(force=False)
            except Exception as exc:
                logger.error("Config hot-reload error: %s", exc)
            self._stop_event.wait(1.0)

    def reload_config(self, force: bool = False) -> None:
        cfg_file = Path(CONFIG_PATH)
        if not cfg_file.is_file():
            logger.warning("Config file not found at %s", CONFIG_PATH)
            return

        mtime = cfg_file.stat().st_mtime
        if not force and mtime == self._last_mtime:
            return

        with cfg_file.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        cameras_list = raw.get("cameras", [])
        parsed: dict[str, CameraConfig] = {}
        for item in cameras_list:
            cam_id = str(item.get("id", "")).strip()
            if not cam_id:
                continue
            parsed[cam_id] = CameraConfig(
                id=cam_id,
                name=str(item.get("name", cam_id)),
                rtsp_url=str(item.get("rtsp_url", "")),
                enabled=bool(item.get("enabled", True)),
                roi_polygon=item.get("roi_polygon", []) or [],
                roi_match_mode=str(item.get("roi_match_mode", "foot_point")).strip() or "foot_point",
                violation_rule=str(item.get("violation_rule", "")),
                enable_fire_detect=bool(item.get("enable_fire_detect", True)),
            )

        with self._lock:
            # Remove deleted cameras
            for old_id in list(self._pipelines.keys()):
                if old_id not in parsed:
                    logger.info("Removing camera pipeline: %s", old_id)
                    self._pipelines[old_id].stop()
                    del self._pipelines[old_id]

            # Add or update cameras
            for cam_id, cam_cfg in parsed.items():
                if cam_id in self._pipelines:
                    self._pipelines[cam_id].update_config(cam_cfg)
                else:
                    pipe = CameraPipeline(
                        config=cam_cfg,
                        yolo_weights_path=self.yolo_weights_path,
                        fire_detector=self.fire_detector,
                        vlm_client=self.vlm_client,
                    )
                    pipe.start()
                    self._pipelines[cam_id] = pipe

        self._last_mtime = mtime
        logger.info("Loaded config/cameras.json (%d camera(s), mtime=%.2f)", len(parsed), mtime)

    def get_pipeline(self, cam_id: str) -> CameraPipeline | None:
        with self._lock:
            return self._pipelines.get(cam_id)

    def get_all_status(self) -> dict[str, Any]:
        with self._lock:
            cams = [pipe.get_status() for pipe in self._pipelines.values()]
        return {
            "service": "safelens-yolo-worker",
            "yolo_device": YOLO_DEVICE,
            "detect_fps_target": DETECT_FPS,
            "stay_threshold_sec": STAY_THRESHOLD_SEC,
            "alert_cooldown_sec": ALERT_COOLDOWN_SEC,
            "fire_mode": self.fire_detector.mode,
            "vlm_enabled": VLM_ENABLED,
            "vlm_model": VLM_MODEL,
            "cameras": cams,
        }


manager: PipelineManager | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global manager
    manager = PipelineManager()
    manager.start()
    try:
        yield
    finally:
        if manager is not None:
            manager.stop()


app = FastAPI(title="SafeLens YOLO Worker", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/status")
async def get_status() -> dict[str, Any]:
    if manager is None:
        raise HTTPException(status_code=503, detail="Worker not initialized")
    return manager.get_all_status()


@app.get("/stream/{cam_id}")
async def stream_camera(cam_id: str) -> StreamingResponse:
    if manager is None:
        raise HTTPException(status_code=503, detail="Worker not initialized")
    pipe = manager.get_pipeline(cam_id)
    if pipe is None:
        raise HTTPException(status_code=404, detail=f"Camera '{cam_id}' not found")

    async def mjpeg_generator():
        frame_delay = 1.0 / STREAM_RENDER_FPS
        while True:
            jpeg_bytes = pipe.get_latest_jpeg()
            if jpeg_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg_bytes)).encode("ascii") + b"\r\n\r\n"
                    + jpeg_bytes
                    + b"\r\n"
                )
            await asyncio.sleep(frame_delay)

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.post("/trigger-test/{cam_id}")
async def trigger_test(
    cam_id: str,
    event_type: str = Query(default="fire", pattern="^(fire|zone_violation)$"),
    force_save: bool = Query(default=False),
) -> dict[str, Any]:
    if manager is None:
        raise HTTPException(status_code=503, detail="Worker not initialized")
    pipe = manager.get_pipeline(cam_id)
    if pipe is None:
        raise HTTPException(status_code=404, detail=f"Camera '{cam_id}' not found")

    result = await asyncio.to_thread(
        pipe.run_vlm_and_report,
        event_type=event_type,
        context_note=f"手动触发联调测试（event_type={event_type}）",
        force_save=force_save,
        source="manual_test",
    )
    if result.get("error") == "no_frame":
        raise HTTPException(status_code=400, detail=result.get("message", "No active video frame"))
    return result
