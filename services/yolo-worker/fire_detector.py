"""Fire and smoke pre-screening detector.

Supports two operating modes automatically:
1. Custom YOLO weights (when FIRE_MODEL_PATH exists): detects fire/smoke classes.
2. Heuristic fallback (when no custom fire weights are provided yet): detects
   high-brightness orange-red/yellow dynamically flickering flame regions so the
   MVP can be tested immediately with a lighter or fire video + VLM verification.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger("safelens.fire_detector")


@dataclass
class FireBox:
    bbox: tuple[int, int, int, int]
    label: str
    confidence: float


@dataclass
class FireEvaluationResult:
    boxes: list[FireBox] = field(default_factory=list)
    detected_this_frame: bool = False
    consecutive_hits: int = 0
    triggered: bool = False
    mode: str = "heuristic"


@dataclass
class _CameraFireState:
    prev_v: np.ndarray | None = None
    consecutive_hits: int = 0
    last_trigger_ts: float = 0.0
    alert_hold_until: float = 0.0


class FireDetector:
    """Thread-safe fire/smoke detector with 3-frame consecutive debounce and cooldown."""

    def __init__(
        self,
        fire_model_path: str,
        device: str = "cpu",
        consecutive_threshold: int = 3,
        cooldown_sec: float = 15.0,
        model_conf: float = 0.35,
    ) -> None:
        self.fire_model_path = fire_model_path
        self.device = device
        self.consecutive_threshold = max(1, int(consecutive_threshold))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.model_conf = float(model_conf)

        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._cam_states: dict[str, _CameraFireState] = {}
        self._model: Any = None
        self.mode: str = "heuristic"

        self._try_load_custom_model()

    def _try_load_custom_model(self) -> None:
        if self.fire_model_path and os.path.isfile(self.fire_model_path) and os.path.getsize(self.fire_model_path) > 0:
            try:
                from ultralytics import YOLO

                logger.info(
                    "Loading custom fire/smoke model from %s on device=%s",
                    self.fire_model_path,
                    self.device,
                )
                self._model = YOLO(self.fire_model_path)
                self.mode = "custom_model"
                logger.info("Custom fire/smoke YOLO model loaded successfully.")
            except Exception as exc:
                logger.warning(
                    "Failed to load custom fire model %s (%s); falling back to heuristic mode.",
                    self.fire_model_path,
                    exc,
                )
                self._model = None
                self.mode = "heuristic"
        else:
            logger.info(
                "Custom fire model not found at %s; using bright orange/yellow flicker heuristic + VLM verification.",
                self.fire_model_path,
            )
            self._model = None
            self.mode = "heuristic"

    def _get_state(self, cam_id: str) -> _CameraFireState:
        with self._lock:
            state = self._cam_states.get(cam_id)
            if state is None:
                state = _CameraFireState()
                self._cam_states[cam_id] = state
            return state

    def mark_triggered(self, cam_id: str, now: float | None = None) -> None:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            state = self._cam_states.setdefault(cam_id, _CameraFireState())
            state.last_trigger_ts = ts
            state.alert_hold_until = max(state.alert_hold_until, ts + 6.0)

    def is_alert_held(self, cam_id: str, now: float | None = None) -> bool:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            state = self._cam_states.get(cam_id)
            return bool(state and ts < state.alert_hold_until)

    def _detect_custom_model(self, frame_bgr: np.ndarray) -> list[FireBox]:
        boxes: list[FireBox] = []
        with self._model_lock:
            results = self._model.predict(
                frame_bgr,
                device=self.device,
                conf=self.model_conf,
                verbose=False,
            )
        if not results:
            return boxes

        res = results[0]
        names = getattr(res, "names", {}) or {}
        if res.boxes is None:
            return boxes

        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = str(names.get(cls_id, f"class_{cls_id}")).lower()
            # Keep all detections for dedicated fire/smoke weights, preferring fire/smoke labels
            if any(k in label for k in ("fire", "flame", "smoke")) or len(names) <= 3:
                x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
                boxes.append(FireBox(bbox=(x1, y1, x2, y2), label=label, confidence=conf))
        return boxes

    def _detect_heuristic(self, cam_id: str, frame_bgr: np.ndarray) -> list[FireBox]:
        """Detect bright orange-red/yellow regions that flicker across frames."""
        orig_h, orig_w = frame_bgr.shape[:2]
        target_w = 480
        scale = target_w / float(orig_w) if orig_w > target_w else 1.0
        if scale < 1.0:
            small_h = max(1, int(round(orig_h * scale)))
            small = cv2.resize(frame_bgr, (target_w, small_h), interpolation=cv2.INTER_AREA)
        else:
            small = frame_bgr
            small_h, target_w = orig_h, orig_w

        blurred = cv2.GaussianBlur(small, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        b_ch, g_ch, r_ch = cv2.split(blurred)

        # Vivid orange-red / golden flame halo (stricter saturation & R-G-B separation to avoid warm ceiling lamps)
        orange_mask = (
            ((h_ch <= 28) | (h_ch >= 170))
            & (s_ch >= 130)
            & (v_ch >= 200)
            & (r_ch >= 215)
            & (r_ch.astype(np.int16) - g_ch.astype(np.int16) >= 15)
            & (r_ch.astype(np.int16) - b_ch.astype(np.int16) >= 85)
        )

        # High-brightness yellow-white flame core
        core_mask = (
            (h_ch <= 34)
            & (s_ch >= 55)
            & (v_ch >= 242)
            & (r_ch >= 240)
            & (g_ch >= 195)
            & (r_ch.astype(np.int16) - b_ch.astype(np.int16) >= 60)
        )

        combined = (orange_mask | core_mask).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.dilate(cleaned, kernel, iterations=2)

        state = self._get_state(cam_id)
        prev_v = state.prev_v
        state.prev_v = v_ch.copy()

        if prev_v is None or prev_v.shape != v_ch.shape:
            return []

        diff_v = cv2.absdiff(v_ch, prev_v)
        flicker_mask = diff_v >= 12

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(120, int(0.0008 * target_w * small_h))

        boxes: list[FireBox] = []
        inv_scale = 1.0 / scale

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            roi_mask = cleaned[y : y + h, x : x + w] > 0
            mask_pixels = int(np.count_nonzero(roi_mask))
            if mask_pixels <= 0:
                continue

            # Require genuine orange-red flame presence (avoid pure white/warm ceiling lamps)
            orange_ratio = float(np.count_nonzero(orange_mask[y : y + h, x : x + w] & roi_mask)) / mask_pixels
            if orange_ratio < 0.25:
                continue

            # Require dynamic temporal flickering (reject static orange walls/lights/TVs)
            roi_diff = diff_v[y : y + h, x : x + w][roi_mask]
            flicker_ratio = float(np.count_nonzero(flicker_mask[y : y + h, x : x + w] & roi_mask)) / mask_pixels
            mean_diff = float(np.mean(roi_diff)) if roi_diff.size else 0.0

            if flicker_ratio < 0.18 and mean_diff < 9.0:
                continue

            mean_v = float(np.mean(v_ch[y : y + h, x : x + w][roi_mask])) / 255.0
            conf = min(0.92, max(0.45, 0.35 + 0.30 * mean_v + 0.25 * min(1.0, flicker_ratio * 2.5) + 0.15 * min(1.0, orange_ratio)))

            ox1 = max(0, int(round(x * inv_scale)))
            oy1 = max(0, int(round(y * inv_scale)))
            ox2 = min(orig_w - 1, int(round((x + w) * inv_scale)))
            oy2 = min(orig_h - 1, int(round((y + h) * inv_scale)))

            boxes.append(FireBox(bbox=(ox1, oy1, ox2, oy2), label="fire_candidate", confidence=round(conf, 2)))

        # Sort by confidence descending and keep top 5 candidates
        boxes.sort(key=lambda b: b.confidence, reverse=True)
        return boxes[:5]

    def evaluate(
        self,
        cam_id: str,
        frame_bgr: np.ndarray,
        now: float | None = None,
    ) -> FireEvaluationResult:
        ts = now if now is not None else time.monotonic()

        if self._model is not None and self.mode == "custom_model":
            boxes = self._detect_custom_model(frame_bgr)
        else:
            boxes = self._detect_heuristic(cam_id, frame_bgr)

        detected = len(boxes) > 0
        with self._lock:
            state = self._cam_states.setdefault(cam_id, _CameraFireState())
            if detected:
                state.consecutive_hits += 1
            else:
                state.consecutive_hits = 0

            hits = state.consecutive_hits
            cooldown_ready = (ts - state.last_trigger_ts) >= self.cooldown_sec
            triggered = detected and hits >= self.consecutive_threshold and cooldown_ready

        return FireEvaluationResult(
            boxes=boxes,
            detected_this_frame=detected,
            consecutive_hits=hits,
            triggered=triggered,
            mode=self.mode,
        )
