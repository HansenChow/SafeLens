"""ROI polygon intrusion rules, stay-time debounce, and alert cooldown management."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from shapely.geometry import Point, Polygon, box as shapely_box


@dataclass
class PersonTrackState:
    track_id: int
    bbox: tuple[int, int, int, int]
    foot_point: tuple[int, int]
    confidence: float
    in_roi: bool
    stay_sec: float
    has_phone_nearby: bool = False
    exceeds_threshold: bool = False


@dataclass
class PhoneDetection:
    bbox: tuple[int, int, int, int]
    confidence: float


@dataclass
class ZoneEvaluationResult:
    persons: list[PersonTrackState] = field(default_factory=list)
    phones: list[PhoneDetection] = field(default_factory=list)
    polygon_px: list[tuple[int, int]] = field(default_factory=list)
    any_in_roi: bool = False
    alert_active: bool = False
    trigger_candidates: list[PersonTrackState] = field(default_factory=list)


class ROIRuleEngine:
    """Evaluates person foot-points against a normalized polygonal ROI with debounce & cooldown."""

    def __init__(
        self,
        roi_polygon: Sequence[Sequence[float]],
        stay_threshold_sec: float = 2.0,
        cooldown_sec: float = 15.0,
        disappear_grace_sec: float = 2.5,
        alert_visual_hold_sec: float = 5.0,
        match_mode: str = "foot_point",
    ) -> None:
        self._lock = threading.Lock()
        self._roi_norm: list[tuple[float, float]] = self._normalize_points(roi_polygon)
        self.stay_threshold_sec = max(0.0, float(stay_threshold_sec))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.disappear_grace_sec = max(0.2, float(disappear_grace_sec))
        self.alert_visual_hold_sec = max(1.0, float(alert_visual_hold_sec))
        self._match_mode: str = match_mode if match_mode in {"foot_point", "bbox_overlap"} else "foot_point"

        self._enter_ts: dict[int, float] = {}
        self._last_in_roi_ts: dict[int, float] = {}
        self._last_seen_ts: dict[int, float] = {}
        self._track_last_trigger_ts: dict[int, float] = {}
        self._cam_last_trigger_ts: float = 0.0
        self._alert_hold_until: float = 0.0

    @staticmethod
    def _normalize_points(points: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
        cleaned: list[tuple[float, float]] = []
        for pt in points or []:
            if len(pt) >= 2:
                x = min(1.0, max(0.0, float(pt[0])))
                y = min(1.0, max(0.0, float(pt[1])))
                cleaned.append((x, y))
        return cleaned

    def update_polygon(self, roi_polygon: Sequence[Sequence[float]], match_mode: str | None = None) -> None:
        new_norm = self._normalize_points(roi_polygon)
        with self._lock:
            changed = new_norm != self._roi_norm
            if changed:
                self._roi_norm = new_norm
            if match_mode in {"foot_point", "bbox_overlap"} and match_mode != self._match_mode:
                self._match_mode = match_mode
                changed = True
            if changed:
                self._enter_ts.clear()
                self._last_in_roi_ts.clear()

    def get_polygon_px(self, frame_w: int, frame_h: int) -> list[tuple[int, int]]:
        with self._lock:
            pts = list(self._roi_norm)
        return [(int(round(x * frame_w)), int(round(y * frame_h))) for x, y in pts]

    def _build_polygon(self, pts_px: list[tuple[int, int]]) -> Polygon | None:
        if len(pts_px) < 3:
            return None
        poly = Polygon(pts_px)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area <= 1.0:
            return None
        return poly

    @staticmethod
    def _is_phone_near_person(
        person_bbox: tuple[int, int, int, int],
        phones: list[PhoneDetection],
        margin: int = 35,
    ) -> bool:
        px1, py1, px2, py2 = person_bbox
        for phone in phones:
            bx1, by1, bx2, by2 = phone.bbox
            cx = (bx1 + bx2) / 2.0
            cy = (by1 + by2) / 2.0
            if (px1 - margin) <= cx <= (px2 + margin) and (py1 - margin) <= cy <= (py2 + margin):
                return True
        return False

    def mark_triggered(self, track_ids: Iterable[int], now: float | None = None) -> None:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            self._cam_last_trigger_ts = ts
            self._alert_hold_until = max(self._alert_hold_until, ts + self.alert_visual_hold_sec)
            for tid in track_ids:
                self._track_last_trigger_ts[int(tid)] = ts

    def mark_confirmed_alert(self, now: float | None = None) -> None:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            self._alert_hold_until = max(self._alert_hold_until, ts + self.alert_visual_hold_sec)

    def shorten_cooldown_after_dismiss(self, recheck_sec: float = 4.0, now: float | None = None) -> None:
        """When VLM judges a person inside ROI as not violating yet, re-check sooner than full alert cooldown."""
        ts = now if now is not None else time.monotonic()
        effective_recheck = min(self.cooldown_sec, max(2.0, float(recheck_sec)))
        adjusted_last_ts = ts - (self.cooldown_sec - effective_recheck)
        with self._lock:
            self._cam_last_trigger_ts = min(self._cam_last_trigger_ts, adjusted_last_ts)
            for tid in list(self._track_last_trigger_ts.keys()):
                self._track_last_trigger_ts[tid] = min(self._track_last_trigger_ts[tid], adjusted_last_ts)

    def _check_person_in_roi(
        self,
        poly: Polygon | None,
        bbox: tuple[int, int, int, int],
        foot_pt: tuple[int, int],
    ) -> bool:
        if poly is None:
            return False
        if self._match_mode == "bbox_overlap":
            x1, y1, x2, y2 = bbox
            pbox = shapely_box(x1, y1, x2, y2)
            if pbox.area <= 1.0:
                return bool(poly.covers(Point(foot_pt[0], foot_pt[1])))
            overlap_ratio = pbox.intersection(poly).area / pbox.area
            return overlap_ratio >= 0.25
        return bool(poly.covers(Point(foot_pt[0], foot_pt[1])))

    def evaluate(
        self,
        persons_raw: Sequence[tuple[int, int, int, int, int, float]],
        phones_raw: Sequence[tuple[int, int, int, int, float]],
        frame_w: int,
        frame_h: int,
        now: float | None = None,
    ) -> ZoneEvaluationResult:
        """
        Evaluate tracked person detections against the ROI polygon.

        persons_raw: sequence of (track_id, x1, y1, x2, y2, confidence)
        phones_raw:  sequence of (x1, y1, x2, y2, confidence)
        """
        ts = now if now is not None else time.monotonic()
        phones = [
            PhoneDetection(bbox=(int(x1), int(y1), int(x2), int(y2)), confidence=float(conf))
            for x1, y1, x2, y2, conf in phones_raw
        ]

        with self._lock:
            polygon_px = [
                (int(round(x * frame_w)), int(round(y * frame_h))) for x, y in self._roi_norm
            ]
            poly = self._build_polygon(polygon_px)

            person_states: list[PersonTrackState] = []
            trigger_candidates: list[PersonTrackState] = []
            any_in_roi = False
            any_exceeds = False

            cam_ready = (ts - self._cam_last_trigger_ts) >= self.cooldown_sec

            for track_id, x1, y1, x2, y2, conf in persons_raw:
                tid = int(track_id)
                bbox = (int(x1), int(y1), int(x2), int(y2))
                fx = int(round((x1 + x2) / 2.0))
                fy = int(round(y2))
                foot_pt = (fx, fy)
                self._last_seen_ts[tid] = ts

                in_roi = self._check_person_in_roi(poly, bbox, foot_pt)
                stay_sec = 0.0

                if in_roi:
                    any_in_roi = True
                    last_in = self._last_in_roi_ts.get(tid)
                    if tid not in self._enter_ts or (
                        last_in is not None and (ts - last_in) > self.disappear_grace_sec
                    ):
                        self._enter_ts[tid] = ts
                    self._last_in_roi_ts[tid] = ts
                    stay_sec = max(0.0, ts - self._enter_ts[tid])
                else:
                    last_in = self._last_in_roi_ts.get(tid)
                    if last_in is not None and (ts - last_in) > self.disappear_grace_sec:
                        self._enter_ts.pop(tid, None)
                        self._last_in_roi_ts.pop(tid, None)

                has_phone = self._is_phone_near_person(bbox, phones)
                exceeds = in_roi and stay_sec >= self.stay_threshold_sec
                if exceeds:
                    any_exceeds = True

                state = PersonTrackState(
                    track_id=tid,
                    bbox=bbox,
                    foot_point=foot_pt,
                    confidence=float(conf),
                    in_roi=in_roi,
                    stay_sec=stay_sec,
                    has_phone_nearby=has_phone,
                    exceeds_threshold=exceeds,
                )
                person_states.append(state)

                if exceeds and cam_ready:
                    track_last = self._track_last_trigger_ts.get(tid, 0.0)
                    if (ts - track_last) >= self.cooldown_sec:
                        trigger_candidates.append(state)

            # Prune expired track records to avoid unbounded growth
            stale_ids = [
                tid for tid, last_seen in self._last_seen_ts.items() if (ts - last_seen) > 15.0
            ]
            for tid in stale_ids:
                self._last_seen_ts.pop(tid, None)
                self._enter_ts.pop(tid, None)
                self._last_in_roi_ts.pop(tid, None)
                self._track_last_trigger_ts.pop(tid, None)

            alert_active = any_exceeds or (ts < self._alert_hold_until)

            return ZoneEvaluationResult(
                persons=person_states,
                phones=phones,
                polygon_px=polygon_px,
                any_in_roi=any_in_roi,
                alert_active=alert_active,
                trigger_candidates=trigger_candidates,
            )
