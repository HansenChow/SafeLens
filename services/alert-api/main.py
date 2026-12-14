"""SafeLens Alert API & Dashboard Backend (FastAPI + SQLite)."""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from db import AlertDatabase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("safelens.alert_api")

CONFIG_PATH = Path(os.getenv("CONFIG_PATH", "/app/config/cameras.json"))
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", "/app/storage"))
DB_PATH = os.getenv("DB_PATH", str(STORAGE_DIR / "alerts.db"))
YOLO_WORKER_URL = os.getenv("YOLO_WORKER_URL", "http://yolo-worker:8001").rstrip("/")

VLM_ENABLED = os.getenv("VLM_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
VLM_BASE_URL = os.getenv("VLM_BASE_URL", "http://host.docker.internal:11434/v1").rstrip("/")
VLM_API_KEY = os.getenv("VLM_API_KEY", "ollama").strip()
VLM_MODEL = os.getenv("VLM_MODEL", "qwen3-vl:8b-instruct").strip()
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "").strip()

STATIC_DIR = Path(__file__).parent / "static"

# Ensure required runtime directories exist before StaticFiles mount
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
(STORAGE_DIR / "alerts").mkdir(parents=True, exist_ok=True)

db = AlertDatabase(DB_PATH)
_config_lock = threading.Lock()


class CameraUpdatePayload(BaseModel):
    name: str | None = None
    rtsp_url: str | None = None
    enabled: bool | None = None
    roi_polygon: list[list[float]] | None = None
    roi_match_mode: str | None = Field(default=None, pattern="^(foot_point|bbox_overlap)$")
    violation_rule: str | None = None
    enable_fire_detect: bool | None = None

    @field_validator("roi_polygon")
    @classmethod
    def validate_polygon(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        if value is None:
            return None
        if len(value) < 3:
            raise ValueError("roi_polygon must contain at least 3 vertices")
        cleaned: list[list[float]] = []
        for pt in value:
            if len(pt) != 2:
                raise ValueError("Each polygon vertex must have [x, y] coordinates")
            x = round(min(1.0, max(0.0, float(pt[0]))), 4)
            y = round(min(1.0, max(0.0, float(pt[1]))), 4)
            cleaned.append([x, y])
        return cleaned


class AlertCreatePayload(BaseModel):
    camera_id: str = Field(..., min_length=1)
    camera_name: str = ""
    event_type: str = Field(..., pattern="^(zone_violation|fire)$")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    description: str = ""
    confirmed: bool = True
    image_path: str | None = None
    video_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None


def _read_cameras_file() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {"cameras": []}
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "cameras" not in data:
        return {"cameras": []}
    return data


def _write_cameras_file(data: dict[str, Any]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = CONFIG_PATH.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, CONFIG_PATH)


async def _send_webhook(alert_data: dict[str, Any]) -> None:
    if not ALERT_WEBHOOK_URL:
        return
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(ALERT_WEBHOOK_URL, json=alert_data)
            resp.raise_for_status()
        logger.info("Webhook delivered successfully to %s (alert_id=%s)", ALERT_WEBHOOK_URL, alert_data.get("id"))
    except Exception as exc:
        logger.warning("Webhook delivery failed (%s): %s", ALERT_WEBHOOK_URL, exc)


app = FastAPI(title="SafeLens Alert API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/cameras")
async def get_cameras() -> dict[str, Any]:
    with _config_lock:
        return _read_cameras_file()


@app.put("/api/cameras/{cam_id}")
async def update_camera(cam_id: str, payload: CameraUpdatePayload) -> dict[str, Any]:
    with _config_lock:
        data = _read_cameras_file()
        cameras = data.get("cameras", [])
        target = next((c for c in cameras if c.get("id") == cam_id), None)
        if target is None:
            raise HTTPException(status_code=404, detail=f"Camera '{cam_id}' not found")

        updates = payload.model_dump(exclude_none=True)
        for key, value in updates.items():
            target[key] = value

        _write_cameras_file(data)
        logger.info("Updated camera '%s' config (keys=%s)", cam_id, list(updates.keys()))
        return {"status": "ok", "camera": target}


@app.post("/api/alerts")
async def create_alert(
    payload: AlertCreatePayload,
    background_tasks: BackgroundTasks,
) -> dict[str, Any]:
    record = db.insert_alert(
        camera_id=payload.camera_id,
        camera_name=payload.camera_name,
        event_type=payload.event_type,
        confidence=payload.confidence,
        description=payload.description,
        confirmed=payload.confirmed,
        image_path=payload.image_path,
        video_path=payload.video_path,
        metadata=payload.metadata,
        created_at=payload.created_at,
    )
    if ALERT_WEBHOOK_URL:
        background_tasks.add_task(_send_webhook, record)
    return record


@app.get("/api/alerts")
async def list_alerts(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    camera_id: str | None = Query(default=None),
    event_type: str | None = Query(default=None),
) -> dict[str, Any]:
    return db.list_alerts(
        page=page,
        page_size=page_size,
        camera_id=camera_id,
        event_type=event_type,
    )


@app.post("/api/trigger-test/{cam_id}")
async def proxy_trigger_test(
    cam_id: str,
    event_type: str = Query(default="fire", pattern="^(fire|zone_violation)$"),
    force_save: bool = Query(default=False),
) -> dict[str, Any]:
    """Convenience proxy so the web UI can trigger VLM test verification on same origin."""
    url = f"{YOLO_WORKER_URL}/trigger-test/{cam_id}"
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                url,
                params={"event_type": event_type, "force_save": str(force_save).lower()},
            )
            if resp.status_code >= 400:
                detail = resp.text
                try:
                    detail = resp.json().get("detail", detail)
                except Exception:
                    pass
                raise HTTPException(status_code=resp.status_code, detail=detail)
            return resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to trigger test on yolo-worker: %s", exc)
        raise HTTPException(status_code=502, detail=f"无法连接视觉工作节点 yolo-worker: {exc}")


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    yolo_info: dict[str, Any] = {"reachable": False, "cameras": [], "error": None}
    vlm_info: dict[str, Any] = {
        "enabled": VLM_ENABLED,
        "reachable": False,
        "base_url": VLM_BASE_URL,
        "configured_model": VLM_MODEL,
        "model_ready": False,
        "available_models": [],
        "error": None,
    }

    async with httpx.AsyncClient(timeout=3.5) as client:
        # 1. Check yolo-worker status
        try:
            r_yolo = await client.get(f"{YOLO_WORKER_URL}/status")
            r_yolo.raise_for_status()
            data = r_yolo.json()
            yolo_info["reachable"] = True
            yolo_info.update(data)
        except Exception as exc:
            yolo_info["error"] = str(exc)

        # 2. Check VLM / Ollama /v1/models connectivity
        if VLM_ENABLED:
            try:
                headers = {"Authorization": f"Bearer {VLM_API_KEY}"} if VLM_API_KEY else {}
                r_vlm = await client.get(f"{VLM_BASE_URL}/models", headers=headers)
                r_vlm.raise_for_status()
                vlm_data = r_vlm.json()
                models_list = [
                    str(item.get("id", ""))
                    for item in vlm_data.get("data", [])
                    if isinstance(item, dict) and item.get("id")
                ]
                vlm_info["reachable"] = True
                vlm_info["available_models"] = models_list
                vlm_info["model_ready"] = any(
                    m == VLM_MODEL or m.startswith(f"{VLM_MODEL}:") or VLM_MODEL in m
                    for m in models_list
                )
            except Exception as exc:
                vlm_info["error"] = str(exc)

    overall = "ok" if yolo_info["reachable"] and (not VLM_ENABLED or vlm_info["reachable"]) else "degraded"
    return {
        "service": "safelens-alert-api",
        "status": overall,
        "yolo_worker": yolo_info,
        "vlm": vlm_info,
    }


# Static mounts: alert evidence files & dashboard frontend
app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
