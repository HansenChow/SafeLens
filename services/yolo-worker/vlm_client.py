"""OpenAI-compatible Vision Language Model (VLM) verification client.

Works seamlessly with macOS host Ollama (qwen2.5vl:7b via http://host.docker.internal:11434/v1)
and production Linux/NVIDIA vLLM servers without code changes.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import httpx
import numpy as np

logger = logging.getLogger("safelens.vlm_client")

ZONE_VIOLATION_SYSTEM_PROMPT = """你是工厂视觉安全监控系统 SafeLens 的资深安全复核专家。
你会收到按时间先后顺序排列的 3 张监控关键帧（画面中已用多边形线框标出“禁区”范围）。
请严格结合给定的【禁区违规规则】，仔细对比连续 3 帧中人员的位置与动作，判断人员是否真正构成违规行为。

复核要求：
1. 仔细区分“真实违规”（例如在禁区内玩手机、举手攀爬、翻越设备、长时间逗留等）与“误检/正常短暂路过”。
2. 若画面中仅有人影边缘掠过、明显不在禁区内或未出现违规动作，应返回 confirmed: false。
3. 请严格只输出一个合法 JSON 对象，不要输出任何额外说明或 Markdown 标记，格式如下：
{
  "confirmed": true,
  "event_type": "zone_violation",
  "confidence": 0.92,
  "description": "用简洁准确的中文说明你在连续画面中观察到的具体违规行为或排除原因"
}"""

FIRE_SYSTEM_PROMPT = """你是工厂消防安全视觉监控系统 SafeLens 的火灾复核专家。
你会收到按时间先后顺序排列的 3 张监控关键帧。
请仔细鉴别画面中是否出现了真实的明火火焰或浓烟（包括测试阶段展示的打火机明火或清晰的火焰燃烧画面）。

复核要求：
1. 必须严格鉴别并排除常见工厂与室内干扰源：电焊火花、反光背心、橘红色灯光/警示灯、水蒸气、夕阳光斑、普通红色或橙色衣物/墙面。
2. 只有在连续画面中确认为真实明火火焰（有明显火焰形态/动态燃烧特征）或真实浓烟时，才返回 confirmed: true；若属于上述干扰源或画面正常无火情，必须返回 confirmed: false。
3. 请严格只输出一个合法 JSON 对象，不要输出任何额外说明或 Markdown 标记，格式如下：
{
  "confirmed": true,
  "event_type": "fire",
  "confidence": 0.95,
  "description": "用简洁准确的中文说明确认火情的具体特征，或说明排除误报的依据"
}"""


@dataclass
class VLMVerificationResult:
    confirmed: bool
    event_type: str
    confidence: float
    description: str
    raw_response: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "confirmed": self.confirmed,
            "event_type": self.event_type,
            "confidence": round(self.confidence, 3),
            "description": self.description,
            "error": self.error,
        }


class VLMClient:
    """Calls OpenAI-compatible /chat/completions endpoints with 3 keyframes."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        enabled: bool = True,
        timeout_sec: float = 90.0,
        target_width: int = 640,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "ollama"
        self.model = model
        self.enabled = enabled
        self.timeout_sec = timeout_sec
        self.target_width = target_width

    def _encode_frame_b64(self, frame_bgr: np.ndarray) -> str:
        h, w = frame_bgr.shape[:2]
        if w > self.target_width:
            scale = self.target_width / float(w)
            resized = cv2.resize(
                frame_bgr,
                (self.target_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = frame_bgr
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise ValueError("Failed to JPEG-encode frame for VLM verification.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _extract_json_payload(text: str) -> dict[str, Any] | None:
        cleaned = text.strip()
        # Remove ```json ... ``` or ``` ... ``` fences
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        # Direct JSON parse
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # Fallback: extract first balanced {...} object from text
        start = cleaned.find("{")
        if start == -1:
            return None
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = cleaned[start : idx + 1]
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
        return None

    @staticmethod
    def _coerce_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "y", "是"}
        return False

    def verify(
        self,
        event_type: str,
        frames_bgr: Sequence[np.ndarray],
        violation_rule: str = "",
        context_note: str = "",
    ) -> VLMVerificationResult:
        normalized_event = "fire" if event_type == "fire" else "zone_violation"

        if not self.enabled:
            desc = (
                "VLM二次复核已关闭（直通模式）：检测到疑似火情告警。"
                if normalized_event == "fire"
                else f"VLM二次复核已关闭（直通模式）：检测到人员在禁区停留超时（规则：{violation_rule}）。"
            )
            return VLMVerificationResult(
                confirmed=True,
                event_type=normalized_event,
                confidence=0.80,
                description=desc,
            )

        if not frames_bgr:
            return VLMVerificationResult(
                confirmed=False,
                event_type=normalized_event,
                confidence=0.0,
                description="缺少可供复核的监控图像帧。",
                error="no_frames",
            )

        # Ensure exactly 3 keyframes (pad if fewer, sample evenly if more)
        selected: list[np.ndarray] = list(frames_bgr)
        if len(selected) > 3:
            idxs = [0, len(selected) // 2, len(selected) - 1]
            selected = [selected[i] for i in idxs]
        while len(selected) < 3:
            selected.append(selected[-1])

        if normalized_event == "fire":
            system_prompt = FIRE_SYSTEM_PROMPT
            user_text = (
                "以下是按时间顺序截取的 3 张工厂监控画面，请判断是否存在真实明火或浓烟，并排除电焊火花、反光背心、橘红灯光与水蒸气等干扰。"
            )
        else:
            system_prompt = ZONE_VIOLATION_SYSTEM_PROMPT
            rule_text = violation_rule.strip() or "人员禁止在禁区内长时间滞留或违规操作"
            user_text = (
                f"【当前摄像头禁区违规规则】：{rule_text}\n"
                "以下是按时间顺序截取的 3 张监控画面（多边形框为禁区边界），请判断人员是否真正违反了上述规则。"
            )

        if context_note:
            user_text += f"\n【初筛上下文】：{context_note}"

        content_parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for frame in selected:
            b64_img = self._encode_frame_b64(frame)
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                }
            )

        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 300,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content_parts},
            ],
        }

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            logger.error("VLM request timed out (%s): %s", url, exc)
            return VLMVerificationResult(
                confirmed=False,
                event_type=normalized_event,
                confidence=0.0,
                description="VLM复核请求超时，请检查宿主机 Ollama 负载或模型状态。",
                error=f"timeout: {exc}",
            )
        except Exception as exc:
            logger.error("VLM request failed (%s): %s", url, exc)
            return VLMVerificationResult(
                confirmed=False,
                event_type=normalized_event,
                confidence=0.0,
                description=f"无法连接 VLM 服务（{self.base_url}），请确认宿主机 Ollama 及模型 {self.model} 已就绪。",
                error=str(exc),
            )

        raw_content = ""
        try:
            raw_content = str(data["choices"][0]["message"]["content"])
        except Exception:
            raw_content = json.dumps(data, ensure_ascii=False)

        parsed = self._extract_json_payload(raw_content)
        if not parsed:
            logger.warning("Failed to parse VLM JSON output: %s", raw_content[:300])
            return VLMVerificationResult(
                confirmed=False,
                event_type=normalized_event,
                confidence=0.0,
                description=f"VLM 返回格式无法解析，原始输出：{raw_content[:160]}",
                raw_response=raw_content,
                error="json_parse_error",
            )

        confirmed = self._coerce_bool(parsed.get("confirmed", False))
        returned_type = str(parsed.get("event_type", normalized_event)).strip()
        if returned_type not in {"zone_violation", "fire"}:
            returned_type = normalized_event

        try:
            confidence = float(parsed.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = min(1.0, max(0.0, confidence))

        description = str(parsed.get("description", "")).strip()
        if not description:
            description = (
                "VLM 确认触发安全告警。" if confirmed else "VLM 复核后判定为正常画面或误检。"
            )

        return VLMVerificationResult(
            confirmed=confirmed,
            event_type=returned_type,
            confidence=confidence,
            description=description,
            raw_response=raw_content,
        )
