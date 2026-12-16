from __future__ import annotations

import math
from pathlib import Path

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import ValidationError
from app.core.ids import new_id
from app.core.models import ClassLabel, Dataset
from app.core.schemas import BBox, OBB
from app.core.storage import Storage
from app.dataset.annotation.geometry import validate_bbox, validate_obb, validate_polygon
from app.dataset.images import get_image
from app.settings.service import SettingsService
from app.vlm.schemas import (
    VlmConnectionTestRequest,
    VlmConnectionTestResult,
    VlmPredictRequest,
    VlmPredictResponse,
    VlmProposal,
)

# Ultralytics Platform's hosted VLM models. Keep this list small and explicit:
# the value is sent to the cloud service, never used to load local weights.
SUPPORTED_MODELS = frozenset(
    {
        "vlm-2b",
        "vlm-4b",
        "nemotron",
        "moondream",
        "wevisone",
        "lens",
        "florence2",
        "owlv2",
        "yoloe26x",
        "groundingdino",
    }
)

_MAX_IMAGE_BYTES = 4_500_000  # documented 4.5 MB per-image limit


def _error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        for key in ("error", "message", "detail"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return f"Ultralytics Platform 返回 HTTP {response.status_code}。"


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


class VlmService:
    """Cloud VLM proposals for a single managed image, review-only by design."""

    def __init__(self, storage: Storage, settings: Settings) -> None:
        self.storage = storage
        self.settings = settings

    # --- settings ---------------------------------------------------------

    def _settings(self) -> SettingsService:
        return SettingsService(self.settings)

    def test_connection(self, payload: VlmConnectionTestRequest) -> VlmConnectionTestResult:
        current = self._settings().get_vlm_settings_internal()
        api_base = (payload.api_base or current.api_base or "").strip().rstrip("/")
        if not api_base:
            return VlmConnectionTestResult(ok=False, message="请填写接口地址，例如 https://api.ultralytics.com。", code="missing_api_base")
        api_key = (payload.api_key or "").strip() or current.api_key.strip()
        if not api_key:
            return VlmConnectionTestResult(ok=False, message="请先填写 Ultralytics Platform API Key。", code="missing_api_key")
        url = f"{api_base}/v1/account/summary"
        headers = {"Authorization": f"Bearer {api_key}"}
        try:
            with httpx.Client(timeout=httpx.Timeout(payload.timeout_seconds), trust_env=False) as client:
                response = client.get(url, headers=headers)
        except httpx.TimeoutException:
            return VlmConnectionTestResult(ok=False, message="连接超时，请检查网络或接口地址。", code="timeout")
        except httpx.HTTPError as exc:
            return VlmConnectionTestResult(ok=False, message=f"连接失败：{exc}", code="connect_error")
        if response.status_code == 200:
            return VlmConnectionTestResult(ok=True, message="连接成功，API Key 可用。", http_status=200)
        if response.status_code in (401, 403):
            return VlmConnectionTestResult(ok=False, message="API Key 无效或已过期。", code="invalid_key", http_status=response.status_code)
        return VlmConnectionTestResult(
            ok=False,
            message=_error_message(response),
            code="http_error",
            http_status=response.status_code,
        )

    # --- suggestions ------------------------------------------------------

    def predict(self, session: Session, request: VlmPredictRequest) -> VlmPredictResponse:
        image = get_image(session, request.image_id)
        dataset = session.get(Dataset, image.dataset_id)
        if dataset is None:
            raise ValidationError("dataset_not_found", "图片所属数据集不存在。")
        expected = {"detect": "bbox", "segment": "polygon", "obb": "obb"}[request.task]
        if request.task == "detect" and dataset.task_type != "detect":
            raise ValidationError("vlm_task_mismatch", "VLM 检测建议只能用于 detect 数据集。")
        if request.task == "segment" and dataset.task_type != "segment":
            raise ValidationError("vlm_task_mismatch", "VLM 分割建议只能用于 segment 数据集。")
        if request.task == "obb" and dataset.task_type != "obb":
            raise ValidationError("vlm_task_mismatch", "VLM 旋转框建议只能用于 obb 数据集。")

        class_labels = list(
            session.scalars(select(ClassLabel).where(ClassLabel.dataset_id == dataset.id).order_by(ClassLabel.class_index))
        )
        by_name: dict[str, ClassLabel] = {label.name.strip().lower(): label for label in class_labels}
        if not class_labels:
            raise ValidationError("vlm_no_classes", "请先为数据集添加类别，再使用 VLM 智能标注。")

        requested = [name.strip() for name in request.classes if name.strip()]
        if not requested:
            requested = [label.name for label in class_labels]
        # Only ask the cloud for classes that exist locally; unknown names are
        # skipped rather than guessed, so a suggestion always maps to a real class.
        ask: list[str] = []
        for name in requested:
            label = by_name.get(name.lower())
            if label is not None and label.name not in ask:
                ask.append(label.name)
        if not ask:
            raise ValidationError("vlm_classes_not_matched", "所选类别在数据集中不存在。")

        config = self._settings().get_vlm_settings_internal()
        if not config.enabled:
            raise ValidationError("vlm_disabled", "VLM 智能标注已在设置中关闭。")
        if not config.api_key:
            raise ValidationError("vlm_api_key_missing", "请先在设置中填写 Ultralytics Platform API Key。")

        model = (request.model or config.model or "vlm-4b").strip()
        if model not in SUPPORTED_MODELS:
            raise ValidationError("vlm_model_unsupported", f"不支持的 VLM 模型：{model}。")

        path = self.storage.image_path(image.dataset_id, image.storage_name)
        if not path.is_file():
            raise ValidationError("image_file_missing", "受管图片文件不存在。")
        if path.stat().st_size > _MAX_IMAGE_BYTES:
            raise ValidationError("vlm_image_too_large", "图片超过 Ultralytics Platform 的 4.5 MB 上限，请压缩后再试。")

        results = self._call_platform(config, model, request.task, ask, path)
        proposals, raw_count, unmatched = self._to_proposals(results, request.task, by_name, image.width, image.height, expected)

        return VlmPredictResponse(
            image_id=image.id,
            task=request.task,
            model=model,
            proposals=proposals,
            requested_classes=ask,
            raw_count=raw_count,
            unmatched_count=unmatched,
        )

    def _call_platform(self, config, model: str, task: str, classes: list[str], path: Path) -> list[dict]:
        url = f"{config.api_base.rstrip('/')}/v1/predict"
        headers = {"Authorization": f"Bearer {config.api_key}"}
        # The API accepts one `classes` field with comma-separated names,
        # which httpx multipart encodes reliably as a plain string.
        data = {"model": model, "task": task, "classes": ",".join(classes)}
        try:
            with path.open("rb") as handle:
                files = {"file": (path.name, handle, "application/octet-stream")}
                with httpx.Client(timeout=httpx.Timeout(config.timeout_seconds), trust_env=False) as client:
                    response = client.post(url, headers=headers, data=data, files=files)
        except httpx.TimeoutException as exc:
            raise ValidationError("vlm_timeout", "VLM 请求超时，请稍后重试。") from exc
        except httpx.HTTPError as exc:
            raise ValidationError("vlm_connect_error", f"无法连接 Ultralytics Platform：{exc}") from exc
        if response.status_code == 401:
            raise ValidationError("vlm_unauthorized", "Ultralytics API Key 无效或已过期。")
        if response.status_code == 402:
            raise ValidationError("vlm_payment_required", "Ultralytics 账户余额不足，请充值后再试。")
        if response.status_code == 413:
            raise ValidationError("vlm_image_too_large", "图片超过 Ultralytics Platform 的大小限制。")
        if response.status_code == 429:
            raise ValidationError("vlm_rate_limited", "请求过于频繁，请稍后重试。")
        if response.status_code >= 400:
            raise ValidationError("vlm_request_failed", _error_message(response))
        try:
            payload = response.json()
        except ValueError as exc:
            raise ValidationError("vlm_invalid_response", "VLM 返回内容无法解析。") from exc
        images = payload.get("images") if isinstance(payload, dict) else None
        if not isinstance(images, list) or not images:
            return []
        first = images[0]
        results = first.get("results") if isinstance(first, dict) else None
        return [item for item in results if isinstance(item, dict)] if isinstance(results, list) else []

    def _to_proposals(
        self,
        results: list[dict],
        task: str,
        by_name: dict[str, ClassLabel],
        width: int,
        height: int,
        expected: str,
    ) -> tuple[list[VlmProposal], int, int]:
        proposals: list[VlmProposal] = []
        unmatched = 0
        for item in results:
            name = str(item.get("name", "")).strip()
            label = by_name.get(name.lower())
            if label is None:
                unmatched += 1
                continue
            try:
                proposal = self._build_proposal(item, task, label, width, height)
            except ValidationError:
                # Skip geometry that cannot be represented safely; the user
                # still sees the count of usable proposals in the response.
                continue
            if proposal is not None:
                proposals.append(proposal)
        return proposals, len(results), unmatched

    def _build_proposal(self, item: dict, task: str, label: ClassLabel, width: int, height: int) -> VlmProposal | None:
        confidence = item.get("confidence")
        confidence_value = float(confidence) if isinstance(confidence, (int, float)) and math.isfinite(float(confidence)) else None
        common = dict(
            id=new_id("vlm"),
            class_id=label.id,
            class_name=label.name,
            label=label.name,
            confidence=confidence_value,
        )
        box = item.get("box") if isinstance(item.get("box"), dict) else {}
        if task == "detect":
            bbox = self._to_bbox(box, width, height)
            validate_bbox(bbox, width, height)
            return VlmProposal(type="bbox", bbox=bbox, **common)
        if task == "segment":
            polygon = self._to_polygon(item, width, height)
            validate_polygon(polygon, width, height)
            return VlmProposal(type="polygon", polygon=polygon, **common)
        if task == "obb":
            obb = self._to_obb(box, width, height)
            if obb is None:
                return None
            validate_obb(obb, width, height)
            return VlmProposal(type="obb", obb=obb, **common)
        return None

    def _to_bbox(self, box: dict, width: int, height: int) -> BBox:
        x1 = _clamp(float(box.get("x1", 0)), 0, width)
        y1 = _clamp(float(box.get("y1", 0)), 0, height)
        x2 = _clamp(float(box.get("x2", 0)), 0, width)
        y2 = _clamp(float(box.get("y2", 0)), 0, height)
        x, x2 = min(x1, x2), max(x1, x2)
        y, y2 = min(y1, y2), max(y1, y2)
        return BBox(x=x, y=y, width=x2 - x, height=y2 - y)

    def _to_polygon(self, item: dict, width: int, height: int) -> list[tuple[float, float]]:
        segments = item.get("segments") if isinstance(item.get("segments"), dict) else {}
        xs = segments.get("x") if isinstance(segments.get("x"), list) else []
        ys = segments.get("y") if isinstance(segments.get("y"), list) else []
        if len(xs) != len(ys) or len(xs) < 3:
            raise ValidationError("vlm_polygon_invalid", "VLM 未返回可用的分割轮廓。")
        return [(_clamp(float(x), 0, width), _clamp(float(y), 0, height)) for x, y in zip(xs, ys)]

    def _to_obb(self, box: dict, width: int, height: int) -> OBB | None:
        required = ("x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4")
        if any(key not in box for key in required):
            return None
        corners = [
            (_clamp(float(box["x1"]), 0, width), _clamp(float(box["y1"]), 0, height)),
            (_clamp(float(box["x2"]), 0, width), _clamp(float(box["y2"]), 0, height)),
            (_clamp(float(box["x3"]), 0, width), _clamp(float(box["y3"]), 0, height)),
            (_clamp(float(box["x4"]), 0, width), _clamp(float(box["y4"]), 0, height)),
        ]
        cx = sum(point[0] for point in corners) / 4
        cy = sum(point[1] for point in corners) / 4
        top = math.dist(corners[0], corners[1])
        side = math.dist(corners[1], corners[2])
        if top < 1 or side < 1:
            return None
        angle = math.degrees(math.atan2(corners[1][1] - corners[0][1], corners[1][0] - corners[0][0]))
        return OBB(cx=cx, cy=cy, width=top, height=side, angle=angle)
