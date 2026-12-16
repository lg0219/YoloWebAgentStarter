from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.core.schemas import BBox, OBB
from app.settings.schemas import VlmSettingsInternal, VlmSettingsOut, VlmSettingsUpdate

__all__ = [
    "VlmConnectionTestRequest",
    "VlmConnectionTestResult",
    "VlmPredictRequest",
    "VlmPredictResponse",
    "VlmProposal",
    "VlmSettingsInternal",
    "VlmSettingsOut",
    "VlmSettingsUpdate",
    "VlmTask",
]

VlmTask = Literal["detect", "segment", "obb"]
VlmProposalType = Literal["bbox", "polygon", "obb"]


class VlmPredictRequest(BaseModel):
    """Ask the cloud VLM for review-only proposals for one managed image."""

    image_id: str
    task: VlmTask = "detect"
    model: str = Field(default="", max_length=64)
    classes: list[str] = Field(default_factory=list, max_length=200)


class VlmProposal(BaseModel):
    id: str
    class_id: str
    class_name: str
    label: str
    type: VlmProposalType
    bbox: BBox | None = None
    polygon: list[tuple[float, float]] | None = None
    obb: OBB | None = None
    confidence: float | None = None


class VlmPredictResponse(BaseModel):
    image_id: str
    task: VlmTask
    model: str
    proposals: list[VlmProposal]
    requested_classes: list[str]
    raw_count: int
    unmatched_count: int


class VlmConnectionTestRequest(BaseModel):
    api_base: str = ""
    api_key: str | None = Field(default=None, description="留空则使用已保存的密钥。")
    timeout_seconds: int = Field(default=30, ge=5, le=600)


class VlmConnectionTestResult(BaseModel):
    ok: bool
    message: str
    code: str = "ok"
    http_status: int | None = None
