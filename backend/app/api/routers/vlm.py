from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.dependencies import get_session, get_settings, get_storage
from app.core.config import Settings
from app.core.storage import Storage
from app.settings.service import SettingsService
from app.vlm.schemas import (
    VlmConnectionTestRequest,
    VlmConnectionTestResult,
    VlmPredictRequest,
    VlmPredictResponse,
    VlmSettingsOut,
    VlmSettingsUpdate,
)
from app.vlm.service import VlmService

router = APIRouter(prefix="/vlm", tags=["vlm"])


@router.get("/settings", response_model=VlmSettingsOut)
def get_vlm_settings(settings: Settings = Depends(get_settings)) -> VlmSettingsOut:
    return SettingsService(settings).get_vlm_settings()


@router.put("/settings", response_model=VlmSettingsOut)
def update_vlm_settings(payload: VlmSettingsUpdate, settings: Settings = Depends(get_settings)) -> VlmSettingsOut:
    return SettingsService(settings).update_vlm_settings(payload)


@router.post("/test", response_model=VlmConnectionTestResult)
def test_vlm_connection(
    payload: VlmConnectionTestRequest,
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> VlmConnectionTestResult:
    return VlmService(storage, settings).test_connection(payload)


@router.post("/predict", response_model=VlmPredictResponse)
def vlm_predict(
    payload: VlmPredictRequest,
    session: Session = Depends(get_session),
    storage: Storage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> VlmPredictResponse:
    return VlmService(storage, settings).predict(session, payload)
