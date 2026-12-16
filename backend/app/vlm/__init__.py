"""Ultralytics Platform VLM annotation suggestions (review-only).

A cloud VLM proposes boxes/polygons/OBB corners for a single image. The
proposal is never persisted by this module: it is returned to the annotation
editor and saved only after the user confirms it through the normal annotation
service, with ``source='vlm'``.
"""

from app.vlm.service import VlmService

__all__ = ["VlmService"]
