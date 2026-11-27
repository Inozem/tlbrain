"""Public Firestore repository facade for Telegram connector persistence."""

from __future__ import annotations

from typing import Any

from core.integrations.firestore.client import get_client
from services.connectors.telegram.repository._common import (
    NOTIFICATIONS,
    NOTIFICATION_ATTEMPT_LEASE,
    NOTIFICATION_KINDS,
    NOTIFICATION_MAX_SENDS,
    SESSIONS,
    TelegramIntakeResult,
)
from services.connectors.telegram.repository._commands import _TelegramCommandMixin
from services.connectors.telegram.repository._clarifications import _TelegramClarificationMixin
from services.connectors.telegram.repository._annotations import _TelegramAnnotationMixin
from services.connectors.telegram.repository._audio_preview import _TelegramAudioPreviewMixin
from services.connectors.telegram.repository._audio_recovery import _TelegramAudioRecoveryMixin
from services.connectors.telegram.repository._conversations import _TelegramConversationMixin
from services.connectors.telegram.repository._drafts import _TelegramDraftMixin
from services.connectors.telegram.repository._intake import _TelegramIntakeMixin
from services.connectors.telegram.repository._notifications import _TelegramNotificationMixin
from services.connectors.telegram.repository._retry import _TelegramRetryMixin
from services.connectors.telegram.repository._save_commands import _TelegramSaveCommandMixin


class TelegramRepository(
    _TelegramIntakeMixin,
    _TelegramCommandMixin,
    _TelegramAnnotationMixin,
    _TelegramAudioPreviewMixin,
    _TelegramAudioRecoveryMixin,
    _TelegramNotificationMixin,
    _TelegramDraftMixin,
    _TelegramConversationMixin,
    _TelegramSaveCommandMixin,
    _TelegramRetryMixin,
    _TelegramClarificationMixin,
):
    """Own Firestore transactions for durable Telegram intake state."""

    def __init__(self, client: Any | None = None, *, audio_preview_enabled: bool = False) -> None:
        self.client = client if client is not None else get_client()
        self.audio_preview_enabled = bool(audio_preview_enabled)


__all__ = [
    "NOTIFICATIONS",
    "NOTIFICATION_ATTEMPT_LEASE",
    "NOTIFICATION_KINDS",
    "NOTIFICATION_MAX_SENDS",
    "SESSIONS",
    "TelegramIntakeResult",
    "TelegramRepository",
]
