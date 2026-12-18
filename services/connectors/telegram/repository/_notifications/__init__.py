"""Private Telegram notification ledger and delivery repository mixins."""

from services.connectors.telegram.repository._notifications.delivery import (
    _NotificationDeliveryMixin,
)
from services.connectors.telegram.repository._notifications.ledger import (
    _NotificationLedgerMixin,
)
from services.connectors.telegram.repository._notifications.preview import (
    _NotificationPreviewMixin,
)
from services.connectors.telegram.repository._notifications.receipt_cards import (
    _NotificationReceiptCardMixin,
)


class _TelegramNotificationMixin(
    _NotificationLedgerMixin,
    _NotificationDeliveryMixin,
    _NotificationPreviewMixin,
    _NotificationReceiptCardMixin,
):
    """Compose the private persistence behaviors used by TelegramRepository."""


__all__ = ["_TelegramNotificationMixin"]
