"""Native J.A.R.V.I.S.-style desktop HUD package for Velan."""

from velan.ui.events import UIEventBus, emit_ui_event, get_current_ui_bus, use_ui_bus

__all__ = [
    "UIEventBus",
    "emit_ui_event",
    "get_current_ui_bus",
    "use_ui_bus",
]
