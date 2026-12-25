"""Models package: turn formatting, deterministic constraint extraction, and neural sidecar heads."""

from .constraint_extractor import extract_hard_constraints
from .formatting import format_dialogue_full, format_dialogue_last_turn, format_user_history_for_retrieval

__all__ = [
    "extract_hard_constraints",
    "format_dialogue_full",
    "format_dialogue_last_turn",
    "format_user_history_for_retrieval",
]
