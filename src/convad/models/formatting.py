"""Canonical multi-turn dialogue serialization (preserving final user turn under truncation)."""

from __future__ import annotations

from convad.schema import Dialogue


def format_dialogue_full(dlg: Dialogue, max_asst_chars: int = 180) -> str:
    """Format full conversation history placing the target eval turn clearly at the end."""
    turns = dlg.turns[: dlg.eval_turn_idx + 1]
    parts = []
    for t in turns[:-1]:
        asst = (t.assistant_text or "")[:max_asst_chars]
        parts.append(f"[T{t.turn_idx+1} User]: {t.user_text}\n[T{t.turn_idx+1} Asst]: {asst}")
    last = turns[-1]
    parts.append(f"[FINAL TURN User]: {last.user_text}")
    return "\n".join(parts)


def format_dialogue_last_turn(dlg: Dialogue) -> str:
    """Stateless last-turn-only ablation input."""
    return f"[FINAL TURN User]: {dlg.turns[dlg.eval_turn_idx].user_text}"


def format_user_history_for_retrieval(dlg: Dialogue) -> str:
    """Compact multi-turn user-only representation emphasizing final turn + earlier product context."""
    turns = dlg.turns[: dlg.eval_turn_idx + 1]
    last_u = turns[-1].user_text
    prior_u = " | ".join(t.user_text[:220] for t in turns[:-1])
    if prior_u:
        return f"Current request: {last_u} || Prior context: {prior_u}"
    return f"Current request: {last_u}"
