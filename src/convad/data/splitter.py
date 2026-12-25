"""Strict dialogue_id, esci_query_id, and held-out department leakage verification."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Set

from convad.schema import Dialogue, SplitName


@dataclass(frozen=True)
class SplitAuditReport:
    split_counts: Dict[str, int]
    overlapping_dialogue_ids: List[str]
    overlapping_query_ids: List[int]
    train_heldout_violations: List[str]
    passed: bool


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_dialogue_splits(dialogues: Iterable[Dialogue]) -> SplitAuditReport:
    """Assert zero dialogue_id overlap, zero ESCI query_id overlap, and zero held-out dept leakage in train."""
    by_split_dids: Dict[SplitName, Set[str]] = {
        "train_distill": set(),
        "val_dev": set(),
        "cal_conformal": set(),
        "test_eval": set(),
    }
    by_split_qids: Dict[SplitName, Set[int]] = {
        "train_distill": set(),
        "val_dev": set(),
        "cal_conformal": set(),
        "test_eval": set(),
    }
    train_heldout_violations: List[str] = []
    seen_dids_global: Set[str] = set()
    dup_dids: Set[str] = set()

    for dlg in dialogues:
        if dlg.dialogue_id in seen_dids_global:
            dup_dids.add(dlg.dialogue_id)
        seen_dids_global.add(dlg.dialogue_id)
        by_split_dids[dlg.split].add(dlg.dialogue_id)

        if dlg.split == "train_distill" and dlg.is_heldout_department:
            train_heldout_violations.append(dlg.dialogue_id)

        for turn in dlg.turns:
            if turn.esci_query_id is not None:
                by_split_qids[dlg.split].add(turn.esci_query_id)

    # Check pairwise ESCI query_id overlaps across any two splits
    split_names: List[SplitName] = ["train_distill", "val_dev", "cal_conformal", "test_eval"]
    overlap_qids: Set[int] = set()
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            overlap_qids |= by_split_qids[split_names[i]] & by_split_qids[split_names[j]]

    counts = {s: len(by_split_dids[s]) for s in split_names}
    passed = (len(dup_dids) == 0) and (len(overlap_qids) == 0) and (len(train_heldout_violations) == 0)

    return SplitAuditReport(
        split_counts=counts,
        overlapping_dialogue_ids=sorted(dup_dids),
        overlapping_query_ids=sorted(overlap_qids),
        train_heldout_violations=sorted(train_heldout_violations),
        passed=passed,
    )
