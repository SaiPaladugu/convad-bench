"""Leakage-prevention tests for dialogue_id, esci_query_id, and held-out departments."""

from pathlib import Path
from convad.data import audit_dialogue_splits
from convad.schema import Dialogue, Turn


def _mk_dialogue(
    did: str,
    split: str,
    qid: int | None,
    heldout: bool = False,
) -> Dialogue:
    return Dialogue(
        dialogue_id=did,
        split=split,
        source_type="esci_grounded_drift",
        department="Sports & Outdoors" if heldout else "Electronics",
        is_heldout_department=heldout,
        eval_turn_idx=0,
        turns=[
            Turn(
                turn_idx=0,
                user_text="Need recommendations",
                slice_tag="high_intent",
                gold_ad_eligible=1 if qid is not None else 0,
                esci_query_id=qid,
            )
        ],
    )


def test_clean_splits_pass_audit() -> None:
    dlgs = [
        _mk_dialogue("d1", "train_distill", 101, heldout=False),
        _mk_dialogue("d2", "val_dev", 202, heldout=False),
        _mk_dialogue("d3", "cal_conformal", 303, heldout=True),
        _mk_dialogue("d4", "test_eval", 404, heldout=True),
    ]
    rep = audit_dialogue_splits(dlgs)
    assert rep.passed
    assert rep.overlapping_dialogue_ids == []
    assert rep.overlapping_query_ids == []
    assert rep.train_heldout_violations == []


def test_catches_query_id_and_heldout_leakage() -> None:
    dlgs = [
        _mk_dialogue("d1", "train_distill", 999, heldout=True),
        _mk_dialogue("d2", "test_eval", 999, heldout=True),
    ]
    rep = audit_dialogue_splits(dlgs)
    assert not rep.passed
    assert 999 in rep.overlapping_query_ids
    assert "d1" in rep.train_heldout_violations


def test_built_dataset_splits_have_zero_leakage() -> None:
    splits_dir = Path("data/splits")
    expected = ("train_distill", "val_dev", "cal_conformal", "test_eval")
    if not all((splits_dir / f"{s}.jsonl").exists() for s in expected):
        return
    dlgs = []
    for s in expected:
        for line in (splits_dir / f"{s}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                dlgs.append(Dialogue.model_validate_json(line))
    rep = audit_dialogue_splits(dlgs)
    assert rep.passed
    assert rep.split_counts["train_distill"] >= 1800
    assert rep.split_counts["val_dev"] >= 200
    assert rep.split_counts["cal_conformal"] >= 350
    assert rep.split_counts["test_eval"] >= 450

