"""Grouped evaluation helpers. Keep related clips together only when intentional."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


def infer_group_id(filename: str, explicit: str | None = None) -> str:
    """
    Derive a grouping key for leave-one-group-out / leakage control.

    Priority:
    1. Explicit group id from the manifest (`group_id` / `group` / `call_id` /
       `speaker_id`) — preferred when present.
    2. Otherwise the full path stem (lowercased), with no suffix stripping.

    Independent files such as ``call_001.ogg``, ``call_002.ogg``, ``call_003.ogg``
    therefore remain three distinct groups. Segmented clips are grouped only
    when the manifest supplies a shared explicit identifier — never by silently
    stripping ``_001`` / ``_part1``-style suffixes that happen to share a prefix.
    """
    if explicit and explicit.strip():
        return explicit.strip().lower()
    stem = Path(filename).stem.strip().lower()
    return stem or "unknown"


@dataclass(frozen=True)
class GroupedExample:
    sample_id: str
    group_id: str
    filename: str
    path: Path


@dataclass(frozen=True)
class GroupSplit:
    """One fold of leave-one-group-out (or train/held-out)."""

    fold_id: str
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    held_out_group: str

    @property
    def is_validation_fold(self) -> bool:
        return True


def unique_groups(group_ids: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for g in group_ids:
        if g not in seen:
            seen.append(g)
    return seen


def leave_one_group_out(group_ids: Sequence[str]) -> list[GroupSplit]:
    """
    Build LOGO folds. Related clips sharing a group_id always stay together.

    Never treat the union of train folds' *fit* metrics as validation — callers
    must score only the held-out test_indices per fold.
    """
    groups = unique_groups(group_ids)
    if len(groups) < 2:
        return []
    folds: list[GroupSplit] = []
    for held in groups:
        test_idx = tuple(i for i, g in enumerate(group_ids) if g == held)
        train_idx = tuple(i for i, g in enumerate(group_ids) if g != held)
        folds.append(
            GroupSplit(
                fold_id=f"logo_holdout_{held}",
                train_indices=train_idx,
                test_indices=test_idx,
                held_out_group=held,
            )
        )
    return folds


def indices_for_groups(group_ids: Sequence[str], selected: set[str]) -> tuple[int, ...]:
    return tuple(i for i, g in enumerate(group_ids) if g in selected)
