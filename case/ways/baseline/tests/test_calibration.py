"""Calibration must respect grouped training data without changing legacy splits."""

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from case.ways.baseline.calibration import SEED, split_train_indices


def test_calibration_is_reproducible_and_keeps_families_whole():
    rows = [{'id': f'{group}-{label}', 'input': str(group), 'label': label, 'group_id': str(group)}
            for group in range(20) for label in (0, 1)]
    fit, heldout = split_train_indices(rows)
    assert (fit, heldout) == split_train_indices(rows)
    assert len(heldout) == 8
    assert set(fit).isdisjoint(heldout)
    assert set(fit) | set(heldout) == set(range(len(rows)))
    assert {rows[i]['group_id'] for i in fit}.isdisjoint(rows[i]['group_id'] for i in heldout)
    for indices in (fit, heldout):
        assert {rows[i]['label'] for i in indices} == {0, 1}


def test_ungrouped_calibration_matches_historical_policy():
    rows = [{'label': i % 2} for i in range(40)]
    expected = train_test_split(list(range(40)), test_size=0.2,
                                stratify=[r['label'] for r in rows], random_state=SEED)
    actual = split_train_indices(rows)
    for first, second in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(first, second)


def test_incomplete_groups_are_rejected():
    with pytest.raises(ValueError, match='Every training row'):
        split_train_indices([{'label': 0, 'group_id': 'x'}, {'label': 1}])


def test_indivisible_labels_cannot_be_calibrated():
    with pytest.raises(ValueError, match='group-disjoint'):
        split_train_indices([{'label': i % 2, 'group_id': str(i % 2)} for i in range(20)])
