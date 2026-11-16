"""Test expression scaling and within-dataset replicate pseudobulks."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from lgi.errors import DataContractError
from lgi.pseudobulk import (
    _count_rescaled_groups,
    label_weights,
    log_cp10k,
    replicate_pseudobulks,
)
from scripts.expr0c2 import _rows_in_labels


def _adata(rows: list[list[int]], obs_ids: list[str]) -> SimpleNamespace:
    """Build a small count AnnData fixture with stable observation names."""
    return SimpleNamespace(
        X=sparse.csr_matrix(np.asarray(rows, dtype=np.int32)),
        obs_names=pd.Index(obs_ids, name="obs_id"),
        n_vars=4,
    )


def _obs(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build the observation metadata consumed by replicate_pseudobulks."""
    return pd.DataFrame(rows)


def test_log_cp10k_uses_mean_of_log1p_and_rejects_zero_count_rows() -> None:
    """Check E1's log1p CP10k scale and zero-library contract."""
    adata = _adata([[1, 2, 0, 1], [0, 0, 0, 0], [4, 0, 2, 0]], ["o1", "o2", "o3"])

    expected = np.log1p(10000.0 * np.asarray([[1, 2, 0, 1]], dtype=float) / 4.0)
    np.testing.assert_allclose(log_cp10k(adata, ["o1"]), expected)
    with pytest.raises(DataContractError, match="o2"):
        log_cp10k(adata, ["o2"])


def test_label_weights_rescale_each_label_group_to_atom_count() -> None:
    """Check E2's per-label weights for ordinary, ambiguous, and 3:1 groups."""
    frame = _obs(
        [
            {"label_set": "A|B", "cells_per_library": 2},
            {"label_set": "C", "cells_per_library": 1},
            {"label_set": "D|E", "cells_per_library": 1},
            {"label_set": "D|E", "cells_per_library": 1},
            {"label_set": "F|G", "cells_per_library": 1},
            {"label_set": "F|G", "cells_per_library": 1},
            {"label_set": "F|G", "cells_per_library": 1},
            {"label_set": "H|I", "cells_per_library": 1},
        ]
    )

    np.testing.assert_allclose(label_weights(frame), [2, 1, 1, 1, 2 / 3, 2 / 3, 2 / 3, 2])


def test_replicate_pseudobulks_selects_complete_embryos_and_mean_log_values() -> None:
    """Check E2's side selection, complete-embryo filter, and non-proportional hand mean."""
    obs = _obs(
        [
            {
                "obs_id": "o1",
                "dataset": "tintori",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "S1",
                "label_set": "A|B",
                "cells_per_library": 2,
            },
            {
                "obs_id": "o2",
                "dataset": "tintori",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "S1",
                "label_set": "C",
                "cells_per_library": 1,
            },
            {
                "obs_id": "o3",
                "dataset": "tintori",
                "embryo_id": "e2",
                "batch": "b2",
                "stage_nominal": "S1",
                "label_set": "A|B",
                "cells_per_library": 2,
            },
        ]
    )
    adata = _adata([[1, 2, 0, 1], [4, 0, 2, 0], [8, 1, 0, 0]], ["o1", "o2", "o3"])
    window = {
        "unit_id": "U1",
        "stage_a": "S1",
        "stage_b": "S1",
        "cells": "A|B|C",
        "labels_a": "A|B;C",
        "labels_b": "A|B;C",
        "p3_complete_embryos_a": "e1",
        "p3_complete_embryos_b": "e1",
    }

    frame, values = replicate_pseudobulks(window, "a", obs, adata)

    assert frame["replicate"].tolist() == ["e1"]
    assert frame["n_obs"].tolist() == [2]
    assert frame["n_rescaled_labels"].tolist() == [0]
    expected = (2 * log_cp10k(adata, ["o1"])[0] + log_cp10k(adata, ["o2"])[0]) / 3
    np.testing.assert_allclose(values[0], expected)


def test_replicate_pseudobulks_uses_eligible_large_cells_once_per_batch() -> None:
    """Check E2's Large batches and eligible_b filtering."""
    obs = _obs(
        [
            {
                "obs_id": "l1",
                "dataset": "large",
                "embryo_id": "",
                "batch": "b1",
                "stage_nominal": "",
                "label_set": "A",
                "cells_per_library": 1,
            },
            {
                "obs_id": "l2",
                "dataset": "large",
                "embryo_id": "",
                "batch": "b2",
                "stage_nominal": "",
                "label_set": "A",
                "cells_per_library": 1,
            },
            {
                "obs_id": "l3",
                "dataset": "large",
                "embryo_id": "",
                "batch": "b3",
                "stage_nominal": "",
                "label_set": "A",
                "cells_per_library": 1,
            },
        ]
    )
    adata = _adata([[1, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0]], ["l1", "l2", "l3"])
    eligibility = pd.DataFrame(
        {
            "unit_id": ["U1", "U1", "U1"],
            "stage_a": ["S1"] * 3,
            "obs_id": ["l1", "l2", "l3"],
            "eligible_b": [True, False, True],
        }
    )
    window = {
        "unit_id": "U1",
        "stage_a": "S1",
        "stage_b": "",
        "cells": "A",
        "labels_a": "A",
        "labels_b": "A",
    }

    frame, values = replicate_pseudobulks(window, "b", obs, adata, eligibility)

    assert frame["replicate"].tolist() == ["b1", "b3"]
    assert frame["n_obs"].tolist() == [1, 1]
    assert frame["weight_sum"].tolist() == [1.0, 1.0]
    np.testing.assert_allclose(values[:, 1:], 0.0)


def test_window_membership_selects_a_label_set_that_meets_unit_cells() -> None:
    """Check E2's meets rule for a label set that straddles the unit boundary."""
    obs = _obs(
        [
            {
                "obs_id": "o1",
                "dataset": "tintori",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "S1",
                "label_set": "B|C",
                "cells_per_library": 2,
            },
            {
                "obs_id": "o2",
                "dataset": "tintori",
                "embryo_id": "e1",
                "batch": "b1",
                "stage_nominal": "S1",
                "label_set": "D",
                "cells_per_library": 1,
            },
        ]
    )
    adata = _adata([[1, 2, 0, 1], [4, 0, 2, 0]], ["o1", "o2"])
    window = {
        "unit_id": "U1",
        "stage_a": "S1",
        "stage_b": "S1",
        "cells": "A|B",
        "p3_complete_embryos_a": "e1",
        "p3_complete_embryos_b": "e1",
    }

    frame, _values = replicate_pseudobulks(window, "a", obs, adata)

    assert frame["n_obs"].tolist() == [1]


def test_rows_in_labels_selects_a_label_set_that_meets_unit_cells() -> None:
    """Check the script's same-partition selector uses the same meets rule."""
    frame = pd.DataFrame(
        {
            "label_set": ["B|C", "D"],
            "stage_nominal": ["S1", "S1"],
            "obs_id": ["o1", "o2"],
        }
    )

    selected = _rows_in_labels(frame, {frozenset({"A", "B"})}, "S1")

    assert selected["obs_id"].tolist() == ["o1"]


def test_count_rescaled_groups_keeps_interleaved_rows_aligned() -> None:
    """Check E2's rescaling diagnostic against interleaved label groups."""
    frame = _obs(
        [
            {"label_set": "C|D", "cells_per_library": 1},
            {"label_set": "A|B", "cells_per_library": 1},
            {"label_set": "C|D", "cells_per_library": 1},
            {"label_set": "C|D", "cells_per_library": 1},
            {"label_set": "A|B", "cells_per_library": 1},
        ]
    )

    weights = label_weights(frame)

    assert _count_rescaled_groups(frame, weights) == 1


def test_count_rescaled_groups_canonicalizes_label_order() -> None:
    """Check E2's counter treats A|B and B|A as one label group."""
    frame = _obs(
        [
            {"label_set": "A|B", "cells_per_library": 1},
            {"label_set": "B|A", "cells_per_library": 1},
        ]
    )

    assert _count_rescaled_groups(frame, np.asarray([0.5, 1.5])) == 1
