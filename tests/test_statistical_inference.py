import math

import numpy as np
import pytest

from experiments.statistical_inference import (
    apply_endpoint_multiplicity,
    corrected_resampled_paired_inference,
    endpoint_specs,
    holm_adjust,
    moving_block_paired_inference,
)


def test_endpoint_hierarchy_requires_exactly_one_primary_endpoint():
    with pytest.raises(ValueError, match="Exactly one"):
        endpoint_specs({"endpoints": {"primary": [], "secondary": []}})

    specs = endpoint_specs(
        {
            "endpoints": {
                "primary": {"metric": "cost", "direction": "minimize"},
                "secondary": [{"metric": "recall", "direction": "maximize"}],
                "exploratory": [{"metric": "precision", "direction": "maximize"}],
            }
        }
    )

    assert [spec["endpoint_role"] for spec in specs] == [
        "primary",
        "secondary",
        "exploratory",
    ]
    assert [spec["claim_class"] for spec in specs] == [
        "confirmatory",
        "exploratory",
        "descriptive",
    ]


def test_corrected_resampled_inference_accounts_for_overlapping_training_sets():
    result = corrected_resampled_paired_inference(
        selected_values=[1.0, 2.0, 1.0, 2.0],
        baseline_values=[2.0, 2.0, 2.0, 2.0],
        train_sizes=[80, 80, 80, 80],
        test_sizes=[20, 20, 20, 20],
    )

    assert result["effect_estimate"] == pytest.approx(-0.5)
    assert result["dependence_correction"] == pytest.approx(0.5)
    assert result["dependence_correction"] > 1 / result["n_pairs"]
    assert result["ci_lower"] < result["effect_estimate"] < result["ci_upper"]
    assert result["inference_method"] == "corrected_resampled_t"


def test_holm_adjustment_applies_only_to_secondary_family():
    assert holm_adjust([0.01, 0.04, 0.02]).tolist() == pytest.approx(
        [0.03, 0.04, 0.04]
    )
    rows = apply_endpoint_multiplicity(
        [
            {"endpoint_role": "primary", "raw_p_value": 0.02},
            {"endpoint_role": "secondary", "raw_p_value": 0.01},
            {"endpoint_role": "secondary", "raw_p_value": 0.04},
            {"endpoint_role": "exploratory", "raw_p_value": 0.001},
        ]
    )

    assert rows[0]["adjusted_p_value"] == 0.02
    assert rows[1]["adjusted_p_value"] == pytest.approx(0.02)
    assert rows[2]["adjusted_p_value"] == pytest.approx(0.04)
    assert math.isnan(rows[3]["adjusted_p_value"])


def test_moving_block_paired_inference_is_reproducible_and_not_iid_bootstrap():
    differences = np.array([-2.0, -1.0, -1.5, -0.5, -2.5, -1.0, -0.8, -1.2])

    first = moving_block_paired_inference(
        differences,
        n_iterations=200,
        block_length=3,
        random_state=7,
    )
    second = moving_block_paired_inference(
        differences,
        n_iterations=200,
        block_length=3,
        random_state=7,
    )

    assert first == second
    assert first["block_length"] == 3
    assert first["effect_estimate"] == pytest.approx(differences.mean())
    assert first["ci_upper"] < 0.0

    null_result = moving_block_paired_inference(
        np.array([-1.0, 1.0] * 8),
        n_iterations=200,
        block_length=2,
        random_state=11,
    )
    assert null_result["raw_p_value"] > 0.05
    assert null_result["ci_lower"] <= 0.0 <= null_result["ci_upper"]
