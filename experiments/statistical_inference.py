import math

import numpy as np
import pandas as pd
from scipy import stats


def endpoint_specs(reporting_config):
    """Validate and flatten the pre-specified endpoint hierarchy."""
    endpoints = reporting_config.get("endpoints", {})
    primary = endpoints.get("primary")
    if not isinstance(primary, dict) or not primary.get("metric"):
        raise ValueError("Exactly one reporting.endpoints.primary endpoint must be configured.")

    specs = []
    for endpoint_role, configured, default_claim_class in [
        ("primary", [primary], "confirmatory"),
        ("secondary", endpoints.get("secondary", []), "exploratory"),
        ("exploratory", endpoints.get("exploratory", []), "descriptive"),
    ]:
        if not isinstance(configured, list):
            raise ValueError(f"reporting.endpoints.{endpoint_role} must be a list.")
        for item in configured:
            if not isinstance(item, dict) or not item.get("metric"):
                raise ValueError(f"Invalid {endpoint_role} endpoint specification: {item!r}")
            direction = item.get("direction")
            if direction not in {"minimize", "maximize"}:
                raise ValueError(
                    f"Endpoint {item['metric']} must declare direction minimize or maximize."
                )
            specs.append(
                {
                    **item,
                    "endpoint_role": endpoint_role,
                    "claim_class": item.get("claim_class", default_claim_class),
                }
            )

    metrics = [spec["metric"] for spec in specs]
    duplicates = sorted({metric for metric in metrics if metrics.count(metric) > 1})
    if duplicates:
        raise ValueError(f"Endpoint metrics must be unique across tiers: {duplicates}")
    return specs


def endpoint_lookup(reporting_config):
    return {spec["metric"]: spec for spec in endpoint_specs(reporting_config)}


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, preserving missing values."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(values), np.nan, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(values))
    if len(finite_indices) == 0:
        return adjusted

    order = finite_indices[np.argsort(values[finite_indices], kind="mergesort")]
    running = 0.0
    count = len(order)
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def corrected_resampled_paired_inference(
    selected_values,
    baseline_values,
    train_sizes,
    test_sizes,
    confidence=0.95,
):
    """Nadeau-Bengio-style corrected inference for paired resampling results.

    Outer-fold differences are retained as paired observations, while the
    variance correction ``1/n + mean(n_test/n_train)`` explicitly prevents the
    overlapping training samples from being treated as iid replications.
    """
    frame = pd.DataFrame(
        {
            "selected": selected_values,
            "baseline": baseline_values,
            "train_rows": train_sizes,
            "test_rows": test_sizes,
        }
    ).dropna()
    differences = (frame["selected"] - frame["baseline"]).to_numpy(dtype=float)
    n_pairs = len(differences)
    if n_pairs == 0:
        return _empty_inference("corrected_resampled_t")

    effect = float(differences.mean())
    if n_pairs == 1:
        return {
            "effect_estimate": effect,
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "standardized_paired_effect": float("nan"),
            "raw_p_value": float("nan"),
            "n_pairs": 1,
            "inference_method": "corrected_resampled_t",
            "dependence_correction": float("nan"),
        }

    standard_deviation = float(differences.std(ddof=1))
    test_train_ratio = float((frame["test_rows"] / frame["train_rows"]).mean())
    correction = float(1.0 / n_pairs + test_train_ratio)
    standard_error = float(math.sqrt(correction) * standard_deviation)
    standardized = (
        float(effect / standard_deviation)
        if standard_deviation > 0.0
        else (0.0 if effect == 0.0 else math.copysign(float("inf"), effect))
    )
    alpha = 1.0 - float(confidence)
    if standard_error == 0.0:
        ci_lower = effect
        ci_upper = effect
        p_value = 1.0 if effect == 0.0 else 0.0
    else:
        critical = float(stats.t.ppf(1.0 - alpha / 2.0, df=n_pairs - 1))
        ci_lower = effect - critical * standard_error
        ci_upper = effect + critical * standard_error
        statistic = effect / standard_error
        p_value = float(2.0 * stats.t.sf(abs(statistic), df=n_pairs - 1))
    return {
        "effect_estimate": effect,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "standardized_paired_effect": standardized,
        "raw_p_value": p_value,
        "n_pairs": int(n_pairs),
        "inference_method": "corrected_resampled_t",
        "dependence_correction": correction,
    }


def moving_block_paired_inference(
    paired_differences,
    confidence=0.95,
    n_iterations=2000,
    block_length=None,
    random_state=123,
):
    """Paired moving-block bootstrap CI and centered-bootstrap two-sided p-value."""
    differences = np.asarray(pd.Series(paired_differences).dropna(), dtype=float)
    n_pairs = len(differences)
    if n_pairs == 0:
        return _empty_inference("paired_moving_block_bootstrap")
    if block_length is None:
        block_length = max(2, int(round(n_pairs ** (1.0 / 3.0))))
    block_length = max(1, min(int(block_length), n_pairs))
    effect = float(differences.mean())
    standard_deviation = float(differences.std(ddof=1)) if n_pairs > 1 else 0.0
    standardized = (
        float(effect / standard_deviation)
        if standard_deviation > 0.0
        else (0.0 if effect == 0.0 else math.copysign(float("inf"), effect))
    )
    if n_pairs == 1:
        return {
            "effect_estimate": effect,
            "ci_lower": effect,
            "ci_upper": effect,
            "standardized_paired_effect": standardized,
            "raw_p_value": float("nan"),
            "n_pairs": 1,
            "inference_method": "paired_moving_block_bootstrap",
            "block_length": 1,
        }

    rng = np.random.default_rng(random_state)
    blocks_needed = int(math.ceil(n_pairs / block_length))
    starts = rng.integers(0, n_pairs, size=(int(n_iterations), blocks_needed))
    offsets = np.arange(block_length)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n_pairs
    indices = indices.reshape(int(n_iterations), -1)[:, :n_pairs]
    bootstrap_means = differences[indices].mean(axis=1)
    centered = differences - effect
    null_means = centered[indices].mean(axis=1)
    alpha = 1.0 - float(confidence)
    p_value = float(
        (1 + np.count_nonzero(np.abs(null_means) >= abs(effect)))
        / (int(n_iterations) + 1)
    )
    lower_quantile = float(np.quantile(bootstrap_means, 1.0 - alpha / 2.0))
    upper_quantile = float(np.quantile(bootstrap_means, alpha / 2.0))
    return {
        "effect_estimate": effect,
        "ci_lower": float(2.0 * effect - lower_quantile),
        "ci_upper": float(2.0 * effect - upper_quantile),
        "standardized_paired_effect": standardized,
        "raw_p_value": p_value,
        "n_pairs": int(n_pairs),
        "inference_method": "paired_moving_block_bootstrap",
        "block_length": int(block_length),
    }


def apply_endpoint_multiplicity(rows):
    """Leave the sole primary test raw; Holm-adjust the secondary family only."""
    output = [dict(row) for row in rows]
    secondary_indices = [
        index for index, row in enumerate(output) if row["endpoint_role"] == "secondary"
    ]
    adjusted = holm_adjust([output[index]["raw_p_value"] for index in secondary_indices])
    for index, adjusted_p in zip(secondary_indices, adjusted):
        output[index]["adjusted_p_value"] = float(adjusted_p)
        output[index]["multiplicity_method"] = "holm"
    for row in output:
        if row["endpoint_role"] == "primary":
            row["adjusted_p_value"] = row["raw_p_value"]
            row["multiplicity_method"] = "none_single_primary"
        elif row["endpoint_role"] == "exploratory":
            row["adjusted_p_value"] = float("nan")
            row["multiplicity_method"] = "not_tested_descriptive"
    return output


def _empty_inference(method):
    return {
        "effect_estimate": float("nan"),
        "ci_lower": float("nan"),
        "ci_upper": float("nan"),
        "standardized_paired_effect": float("nan"),
        "raw_p_value": float("nan"),
        "n_pairs": 0,
        "inference_method": method,
    }
