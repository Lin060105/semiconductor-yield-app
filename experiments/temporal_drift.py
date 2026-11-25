import numpy as np
import pandas as pd


def _population_stability_index(reference, comparison, bins=10, epsilon=1e-6):
    reference = pd.Series(reference, dtype=float)
    comparison = pd.Series(comparison, dtype=float)
    non_missing_reference = reference.dropna()
    if non_missing_reference.empty:
        return float("nan")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(non_missing_reference.quantile(quantiles).to_numpy())
    if len(edges) < 2:
        ref_counts = np.array([reference.notna().sum(), reference.isna().sum()], dtype=float)
        cmp_counts = np.array([comparison.notna().sum(), comparison.isna().sum()], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_bins = pd.cut(reference, bins=edges, include_lowest=True)
        cmp_bins = pd.cut(comparison, bins=edges, include_lowest=True)
        categories = ref_bins.cat.categories
        ref_counts = ref_bins.value_counts(sort=False).reindex(categories, fill_value=0).to_numpy(dtype=float)
        cmp_counts = cmp_bins.value_counts(sort=False).reindex(categories, fill_value=0).to_numpy(dtype=float)
        ref_counts = np.append(ref_counts, reference.isna().sum())
        cmp_counts = np.append(cmp_counts, comparison.isna().sum())

    ref_rate = np.clip(ref_counts / max(1, len(reference)), epsilon, None)
    cmp_rate = np.clip(cmp_counts / max(1, len(comparison)), epsilon, None)
    return float(np.sum((cmp_rate - ref_rate) * np.log(cmp_rate / ref_rate)))


def feature_drift_rows(reference, comparison):
    if list(reference.columns) != list(comparison.columns):
        raise ValueError("Reference and comparison features must have identical columns.")
    rows = []
    for feature in reference.columns:
        ref = pd.to_numeric(reference[feature], errors="coerce")
        cmp = pd.to_numeric(comparison[feature], errors="coerce")
        ref_mean = float(ref.mean()) if ref.notna().any() else float("nan")
        cmp_mean = float(cmp.mean()) if cmp.notna().any() else float("nan")
        ref_std = float(ref.std(ddof=0)) if ref.notna().any() else float("nan")
        if np.isfinite(ref_std) and ref_std > 1e-12:
            standardized_mean_difference = (cmp_mean - ref_mean) / ref_std
        elif np.isclose(ref_mean, cmp_mean, equal_nan=False):
            standardized_mean_difference = 0.0
        else:
            standardized_mean_difference = float("nan")
        ref_missing = float(ref.isna().mean())
        cmp_missing = float(cmp.isna().mean())
        rows.append(
            {
                "feature": feature,
                "reference_missing_rate": ref_missing,
                "comparison_missing_rate": cmp_missing,
                "missing_rate_delta": cmp_missing - ref_missing,
                "reference_mean": ref_mean,
                "comparison_mean": cmp_mean,
                "reference_std": ref_std,
                "standardized_mean_difference": standardized_mean_difference,
                "population_stability_index": _population_stability_index(ref, cmp),
            }
        )
    return rows


def summarize_feature_drift(rows):
    frame = pd.DataFrame(rows)
    abs_missing = frame["missing_rate_delta"].abs()
    abs_smd = frame["standardized_mean_difference"].abs()
    psi = frame["population_stability_index"]
    return {
        "mean_absolute_missing_rate_delta": float(abs_missing.mean()),
        "max_absolute_missing_rate_delta": float(abs_missing.max()),
        "features_missing_delta_over_0_05": int((abs_missing > 0.05).sum()),
        "mean_absolute_standardized_mean_difference": float(abs_smd.mean()),
        "max_absolute_standardized_mean_difference": float(abs_smd.max()),
        "features_absolute_smd_over_0_2": int((abs_smd > 0.2).sum()),
        "mean_population_stability_index": float(psi.mean()),
        "max_population_stability_index": float(psi.max()),
        "features_psi_over_0_2": int((psi > 0.2).sum()),
    }
