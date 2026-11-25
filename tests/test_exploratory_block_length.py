"""E4 test 6: the block-length script reproduces the frozen temporal inference."""
from pathlib import Path

import pandas as pd
import yaml

from scripts.exploratory_block_length import block_length_rows, max_difference_from_reference


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = REPO_ROOT / "results" / "research_v3" / "temporal_formal"

# Independent recomputation (docs/independent_audit_zh.md, G1) of the log-loss
# CI upper bound with ties ordered by source_row_id, which is the order the
# temporal inference uses since A4. The frozen formal file was written before
# A4 and records 0.1521667 for this bound because its tie order was undefined.
LOG_LOSS_CI_UPPER_TIES_BY_SOURCE_ROW_ID = 0.152179


def test_block_length_25_reproduces_formal_temporal_inference():
    source_config = yaml.safe_load((SOURCE_DIR / "resolved_config.yaml").read_text(encoding="utf-8"))
    predictions = pd.read_csv(SOURCE_DIR / "temporal_test_predictions.csv").to_dict("records")
    reference = pd.read_csv(SOURCE_DIR / "statistical_inference.csv")
    configured = int(source_config["reporting"]["inference"]["block_length"])
    assert configured == 25

    rows = block_length_rows(source_config, predictions, [configured])
    differences = max_difference_from_reference(rows, reference, configured)

    # Primary and Brier endpoints are unaffected by the tie order: exact to 6 decimals.
    assert differences["cost_per_1000_wafers"] < 5e-7
    assert differences["brier_score"] < 5e-7
    log_loss = pd.DataFrame(rows).set_index("metric").loc["log_loss"]
    log_loss_reference = reference.set_index("metric").loc["log_loss"]
    for column in ["effect_estimate", "ci_lower", "raw_p_value", "adjusted_p_value"]:
        assert abs(log_loss[column] - log_loss_reference[column]) < 5e-7, column
    assert round(float(log_loss["ci_upper"]), 6) == LOG_LOSS_CI_UPPER_TIES_BY_SOURCE_ROW_ID
