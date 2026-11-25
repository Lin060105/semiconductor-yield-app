from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]

# Inputs the research pipeline cannot run without.
RESEARCH_FILES = [
    "requirements-lock.txt",
    "config_temporal.yaml",
    "config.yaml",
    "config_research_v2.yaml",
    "data/secom_features.txt",
    "data/secom_labels.txt",
    "data/secom_metadata.yaml",
    "schemas/research-output-schema.yaml",
]

# The legacy Streamlit demo needs these together. The pickles and the processed
# CSV are excluded by .gitignore, so a research-only checkout may not have them;
# the check below then skips instead of failing research CI.
LEGACY_DEMO_FILES = [
    "app.py",
    "utils.py",
    "requirements.txt",
    "Dockerfile",
    "data/secom_processed.csv",
    "output/final_yield_prediction_model.pkl",
    "required_features.pkl",
]
LEGACY_DEMO_MODEL = "output/final_yield_prediction_model.pkl"


def test_research_input_files_exist():
    missing = [path for path in RESEARCH_FILES if not (REPO_ROOT / path).exists()]

    assert missing == []


def test_legacy_demo_files_are_complete_when_demo_model_is_present():
    if not (REPO_ROOT / LEGACY_DEMO_MODEL).exists():
        pytest.skip("Legacy demo model is not part of this checkout.")

    missing = [path for path in LEGACY_DEMO_FILES if not (REPO_ROOT / path).exists()]

    assert missing == []


def test_documentation_mermaid_block_is_closed():
    doc = (REPO_ROOT / "docs" / "data_pipeline.md").read_text(encoding="utf-8")

    assert doc.count("```") % 2 == 0
