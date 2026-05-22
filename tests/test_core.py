from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_critical_project_files_exist():
    required_files = [
        "app.py",
        "utils.py",
        "requirements.txt",
        "train_upgrade.py",
        "Dockerfile",
        "data/secom_processed.csv",
        "output/final_yield_prediction_model.pkl",
        "required_features.pkl",
    ]

    missing = [path for path in required_files if not (REPO_ROOT / path).exists()]

    assert missing == []


def test_documentation_mermaid_block_is_closed():
    doc = (REPO_ROOT / "docs" / "data_pipeline.md").read_text(encoding="utf-8")

    assert doc.count("```") % 2 == 0
