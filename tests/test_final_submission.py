"""Release gate tests: deliberately incomplete fixtures, never scientific evidence."""
from scripts.build_final_submission import validate, allowed_source, REQUIRED

def test_missing_evidence_refuses_final_zip(tmp_path):
    failures=validate(tmp_path,"fixture-not-a-commit")
    assert all(any(name in e for e in failures) for name in REQUIRED)
    assert any("captures" in e for e in failures)

def test_secrets_and_model_blobs_not_archived_from_source():
    assert not allowed_source(".env")
    assert not allowed_source(".streamlit/secrets.toml")
    assert not allowed_source("scripts/kaggle.json")
    assert not allowed_source("src/checkpoint.pt")
    assert allowed_source("scripts/run_scientific_pipeline.py")
    assert allowed_source(".streamlit/config.toml")
