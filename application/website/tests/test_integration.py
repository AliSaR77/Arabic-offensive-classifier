"""Opt-in checks against saved outputs from the real Experiment 5 model."""
import os
from pathlib import Path
import pandas as pd
import pytest
from config import Settings
from model_service import OffensiveLanguageClassifier
pytestmark=pytest.mark.integration
@pytest.fixture(scope="module")
def real_service():
    if os.getenv("RUN_MODEL_INTEGRATION")!="1":pytest.skip("Real model integration not enabled")
    service=OffensiveLanguageClassifier(Settings())
    assert service.load(), "Model/preprocessing not ready; inspect local bundle and metadata"
    return service

def saved_cases():
    default = Path(__file__).resolve().parents[1] / "review_outputs" / "two_branch_untouched_predictions.csv"
    path = Path(os.environ.get("PREDICTION_REFERENCE", default))
    assert path.is_file(), "Saved Experiment 5 prediction reference is missing"
    frame = pd.read_csv(path)
    cases = pd.concat([
        frame[frame.sentence_prediction == "NOT"].head(1),
        frame[frame.sentence_prediction == "OFF"].head(1),
    ], ignore_index=True)
    assert len(cases) == 2
    return cases

def test_saved_prediction_parity(real_service):
    for case in saved_cases().itertuples(index=False):
        result=real_service.predict(case.sentence)
        assert result["prediction"]==case.sentence_prediction
        assert result["off_probability"]==pytest.approx(case.sentence_off_probability,abs=1e-4)
        assert result["not_probability"]==pytest.approx(1-case.sentence_off_probability,abs=1e-4)
        assert real_service.predict(case.sentence)["confidence"]==pytest.approx(result["confidence"],abs=1e-6)

def test_batch_matches_single(real_service):
    cases=saved_cases()
    results=real_service.predict_batch(cases.sentence.tolist())
    for result,case in zip(results,cases.itertuples(index=False)):
        assert result["prediction"]==case.sentence_prediction
        assert result["off_probability"]==pytest.approx(case.sentence_off_probability,abs=1e-4)
