"""Opt-in real-model parity tests. No mock inference here."""
import json
import os
from pathlib import Path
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

def test_notebook_parity(real_service):
    path=Path(os.environ.get("NOTEBOOK_REFERENCE","integration/notebook_reference.json"))
    assert path.is_file(), "Supply actual notebook outputs, not the example template"
    cases=json.loads(path.read_text(encoding="utf-8"))["cases"]
    assert len(cases)>=2 and {c["prediction"] for c in cases}=={"NOT","OFF"}, "Include known examples of both classes"
    for case in cases:
        result=real_service.predict(case["text"])
        assert result["processed_text"]==case["processed_text"]
        tokens=real_service.tokenizer(case["processed_text"],truncation=True,max_length=128)["input_ids"]
        assert tokens==case["input_ids"]
        assert result["prediction"]==case["prediction"]
        assert result["not_probability"]==pytest.approx(case["not_probability"],abs=1e-4)
        assert result["off_probability"]==pytest.approx(case["off_probability"],abs=1e-4)
        assert real_service.predict(case["text"])["confidence"]==pytest.approx(result["confidence"],abs=1e-6)

def test_batch_matches_single(real_service):
    cases=json.loads(Path(os.environ.get("NOTEBOOK_REFERENCE","integration/notebook_reference.json")).read_text(encoding="utf-8"))["cases"]
    results=real_service.predict_batch([c["text"] for c in cases])
    for result,case in zip(results,cases):
        assert result["prediction"]==case["prediction"]
        assert result["off_probability"]==pytest.approx(case["off_probability"],abs=1e-4)
