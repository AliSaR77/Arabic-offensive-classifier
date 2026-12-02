import pandas as pd

from research_service import DISPLAY_COLUMNS, WordTraceService


def _evidence(path):
    frame = pd.DataFrame([
        {
            "evidence_id": "TRACE-1",
            "search_word": "تحرش",
            "sentence": "مثال عن التحرش",
            "source": "test",
            "gold_label": "OFF",
            "directness_label": "indirect",
            "model_prediction": "",
            "off_probability": "",
            "prediction_correct": "",
        },
        {
            "evidence_id": "TRACE-2",
            "search_word": "مدينة",
            "sentence": "هذه مدينة جميلة",
            "source": "test",
            "gold_label": "NOT",
            "directness_label": "",
            "model_prediction": "",
            "off_probability": "",
            "prediction_correct": "",
        },
    ])
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def test_search_without_model_never_invents_predictions(tmp_path):
    path = tmp_path / "evidence.csv"
    _evidence(path)
    classifier = type("Classifier", (), {"ready": False})()
    service = WordTraceService(path, classifier)
    result, message = service.search("تحرش")
    assert len(result) == 1
    assert result.iloc[0]["model_prediction"] == ""
    assert "model bundle" in message


def test_search_uses_real_classifier_result_when_ready(tmp_path):
    path = tmp_path / "evidence.csv"
    _evidence(path)

    class Classifier:
        ready = True

        def predict_batch(self, texts):
            return [{"prediction": "OFF", "off_probability": 0.91, "not_probability": 0.09} for _ in texts]

    result, _ = WordTraceService(path, Classifier()).search("تحرش")
    assert result.iloc[0]["model_prediction"] == "OFF"
    assert result.iloc[0]["prediction_correct"] == "True"


def test_export_preserves_displayed_rows(tmp_path):
    path = tmp_path / "evidence.csv"
    _evidence(path)
    service = WordTraceService(path, type("Classifier", (), {"ready": False})())
    result, _ = service.search("مدينة")
    exported = service.export(result, tmp_path)
    restored = pd.read_csv(exported)
    assert list(restored.columns) == DISPLAY_COLUMNS
    assert restored.iloc[0]["evidence_id"] == "TRACE-2"
