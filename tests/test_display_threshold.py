"""The low-confidence warning threshold changes only the warning, never the label."""

import sys
from pathlib import Path

WEBSITE = Path(__file__).resolve().parents[1] / "application" / "website"
sys.path.insert(0, str(WEBSITE))

from app import analyze_text, result_card  # noqa: E402


def _result(confidence):
    return {
        "prediction": "OFF",
        "confidence": confidence,
        "low_confidence": confidence < 0.65,
        "off_probability": confidence,
        "not_probability": 1 - confidence,
        "warning": None,
    }


def test_default_uses_stored_flag():
    assert "Low confidence" not in result_card(_result(0.70))
    assert "Low confidence" in result_card(_result(0.60))


def test_slider_threshold_overrides_warning_only():
    card = result_card(_result(0.70), threshold=0.80)
    assert "Low confidence" in card and ">OFF<" in card
    assert "Low confidence" not in result_card(_result(0.70), threshold=0.60)


def test_analyze_text_accepts_threshold(monkeypatch):
    class Service:
        def predict(self, text):
            return dict(
                _result(0.70), processed_text=text, processing_time_ms=1.0, model_version="t"
            )

    assert "Low confidence" in analyze_text("x", Service(), 0.90)[0]
