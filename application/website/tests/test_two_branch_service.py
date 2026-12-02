import json

import numpy as np
import pytest

from model_service import InputError
from two_branch_service import TwoBranchService


class FakeClassifier:
    ready = True

    def predict(self, text):
        return {
            "prediction": "OFF", "off_probability": 0.8,
            "processed_text": text, "model_version": "test",
        }

    def contextual_embedding(self, text, target_word):
        vector = np.zeros(768, dtype=np.float32)
        vector[0] = 1.0
        return vector


def artifacts(tmp_path):
    metadata = {"eligible_words": ["كلب"], "training_examples": 6}
    fusion = {
        "feature_mean": [0.0, 0.0], "feature_scale": [1.0, 1.0],
        "coefficient": [1.0, 1.0], "intercept": 0.0,
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "fusion_parameters.json").write_text(json.dumps(fusion), encoding="utf-8")
    off = np.zeros(768, dtype=np.float32); off[0] = 1.0
    not_off = np.zeros(768, dtype=np.float32); not_off[1] = 1.0
    np.savez_compressed(tmp_path / "word_centroids.npz", **{"كلب__OFF": off, "كلب__NOT": not_off})
    return tmp_path


def test_supported_word_runs_context_and_fusion(tmp_path):
    service = TwoBranchService(artifacts(tmp_path), FakeClassifier())
    result = service.predict("أنت كلب", "Auto-detect")
    assert result["context_used"] is True
    assert result["target_word"] == "كلب"
    assert result["context_score"] == pytest.approx(1.0)
    assert result["final_off_probability"] > result["sentence_off_probability"]


def test_sentence_without_supported_word_is_explicit_fallback(tmp_path):
    service = TwoBranchService(artifacts(tmp_path), FakeClassifier())
    result = service.predict("هذا مثال عادي", "Auto-detect")
    assert result["context_used"] is False
    assert result["final_off_probability"] == result["sentence_off_probability"]
    assert result["final_prediction"] == result["sentence_prediction"]


def test_selected_word_must_exist_in_sentence(tmp_path):
    service = TwoBranchService(artifacts(tmp_path), FakeClassifier())
    with pytest.raises(InputError):
        service.predict("هذا مثال عادي", "كلب")
