"""Isolated inference service for the five-word two-branch proof of concept."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np

from model_service import InputError, ModelUnavailable

LOGGER = logging.getLogger(__name__)


class TwoBranchUnavailable(RuntimeError):
    pass


class TwoBranchService:
    def __init__(self, artifact_dir: Path, classifier):
        self.artifact_dir = Path(artifact_dir)
        self.classifier = classifier
        self.ready = False
        self.reason = "Two-branch artifacts are not installed."
        self.metadata = {}
        self.centroids = {}
        self.fusion = {}
        self._load()

    def _load(self):
        try:
            metadata_path = self.artifact_dir / "metadata.json"
            centroids_path = self.artifact_dir / "word_centroids.npz"
            fusion_path = self.artifact_dir / "fusion_parameters.json"
            if not all(path.is_file() for path in (metadata_path, centroids_path, fusion_path)):
                raise FileNotFoundError("required two-branch artifacts")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            fusion = json.loads(fusion_path.read_text(encoding="utf-8"))
            eligible = metadata.get("eligible_words")
            if not isinstance(eligible, list) or not eligible:
                raise ValueError("eligible_words")
            archive = np.load(centroids_path)
            centroids = {}
            for word in eligible:
                off = np.asarray(archive[f"{word}__OFF"], dtype=np.float32)
                not_off = np.asarray(archive[f"{word}__NOT"], dtype=np.float32)
                if off.shape != (768,) or not_off.shape != (768,):
                    raise ValueError(f"invalid centroid for {word}")
                centroids[word] = {"OFF": self._unit(off), "NOT": self._unit(not_off)}
            for key in ("feature_mean", "feature_scale", "coefficient"):
                if len(fusion.get(key, [])) != 2:
                    raise ValueError(key)
            self.metadata, self.centroids, self.fusion = metadata, centroids, fusion
            self.ready = True
            self.reason = "Five-word context model and fusion parameters are ready."
        except Exception:
            LOGGER.exception("Two-branch artifact validation failed")
            self.ready = False
            self.reason = "The two-branch artifacts could not be verified. Rebuild them from Experiment 5."
        return self.ready

    @staticmethod
    def _unit(vector):
        vector = np.asarray(vector, dtype=np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    @property
    def eligible_words(self):
        return list(self.metadata.get("eligible_words", []))

    def detected_words(self, sentence):
        sentence = sentence or ""
        return [word for word in self.eligible_words if word in sentence]

    def _fusion_probability(self, sentence_logit, context_score):
        features = np.asarray([sentence_logit, context_score], dtype=np.float64)
        mean = np.asarray(self.fusion["feature_mean"], dtype=np.float64)
        scale = np.asarray(self.fusion["feature_scale"], dtype=np.float64)
        coefficient = np.asarray(self.fusion["coefficient"], dtype=np.float64)
        standardized = (features - mean) / np.where(scale == 0, 1.0, scale)
        logit = float(standardized @ coefficient + float(self.fusion["intercept"]))
        return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit))))

    def predict(self, sentence, target_word="Auto-detect"):
        if not getattr(self.classifier, "ready", False):
            raise ModelUnavailable("Install the local Experiment 5 model to use this tab.")
        sentence_result = self.classifier.predict(sentence)
        p_sentence = float(sentence_result["off_probability"])
        detected = self.detected_words(sentence)
        if target_word in (None, "", "Auto-detect"):
            target_word = detected[0] if detected else None
        elif target_word not in self.eligible_words:
            raise InputError("Select one of the five supported words or use Auto-detect.")
        elif target_word not in sentence:
            raise InputError(f"The selected word {target_word!r} is not present in the sentence.")

        base = {
            "sentence_prediction": sentence_result["prediction"],
            "sentence_off_probability": p_sentence,
            "detected_words": detected,
            "target_word": target_word or "",
            "processed_text": sentence_result["processed_text"],
            "model_version": sentence_result["model_version"],
        }
        if target_word is None:
            return {
                **base, "context_used": False, "off_similarity": None,
                "not_similarity": None, "context_score": None,
                "final_off_probability": p_sentence,
                "final_prediction": sentence_result["prediction"],
                "explanation": "No supported word was found. Only the independent Experiment 5 sentence branch was used.",
            }
        if not self.ready:
            raise TwoBranchUnavailable(self.reason)

        vector = self._unit(self.classifier.contextual_embedding(sentence, target_word))
        off_similarity = float(vector @ self.centroids[target_word]["OFF"])
        not_similarity = float(vector @ self.centroids[target_word]["NOT"])
        context_score = off_similarity - not_similarity
        clipped = min(max(p_sentence, 1e-6), 1 - 1e-6)
        sentence_logit = math.log(clipped / (1 - clipped))
        final_probability = self._fusion_probability(sentence_logit, context_score)
        return {
            **base, "context_used": True, "off_similarity": off_similarity,
            "not_similarity": not_similarity, "context_score": context_score,
            "final_off_probability": final_probability,
            "final_prediction": "OFF" if final_probability >= 0.5 else "NOT",
            "explanation": "The separate contextual branch was activated and combined with the sentence branch by the frozen fusion layer.",
        }
