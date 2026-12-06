"""Local-only binary inference; injectable backend exists for tests only."""
import json
import logging
import math
import re
import threading
import time
from pathlib import Path
from config import Settings
from preprocessing import get_preprocessor

LOGGER = logging.getLogger(__name__)
class ModelUnavailable(RuntimeError): pass
class InputError(ValueError): pass

def verify_labels(config):
    ids = {str(k): v for k, v in config.get("id2label", {}).items()}
    if ids != {"0": "NOT", "1": "OFF"}: raise ValueError("Expected saved mapping 0=NOT, 1=OFF")
    reverse = config.get("label2id")
    if reverse is not None and reverse != {"NOT": 0, "OFF": 1}: raise ValueError("Inconsistent label2id")
    if config.get("num_labels", 2) != 2: raise ValueError("Expected binary classifier")

def select_device(torch, requested):
    if requested == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    return torch.device("cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu")

class OffensiveLanguageClassifier:
    def __init__(self, settings=None):
        self.settings = settings or Settings()
        self.ready = False
        self.status = "Model unavailable"
        self.reason = "Install the local model bundle to enable classification."
        self.model = self.tokenizer = self.preprocessor = None
        self.metadata = {}
        self.device = None
        self._lock = threading.RLock()
        self._attempted = False
    def load(self):
        with self._lock:
            if self._attempted: return self.ready
            self._attempted = True
            try:
                directory = self.settings.model_dir
                if not directory.is_dir(): raise FileNotFoundError("model directory")
                for name in ("config.json", "tokenizer_config.json", "model_metadata.json"):
                    if not (directory / name).is_file(): raise FileNotFoundError(name)
                if not any((directory / name).is_file() for name in ("model.safetensors", "model.safetensors.index.json")):
                    raise FileNotFoundError("safetensors weights")
                if not any((directory / name).is_file() for name in ("tokenizer.json", "vocab.txt")):
                    raise FileNotFoundError("saved tokenizer")
                config = json.loads((directory / "config.json").read_text())
                verify_labels(config)
                metadata = json.loads((directory / "model_metadata.json").read_text())
                if metadata.get("max_length") != 128: raise ValueError("max_length")
                # The original Experiment 5 export used `model_name` and
                # `labels`; later website bundles added the equivalent
                # `model_version` and `id2label` fields. Accept both documented
                # formats without requiring users to alter the trained bundle.
                metadata.setdefault("model_version", metadata.get("model_name"))
                metadata.setdefault("id2label", metadata.get("labels"))
                if not isinstance(metadata.get("model_version"), str) or not metadata["model_version"].strip():
                    raise ValueError("model_version")
                verify_labels(metadata)
                function, version = get_preprocessor(self.settings.preprocessing_module, self.settings.preprocessing_verified)
                recorded_preprocessing = metadata.get("preprocessing_version")
                if recorded_preprocessing is not None and version != recorded_preprocessing:
                    raise ValueError("preprocessing version mismatch")
                metadata["preprocessing_version"] = version
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
                model = AutoModelForSequenceClassification.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False, use_safetensors=True)
                verify_labels(model.config.to_dict())
                device = select_device(torch, self.settings.device)
                model.to(device)
                model.eval()
                self.tokenizer, self.model, self.device = tokenizer, model, device
                self.preprocessor, self.metadata = function, metadata
                self.ready = True
                self.status = "Model ready"
                self.reason = "Local inference is running" + (" on CPU; responses may take slightly longer." if str(device) == "cpu" else " on GPU.")
            except Exception:
                # Keep the interface generic, but retain the technical cause in
                # the local terminal so a failed demonstration can be repaired.
                LOGGER.exception("Model activation failed")
                self.ready = False
                self.reason = "The model could not be activated. Check its files, label mapping, preprocessing version, and dependencies."
            return self.ready
    def model_info(self):
        return {"ready": self.ready, "status": self.status, "reason": self.reason,
                "model_version": self.metadata.get("model_version", "Unavailable"), "device": str(self.device)}
    def validate(self, text):
        if not isinstance(text, str) or not text.strip(): raise InputError("Enter a non-empty text.")
        if len(text) > self.settings.max_chars: raise InputError("The text exceeds the allowed character limit.")
    def _probabilities(self, processed):
        import torch
        encoded = self.tokenizer(processed, return_tensors="pt", truncation=True, max_length=128, padding=True)
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = self.model(**encoded).logits
            if logits.ndim != 2 or logits.shape != (len(processed), 2): raise RuntimeError("Invalid logits")
            return torch.softmax(logits, dim=-1).cpu().tolist()
    def predict_batch(self, texts, batch_size=None):
        if not self.ready: raise ModelUnavailable("The model is currently unavailable.")
        texts = list(texts)
        for text in texts: self.validate(text)
        size = batch_size or self.settings.batch_size
        if size <= 0: raise ValueError("batch_size")
        results = []
        with self._lock:
            for offset in range(0, len(texts), size):
                chunk = texts[offset:offset+size]
                started = time.perf_counter()
                processed = [self.preprocessor(text) for text in chunk]
                if any(not isinstance(t, str) or not t.strip() for t in processed): raise InputError("The text is empty after preprocessing.")
                probabilities = self._probabilities(processed)
                if len(probabilities) != len(chunk): raise RuntimeError("Invalid result count")
                elapsed = (time.perf_counter()-started)*1000/len(chunk)
                for text, clean, probs in zip(chunk, processed, probabilities):
                    if len(probs) != 2 or any(not math.isfinite(p) or not 0<=p<=1 for p in probs) or abs(sum(probs)-1)>1e-5:
                        raise RuntimeError("Invalid probabilities")
                    label = "OFF" if probs[1] > probs[0] else "NOT"
                    confidence = max(probs)
                    arabic_letters = len(re.findall(r"[\u0621-\u064a]", text))
                    all_letters = sum(c.isalpha() for c in text)
                    warning = None if arabic_letters and arabic_letters / max(1, all_letters) >= 0.2 else "This model is designed primarily for Arabic; this result may be unreliable."
                    results.append(dict(prediction=label, not_probability=probs[0], off_probability=probs[1], confidence=confidence,
                        low_confidence=confidence<self.settings.low_confidence, processed_text=clean,
                        processing_time_ms=elapsed, model_version=self.metadata["model_version"], warning=warning))
        return results
    def predict(self, text): return self.predict_batch([text])[0]

    def contextual_embedding(self, text, target_word):
        """Extract the normalized contextual vector for one word occurrence.

        This method is used only by the separate two-branch research service.
        It does not change the ordinary sentence-classification pipeline.
        """
        if not self.ready: raise ModelUnavailable("The model is currently unavailable.")
        self.validate(text)
        if not isinstance(target_word, str) or not target_word.strip():
            raise InputError("Select a supported target word.")
        processed = self.preprocessor(text)
        start = processed.find(target_word)
        if start < 0:
            raise InputError(f"The selected word {target_word!r} is not present after preprocessing.")
        end = start + len(target_word)
        import torch
        encoded = self.tokenizer(
            processed, return_tensors="pt", truncation=True, max_length=128,
            return_offsets_mapping=True,
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()
        positions = [
            index for index, (left, right) in enumerate(offsets)
            if right > left and left < end and right > start
        ]
        if not positions:
            raise InputError("The selected word was truncated or could not be aligned to tokens.")
        model_inputs = {key: value.to(self.device) for key, value in encoded.items()}
        with self._lock, torch.inference_mode():
            hidden = self.model.base_model(**model_inputs).last_hidden_state[0]
            vector = hidden[positions].mean(dim=0)
            vector = vector / torch.clamp(torch.linalg.vector_norm(vector), min=1e-12)
        return vector.detach().cpu().numpy()
