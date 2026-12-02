"""Local-only binary inference; injectable backend exists for tests only."""
import json
import math
import re
import threading
import time
from pathlib import Path
from config import Settings
from preprocessing import get_preprocessor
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
                for key in ("model_version", "preprocessing_version"):
                    if not isinstance(metadata.get(key), str) or not metadata[key].strip(): raise ValueError(key)
                if metadata.get("max_length") != 128: raise ValueError("max_length")
                verify_labels(metadata)
                function, version = get_preprocessor(self.settings.preprocessing_module, self.settings.preprocessing_verified)
                if version != metadata["preprocessing_version"]: raise ValueError("preprocessing version mismatch")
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
                # Do not expose paths, third-party exceptions or raw input in logs/UI.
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

    def integrated_gradients(self, text, steps=16):
        """Return token attributions for the OFF logit using integrated gradients.

        This is an explanatory research aid, not a calibrated causal explanation.
        It runs only against the already-loaded local model and never downloads a
        model or sends text to an external service.
        """
        if not self.ready: raise ModelUnavailable("The model is currently unavailable.")
        self.validate(text)
        if not 4 <= int(steps) <= 128: raise ValueError("steps must be between 4 and 128")
        import torch
        processed = self.preprocessor(text)
        encoded = self.tokenizer(processed, return_tensors="pt", truncation=True, max_length=128)
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        input_ids = encoded.pop("input_ids")
        embedding_layer = self.model.get_input_embeddings()
        input_embeddings = embedding_layer(input_ids).detach()
        baseline = torch.zeros_like(input_embeddings)
        total_gradient = torch.zeros_like(input_embeddings)

        with self._lock:
            for alpha in torch.linspace(0.0, 1.0, int(steps), device=self.device):
                interpolated = (baseline + alpha * (input_embeddings - baseline)).detach()
                interpolated.requires_grad_(True)
                self.model.zero_grad(set_to_none=True)
                off_logit = self.model(inputs_embeds=interpolated, **encoded).logits[0, 1]
                gradient = torch.autograd.grad(off_logit, interpolated)[0]
                total_gradient += gradient.detach()

        attribution = ((input_embeddings - baseline) * total_gradient / int(steps)).sum(dim=-1).abs()[0]
        maximum = float(attribution.max().item()) if attribution.numel() else 0.0
        if maximum > 0: attribution = attribution / maximum
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0].detach().cpu().tolist())
        special = set(getattr(self.tokenizer, "all_special_tokens", []))
        return [
            {"token": token, "attribution": round(float(score), 6)}
            for token, score in zip(tokens, attribution.detach().cpu().tolist())
            if token not in special
        ]
