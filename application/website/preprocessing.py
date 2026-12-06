"""Adapter only. No guessed normalization or production identity fallback."""

import importlib
from functools import lru_cache
from config import Settings


class PreprocessingUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=8)
def get_preprocessor(module_name, verified):
    if not verified:
        raise PreprocessingUnavailable("Training-compatible preprocessing has not been verified.")
    module = importlib.import_module(module_name)
    function = getattr(module, "preprocess_text", None)
    version = getattr(module, "PREPROCESSING_VERSION", None)
    if not callable(function) or not isinstance(version, str) or not version.strip():
        raise PreprocessingUnavailable("The preprocessing module or version is incomplete.")
    return function, version


def preprocess_text(text):
    settings = Settings()
    function, _ = get_preprocessor(settings.preprocessing_module, settings.preprocessing_verified)
    result = function(text)
    if not isinstance(result, str):
        raise PreprocessingUnavailable("Preprocessing did not return valid text.")
    return result
