import sys
from types import SimpleNamespace
import pytest
from preprocessing import get_preprocessor, preprocess_text, PreprocessingUnavailable

def test_unverified_never_calls_preprocessor(monkeypatch):
    monkeypatch.setenv("PREPROCESSING_VERIFIED","false")
    with pytest.raises(PreprocessingUnavailable):preprocess_text("أَهلاً")

def test_injected_function_is_used_without_extra_normalization(monkeypatch):
    get_preprocessor.cache_clear()
    raw="أَـ https://example.test @name"
    seen=[]
    def function(text):seen.append(text);return "exact notebook result"
    monkeypatch.setitem(sys.modules,"test_training",SimpleNamespace(preprocess_text=function,PREPROCESSING_VERSION="test-v1"))
    monkeypatch.setenv("PREPROCESSING_MODULE","test_training")
    monkeypatch.setenv("PREPROCESSING_VERIFIED","true")
    assert preprocess_text(raw)=="exact notebook result"
    assert seen==[raw]

def test_version_required(monkeypatch):
    get_preprocessor.cache_clear()
    monkeypatch.setitem(sys.modules,"bad_training",SimpleNamespace(preprocess_text=lambda text:text))
    with pytest.raises(PreprocessingUnavailable):get_preprocessor("bad_training",True)
