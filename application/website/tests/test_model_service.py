from types import SimpleNamespace
import pytest
from config import Settings
from model_service import OffensiveLanguageClassifier, ModelUnavailable, InputError, verify_labels, select_device

def test_missing_model(tmp_path):
    service=OffensiveLanguageClassifier(Settings(model_dir=tmp_path/"absent"))
    assert not service.load()
    assert service.status=="Model unavailable"
    with pytest.raises(ModelUnavailable):service.predict("مرحبا")

@pytest.mark.parametrize("mapping",[{"0":"OFF","1":"NOT"},{"0":"LABEL_0","1":"LABEL_1"},{}])
def test_reject_bad_labels(mapping):
    with pytest.raises(ValueError):verify_labels({"id2label":mapping})

def test_good_labels():verify_labels({"id2label":{"0":"NOT","1":"OFF"},"label2id":{"NOT":0,"OFF":1}})

@pytest.mark.parametrize("text",["","   ","x"*31])
def test_invalid_input(fake_service,text):
    with pytest.raises(InputError):fake_service.predict(text)

def test_results(fake_service):
    results=fake_service.predict_batch(["مرحبا","hello"])
    assert results[0]["prediction"]=="OFF"
    assert sum([results[0]["not_probability"],results[0]["off_probability"]])==pytest.approx(1)
    assert results[1]["warning"]
    assert results[0]["warning"] is None

def test_cpu_fallback():
    torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False),device=lambda x:x)
    assert select_device(torch,"auto")=="cpu"
    with pytest.raises(RuntimeError):select_device(torch,"cuda")

def test_nan_probabilities_rejected(fake_service):
    fake_service._probabilities=lambda texts:[[float("nan"),0.5]]
    with pytest.raises(RuntimeError):fake_service.predict("مرحبا")

def test_load_only_once(tmp_path):
    service=OffensiveLanguageClassifier(Settings(model_dir=tmp_path/"missing"))
    service.load();service._attempted=True
    assert not service.load()

def test_repeated_inference_is_stable(fake_service):
    expected = fake_service.predict("مرحبا")
    for _ in range(250):
        result = fake_service.predict("مرحبا")
        assert result["prediction"] == expected["prediction"]
        assert result["off_probability"] == pytest.approx(expected["off_probability"])
        assert result["not_probability"] == pytest.approx(expected["not_probability"])

def test_verified_bundle_loads_offline_once(tmp_path,monkeypatch):
    import json,sys
    from preprocessing import get_preprocessor
    labels={"0":"NOT","1":"OFF"}
    (tmp_path/'config.json').write_text(json.dumps({'id2label':labels}))
    (tmp_path/'tokenizer_config.json').write_text('{}')
    (tmp_path/'tokenizer.json').write_text('{}')
    (tmp_path/'model.safetensors').write_bytes(b'test only')
    # Match the original Experiment 5 export format. The loader accepts this
    # without requiring users to edit the authentic private bundle.
    (tmp_path/'model_metadata.json').write_text(json.dumps({'labels':labels,'max_length':128,'model_name':'test'}))
    calls=[]
    class Model:
        config=SimpleNamespace(to_dict=lambda:{'id2label':labels})
        def to(self,device):calls.append(('device',device))
        def eval(self):calls.append(('eval',True))
    def loader(name):
        def load(path,**kwargs):calls.append((name,kwargs));return Model() if name=='model' else object()
        return SimpleNamespace(from_pretrained=load)
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False),device=lambda x:x))
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(AutoTokenizer=loader('tokenizer'),AutoModelForSequenceClassification=loader('model')))
    monkeypatch.setitem(sys.modules,'verified_test_preprocessing',SimpleNamespace(preprocess_text=lambda x:x,PREPROCESSING_VERSION='v1'))
    get_preprocessor.cache_clear()
    service=OffensiveLanguageClassifier(Settings(model_dir=tmp_path,preprocessing_module='verified_test_preprocessing',preprocessing_verified=True))
    assert service.load()
    assert service.load()
    assert service.model_info()['model_version']=='test'
    assert len([c for c in calls if c[0]=='model'])==1
    for name,kwargs in calls:
        if name in {'model','tokenizer'}:
            assert kwargs['local_files_only'] is True
            assert kwargs['trust_remote_code'] is False
    assert ('eval',True) in calls
