from app import create_app, analyze_text, result_card, choose_text_column, make_batch_preview
from config import Settings
from model_service import OffensiveLanguageClassifier
import pandas as pd

def test_batch_defaults_to_sentence_and_has_compact_preview():
    frame = pd.DataFrame({
        "sample_id": [1], "sentence": ["مرحبا"], "expected_interpretation": ["NOT"],
        "model_prediction": ["NOT"], "off_probability": [0.1], "processing_error": [""],
        "not_probability": [0.9], "model_confidence": [0.9], "low_confidence": [False],
        "processed_text": ["مرحبا"], "model_version": ["test"],
    })
    assert choose_text_column(frame) == "sentence"
    preview = make_batch_preview(frame, "sentence")
    assert list(preview.columns) == ["Sample ID", "Sentence", "Expected label", "Model prediction", "OFF probability", "Correct"]
    assert preview.iloc[0]["Correct"] == "Yes"

def test_unavailable_ui(tmp_path):
    service=OffensiveLanguageClassifier(Settings(model_dir=tmp_path/"missing"));service.load()
    app=create_app(service)
    config=app.get_config_file()
    buttons=[c["props"] for c in config["components"] if c["type"]=="button"]
    assert all(not p["interactive"] for p in buttons if p["value"] in {"Analyze Text","Analyze File"})
    result=analyze_text("مرحبا",service)
    assert "currently unavailable" in result[0]
    assert result[1:]==("","","")

def test_ready_ui_and_callback(fake_service):
    app=create_app(fake_service)
    assert app.get_config_file()["components"]
    result=analyze_text("مرحبا",fake_service)
    assert "Offensive" in result[0]
    assert result[1]=="مرحبا"

def test_escape_warning(fake_service):
    result=fake_service.predict("مرحبا");result["warning"]="<script>alert(1)</script>"
    assert "<script>" not in result_card(result)


def test_actual_http_startup(tmp_path):
    import socket,json,urllib.request
    from app import launch_options
    service=OffensiveLanguageClassifier(Settings(model_dir=tmp_path/"absent"));service.load()
    app=create_app(service)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
    options=launch_options(service.settings)
    options.update(server_name="127.0.0.1",server_port=port,prevent_thread_lock=True,quiet=True)
    try:
        app.queue(default_concurrency_limit=1,max_size=20).launch(**options)
        response=urllib.request.urlopen(f"http://127.0.0.1:{port}/config",timeout=5)
        assert response.status==200
        config=json.load(response)
        assert "navigator" in config["head"]
        buttons=[c["props"] for c in config["components"] if c["type"]=="button"]
        assert all(not c["interactive"] for c in buttons if c["value"] in {"Analyze Text","Analyze File"})
    finally:app.close()
