import os
# Set offline/privacy behavior before importing ML or UI libraries.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import html
import logging
import tempfile
from pathlib import Path
import gradio as gr
from config import Settings, ROOT
from localization import TEXT as T, EXAMPLES
from model_service import OffensiveLanguageClassifier, InputError, ModelUnavailable
from batch_service import read_table, classify_table, export_table
from research_service import WordTraceService
from two_branch_service import TwoBranchService, TwoBranchUnavailable

LOGGER = logging.getLogger(__name__)

def choose_text_column(frame):
    """Prefer an obvious text field instead of silently selecting an ID."""
    preferred = ("sentence", "text", "tweet", "content", "comment")
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    for name in preferred:
        if name in lookup:
            return lookup[name]
    return frame.columns[0]

def make_batch_preview(result, text_column):
    """Show only decision-relevant fields while preserving the full download."""
    columns = []
    for candidate in ("sample_id", "example_id", "id"):
        if candidate in result.columns:
            columns.append(candidate)
            break
    if text_column in result.columns:
        columns.append(text_column)
    expected = next(
        (name for name in ("expected_interpretation", "human_label", "gold_label", "label") if name in result.columns),
        None,
    )
    if expected:
        columns.append(expected)
    columns.extend(["model_prediction", "off_probability"])
    if expected:
        result = result.copy()
        result["correct"] = result[expected].astype(str).str.upper() == result["model_prediction"].astype(str).str.upper()
        columns.append("correct")
    if result["processing_error"].fillna("").ne("").any():
        columns.append("processing_error")
    preview = result.loc[:, columns].head(30).copy()
    labels = {
        "sample_id": "Sample ID", "example_id": "Example ID", "id": "ID",
        text_column: "Sentence", "expected_interpretation": "Expected label",
        "human_label": "Expected label", "gold_label": "Expected label", "label": "Expected label",
        "model_prediction": "Model prediction", "off_probability": "OFF probability",
        "correct": "Correct", "processing_error": "Error",
    }
    return preview.rename(columns=labels).replace({True: "Yes", False: "No"})

def result_card(result, threshold=None):
    """Render the result card; ``threshold`` overrides the default low-confidence limit."""
    offensive = result["prediction"] == "OFF"
    label = "Offensive" if offensive else "Not Offensive"
    explanation = "The model detected patterns associated with offensive language." if offensive else "The model did not detect strong patterns associated with offensive language."
    confidence = result["confidence"]*100
    warnings = []
    low_confidence = result["confidence"] < threshold if threshold is not None else result["low_confidence"]
    if low_confidence: warnings.append("Low confidence: manual review is recommended.")
    if result.get("warning"): warnings.append(result["warning"])
    warning = " ".join(html.escape(w) for w in warnings)
    warning_html = f'<p class="result-warning">{warning}</p>' if warning else ""
    return f'<section class="result {"off" if offensive else "not"}" aria-live="polite"><div class="result-top"><span class="result-kicker">CLASSIFICATION</span><span class="result-code">{result["prediction"]}</span></div><h2>{label}</h2><p class="result-summary">{explanation}</p><div class="confidence-row"><strong>Confidence</strong><strong>{confidence:.1f}%</strong></div><div class="meter" role="meter" aria-label="Model confidence" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{confidence:.1f}"><span style="width:{confidence:.1f}%"></span></div><div class="probability-grid"><div><span>OFF probability</span><strong>{result["off_probability"]*100:.1f}%</strong></div><div><span>NOT probability</span><strong>{result["not_probability"]*100:.1f}%</strong></div></div>{warning_html}</section>'

def analyze_text(text, service, threshold=None):
    """Classify one text and return the card, processed text, timing and model version."""
    try:
        result = service.predict(text)
        return result_card(result, threshold), result["processed_text"], f'{result["processing_time_ms"]:.1f} ms', result["model_version"]
    except (InputError, ModelUnavailable) as exc:
        return f'<div class="notice" role="alert">{html.escape(str(exc))}</div>', "", "", ""
    except Exception:
        LOGGER.exception("Single-text analysis failed")
        return '<div class="notice error" role="alert">The text could not be analyzed. Check the model configuration and try again.</div>', "", "", ""

def two_branch_card(result):
    final_off = result["final_off_probability"]
    final_prediction = result["final_prediction"]
    final_label = "Offensive" if final_prediction == "OFF" else "Not Offensive"
    if result["context_used"]:
        context = f'''<div class="branch-card context-branch"><span>BRANCH 2 · CONTEXT</span><h3>{html.escape(result["target_word"])}</h3><p>OFF similarity: <strong>{result["off_similarity"]:.4f}</strong></p><p>NOT similarity: <strong>{result["not_similarity"]:.4f}</strong></p><p>Context score: <strong>{result["context_score"]:+.4f}</strong></p></div>'''
        fusion = f'''<div class="branch-card fusion-branch"><span>FUSION RESULT</span><h3>{final_label}</h3><p>Combined OFF probability: <strong>{final_off*100:.1f}%</strong></p><p>The frozen two-feature logistic layer combined both independent signals.</p></div>'''
    else:
        context = '<div class="branch-card skipped-branch"><span>BRANCH 2 · SKIPPED</span><h3>No supported word</h3><p>The contextual branch did not run.</p></div>'
        fusion = f'''<div class="branch-card fallback-branch"><span>FINAL RESULT · FALLBACK</span><h3>{final_label}</h3><p>OFF probability: <strong>{final_off*100:.1f}%</strong></p><p>No fusion was performed; this is the sentence result.</p></div>'''
    detected = ", ".join(result["detected_words"]) if result["detected_words"] else "None"
    return f'''<section class="two-branch-output"><div class="branch-flow"><div class="branch-card sentence-branch"><span>BRANCH 1 · SENTENCE</span><h3>{result["sentence_prediction"]}</h3><p>OFF probability: <strong>{result["sentence_off_probability"]*100:.1f}%</strong></p><p>Detected supported words: <strong>{html.escape(detected)}</strong></p></div>{context}{fusion}</div><p class="research-boundary">{html.escape(result["explanation"])}</p></section>'''

def analyze_two_branch(text, target_word, service):
    try:
        result = service.predict(text, target_word)
        return two_branch_card(result), result["processed_text"], result["target_word"] or "Not used"
    except (InputError, ModelUnavailable, TwoBranchUnavailable) as exc:
        return f'<div class="notice" role="alert">{html.escape(str(exc))}</div>', "", ""
    except Exception:
        LOGGER.exception("Two-branch analysis failed")
        return '<div class="notice error" role="alert">The two-branch analysis could not be completed. Check the local artifacts and model.</div>', "", ""

def create_app(service=None):
    settings = service.settings if service is not None else Settings()
    if service is None:
        service = OffensiveLanguageClassifier(settings)
        service.load()
    trace_service = WordTraceService(settings.word_trace_data, service)
    two_branch_service = TwoBranchService(settings.two_branch_artifacts, service)
    empty = '<section class="result" aria-live="polite">'+T["empty"]+'</section>'
    with gr.Blocks(title=T["title"], css=(ROOT/"assets/styles.css").read_text(), theme=gr.themes.Soft(), head="<script>"+(ROOT/"assets/arabic.js").read_text()+"</script>", analytics_enabled=False, delete_cache=(300,3600)) as demo:
        gr.HTML('<header class="hero"><div class="eyebrow">'+T["eyebrow"]+'</div><h1>'+T["title"]+'</h1><p>'+T["subtitle"]+'</p><div class="hero-chips"><span>Local inference</span><span>Binary OFF / NOT</span><span>Arabic text</span></div></header>', padding=True)
        status_class = "ready" if service.ready else "unavailable"
        gr.HTML('<div class="status-card '+status_class+'" role="status"><span class="status-dot"></span><div><strong>'+html.escape(service.status)+'</strong><p>'+html.escape(service.reason)+'</p></div></div>', padding=True)
        # Keep the navigation labels short so every independent tool remains
        # visible on ordinary laptop screens. Each tab still has a full
        # descriptive heading inside it.
        with gr.Tab("Single"):
            text=gr.Textbox(label=T["input"],placeholder=T["placeholder"],lines=7,max_lines=14,max_length=settings.max_chars,rtl=True)
            counter=gr.Markdown(f"0 / {settings.max_chars} characters")
            text.change(lambda x:f"{len(x or '')} / {settings.max_chars} characters",text,counter,queue=False,api_name=False)
            gr.Examples(examples=[[x] for x in EXAMPLES], inputs=text,label="Try an example",cache_examples=False)
            with gr.Row():
                analyze=gr.Button(T["analyze"],variant="primary",interactive=service.ready)
                clear=gr.Button(T["clear"])
            card=gr.HTML(empty, padding=True)
            gr.Markdown(T["calibration"])
            with gr.Accordion("Display setting: low-confidence warning",open=False):
                threshold=gr.Slider(0.5,0.95,value=settings.low_confidence,step=0.01,label="Warn when confidence is below",info="Only changes when the warning is shown; it never changes the OFF/NOT decision.")
            with gr.Accordion(T["technical"],open=False):
                processed=gr.Textbox(label="Processed text",interactive=False,rtl=True)
                timing=gr.Textbox(label="Processing time",interactive=False)
                version=gr.Textbox(label="Model version",interactive=False)
            analyze.click(lambda x,t:analyze_text(x,service,t),[text,threshold],[card,processed,timing,version],api_name=False)
            clear.click(lambda:("",empty,"","",""),outputs=[text,card,processed,timing,version],queue=False,api_name=False)
        with gr.Tab("Two-Branch"):
            gr.Markdown(
                "## Context-aware proof of concept\n"
                "This tab is separate from the general classifier. Branch 2 activates only for "
                "**كلب، خنزير، عبد، منحرف، وسخ**. If none is present, the tab clearly falls back "
                "to Branch 1 without claiming fusion."
            )
            branch_status_class = "ready" if two_branch_service.ready else "unavailable"
            gr.HTML(
                f'<div class="status-card {branch_status_class}"><span class="status-dot"></span>'
                f'<div><strong>Two-branch artifacts</strong><p>{html.escape(two_branch_service.reason)}</p></div></div>',
                padding=True,
            )
            branch_text = gr.Textbox(
                label="Arabic sentence", placeholder="Enter a sentence containing a supported word",
                lines=6, max_lines=12, max_length=settings.max_chars, rtl=True,
            )
            branch_word = gr.Dropdown(
                choices=["Auto-detect"] + two_branch_service.eligible_words,
                value="Auto-detect", label="Target word", allow_custom_value=False,
            )
            with gr.Row():
                branch_run = gr.Button("Run the two separate branches", variant="primary", interactive=service.ready)
                branch_clear = gr.Button("Clear")
            branch_output = gr.HTML('<section class="result">Enter a sentence to see Branch 1, Branch 2, and the fusion decision separately.</section>', padding=True)
            with gr.Accordion("Technical trace", open=False):
                branch_processed = gr.Textbox(label="Processed sentence", interactive=False, rtl=True)
                branch_selected = gr.Textbox(label="Context word actually used", interactive=False)
            branch_run.click(
                lambda sentence, word: analyze_two_branch(sentence, word, two_branch_service),
                [branch_text, branch_word], [branch_output, branch_processed, branch_selected], api_name=False,
            )
            branch_clear.click(
                lambda: ("", "Auto-detect", '<section class="result">Enter a sentence to see Branch 1, Branch 2, and the fusion decision separately.</section>', "", ""),
                outputs=[branch_text, branch_word, branch_output, branch_processed, branch_selected],
                queue=False, api_name=False,
            )
            gr.Markdown(
                "**Research boundary:** This model was developed with 60 reviewed examples and tested on "
                "40 newly constructed sentences. It is evidence of feasibility for five words, not a "
                "replacement for the general classifier."
            )
        with gr.Tab("Batch"):
            gr.Markdown(T["batch_help"]+f" Limits: {settings.max_file_mb} MB and {settings.max_rows} rows.")
            upload=gr.File(label=T["file"],file_types=[".csv",".xlsx"],type="filepath")
            column=gr.Dropdown(label=T["column"],choices=[])
            message=gr.Markdown("")
            run=gr.Button(T["batch_button"],interactive=service.ready,variant="primary")
            preview=gr.Dataframe(label=T["preview"],interactive=False,row_count=1)
            download=gr.File(label=T["download"],interactive=False)
            def columns(path):
                if not path:return gr.update(choices=[],value=None),""
                try:
                    frame=read_table(path,settings)
                    selected = choose_text_column(frame)
                    return (
                        gr.update(choices=list(frame.columns), value=selected),
                        f'Loaded {len(frame)} rows. Text column selected: "{selected}".',
                    )
                except Exception as exc:
                    LOGGER.warning("Uploaded file inspection failed: %s", exc, exc_info=True)
                    return gr.update(choices=[],value=None),str(exc) if isinstance(exc,ValueError) else "The file could not be read."
            upload.change(columns,upload,[column,message],api_name=False)
            def batch(path,name,progress=gr.Progress()):
                try:
                    if not service.ready:raise ModelUnavailable("The model is currently unavailable.")
                    if not path:raise InputError("Select a file first.")
                    result=classify_table(read_table(path,settings),name,service,progress)
                    # Export under Gradio's managed cache so delete_cache removes user files.
                    folder=tempfile.mkdtemp(prefix="arabic_results_",dir=demo.GRADIO_CACHE)
                    output=export_table(result,folder)
                    view = make_batch_preview(result, name)
                    off=int((result.model_prediction=="OFF").sum());not_=int((result.model_prediction=="NOT").sum())
                    errors=int(result.processing_error.fillna("").ne("").sum())
                    return view,output,f"OFF: {off} · NOT: {not_} · Errors: {errors}"
                except (ValueError,ModelUnavailable) as exc:return None,None,str(exc)
                except Exception:
                    LOGGER.exception("Batch analysis failed")
                    return None,None,"The file could not be analyzed. Check the configuration and try again."
            run.click(batch,[upload,column],[preview,download,message],api_name=False)
        with gr.Tab("Word Trace"):
            gr.Markdown(
                "## Trace context-dependent words\n"
                "Search the frozen corpus, inspect labels and real model outputs, and compare original "
                "with fine-tuned contextual coordinates when the notebook export is installed."
            )
            with gr.Row():
                trace_word = gr.Textbox(
                    label="Arabic word", placeholder="Example: خنازير", rtl=True,
                    value=trace_service.available_words[0] if trace_service.available_words else "",
                )
                trace_limit = gr.Slider(10, 500, value=100, step=10, label="Maximum displayed sentences")
            with gr.Row():
                trace_search = gr.Button("Search corpus", variant="primary")
                trace_export = gr.Button("Export displayed evidence")
            trace_message = gr.Markdown(
                f"Evidence dataset: {len(trace_service.frame):,} word–sentence occurrences across "
                f"{len(trace_service.available_words):,} selected words."
            )
            trace_table = gr.Dataframe(label="Sentence-level evidence", interactive=False, wrap=True, type="pandas", row_count=1)
            trace_download = gr.File(label="Evidence export", interactive=False)
            trace_plot = gr.Plot(label="Original versus fine-tuned contextual representations")
            trace_plot_status = gr.Markdown(
                "PCA plots appear when the contextual-embedding notebook export is merged into the evidence file."
            )

            def run_trace(word, limit):
                frame, status = trace_service.search(word, int(limit))
                figure = trace_service.plot(word)
                plot_status = "" if figure is not None else (
                    "No saved PCA coordinates are available for this word yet. "
                    "Sentence tracing remains available."
                )
                return frame, status, figure, plot_status

            trace_search.click(
                run_trace, [trace_word, trace_limit],
                [trace_table, trace_message, trace_plot, trace_plot_status], api_name=False,
            )
            trace_export.click(
                lambda frame: trace_service.export(frame, demo.GRADIO_CACHE),
                trace_table, trace_download, api_name=False,
            )

        with gr.Tab("Evidence"):
            gr.Markdown(
                "## Evidence behind the context-aware model\n"
                "These are saved experimental results. This tab does not run classification and does not "
                "change either model."
            )
            gr.Markdown(
                "| Study | Result |\n|---|---:|\n"
                "| Full fine-tuning Macro F1 | **0.9130** |\n"
                "| Frozen encoder Macro F1 | **0.7811** |\n"
                "| Mean silhouette: original → fine-tuned | **0.0395 → 0.5626** |\n"
                "| Mean ARI: original → fine-tuned | **0.0440 → 0.6833** |\n"
                "| Sentence branch accuracy on 40 new examples | **82.5%** |\n"
                "| Combined model accuracy on the same examples | **92.5%** |"
            )
            repository_root = ROOT.parents[1]
            evidence_figures = [
                ("Full versus frozen encoder", repository_root / "experiments/03_full_vs_frozen_encoder/results/full_vs_frozen_performance.png"),
                ("Global contextual separation", repository_root / "experiments/04_contextual_embedding_analysis/figures/global_separation_means.png"),
                ("Five-word manual-label PCA", repository_root / "experiments/05_two_branch_hidden_meaning/figures/manual_label_pca_by_word.png"),
                ("Two-branch comparison", repository_root / "experiments/05_two_branch_hidden_meaning/figures/two_signal_poc_comparison.png"),
            ]
            for label, figure_path in evidence_figures:
                if figure_path.is_file():
                    gr.Image(value=str(figure_path), label=label, interactive=False, show_download_button=False)
        with gr.Tab("Model & Results"):
            gr.Markdown("**Local model version:** "+str(service.model_info()["model_version"]))
            gr.Markdown(T["about_text"])
        with gr.Tab("Guide"):gr.Markdown(T["how_text"])
        gr.Markdown(T["privacy"])
        gr.Markdown(T["ethics"])
    return demo

def launch_options(settings=None):
    settings = settings or Settings()
    return dict(server_name=os.getenv("HOST","127.0.0.1"),server_port=int(os.getenv("PORT","7860")),
                share=False,show_error=False,show_api=False,max_file_size=f"{settings.max_file_mb}mb")

if __name__=="__main__":
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    create_app().queue(default_concurrency_limit=1,max_size=20).launch(**launch_options())
