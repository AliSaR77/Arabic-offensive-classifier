import os
# Set offline/privacy behavior before importing ML or UI libraries.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import html
import tempfile
from pathlib import Path
import gradio as gr
from config import Settings, ROOT
from localization import TEXT as T, EXAMPLES
from model_service import OffensiveLanguageClassifier, InputError, ModelUnavailable
from batch_service import read_table, classify_table, export_table, RESULT_COLUMNS, ARABIC_COLUMNS
from research_service import WordTraceService

def result_card(result):
    offensive = result["prediction"] == "OFF"
    label = "Offensive" if offensive else "Not Offensive"
    explanation = "The model detected patterns associated with offensive language." if offensive else "The model did not detect strong patterns associated with offensive language."
    confidence = result["confidence"]*100
    warnings = []
    if result["low_confidence"]: warnings.append("Low confidence: manual review is recommended.")
    if result.get("warning"): warnings.append(result["warning"])
    warning = " ".join(html.escape(w) for w in warnings)
    warning_html = f'<p class="result-warning">{warning}</p>' if warning else ""
    return f'<section class="result {"off" if offensive else "not"}" aria-live="polite"><div class="result-top"><span class="result-kicker">CLASSIFICATION</span><span class="result-code">{result["prediction"]}</span></div><h2>{label}</h2><p class="result-summary">{explanation}</p><div class="confidence-row"><strong>Confidence</strong><strong>{confidence:.1f}%</strong></div><div class="meter" role="meter" aria-label="Model confidence" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{confidence:.1f}"><span style="width:{confidence:.1f}%"></span></div><div class="probability-grid"><div><span>OFF probability</span><strong>{result["off_probability"]*100:.1f}%</strong></div><div><span>NOT probability</span><strong>{result["not_probability"]*100:.1f}%</strong></div></div>{warning_html}</section>'

def analyze_text(text, service):
    try:
        result = service.predict(text)
        return result_card(result), result["processed_text"], f'{result["processing_time_ms"]:.1f} ms', result["model_version"]
    except (InputError, ModelUnavailable) as exc:
        return f'<div class="notice" role="alert">{html.escape(str(exc))}</div>', "", "", ""
    except Exception:
        return '<div class="notice error" role="alert">The text could not be analyzed. Check the model configuration and try again.</div>', "", "", ""

def create_app(service=None):
    settings = service.settings if service is not None else Settings()
    if service is None:
        service = OffensiveLanguageClassifier(settings)
        service.load()
    trace_service = WordTraceService(settings.word_trace_data, service)
    empty = '<section class="result" aria-live="polite">'+T["empty"]+'</section>'
    with gr.Blocks(title=T["title"], css=(ROOT/"assets/styles.css").read_text(), theme=gr.themes.Soft(), head="<script>"+(ROOT/"assets/arabic.js").read_text()+"</script>", analytics_enabled=False, delete_cache=(300,3600)) as demo:
        gr.HTML('<header class="hero"><div class="eyebrow">'+T["eyebrow"]+'</div><h1>'+T["title"]+'</h1><p>'+T["subtitle"]+'</p><div class="hero-chips"><span>Local inference</span><span>Binary OFF / NOT</span><span>Arabic text</span></div></header>')
        status_class = "ready" if service.ready else "unavailable"
        gr.HTML('<div class="status-card '+status_class+'" role="status"><span class="status-dot"></span><div><strong>'+html.escape(service.status)+'</strong><p>'+html.escape(service.reason)+'</p></div></div>')
        with gr.Tab(T["single"]):
            text=gr.Textbox(label=T["input"],placeholder=T["placeholder"],lines=7,max_lines=14,max_length=settings.max_chars,rtl=True)
            counter=gr.Markdown(f"0 / {settings.max_chars} characters")
            text.change(lambda x:f"{len(x or '')} / {settings.max_chars} characters",text,counter,queue=False,api_name=False)
            gr.Examples(examples=[[x] for x in EXAMPLES], inputs=text,label="Try an example",cache_examples=False)
            with gr.Row():
                analyze=gr.Button(T["analyze"],variant="primary",interactive=service.ready)
                clear=gr.Button(T["clear"])
            card=gr.HTML(empty)
            gr.Markdown(T["calibration"])
            with gr.Accordion(T["technical"],open=False):
                processed=gr.Textbox(label="Processed text",interactive=False,rtl=True)
                timing=gr.Textbox(label="Processing time",interactive=False)
                version=gr.Textbox(label="Model version",interactive=False)
            analyze.click(lambda x:analyze_text(x,service),text,[card,processed,timing,version],api_name=False)
            clear.click(lambda:("",empty,"","",""),outputs=[text,card,processed,timing,version],queue=False,api_name=False)
        with gr.Tab(T["batch"]):
            gr.Markdown(T["batch_help"]+f" Limits: {settings.max_file_mb} MB and {settings.max_rows} rows.")
            upload=gr.File(label=T["file"],file_types=[".csv",".xlsx"],type="filepath")
            column=gr.Dropdown(label=T["column"],choices=[])
            message=gr.Markdown("")
            run=gr.Button(T["batch_button"],interactive=service.ready,variant="primary")
            preview=gr.Dataframe(label=T["preview"],interactive=False)
            download=gr.File(label=T["download"],interactive=False)
            def columns(path):
                if not path:return gr.update(choices=[],value=None),""
                try:
                    frame=read_table(path,settings)
                    return gr.update(choices=list(frame.columns),value=frame.columns[0]),f"Loaded {len(frame)} rows."
                except Exception as exc:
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
                    view=result.head(30).rename(columns=dict(zip(RESULT_COLUMNS,ARABIC_COLUMNS)))
                    view=view.replace({True:"Yes",False:"No"})
                    off=int((result.model_prediction=="OFF").sum());not_=int((result.model_prediction=="NOT").sum())
                    errors=int(result.processing_error.fillna("").ne("").sum())
                    return view,output,f"OFF: {off} · NOT: {not_} · Errors: {errors}"
                except (ValueError,ModelUnavailable) as exc:return None,None,str(exc)
                except Exception:return None,None,"The file could not be analyzed. Check the configuration and try again."
            run.click(batch,[upload,column],[preview,download,message],api_name=False)
        with gr.Tab("Context Trace"):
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
            trace_table = gr.Dataframe(label="Sentence-level evidence", interactive=False, wrap=True, type="pandas")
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

            gr.Markdown("## Minimal-pair and token-attribution analysis")
            gr.Markdown(
                "Edit one expression while keeping the rest of the sentence as similar as possible. "
                "The comparison uses the installed local model only."
            )
            original_text = gr.Textbox(label="Original sentence", lines=4, rtl=True)
            edited_text = gr.Textbox(label="Edited sentence", lines=4, rtl=True)
            compare_button = gr.Button(
                "Compare prediction and attribution", variant="primary", interactive=service.ready,
            )
            pair_message = gr.Markdown(
                "The local model bundle is required for predictions and integrated gradients."
                if not service.ready else "Ready for local minimal-pair analysis."
            )
            pair_results = gr.Dataframe(label="Prediction comparison", interactive=False, wrap=True)
            attribution_results = gr.Dataframe(
                label="Token attribution for the OFF score", interactive=False, wrap=True,
            )
            compare_button.click(
                trace_service.compare_pair, [original_text, edited_text],
                [pair_results, attribution_results, pair_message], api_name=False,
            )
        with gr.Tab(T["about"]):
            gr.Markdown("**Local model version:** "+str(service.model_info()["model_version"]))
            gr.Markdown(T["about_text"])
        with gr.Tab(T["how"]):gr.Markdown(T["how_text"])
        gr.Markdown(T["privacy"])
        gr.Markdown(T["ethics"])
    return demo

def launch_options(settings=None):
    settings = settings or Settings()
    return dict(server_name=os.getenv("HOST","127.0.0.1"),server_port=int(os.getenv("PORT","7860")),
                share=False,show_error=False,show_api=False,max_file_size=f"{settings.max_file_mb}mb")

if __name__=="__main__":
    create_app().queue(default_concurrency_limit=1,max_size=20).launch(**launch_options())
