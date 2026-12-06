import logging
import tempfile
from pathlib import Path
import pandas as pd
from model_service import ModelUnavailable

LOGGER = logging.getLogger(__name__)
RESULT_COLUMNS = ["model_prediction", "not_probability", "off_probability", "model_confidence", "low_confidence", "processed_text", "model_version", "processing_error"]
ARABIC_COLUMNS = ["Model prediction", "NOT probability", "OFF probability", "Model confidence", "Low confidence", "Processed text", "Model version", "Processing error"]
class BatchError(ValueError): pass

def read_table(path, settings):
    path = Path(path)
    if path.suffix.lower() not in {".csv", ".xlsx"}: raise BatchError("Select a CSV or XLSX file.")
    if path.stat().st_size > settings.max_file_mb*1024*1024: raise BatchError("The file exceeds the allowed size limit.")
    try:
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path, nrows=settings.max_rows+1, dtype=str, keep_default_na=False)
        else:
            from openpyxl import load_workbook
            book = load_workbook(path, read_only=True, data_only=False)
            try:
                rows = book.active.iter_rows(values_only=True)
                header = next(rows)
                if any(not isinstance(v, str) or not v.strip() for v in header) or len(set(header)) != len(header): raise ValueError()
                values = []
                for row in rows:
                    values.append(row)
                    if len(values)>settings.max_rows: break
                frame = pd.DataFrame(values, columns=header).fillna("")
            finally: book.close()
    except Exception as exc:
        LOGGER.warning("Batch input could not be read: %s", exc, exc_info=True)
        raise BatchError("The file could not be read. Check its structure and encoding.") from None
    if len(frame)>settings.max_rows: raise BatchError("The file exceeds the allowed row limit.")
    if frame.empty: raise BatchError("The file contains no rows.")
    if any(c in frame.columns for c in RESULT_COLUMNS): raise BatchError("The file already contains result columns. Rename them first.")
    return frame

def classify_table(frame, column, service, progress=None):
    if not service.ready: raise ModelUnavailable("The model is currently unavailable.")
    if column not in frame.columns: raise BatchError("Select the text column.")
    if len(frame)>service.settings.max_rows: raise BatchError("The file exceeds the allowed row limit.")
    if any(c in frame.columns for c in RESULT_COLUMNS): raise BatchError("Result-column names conflict with existing columns.")
    records = [dict.fromkeys(RESULT_COLUMNS, None) for _ in range(len(frame))]
    valid = []
    for i, value in enumerate(frame[column]):
        try:
            if pd.isna(value): raise ValueError()
            text = str(value)
            service.validate(text)
            valid.append((i, text))
        except Exception as exc:
            LOGGER.info("Rejected batch row %d: %s", i, exc)
            records[i]["processing_error"] = "The text is empty, invalid, or exceeds the allowed limit."
    size = service.settings.batch_size
    for offset in range(0, len(valid), size):
        chunk = valid[offset:offset+size]
        try:
            predictions = service.predict_batch([text for _, text in chunk])
            if len(predictions)!=len(chunk): raise RuntimeError()
        except Exception:
            LOGGER.exception("Batch inference failed; retrying the chunk row by row")
            predictions=[]
            for _, text in chunk:
                try: predictions.append(service.predict(text))
                except Exception:
                    LOGGER.exception("Single-row fallback inference failed")
                    predictions.append(None)
        for (index, _), result in zip(chunk, predictions):
            if result is None: records[index]["processing_error"]="This row could not be analyzed."; continue
            records[index] = dict(zip(RESULT_COLUMNS, [result["prediction"], result["not_probability"], result["off_probability"], result["confidence"], result["low_confidence"], result["processed_text"], result["model_version"], ""]))
        if progress: progress(min(offset+size,len(valid))/max(1,len(valid)), desc="Analyzing rows")
    result = frame.copy()
    for name in RESULT_COLUMNS: result[name] = [r[name] for r in records]
    return result

def export_table(frame, directory):
    # A quoted CSV can still execute spreadsheet formulas; neutralize on export only.
    safe = frame.copy()
    def cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")): return "'" + value
        return value
    for column in safe.columns: safe[column]=safe[column].map(cell)
    safe.columns = [cell(str(c)) for c in safe.columns]
    path = Path(directory)/"classified.csv"
    safe.to_csv(path,index=False,encoding="utf-8-sig")
    return str(path)
