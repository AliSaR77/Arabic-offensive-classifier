"""Sentence tracing, contextual plots, attribution and minimal-pair utilities."""
from __future__ import annotations

import html
import tempfile
from pathlib import Path

import pandas as pd


DISPLAY_COLUMNS = [
    "evidence_id",
    "search_word",
    "sentence",
    "source",
    "gold_label",
    "directness_label",
    "model_prediction",
    "off_probability",
    "prediction_correct",
]


class ResearchDataUnavailable(RuntimeError):
    pass


class WordTraceService:
    def __init__(self, evidence_path: Path, classifier):
        self.evidence_path = Path(evidence_path)
        self.classifier = classifier
        self.frame = self._load()

    def _load(self) -> pd.DataFrame:
        if not self.evidence_path.is_file():
            return pd.DataFrame(columns=DISPLAY_COLUMNS)
        frame = pd.read_csv(self.evidence_path, dtype=str, keep_default_na=False)
        required = {"evidence_id", "search_word", "sentence", "source", "gold_label"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Evidence file is missing required fields: {sorted(missing)}")
        for column in DISPLAY_COLUMNS:
            if column not in frame:
                frame[column] = ""
        return frame

    @property
    def available_words(self) -> list[str]:
        if self.frame.empty:
            return []
        return sorted(self.frame["search_word"].dropna().astype(str).unique().tolist())

    def _matches(self, word: str) -> pd.DataFrame:
        if word in self.available_words:
            return self.frame[self.frame["search_word"] == word].copy()
        matches = self.frame[
            self.frame["sentence"].astype(str).str.contains(word, regex=False, na=False)
        ].copy()
        identity = [column for column in ["source", "source_id", "sentence"] if column in matches]
        return matches.drop_duplicates(identity) if identity else matches.drop_duplicates()

    def search(self, word: str, limit: int = 200) -> tuple[pd.DataFrame, str]:
        word = (word or "").strip()
        if not word:
            return pd.DataFrame(columns=DISPLAY_COLUMNS), "Enter an Arabic word."
        if self.frame.empty:
            return pd.DataFrame(columns=DISPLAY_COLUMNS), "The evidence file has not been generated yet."
        matches = self._matches(word)
        if matches.empty:
            return pd.DataFrame(columns=DISPLAY_COLUMNS), "No matching corpus sentences were found."

        matches = matches.head(max(1, int(limit))).copy()
        missing_predictions = matches["model_prediction"].eq("")
        if missing_predictions.any() and getattr(self.classifier, "ready", False):
            texts = matches.loc[missing_predictions, "sentence"].tolist()
            results = self.classifier.predict_batch(texts)
            indices = matches.index[missing_predictions]
            for index, result in zip(indices, results):
                matches.loc[index, "model_prediction"] = result["prediction"]
                matches.loc[index, "off_probability"] = f'{result["off_probability"]:.6f}'
                matches.loc[index, "not_probability"] = f'{result["not_probability"]:.6f}'
                matches.loc[index, "prediction_correct"] = str(
                    result["prediction"] == matches.loc[index, "gold_label"]
                )

        returned = matches[DISPLAY_COLUMNS].copy()
        message = f"Found {len(self._matches(word)):,} occurrences; showing {len(returned):,}."
        if not getattr(self.classifier, "ready", False):
            message += " Install the local model bundle to calculate missing predictions and probabilities."
        return returned, message

    def export(self, visible: pd.DataFrame | list | None, folder: str | Path | None = None):
        if visible is None:
            return None
        frame = visible if isinstance(visible, pd.DataFrame) else pd.DataFrame(visible, columns=DISPLAY_COLUMNS)
        if frame.empty:
            return None
        target = Path(folder or tempfile.mkdtemp(prefix="word_trace_")) / "word_trace_evidence.csv"
        frame.to_csv(target, index=False, encoding="utf-8-sig")
        return str(target)

    def plot(self, word: str):
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            return None
        word = (word or "").strip()
        rows = self._matches(word)
        coordinate_sets = [
            ("original_pca_x", "original_pca_y", "Original MARBERTv2"),
            ("finetuned_pca_x", "finetuned_pca_y", "Fine-tuned MARBERTv2"),
        ]
        if rows.empty or not all(x in rows and y in rows for x, y, _ in coordinate_sets):
            return None
        for x, y, _ in coordinate_sets:
            rows[x] = pd.to_numeric(rows[x], errors="coerce")
            rows[y] = pd.to_numeric(rows[y], errors="coerce")
        if rows[[c for pair in coordinate_sets for c in pair[:2]]].notna().sum().sum() == 0:
            return None

        figure = make_subplots(rows=1, cols=2, subplot_titles=[c[2] for c in coordinate_sets])
        colors = {"OFF": "#dc2626", "NOT": "#2563eb"}
        for column, (x, y, _) in enumerate(coordinate_sets, start=1):
            valid = rows.dropna(subset=[x, y])
            for label in ["NOT", "OFF"]:
                group = valid[valid["gold_label"] == label]
                figure.add_trace(
                    go.Scatter(
                        x=group[x], y=group[y], mode="markers", name=label,
                        legendgroup=label, showlegend=column == 1,
                        marker={"color": colors[label], "size": 9, "opacity": 0.72},
                        customdata=group[["sentence", "source", "model_prediction"]].values,
                        hovertemplate="%{customdata[0]}<br>Source: %{customdata[1]}<br>Prediction: %{customdata[2]}<extra></extra>",
                    ), row=1, col=column,
                )
        figure.update_layout(
            title=f"Contextual representations for: {html.escape(word)}",
            height=470, template="plotly_white", margin={"l": 30, "r": 20, "t": 70, "b": 35},
        )
        return figure

    def compare_pair(self, original: str, edited: str):
        if not getattr(self.classifier, "ready", False):
            return pd.DataFrame(), pd.DataFrame(), "Install the local model bundle to run minimal-pair analysis."
        if not (original or "").strip() or not (edited or "").strip():
            return pd.DataFrame(), pd.DataFrame(), "Enter both the original and edited sentences."
        predictions = self.classifier.predict_batch([original, edited])
        summary = pd.DataFrame([
            {
                "version": name,
                "text": text,
                "prediction": result["prediction"],
                "OFF probability": round(result["off_probability"], 6),
                "NOT probability": round(result["not_probability"], 6),
            }
            for name, text, result in zip(["Original", "Edited"], [original, edited], predictions)
        ])
        attribution_rows = []
        for name, text in [("Original", original), ("Edited", edited)]:
            for item in self.classifier.integrated_gradients(text):
                attribution_rows.append({"version": name, **item})
        return summary, pd.DataFrame(attribution_rows), "Attribution scores explain the OFF logit locally; they are not proof of causality."
