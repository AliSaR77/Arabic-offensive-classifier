"""All user-visible application copy in one English catalog."""

TEXT = {
    "title": "Arabic Offensive Language Classifier",
    "eyebrow": "LOCAL MARBERTV2 RESEARCH TOOL",
    "subtitle": "Analyze Arabic text for offensive-language patterns with a locally fine-tuned model.",
    "single": "Single Text",
    "batch": "Batch Analysis",
    "about": "Model & Results",
    "how": "How It Works",
    "input": "Arabic text to analyze",
    "placeholder": "Enter or paste Arabic text here…",
    "analyze": "Analyze Text",
    "clear": "Clear",
    "empty": "Your classification result will appear here.",
    "privacy": "**Privacy:** Inference runs locally. Text is not sent to an external prediction service or stored permanently by the application. Temporary batch files are removed periodically.",
    "ethics": "**Responsible use:** This is a research tool and can make both false-positive and false-negative errors. Use it to support human review—not as the sole basis for punishment, censorship, employment, education, legal, or disciplinary decisions.",
    "confidence": "Model confidence",
    "calibration": "Confidence is a model probability, not certainty, and may be uncalibrated. Manually review low-confidence results. Known limits: accuracy is much lower on unseen sources and dialects (Macro F1 0.715 on fully external MLMA text), neutral uses of sensitive words can be flagged as offensive, and the tool must never be the sole basis for a moderation decision.",
    "technical": "Technical Details",
    "file": "Data file",
    "column": "Text column",
    "batch_button": "Analyze File",
    "preview": "Results preview",
    "download": "Download Results",
    "batch_help": "Upload a CSV or XLSX file and select the column containing Arabic text. Original rows and columns are preserved and classification fields are added.",
    "about_text": """### Binary classifier
This application uses a fine-tuned MARBERTv2 model to classify Arabic text as **Offensive (OFF)** or **Not Offensive (NOT)**. It does not predict direct versus indirect offense; that would require a separately trained and evaluated component.

### Experiment 5 unified corpus
The active model was fine-tuned on a unified seven-dataset corpus containing **71,585 unique examples**. The data were split reproducibly into 80% training, 10% validation, and 10% held-out testing using random seed 42. The best checkpoint was selected using validation Macro F1.

### Reported evaluation
These are recorded notebook results, not measurements performed by this interface. On the complete 7,159-example held-out test set, accuracy was **92.14%** and Macro F1 was **92.05%** (NOT F1: 91.22%; OFF F1: 92.88%). On the 334-example held-out MLMA subset, accuracy was **84.43%** and Macro F1 was **78.45%** (NOT F1: 67.09%; OFF F1: 89.80%).

The held-out MLMA subset is not a fully independent external evaluation because other MLMA rows were included in Experiment 5 training and validation. Experiment 1 remains the leakage-safe external-generalization baseline.
""",
    "how_text": """### From input to classification
**1. Input** — You enter an Arabic sentence or upload a table.

**2. Training-compatible preprocessing** — The exact verified preprocessing removes Arabic diacritics and Tatweel, normalizes selected Alef forms, standardizes dataset placeholders, and cleans whitespace.

**3. Tokenization** — The saved MARBERTv2 tokenizer converts the text into model tokens, with a maximum length of 128 tokens.

**4. Local inference** — The fine-tuned model calculates scores for NOT and OFF on the machine running this application.

**5. Probabilities** — Softmax converts the two scores into probabilities.

**6. Result** — The class with the higher probability is displayed with confidence and review warnings. No natural-language prompt or external LLM is used for classification.
""",
}

EXAMPLES = [
    "شكراً لك على مساعدتك، أتمنى لك يوماً سعيداً.",
    "أختلف مع رأيك، لكنني أحترم وجهة نظرك.",
    "هذا التصرف غبي ومزعج.",
]
