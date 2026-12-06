import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    model_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("MODEL_DIR", str(ROOT / "models/marbertv2_experiment5"))
        ).resolve()
    )
    preprocessing_module: str = field(
        default_factory=lambda: os.getenv("PREPROCESSING_MODULE", "training_preprocessing")
    )
    # The bundled function was recovered and verified against the preparation
    # notebook. Set PREPROCESSING_VERIFIED=false to disable it explicitly.
    preprocessing_verified: bool = field(
        default_factory=lambda: os.getenv("PREPROCESSING_VERIFIED", "true").lower() == "true"
    )
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "auto"))
    max_length: int = 128
    max_chars: int = field(default_factory=lambda: int(os.getenv("MAX_CHARS", "5000")))
    max_rows: int = field(default_factory=lambda: int(os.getenv("MAX_ROWS", "1000")))
    max_file_mb: int = field(default_factory=lambda: int(os.getenv("MAX_FILE_MB", "10")))
    batch_size: int = field(default_factory=lambda: int(os.getenv("BATCH_SIZE", "16")))
    low_confidence: float = field(
        default_factory=lambda: float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.65"))
    )
    word_trace_data: Path = field(
        default_factory=lambda: Path(
            os.getenv("WORD_TRACE_DATA", str(ROOT / "research_data/word_trace_evidence.csv"))
        ).resolve()
    )
    two_branch_artifacts: Path = field(
        default_factory=lambda: Path(
            os.getenv("TWO_BRANCH_ARTIFACTS", str(ROOT / "two_branch_artifacts"))
        ).resolve()
    )

    def __post_init__(self):
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("Invalid DEVICE")
        if min(self.max_chars, self.max_rows, self.max_file_mb, self.batch_size) <= 0:
            raise ValueError("Limits must be positive")
        if not 0.5 <= self.low_confidence <= 1:
            raise ValueError("Invalid confidence threshold")
