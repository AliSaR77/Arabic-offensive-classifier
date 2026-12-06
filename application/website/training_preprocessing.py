"""Training-compatible normalization used to create the ``tweet_model`` field.

The order and replacement spellings match the SDP2 data-preparation pipeline.
"""

import re


PREPROCESSING_VERSION = "sdp2-unified-tweet-model-v1"

_ARABIC_DIACRITICS = re.compile(
    r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]"
)


def preprocess_text(text: str) -> str:
    """Normalize raw text exactly as expected by the saved classifier."""

    text = str(text)
    text = re.sub(r"@user\b", "USER", text, flags=re.IGNORECASE)
    text = re.sub(r"@url\b", "URL", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    text = _ARABIC_DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")
    text = re.sub(r"[\u0625\u0623\u0622\u0671]", "\u0627", text)
    return re.sub(r"\s+", " ", text).strip()
