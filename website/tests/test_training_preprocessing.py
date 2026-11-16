from training_preprocessing import PREPROCESSING_VERSION, preprocess_text


def test_version_is_fixed_and_nonempty():
    assert PREPROCESSING_VERSION == "sdp2-unified-tweet-model-v1"


def test_exact_training_sequence():
    raw = "  @UsEr\tإِنَّ هــٰذَا   @URL  "
    assert preprocess_text(raw) == "USER ان هذا URL"


def test_removes_full_notebook_diacritic_ranges():
    assert preprocess_text("قُرْآنٌ ۖ") == "قران"


def test_only_documented_alef_variants_are_normalized():
    assert preprocess_text("إ أ آ ٱ ا") == "ا ا ا ا ا"


def test_placeholder_boundary_matches_notebook():
    assert preprocess_text("@username @urlish") == "@username @urlish"
