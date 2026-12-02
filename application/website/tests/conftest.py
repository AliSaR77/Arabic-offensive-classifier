import pytest
from config import Settings
from model_service import OffensiveLanguageClassifier
@pytest.fixture
def fake_service():
    # Test-only backend; never imported by app.py.
    service=OffensiveLanguageClassifier(Settings(max_chars=30,batch_size=2))
    service.ready=True
    service.status="Test model"
    service.reason="Tests only"
    service.preprocessor=lambda text:text.strip()
    service.metadata={"model_version":"test-only"}
    service._probabilities=lambda texts:[[0.2,0.8] for text in texts]
    return service
