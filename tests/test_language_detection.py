from src.language_detection import detect_language
from src.translation import translate

def test_languages():
    assert detect_language('డెలివరీ చాలా ఆలస్యం')[0]=='te'
    assert detect_language('डिलीवरी बहुत देर हुई')[0]=='hi'
    assert detect_language('👍')[0]=='unknown'

def test_unavailable(monkeypatch):
    monkeypatch.setenv('MODEL_BACKEND','rules')
    text,status,error=translate('నమస్కారం','te')
    assert text=='నమస్కారం' and status=='unavailable' and error
