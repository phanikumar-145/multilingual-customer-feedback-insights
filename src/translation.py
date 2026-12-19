from functools import lru_cache
from utils.config import setting
from utils.logger import logger

@lru_cache(maxsize=8)
def _translator(code):
    from transformers import pipeline
    model = {'hi':'Helsinki-NLP/opus-mt-hi-en', 'te':'Helsinki-NLP/opus-mt-tc-big-te-en', 'ta':'Helsinki-NLP/opus-mt-ta-en'}.get(code)
    if not model: raise ValueError('No configured translation model for this language')
    return pipeline('translation', model=model, model_kwargs={'local_files_only': setting('ALLOW_MODEL_DOWNLOAD','0') != '1'})

def translate(text, code):
    if code == 'en': return text, 'not_needed', ''
    if code == 'unknown': return text, 'unsupported', 'Unknown language'
    if setting('MODEL_BACKEND','rules') != 'transformers': return text, 'unavailable', 'Translation model not enabled'
    try:
        output = _translator(code)(text, max_length=256)[0]['translation_text']
        if not output.strip(): raise ValueError('Empty translation')
        return output, 'translated', ''
    except Exception as e:
        logger.warning('Translation unavailable for %s: %s', code, e)
        return text, 'failed', str(e)[:250]
